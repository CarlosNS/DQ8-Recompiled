#include "gfx/backends/sdlgpu/sdlgpu_submitter.h"

#include "ThreadNaming.h"

#include <SDL3/SDL_error.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>

namespace dq8::gfx {

namespace {

// Not made yet, and made but not finished by the GPU. More than the frames in
// flight need; past them whoever records waits. Without a limit a game that
// outruns the GPU piles up command buffers with their vertices and textures
// until the memory is gone: the TrimUI Smart Pro stopped answering at all.
constexpr size_t kMostJobs = 3u;
constexpr size_t kMostRunning = 3u;

// Between two looks at whether the GPU is done, where two threads may wait for
// the same submission. A frame takes it tens of milliseconds.
constexpr std::chrono::microseconds kFencePoll{200};
// A lost device never finishes: go on, and let the next submission report it.
constexpr std::chrono::seconds kFencePatience{10};

// Long enough for the frames in flight.
constexpr std::chrono::seconds kExitPatience{2};

std::mutex g_permitMutex;
std::condition_variable g_permitChanged;
int g_permits = 0;
bool g_exiting = false;

bool threadAllowed(SDL_GPUDevice *device) {
#if defined(SDL_DQ8_GPU_EXTENSIONS) && SDL_DQ8_GPU_EXTENSIONS >= 2
    const char *value = std::getenv("DQ8_GFX_SUBMIT_THREAD");
    const char *driver = SDL_GetGPUDeviceDriver(device);
    return driver && std::strcmp(driver, "vulkan") == 0 && !(value && std::strcmp(value, "0") == 0);
#else
    (void)device;
    return false;
#endif
}

// DQ8_GFX_ARRANGE=0: the passes in the order the game asked for them.
bool arrangesPasses() {
    static const bool arranges = [] {
        const char *value = std::getenv("DQ8_GFX_ARRANGE");
        return !(value && std::strcmp(value, "0") == 0);
    }();
    return arranges;
}

// DQ8_GFX_STORE_ALL=1: every pass keeps all its targets, to compare.
bool dropsStores() {
    static const bool drops = std::getenv("DQ8_GFX_STORE_ALL") == nullptr;
    return drops;
}

// Adds the time it lives to a total.
class Timed {
public:
    explicit Timed(std::atomic<uint64_t> &total) : m_total(total), m_start(std::chrono::steady_clock::now()) {}
    ~Timed() {
        const auto spent = std::chrono::steady_clock::now() - m_start;
        m_total.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(spent).count(), std::memory_order_relaxed);
    }

private:
    std::atomic<uint64_t> &m_total;
    std::chrono::steady_clock::time_point m_start;
};

} // namespace

GpuSubmissionPermit::GpuSubmissionPermit() {
    std::unique_lock lock(g_permitMutex);
    // The process is ending: this thread has nothing left to do.
    g_permitChanged.wait(lock, [] { return !g_exiting; });
    ++g_permits;
}

GpuSubmissionPermit::~GpuSubmissionPermit() {
    std::lock_guard lock(g_permitMutex);
    --g_permits;
    g_permitChanged.notify_all();
}

void settleGpuForExit(SDL_GPUDevice *device) {
    if (!device)
        return;
    {
        std::unique_lock lock(g_permitMutex);
        g_exiting = true;
        if (!g_permitChanged.wait_for(lock, kExitPatience, [] { return g_permits == 0; }))
            return;
    }
    // On a thread of its own, since a lost device may never answer.
    auto idle = std::make_shared<std::promise<void>>();
    auto done = idle->get_future();
    std::thread([device, idle] {
        SDL_WaitForGPUIdle(device);
        idle->set_value();
    }).detach();
    done.wait_for(kExitPatience);
}

GpuSubmissionTimes &gpuSubmissionTimes() {
    static GpuSubmissionTimes times;
    return times;
}

namespace {

// Empty lists with memory of their own, for whoever fills the next ones. Kept
// in one place: each work with its own kept the longest lists of a battle many
// times over, well over 100 MB in all.
class VertexMemory {
public:
    void take(GsGpuVertices &vertices, GsGpuIndices &indices) {
        vertices = {};
        indices = {};
        std::lock_guard lock(m_mutex);
        if (m_free.empty())
            return;
        vertices = std::move(m_free.back().vertices);
        indices = std::move(m_free.back().indices);
        m_free.pop_back();
        m_bytes -= bytesOf(vertices, indices);
    }
    void give(GsGpuVertices &&vertices, GsGpuIndices &&indices) {
        vertices.clear();
        indices.clear();
        const size_t bytes = bytesOf(vertices, indices);
        std::lock_guard lock(m_mutex);
        if (m_bytes + bytes > kMostBytes)
            return;
        m_bytes += bytes;
        m_free.push_back({std::move(vertices), std::move(indices)});
    }

private:
    struct Lists {
        GsGpuVertices vertices;
        GsGpuIndices indices;
    };
    static constexpr size_t kMostBytes = 12u << 20u;
    static size_t bytesOf(const GsGpuVertices &vertices, const GsGpuIndices &indices) {
        return vertices.capacity() * sizeof(GsGpuVertex) + indices.capacity() * sizeof(uint32_t);
    }
    std::mutex m_mutex;
    std::vector<Lists> m_free;
    size_t m_bytes = 0u;
};

VertexMemory g_vertexMemory;

// Less than this is copied at once: not worth a list.
constexpr size_t kShortCopy = 32u * 1024u;

} // namespace

void GpuWork::VertexCopy::make() const {
    const size_t vertexBytes = vertices.size() * sizeof(GsGpuVertex);
    std::memcpy(to, vertices.data(), vertexBytes);
    gsWriteIndices(to + vertexBytes, indices, vertices.size());
}

void GpuWork::copyVertices(GsGpuVertices &vertices, GsGpuIndices &indices, uint8_t *to) {
    if (vertices.empty())
        return;
    const size_t held = vertices.size(), heldIndices = indices.size();
    VertexCopy copy{std::move(vertices), std::move(indices), to};
    if (held * sizeof(GsGpuVertex) + heldIndices * sizeof(uint32_t) <= kShortCopy) {
        copy.make();
        vertices = std::move(copy.vertices);
        indices = std::move(copy.indices);
        vertices.clear();
        indices.clear();
        return;
    }
    g_vertexMemory.take(vertices, indices);
    if (vertices.capacity() < held)
        vertices.reserve(held + held / 4u);
    if (indices.capacity() < heldIndices)
        indices.reserve(heldIndices + heldIndices / 4u);
    m_copies.push_back(std::move(copy));
}

void GpuWork::makeCopies() {
    for (VertexCopy &copy : m_copies) {
        copy.make();
        g_vertexMemory.give(std::move(copy.vertices), std::move(copy.indices));
    }
    m_copies.clear();
}

void GpuWork::releaseAll(SDL_GPUDevice *device) {
    for (SDL_GPUTexture *texture : releasedTextures)
        SDL_ReleaseGPUTexture(device, texture);
    for (SDL_GPUBuffer *buffer : releasedBuffers)
        SDL_ReleaseGPUBuffer(device, buffer);
    for (SDL_GPUTransferBuffer *buffer : releasedTransferBuffers)
        SDL_ReleaseGPUTransferBuffer(device, buffer);
    releasedTextures.clear();
    releasedBuffers.clear();
    releasedTransferBuffers.clear();
}

void GpuSubmitter::start(SDL_GPUDevice *device) {
    stop();
    m_device = device;
    if (threadAllowed(device))
        m_thread = std::thread([this] { run(); });
}

void GpuSubmitter::stop() {
    if (m_thread.joinable()) {
        {
            std::lock_guard lock(m_mutex);
            m_stopping = true;
        }
        m_queued.notify_one();
        m_thread.join();
        m_stopping = false;
    }
    for (const Running &running : m_running)
        SDL_ReleaseGPUFence(m_device, running.fence);
    m_running.clear();
    m_spare.clear();
    m_finished = 0u;
}

// The GPU finishes them in the order they were submitted.
void GpuSubmitter::collectFinished() {
    while (!m_running.empty() && SDL_QueryGPUFence(m_device, m_running.front().fence)) {
        SDL_ReleaseGPUFence(m_device, m_running.front().fence);
        m_finished.store(m_running.front().serial, std::memory_order_release);
        m_running.pop_front();
    }
}

uint64_t GpuSubmitter::finished() {
    std::lock_guard lock(m_runningMutex);
    collectFinished();
    return m_finished.load(std::memory_order_acquire);
}

void GpuSubmitter::waitForRoom() {
    const auto deadline = std::chrono::steady_clock::now() + kFencePatience;
    for (;;) {
        {
            std::lock_guard lock(m_runningMutex);
            collectFinished();
            if (m_running.size() < kMostRunning || std::chrono::steady_clock::now() > deadline)
                return;
        }
        std::this_thread::sleep_for(kFencePoll);
    }
}

bool GpuSubmitter::perform(Job &job) {
    GpuWork &work = job.work;
    bool submitted = true;
    SDL_GPUFence *fence = nullptr;
    const GpuSubmissionPermit permit;
    // One buffer for both: the early part is a copy pass before the rest.
    if (SDL_GPUCommandBuffer *commands = SDL_AcquireGPUCommandBuffer(m_device)) {
        {
            Timed timed(gpuSubmissionTimes().recording);
            work.makeCopies();
            submitted = work.early.replay(commands);
            const bool arranged = arrangesPasses() && work.main.arrangeInto(m_arranged);
            GpuCommands &main = arranged ? m_arranged : work.main;
            if (dropsStores())
                main.dropStores(work.passing);
            submitted = main.replay(commands) && submitted;
        }
        {
            Timed timed(gpuSubmissionTimes().gpu);
            waitForRoom();
        }
        Timed timed(gpuSubmissionTimes().submitting);
        fence = SDL_SubmitGPUCommandBufferAndAcquireFence(commands);
    }
    work.makeCopies(); // none left, unless there was no command buffer
    work.releaseAll(m_device);
    const uint64_t serial = work.serial;
    work.early.clear();
    work.main.clear();
    work.passing.clear();
    if (fence) {
        std::lock_guard lock(m_runningMutex);
        m_running.push_back({fence, serial});
    }
    if (job.fence)
        job.fence->failed = fence == nullptr;
    return fence != nullptr && submitted;
}

bool GpuSubmitter::submit(GpuWork &work, GpuSubmissionFence *fence) {
    if (fence)
        *fence = {};
    if (work.empty() && !fence)
        return true;
    if (fence)
        fence->serial = work.serial;
    Job job{std::move(work), fence};
    work = {};
    if (!m_thread.joinable()) {
        const bool performed = perform(job);
        work = std::move(job.work);
        return performed;
    }
    std::string error;
    {
        std::unique_lock lock(m_mutex);
        if (m_jobs.size() >= kMostJobs) {
            Timed timed(gpuSubmissionTimes().full);
            m_performed.wait(lock, [&] { return m_jobs.size() < kMostJobs; });
        }
        ++m_submitted;
        if (fence)
            fence->submission = m_submitted;
        m_jobs.push_back(std::move(job));
        if (!m_spare.empty()) {
            work = std::move(m_spare.back());
            m_spare.pop_back();
        }
        error.swap(m_error);
    }
    m_queued.notify_one();
    // Errors are per thread in SDL.
    return error.empty() || SDL_SetError("%s", error.c_str());
}

void GpuSubmitter::run() {
    ThreadNaming::SetCurrentThreadName("GpuSubmit");
    std::unique_lock lock(m_mutex);
    for (;;) {
        m_queued.wait(lock, [&] { return m_stopping || !m_jobs.empty(); });
        if (m_jobs.empty())
            return;
        // Stays in the queue, where submit() counts it; adding others does not
        // move it.
        Job &job = m_jobs.front();
        lock.unlock();
        const bool submitted = perform(job);
        lock.lock();
        if (!submitted)
            m_error = SDL_GetError();
        m_spare.push_back(std::move(job.work));
        m_jobs.pop_front();
        ++m_made;
        m_performed.notify_all();
    }
}

void GpuSubmitter::waitMade(uint64_t submission) {
    std::unique_lock lock(m_mutex);
    m_performed.wait(lock, [&] { return m_made >= submission; });
}

void GpuSubmitter::flush() {
    // Not for the queue to be empty, which it may never be while the game runs.
    std::unique_lock lock(m_mutex);
    const uint64_t last = m_submitted;
    m_performed.wait(lock, [&] { return m_made >= last; });
}

bool GpuSubmitter::waitForSerial(uint64_t serial) {
    const auto deadline = std::chrono::steady_clock::now() + kFencePatience;
    while (finished() < serial) {
        if (std::chrono::steady_clock::now() > deadline)
            return false;
        std::this_thread::sleep_for(kFencePoll);
    }
    return true;
}

void GpuSubmitter::waitFinished(uint64_t serial) {
    if (finished() >= serial)
        return;
    Timed timed(gpuSubmissionTimes().room);
    // Not for the jobs still to be made, which are later ones: the submitting
    // thread goes on with those meanwhile.
    const auto deadline = std::chrono::steady_clock::now() + kFencePatience;
    while (std::chrono::steady_clock::now() < deadline) {
        bool made;
        {
            std::lock_guard lock(m_mutex);
            made = m_jobs.empty();
        }
        if (finished() >= serial)
            return;
        {
            // All made and nothing left to ask about: it failed.
            std::lock_guard lock(m_runningMutex);
            if (made && m_running.empty())
                break;
        }
        std::this_thread::sleep_for(kFencePoll);
    }
    SDL_WaitForGPUIdle(m_device);
}

bool GpuSubmitter::done(const GpuSubmissionFence &fence) {
    if (fence.fence)
        return SDL_QueryGPUFence(m_device, fence.fence);
    if (fence.submission != 0u) {
        std::lock_guard lock(m_mutex);
        if (m_made < fence.submission)
            return false;
    }
    return fence.failed || finished() >= fence.serial;
}

bool GpuSubmitter::wait(const GpuSubmissionFence &fence) {
    if (fence.fence)
        return SDL_QueryGPUFence(m_device, fence.fence) ||
               SDL_WaitForGPUFences(m_device, true, &fence.fence, 1u);
    if (fence.submission != 0u)
        waitMade(fence.submission);
    if (fence.failed)
        return SDL_SetError("the submission failed");
    return waitForSerial(fence.serial) || SDL_SetError("the GPU does not finish");
}

bool GpuSubmitter::settle(GpuSubmissionFence &fence) {
    const bool waited = [&] {
        Timed timed(gpuSubmissionTimes().fences);
        return wait(fence);
    }();
    if (fence.fence)
        SDL_ReleaseGPUFence(m_device, fence.fence);
    fence = {};
    return waited;
}

} // namespace dq8::gfx
