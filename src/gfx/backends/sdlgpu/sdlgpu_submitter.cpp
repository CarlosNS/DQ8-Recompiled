#include "gfx/backends/sdlgpu/sdlgpu_submitter.h"

#include "ThreadNaming.h"

#include <SDL3/SDL_error.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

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

GpuSubmissionTimes &gpuSubmissionTimes() {
    static GpuSubmissionTimes times;
    return times;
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
    for (const Running &running : m_running) {
        if (!running.shared)
            SDL_ReleaseGPUFence(m_device, running.fence);
    }
    m_running.clear();
    m_spare.clear();
    m_finished = 0u;
}

// The GPU finishes them in the order they were submitted.
void GpuSubmitter::collectFinished() {
    while (!m_running.empty() && SDL_QueryGPUFence(m_device, m_running.front().fence)) {
        // Else settle() does it.
        if (!m_running.front().shared)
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
    // One buffer for both: the early part is a copy pass before the rest.
    if (SDL_GPUCommandBuffer *commands = SDL_AcquireGPUCommandBuffer(m_device)) {
        {
            Timed timed(gpuSubmissionTimes().recording);
            submitted = work.early.replay(commands);
            submitted = work.main.replay(commands) && submitted;
        }
        {
            Timed timed(gpuSubmissionTimes().gpu);
            waitForRoom();
        }
        Timed timed(gpuSubmissionTimes().submitting);
        fence = SDL_SubmitGPUCommandBufferAndAcquireFence(commands);
    }
    work.releaseAll(m_device);
    const uint64_t serial = work.serial;
    work.early.clear();
    work.main.clear();
    if (fence) {
        std::lock_guard lock(m_runningMutex);
        m_running.push_back({fence, serial, job.fence != nullptr});
    }
    if (job.fence)
        job.fence->fence = fence;
    return fence != nullptr && submitted;
}

bool GpuSubmitter::submit(GpuWork &work, GpuSubmissionFence *fence) {
    if (fence)
        *fence = {};
    if (work.empty() && !fence)
        return true;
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
    std::unique_lock lock(m_mutex);
    m_performed.wait(lock, [&] { return m_jobs.empty(); });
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
        {
            std::lock_guard lock(m_runningMutex);
            collectFinished();
            if (m_finished.load(std::memory_order_acquire) >= serial)
                return;
            // All made and nothing left to ask about: it failed.
            if (made && m_running.empty())
                break;
        }
        std::this_thread::sleep_for(kFencePoll);
    }
    SDL_WaitForGPUIdle(m_device);
    m_finished.store(serial, std::memory_order_release);
}

bool GpuSubmitter::done(const GpuSubmissionFence &fence) {
    if (fence.submission != 0u) {
        std::lock_guard lock(m_mutex);
        if (m_made < fence.submission)
            return false;
    }
    return !fence.fence || SDL_QueryGPUFence(m_device, fence.fence);
}

bool GpuSubmitter::wait(const GpuSubmissionFence &fence) {
    if (fence.submission != 0u)
        waitMade(fence.submission);
    if (!fence.fence)
        return fence.submission == 0u || SDL_SetError("the submission failed");
    return SDL_QueryGPUFence(m_device, fence.fence) ||
           SDL_WaitForGPUFences(m_device, true, &fence.fence, 1u);
}

bool GpuSubmitter::settle(GpuSubmissionFence &fence) {
    const bool waited = [&] {
        Timed timed(gpuSubmissionTimes().fences);
        return wait(fence);
    }();
    if (fence.fence) {
        std::lock_guard lock(m_runningMutex);
        const auto running = std::find_if(m_running.begin(), m_running.end(),
                                          [&](const Running &entry) { return entry.fence == fence.fence; });
        if (running != m_running.end())
            running->shared = false;
        else
            SDL_ReleaseGPUFence(m_device, fence.fence);
    }
    fence = {};
    return waited;
}

} // namespace dq8::gfx
