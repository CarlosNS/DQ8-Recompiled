#include "gfx/backends/sdlgpu/sdlgpu_submitter.h"

#include "ThreadNaming.h"

#include <SDL3/SDL_error.h>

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

} // namespace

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
    for (SDL_GPUFence *fence : m_running)
        SDL_ReleaseGPUFence(m_device, fence);
    m_running.clear();
}

void GpuSubmitter::waitForRoom() {
    while (!m_running.empty()) {
        SDL_GPUFence *oldest = m_running.front();
        if (!SDL_QueryGPUFence(m_device, oldest)) {
            if (m_running.size() < kMostRunning)
                return;
            // A lost device: the submission itself reports it.
            SDL_WaitForGPUFences(m_device, true, &oldest, 1u);
        }
        SDL_ReleaseGPUFence(m_device, oldest);
        m_running.pop_front();
    }
}

bool GpuSubmitter::perform(const Job &job) {
    waitForRoom();
    SDL_GPUCommandBuffer *last = job.second ? job.second : job.first;
    bool submitted = true;
    if (job.first && job.first != last)
        submitted = SDL_SubmitGPUCommandBuffer(job.first);
    if (!last)
        return true;
    SDL_GPUFence *fence = SDL_SubmitGPUCommandBufferAndAcquireFence(last);
    // A fence somebody asked for is waited for by them.
    if (job.fence)
        job.fence->fence = fence;
    else if (fence)
        m_running.push_back(fence);
    return fence != nullptr && submitted;
}

bool GpuSubmitter::submit(SDL_GPUCommandBuffer *first, SDL_GPUCommandBuffer *second,
                          GpuSubmissionFence *fence) {
    if (fence)
        *fence = {};
    if (!first && !second)
        return !fence;
    const Job job{first, second, fence};
    if (!m_thread.joinable())
        return perform(job);
    std::string error;
    {
        std::unique_lock lock(m_mutex);
        m_performed.wait(lock, [&] { return m_jobs.size() < kMostJobs; });
        ++m_submitted;
        if (fence)
            fence->submission = m_submitted;
        m_jobs.push_back(job);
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
        const Job job = m_jobs.front();
        lock.unlock();
        const bool submitted = perform(job);
        lock.lock();
        if (!submitted)
            m_error = SDL_GetError();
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
    const bool waited = wait(fence);
    if (fence.fence)
        SDL_ReleaseGPUFence(m_device, fence.fence);
    fence = {};
    return waited;
}

} // namespace dq8::gfx
