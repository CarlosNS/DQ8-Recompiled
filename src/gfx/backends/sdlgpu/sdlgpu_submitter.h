// Hands recorded command buffers to the GPU driver, from a thread of its own
// where SDL allows it.
#pragma once

#include <SDL3/SDL_gpu.h>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

namespace dq8::gfx {

// The fence of a submission that may still be on its way to the driver. Only
// GpuSubmitter reads or writes it until that submission has been made.
struct GpuSubmissionFence {
    SDL_GPUFence *fence = nullptr;
    uint64_t submission = 0u;
};

// Submitting a frame costs the TrimUI Smart Pro's driver some 30 ms of CPU
// time, which the GS thread spends better on the next frame.
//
// Submissions reach the driver in the order of the submit() calls. One thread
// submits; any thread may wait for a fence.
class GpuSubmitter {
public:
    ~GpuSubmitter() { stop(); }

    // Without the project's SDL, on Metal, or with DQ8_GFX_SUBMIT_THREAD=0,
    // submit() talks to the driver itself.
    void start(SDL_GPUDevice *device);
    // After the last submission has been made.
    void stop();

    // Submits `first` and then `second`; either may be null. `fence`, when
    // given, completes with the last of them, and has to stay where it is
    // until settled. False (SDL_GetError): this submission, or one made by the
    // thread since the last call, failed.
    bool submit(SDL_GPUCommandBuffer *first, SDL_GPUCommandBuffer *second, GpuSubmissionFence *fence);
    // Until the driver has everything submitted so far.
    void flush();

    // Whether the GPU is done with it, without waiting.
    bool done(const GpuSubmissionFence &fence);
    // Until the GPU is done with it.
    bool wait(const GpuSubmissionFence &fence);
    // The same, and lets go of the fence.
    bool settle(GpuSubmissionFence &fence);

private:
    struct Job {
        SDL_GPUCommandBuffer *first = nullptr, *second = nullptr;
        GpuSubmissionFence *fence = nullptr;
    };
    bool perform(const Job &job);
    void waitForRoom();
    void run();
    void waitMade(uint64_t submission);

    SDL_GPUDevice *m_device = nullptr;
    std::thread m_thread;
    std::mutex m_mutex;
    std::condition_variable m_queued, m_performed;
    std::deque<Job> m_jobs;
    uint64_t m_submitted = 0u; // by submit()
    uint64_t m_made = 0u;      // passed on to the driver
    std::string m_error;       // of a job whose submit() call had returned
    // Of submissions the GPU may still be at, oldest first. For the thread
    // that performs the jobs.
    std::deque<SDL_GPUFence *> m_running;
    bool m_stopping = false;
};

} // namespace dq8::gfx
