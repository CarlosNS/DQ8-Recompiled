// Tells SDL and the GPU driver the work the renderer noted down, from a thread
// of its own where SDL allows it.
#pragma once

#include "gfx/backends/sdlgpu/sdlgpu_commands.h"
#include "gfx/backends/sdlgpu/sdlgpu_vertex.h"

#include <SDL3/SDL_gpu.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace dq8::gfx {

// Where the way to the GPU spends its time, in nanoseconds since the start.
struct GpuSubmissionTimes {
    std::atomic<uint64_t> full{0u};     // the renderer, waiting for a job to finish
    std::atomic<uint64_t> fences{0u};   // the renderer, waiting for the GPU's results
    std::atomic<uint64_t> recording{0u}; // telling SDL
    std::atomic<uint64_t> gpu{0u};      // waiting for the GPU to finish older work
    std::atomic<uint64_t> submitting{0u};
    std::atomic<uint64_t> room{0u};     // the renderer, waiting for an upload buffer
    std::atomic<uint64_t> uploadBytes{0u}; // not a time: the memory of the upload buffers
    std::atomic<uint64_t> textureBytes{0u}, vertexBytes{0u}; // nor these: sent through them
    std::atomic<uint64_t> submissions{0u}, shown{0u}; // pictures in the window
    std::atomic<uint64_t> pictures{0u}; // the renderer, waiting for a picture to be shown
    std::atomic<uint64_t> acquiring{0u}, showing{0u}; // the window thread: for a place to show it, and in all
};
GpuSubmissionTimes &gpuSubmissionTimes();

// Held around making a submission while the game runs.
class GpuSubmissionPermit {
public:
    GpuSubmissionPermit();
    ~GpuSubmissionPermit();
    GpuSubmissionPermit(const GpuSubmissionPermit &) = delete;
    GpuSubmissionPermit &operator=(const GpuSubmissionPermit &) = delete;
};

// For ending the process without closing the device: no submission starts any
// more, and the GPU finishes those it has, or a short while passes. The PowerVR
// driver never frees the memory of a process that ends with work under way.
void settleGpuForExit(SDL_GPUDevice *device);

// A submission to wait for, which may still be on its way to the driver. Only
// GpuSubmitter reads or writes it until that submission has been made.
struct GpuSubmissionFence {
    // Of a submission made elsewhere, and then the caller's own. Those of
    // GpuSubmitter stay there: the PowerVR driver loses a fence that one thread
    // waits for while another asks about it.
    SDL_GPUFence *fence = nullptr;
    uint64_t submission = 0u;
    uint64_t serial = 0u; // of the work
    bool failed = false;
};

// What one submission does. `early` goes before `main`, whatever the order they
// were written in; then `released` is let go of, which SDL puts off until the
// GPU has finished with it.
struct GpuWork {
    GpuCommands early, main;
    std::vector<SDL_GPUTexture *> releasedTextures;
    std::vector<SDL_GPUBuffer *> releasedBuffers;
    std::vector<SDL_GPUTransferBuffer *> releasedTransferBuffers;
    uint64_t serial = 0u;
    // Targets whose contents nobody needs after this work.
    std::vector<SDL_GPUTexture *> passing;

    // Vertices still to be put in the upload buffer the draws read them from:
    // copying them there is left to the thread that submits.
    struct VertexCopy {
        GsGpuVertices vertices;
        GsGpuIndices indices;
        uint8_t *to = nullptr;
        void make() const;
    };
    // Takes both lists, the indices to go after the vertices, and leaves empty
    // ones there with memory of their own from an earlier turn.
    void copyVertices(GsGpuVertices &vertices, GsGpuIndices &indices, uint8_t *to);
    void makeCopies();

    bool empty() const { return early.empty() && main.empty(); }
    void releaseAll(SDL_GPUDevice *device);

private:
    std::vector<VertexCopy> m_copies; // to be made
};

// Submitting a frame costs the TrimUI Smart Pro's driver some 30 ms of CPU
// time, and recording it another 10 to 15, which the GS thread spends better on
// the next frame.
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

    // Takes `work` and leaves an empty one there. `fence`, when given,
    // completes with it, and has to stay where it is until settled. False
    // (SDL_GetError): this submission, or one made by the thread since the last
    // call, failed.
    bool submit(GpuWork &work, GpuSubmissionFence *fence);
    // The serial of the last work the GPU is known to have finished, with all
    // before it. Asks the driver first about what was not finished last time.
    uint64_t finished();
    // Until that is `serial` or later. For the thread that calls submit(), with
    // the serial of something submitted.
    void waitFinished(uint64_t serial);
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
        GpuWork work;
        GpuSubmissionFence *fence = nullptr;
    };
    bool perform(Job &job);
    // Lets go of the submissions the GPU has finished. Caller holds
    // m_runningMutex.
    void collectFinished();
    void waitForRoom();
    void run();
    void waitMade(uint64_t submission);
    // Until the GPU has finished it; false: it took too long.
    bool waitForSerial(uint64_t serial);

    SDL_GPUDevice *m_device = nullptr;
    std::thread m_thread;
    std::mutex m_mutex;
    std::condition_variable m_queued, m_performed;
    std::deque<Job> m_jobs;
    std::vector<GpuWork> m_spare; // done and emptied; they keep their memory
    GpuCommands m_arranged;       // of the job being made
    std::atomic<uint64_t> m_finished{0u};
    uint64_t m_submitted = 0u; // by submit()
    uint64_t m_made = 0u;      // passed on to the driver
    std::string m_error;       // of a job whose submit() call had returned
    // Submissions the GPU may still be at, oldest first. Nobody holds their
    // mutex while waiting for one of them.
    std::mutex m_runningMutex;
    struct Running {
        SDL_GPUFence *fence = nullptr;
        uint64_t serial = 0u;
    };
    std::deque<Running> m_running;
    bool m_stopping = false;
};

} // namespace dq8::gfx
