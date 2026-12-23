#include "memory_guard.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>

namespace dq8 {

namespace {

// A game that starts with little memory would only start again and again.
constexpr long kFirstRenewalSeconds = 300;
constexpr long kCheckSeconds = 2;

// The value of a "Name:   123 kB" line, in MB; -1 when it is not there.
long megabytesIn(const char *file, const char *name) {
    std::FILE *const lines = std::fopen(file, "re");
    if (!lines)
        return -1;
    char line[200];
    long result = -1;
    const size_t length = std::strlen(name);
    while (std::fgets(line, sizeof(line), lines)) {
        if (std::strncmp(line, name, length) == 0 && line[length] == ':') {
            result = std::strtol(line + length + 1u, nullptr, 10) / 1024;
            break;
        }
    }
    std::fclose(lines);
    return result;
}

long numberFrom(const char *variable) {
    const char *const value = std::getenv(variable);
    return value ? std::strtol(value, nullptr, 10) : 0;
}

} // namespace

struct MemoryGuard::Impl {
    std::function<void()> renew;
    const long below = numberFrom("PS2X_RENEW_BELOW_MB");
    const long logEvery = numberFrom("PS2X_MEMORY_LOG");
    std::mutex mutex;
    std::condition_variable wake;
    bool stopping = false;
    std::thread thread;

    void run() {
        int low = 0;
        long nextLog = 0;
        for (long seconds = 0;; seconds += kCheckSeconds) {
            // What could still go out to a swap file counts too.
            const long swap = std::max(megabytesIn("/proc/meminfo", "SwapFree"), 0L);
            const long memory = megabytesIn("/proc/meminfo", "MemAvailable");
            const long available = memory < 0 ? -1 : memory + swap;
            if (logEvery > 0 && seconds >= nextLog) {
                std::fprintf(stderr, "[memory] after %ld min: %ld MB available (%ld of swap), the game holds %ld MB\n",
                             seconds / 60, available, swap, megabytesIn("/proc/self/status", "VmRSS"));
                nextLog += logEvery;
            }
            low = available >= 0 && available < below ? low + 1 : 0;
            if (low >= 2 && seconds >= kFirstRenewalSeconds) {
                std::fprintf(stderr, "[memory] %ld MB available: the game saves and starts again\n", available);
                renew();
            }
            std::unique_lock lock(mutex);
            if (wake.wait_for(lock, std::chrono::seconds(kCheckSeconds), [this] { return stopping; }))
                return;
        }
    }
};

MemoryGuard::MemoryGuard(std::function<void()> renew) : m_impl(std::make_unique<Impl>()) {
    m_impl->renew = std::move(renew);
    if (m_impl->below > 0 || m_impl->logEvery > 0)
        m_impl->thread = std::thread([this] { m_impl->run(); });
}

MemoryGuard::~MemoryGuard() {
    {
        std::lock_guard lock(m_impl->mutex);
        m_impl->stopping = true;
    }
    m_impl->wake.notify_all();
    if (m_impl->thread.joinable())
        m_impl->thread.join();
}

} // namespace dq8
