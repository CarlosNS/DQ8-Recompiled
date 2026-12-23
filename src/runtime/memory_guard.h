// Watches the memory the system has left. On a console with 1 GB and no swap
// the graphics driver's own grows for as long as the game runs, and in the end
// the system kills the game with the player's progress in it. Before that, the
// game saves its whole state, starts again and goes on from there: a pause of
// some seconds.
#pragma once

#include <functional>
#include <memory>

namespace dq8 {

class MemoryGuard {
public:
    // `renew` saves and starts again; it is asked again while memory stays
    // low. PS2X_RENEW_BELOW_MB says when (0, the default: never). Every
    // PS2X_MEMORY_LOG seconds (0: never) a line in the log tells what is left.
    explicit MemoryGuard(std::function<void()> renew);
    ~MemoryGuard();

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace dq8
