// The settings menu over the GPU renderer's window, on a handheld.
#pragma once

#include "gfx/backends/sdlgpu/sdlgpu_window.h"

#include <memory>
#include <string>

class PS2Runtime;

namespace dq8::gfx {
class SdlGpuBackend;
}

namespace dq8 {

class GameConfig;
class SaveSlots;

class GpuGameMenu : public gfx::SdlGpuOverlay {
public:
    // Reads the pad, on the window's thread, each time its state is new.
    virtual void update() = 0;
    // Once the game has ended.
    virtual void close() = 0;
};

// Null, with the reason in `error`, when it cannot be drawn. `backend` has its
// window; what it is given must outlive the menu.
std::unique_ptr<GpuGameMenu> createGpuGameMenu(PS2Runtime &runtime, gfx::SdlGpuBackend &backend, GameConfig &config,
                                               SaveSlots &slots, bool sound, bool atStart, std::string &error);

} // namespace dq8
