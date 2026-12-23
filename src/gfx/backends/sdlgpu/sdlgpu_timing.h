#pragma once

#include <array>
#include <cstdint>

namespace dq8::gfx {

// What the renderer holds on the GPU, by the size it asked SDL for. The copies
// SDL makes when a texture or a buffer is cycled are not in it.
struct GpuHeldMemory {
    enum Kind : int { kTextures, kTargets, kBuffers, kKinds };
    std::array<uint32_t, kKinds> count{};
    std::array<uint64_t, kKinds> bytes{};
};

GpuHeldMemory gpuHeldMemory();

} // namespace dq8::gfx
