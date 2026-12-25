#pragma once

#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace dq8::gfx {

// One vertex as the pipeline consumes it. Positions stay in GS window pixels
// so resolution scaling is entirely a viewport concern.
struct GsGpuVertex {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;  // normalised depth, 0..1
    float q = 1.0f;
    float s = 0.0f;
    float t = 0.0f;
    uint8_t r = 0u, g = 0u, b = 0u, a = 0u;       // of 255
    uint8_t fog = 255u, unused[3] = {0u, 0u, 0u};   // of 255
};
static_assert(sizeof(GsGpuVertex) == 32u, "vertex layout must match gs_draw.vert");

// Making room for vertices that are about to be written need not clear it:
// that took half as long as working the triangles out.
template <typename T>
struct UnclearedAllocator : std::allocator<T> {
    template <typename U>
    struct rebind {
        using other = UnclearedAllocator<U>;
    };
    template <typename U>
    void construct(U *) noexcept {
        static_assert(std::is_trivially_destructible_v<U> && std::is_trivially_copyable_v<U>);
    }
    template <typename U, typename... Args>
    void construct(U *at, Args &&...args) {
        ::new (static_cast<void *>(at)) U(std::forward<Args>(args)...);
    }
};
// What resize() adds holds anything until it is written.
using GsGpuVertices = std::vector<GsGpuVertex, UnclearedAllocator<GsGpuVertex>>;

} // namespace dq8::gfx
