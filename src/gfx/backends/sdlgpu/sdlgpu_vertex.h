#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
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
using GsGpuIndices = std::vector<uint32_t, UnclearedAllocator<uint32_t>>;

// The indices are sent in 16 bits if there are few enough vertices, as there
// nearly always are. 0xffff itself can mean something else to a GPU.
inline size_t gsIndexSize(size_t vertices) { return vertices < 0xffffu ? sizeof(uint16_t) : sizeof(uint32_t); }
inline void gsWriteIndices(uint8_t *to, const GsGpuIndices &indices, size_t vertices) {
    if (gsIndexSize(vertices) == sizeof(uint32_t)) {
        if (!indices.empty())
            std::memcpy(to, indices.data(), indices.size() * sizeof(uint32_t));
        return;
    }
    // After whole vertices, so it is aligned.
    uint16_t *const out = reinterpret_cast<uint16_t *>(to);
    for (size_t i = 0u; i < indices.size(); ++i)
        out[i] = static_cast<uint16_t>(indices[i]);
}

} // namespace dq8::gfx
