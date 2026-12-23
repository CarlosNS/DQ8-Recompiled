#pragma once

#include <cstdint>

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

} // namespace dq8::gfx
