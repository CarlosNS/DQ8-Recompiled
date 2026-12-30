#pragma once

#include <cstdint>

// The SSE4.1 intrinsics, on ARM64 as sse2neon's.
#if defined(USE_SSE2NEON)
#include "sse2neon.h"
#else
#include <smmintrin.h>
#endif

namespace dq8::gfx {
// Of a comparison's result: holds in all four, or in any.
inline bool simdAll(__m128 mask) {
#if defined(USE_SSE2NEON)
    return vminvq_u32(vreinterpretq_u32_m128(mask)) != 0u;
#else
    return _mm_movemask_ps(mask) == 15;
#endif
}
inline bool simdAny(__m128 mask) {
#if defined(USE_SSE2NEON)
    return vmaxvq_u32(vreinterpretq_u32_m128(mask)) != 0u;
#else
    return _mm_movemask_ps(mask) != 0;
#endif
}
// A bit for each of the four it holds in.
inline uint32_t simdLanes(__m128 mask) {
#if defined(USE_SSE2NEON)
    constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
    return vaddvq_u32(vandq_u32(vreinterpretq_u32_m128(mask), vld1q_u32(kBits)));
#else
    return static_cast<uint32_t>(_mm_movemask_ps(mask));
#endif
}
} // namespace dq8::gfx
