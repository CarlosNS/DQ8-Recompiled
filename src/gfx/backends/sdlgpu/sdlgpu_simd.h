#pragma once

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
} // namespace dq8::gfx
