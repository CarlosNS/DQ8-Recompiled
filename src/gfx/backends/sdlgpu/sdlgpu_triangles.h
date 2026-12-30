// Four triangles at a time: where their corners are, and which of them fall
// between the pixels of the target.
#pragma once

#include "gfx/backends/sdlgpu/sdlgpu_simd.h"
#include "runtime/gs/gs_types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace dq8::gfx {

// missesPixels() of four triangles: `x` and `y` by corner, in pixels of the GS,
// and `left` to `bottom` the least and the most of them. True in the lanes of
// those that miss.
inline __m128 missPixels(const __m128 (&x)[3], const __m128 (&y)[3], __m128 left, __m128 right, __m128 top,
                         __m128 bottom, float scale) {
    const __m128 near = _mm_set1_ps(0.035f), half = _mm_set1_ps(0.5f), scales = _mm_set1_ps(scale);
    const __m128 minus = _mm_set1_ps(-0.0f), far = _mm_set1_ps(8192.0f), span = _mm_set1_ps(3.0f);
    const auto sample = [&](__m128 value) { return _mm_sub_ps(_mm_mul_ps(_mm_add_ps(value, half), scales), half); };
    left = _mm_sub_ps(sample(left), near);
    top = _mm_sub_ps(sample(top), near);
    right = _mm_add_ps(sample(right), near);
    bottom = _mm_add_ps(sample(bottom), near);
    const __m128 small = _mm_and_ps(
        _mm_and_ps(_mm_cmplt_ps(_mm_sub_ps(right, left), span), _mm_cmplt_ps(_mm_sub_ps(bottom, top), span)),
        _mm_and_ps(_mm_cmplt_ps(_mm_andnot_ps(minus, left), far), _mm_cmplt_ps(_mm_andnot_ps(minus, top), far)));
    const __m128 firstColumn = _mm_ceil_ps(left);
    __m128 row = _mm_ceil_ps(top);
    __m128 rowIn = _mm_and_ps(small, _mm_and_ps(_mm_cmple_ps(row, bottom), _mm_cmple_ps(firstColumn, right)));
    if (!simdAny(rowIn))
        return small;
    const __m128 px[3] = {sample(x[0]), sample(x[1]), sample(x[2])}, py[3] = {sample(y[0]), sample(y[1]), sample(y[2])};
    __m128 dx[3], dy[3], slack[3];
    for (uint32_t i = 0u; i < 3u; ++i) {
        const uint32_t next = i == 2u ? 0u : i + 1u;
        dx[i] = _mm_sub_ps(px[next], px[i]);
        dy[i] = _mm_sub_ps(py[next], py[i]);
    }
    // Twice the area; its sign on all.
    const __m128 area = _mm_sub_ps(_mm_mul_ps(dx[2], dy[0]), _mm_mul_ps(dx[0], dy[2]));
    const __m128 sign = _mm_and_ps(_mm_cmplt_ps(area, _mm_setzero_ps()), minus);
    for (uint32_t i = 0u; i < 3u; ++i) {
        dx[i] = _mm_xor_ps(dx[i], sign);
        dy[i] = _mm_xor_ps(dy[i], sign);
        slack[i] = _mm_mul_ps(_mm_set1_ps(-0.035f), _mm_add_ps(_mm_andnot_ps(minus, dx[i]), _mm_andnot_ps(minus, dy[i])));
    }
    const __m128 one = _mm_set1_ps(1.0f);
    __m128 covers = _mm_setzero_ps();
    do {
        const __m128 along[3] = {_mm_mul_ps(dx[0], _mm_sub_ps(row, py[0])), _mm_mul_ps(dx[1], _mm_sub_ps(row, py[1])),
                                 _mm_mul_ps(dx[2], _mm_sub_ps(row, py[2]))};
        __m128 column = firstColumn, in = rowIn;
        do {
            const auto within = [&](uint32_t i) {
                return _mm_cmpge_ps(_mm_sub_ps(along[i], _mm_mul_ps(dy[i], _mm_sub_ps(column, px[i]))), slack[i]);
            };
            covers = _mm_or_ps(covers, _mm_and_ps(_mm_and_ps(in, within(0u)), _mm_and_ps(within(1u), within(2u))));
            column = _mm_add_ps(column, one);
            in = _mm_andnot_ps(covers, _mm_and_ps(in, _mm_cmple_ps(column, right)));
        } while (simdAny(in));
        row = _mm_add_ps(row, one);
        rowIn = _mm_andnot_ps(covers, _mm_and_ps(rowIn, _mm_cmple_ps(row, bottom)));
    } while (simdAny(rowIn));
    return _mm_andnot_ps(covers, small);
}

// Where the vertices of some triangles are, taken in one go and by coordinate:
// they come from another core, and one after the other they can be asked for in
// time.
struct GsTrianglePlaces {
    static constexpr size_t kTriangles = 64u, kVertices = 3u * kTriangles;
    alignas(16) float x[kVertices + 4u], y[kVertices + 4u]; // in pixels of the target
    uint32_t made[kVertices];                               // their places in the vertex buffer

    // False if one of them is nowhere.
    bool take(const GSVertex *from, size_t count, float offsetX, float offsetY) {
        const __m128 offsetsX = _mm_set1_ps(offsetX), offsetsY = _mm_set1_ps(offsetY);
        __m128 wrong = _mm_setzero_ps();
        const auto pair = [](const GSVertex *vertex) {
            static_assert(offsetof(GSVertex, y) == offsetof(GSVertex, x) + 4u);
            return _mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(&vertex[0].x))),
                                reinterpret_cast<const __m64 *>(&vertex[1].x));
        };
        const auto put = [&](size_t i, __m128 low, __m128 high) {
            const __m128 nowX = _mm_sub_ps(_mm_shuffle_ps(low, high, _MM_SHUFFLE(2, 0, 2, 0)), offsetsX);
            const __m128 nowY = _mm_sub_ps(_mm_shuffle_ps(low, high, _MM_SHUFFLE(3, 1, 3, 1)), offsetsY);
            _mm_store_ps(x + i, nowX);
            _mm_store_ps(y + i, nowY);
            wrong = _mm_or_ps(wrong, _mm_or_ps(_mm_sub_ps(nowX, nowX), _mm_sub_ps(nowY, nowY)));
        };
        size_t i = 0u;
        for (; i + 4u <= count; i += 4u) {
            const char *const ahead = reinterpret_cast<const char *>(from + i) + 512u;
            _mm_prefetch(ahead, _MM_HINT_T0);
            _mm_prefetch(ahead + 64, _MM_HINT_T0);
            _mm_prefetch(ahead + 128, _MM_HINT_T0);
            put(i, pair(from + i), pair(from + i + 2u));
        }
        if (i < count) {
            GSVertex rest[4];
            for (size_t j = 0u; j < 4u; ++j) {
                rest[j].x = from[std::min(i + j, count - 1u)].x;
                rest[j].y = from[std::min(i + j, count - 1u)].y;
            }
            put(i, pair(rest), pair(rest + 2));
        }
        return simdAll(_mm_cmpeq_ps(wrong, _mm_setzero_ps()));
    }

    // The corners of four triangles that start at `at`.
    void corners(const uint32_t (&at)[4], __m128 (&outX)[3], __m128 (&outY)[3]) const {
        if (at[1] == at[0] + 1u && at[2] == at[0] + 2u && at[3] == at[0] + 3u) { // a strip goes on
            for (uint32_t corner = 0u; corner < 3u; ++corner) {
                outX[corner] = _mm_loadu_ps(x + at[0] + corner);
                outY[corner] = _mm_loadu_ps(y + at[0] + corner);
            }
            return;
        }
#if defined(USE_SSE2NEON)
        if (at[1] == at[0] + 3u && at[2] == at[1] + 3u && at[3] == at[2] + 3u) { // loose ones
            const float32x4x3_t allX = vld3q_f32(x + at[0]), allY = vld3q_f32(y + at[0]);
            for (uint32_t corner = 0u; corner < 3u; ++corner) {
                outX[corner] = vreinterpretq_m128_f32(allX.val[corner]);
                outY[corner] = vreinterpretq_m128_f32(allY.val[corner]);
            }
            return;
        }
#endif
        for (uint32_t corner = 0u; corner < 3u; ++corner) {
            const uint32_t a = at[0] + corner, b = at[1] + corner, c = at[2] + corner, d = at[3] + corner;
            outX[corner] = _mm_setr_ps(x[a], x[b], x[c], x[d]);
            outY[corner] = _mm_setr_ps(y[a], y[b], y[c], y[d]);
        }
    }
};

} // namespace dq8::gfx
