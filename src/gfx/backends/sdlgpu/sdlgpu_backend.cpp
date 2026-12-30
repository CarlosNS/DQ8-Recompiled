#include "gfx/backends/sdlgpu/sdlgpu_backend.h"

#include "gfx/backends/sdlgpu/sdlgpu_device.h"
#include "gfx/backends/sdlgpu/sdlgpu_input.h"
#include "gfx/backends/sdlgpu/sdlgpu_simd.h"
#include "gfx/backends/sdlgpu/sdlgpu_targets.h"
#include "gfx/backends/sdlgpu/sdlgpu_textures.h"
#include "gfx/backends/sdlgpu/sdlgpu_triangles.h"
#include "gfx/gs/gs_held_writes.h"
#include "gfx/gs/gs_state.h"
#include "gfx/gs/gs_transfer.h"
#include "gfx/gs/gs_vram.h"
#include "runtime/gs/gs_depth_probe.h"
#include "runtime/gs/ps2_gs_psmct16.h"
#include "runtime/gs/ps2_gs_psmct32.h"
#include "runtime/gs/ps2_gs_psmt8.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

// Debug accounting published by ps2xRuntime's GIF frontend (gs_frontend.cpp).
// Declared here rather than in a header so measuring costs no rebuild of the
// recompiled corpus, which includes those headers.
extern "C++" {
extern std::atomic<bool> g_gsFrontendTiming;
extern std::atomic<uint64_t> g_gsFrontendPacketNanos;
extern std::atomic<uint64_t> g_gsFrontendPacketCount;
extern std::atomic<uint64_t> g_gsUploadNativeNanos;
extern std::atomic<uint64_t> g_gsUploadNativeCount;
}

// The movie and EE counters live in ps2xRuntime's MPEG stub and EE scheduler.
// The GS dump tools, which have neither, define them in guest_stubs.cpp: a
// weak definition here would do for GCC and Clang, but MSVC has none, and a
// second one breaks the game's link there.
extern "C++" {
extern std::atomic<uint64_t> g_mpegGetPictureNanos;
extern std::atomic<uint64_t> g_mpegGetPictureCount;
extern std::atomic<uint64_t> g_mpegWriteFrameNanos;
extern std::atomic<uint64_t> g_mpegWriteFrameCount;
extern std::atomic<uint64_t> g_mpegDemuxNanos;
extern std::atomic<uint64_t> g_mpegDemuxCount;
extern std::atomic<uint64_t> g_mpegDemuxRefusedCount;
extern std::atomic<uint64_t> g_mpegPendingEsPeakBytes;
extern std::atomic<uint64_t> g_eeGuestDispatchCount;
extern std::atomic<uint64_t> g_eeTransferThrowCount;
extern std::atomic<uint64_t> g_eeTransferSuspendCount;
extern std::atomic<uint64_t> g_eeRunLoopIterations;
extern std::atomic<uint64_t> g_eeRunLoopResumeCount;
extern std::atomic<uint64_t> g_eeProcessPendingEventsCount;
extern std::atomic<uint64_t> g_eeEnterGuestCount;
extern std::atomic<uint32_t> g_mpegDemuxThreadId;
extern std::atomic<uint32_t> g_mpegGetPictureThreadId;
}

namespace dq8::gfx {

namespace {
uint64_t nanosSince(std::chrono::steady_clock::time_point start) {
    const auto spent = std::chrono::steady_clock::now() - start;
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(spent).count());
}

// DQ8_GFX_SCREENSHOT_DIR makes the runtime latch CPU-composed pixels, so the
// paths that would skip or discard that compose have to stand down.
bool gsScreenshotEnabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("DQ8_GFX_SCREENSHOT_DIR");
        return value != nullptr && *value != '\0';
    }();
    return enabled;
}

// DQ8_GFX_STATS_EVERY=N prints a counter delta every N presented frames; zero
// when unset. The timing behind those numbers is only taken when it is set.
uint32_t statsInterval() {
    static const uint32_t interval = [] {
        const char *value = std::getenv("DQ8_GFX_STATS_EVERY");
        const uint32_t every = value != nullptr ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : 0u;
        g_gsFrontendTiming.store(every != 0u, std::memory_order_relaxed);
        return every;
    }();
    return interval;
}

// SDL3 GPU normalises every backend onto a Y-up clip space, so a GS window
// coordinate (Y down from the top-left) is flipped on the way out of the
// vertex shader. Verified by sdlgpu_raster_tests' orientation case, which
// fails loudly rather than mirroring the image if this is wrong.
constexpr float kClipYDirection = -1.0f;

// GS samples at integer window coordinates; the host samples at n + 0.5.
// Without this shift, bilinear copies mix adjacent texels and corrupt the
// channel-shuffle passes which reinterpret framebuffer pixels as CT16.
constexpr float kSampleOffset = 0.5f;

uint32_t depthMaximumForPsm(uint32_t psm) {
    switch (psm & 0x3fu) {
    case GS_PSM_Z16:
    case GS_PSM_Z16S:
        return 0xffffu;
    case GS_PSM_Z24:
        return 0xffffffu;
    case GS_PSM_Z32:
    default:
        return 0xffffffffu;
    }
}

// FBMSK masks individual bits; a host colour write mask is per channel. A
// channel is dropped only when every one of its bits is masked, and a partial
// mask is counted so a scene that depends on one is visible in the stats.
uint8_t colorWriteMaskFromFbmsk(uint32_t fbmsk, bool &partial) {
    uint8_t mask = 0u;
    partial = false;
    const uint32_t channels[4] = {fbmsk & 0xffu, (fbmsk >> 8u) & 0xffu,
                                  (fbmsk >> 16u) & 0xffu, (fbmsk >> 24u) & 0xffu};
    const uint8_t flags[4] = {SDL_GPU_COLORCOMPONENT_R, SDL_GPU_COLORCOMPONENT_G,
                              SDL_GPU_COLORCOMPONENT_B, SDL_GPU_COLORCOMPONENT_A};
    for (int i = 0; i < 4; ++i) {
        if (channels[i] == 0xffu)
            continue;
        if (channels[i] != 0u)
            partial = true;
        mask |= flags[i];
    }
    return mask;
}

// Texels a draw samples just past a target it reads through a snapshot, where
// the GS goes on into the next pages.
struct FeedbackPadding {
    // The column tail and bottom row are separate: their bounding rectangle
    // would include source pixels still owned by the GPU.
    GsRegion uploads[2];
    bool rightColumn = false;
    // Most the bilinear filter weighs the bottom row, 0 to 1.
    double bottomWeight = 1.0;

    bool empty() const { return !rightColumn && uploads[0].empty() && uploads[1].empty(); }
    void merge(const FeedbackPadding &other) {
        uploads[0].merge(other.uploads[0]);
        uploads[1].merge(other.uploads[1]);
        rightColumn = rightColumn || other.rightColumn;
    }
};

struct DrawBatch {
    GsSurface *color = nullptr;
    GsSurface *depth = nullptr;
    GsPipelineKey pipeline{};
    GsVertexUniforms vertexUniforms{};
    GsFragmentUniforms fragmentUniforms{};
    SDL_GPUTexture *texture = nullptr;
    SDL_GPUSampler *sampler = nullptr;
    bool usesBlendConstant = false;
    float blendConstant = 0.0f;
    SDL_Rect scissor{};
    GsRegion written{};
    GsRegion overwritten{};
    GsPageSet writtenPages{};
    // Of those, the ones that need not hold anything before these draws.
    GsPageSet replacedPages{};
    GsRegion replacedLast{}; // by the last ones: strips add up to whole pages
    // Sprites that leave nothing of what is under them, see coversAll.
    bool overwrites = false;

    void replaces(const GsRegion &region) {
        if (region.empty())
            return;
        const GsRegion &last = replacedLast;
        const bool beside = last.y0 == region.y0 && last.y1 == region.y1 && last.x0 <= region.x1 && region.x0 <= last.x1;
        const bool below = last.x0 == region.x0 && last.x1 == region.x1 && last.y0 <= region.y1 && region.y0 <= last.y1;
        if (beside || below)
            replacedLast.merge(region);
        else
            replacedLast = region;
        gsMarkCoveredPages(replacedPages, color->base, color->bufferWidth, color->psm, replacedLast.width(),
                           replacedLast.height(), replacedLast.x0, replacedLast.y0);
    }

    uint32_t firstIndex = 0u; // into `indices`
    uint32_t indexCount = 0u;
    // A live target sampled directly. Its texture is bound when the batch is
    // flushed, after any queued draws into it.
    GsSurface *source = nullptr;
    // The GS pixels of it these draws sample.
    GsRegion sourceReads;
    // At the flush: reads this in place of the source, which other draws have
    // changed since (see gatherLayers).
    SDL_GPUTexture *sourceCopy = nullptr;
    // The live target sampled through a snapshot: its own colour target, or
    // one read past its edge. The flush takes the snapshot before this batch
    // when `snapshot` is set; otherwise the batch before it has the same one.
    GsSurface *snapshotOf = nullptr;
    bool snapshot = false;
    // The texels past the edge are left out and read as the edge itself.
    bool clampedTail = false;
    // With `snapshot`: the GS pixels this batch and the ones sharing its
    // snapshot sample, so the flush copies only that part of the target.
    GsRegion snapshotRegion;
    FeedbackPadding snapshotPadding;
    // Several layers of a blur drawn as one: 1 + their place in blurLayers.
    uint32_t blur = 0u;
    // Pages of the source, moved here as they are (see queuePageCopies).
    bool pageCopy = false;
    // Of the texture. Nobody knows what is in a live target.
    GsAlphaRange textureAlpha;
    // Of the vertices, noted as they come: reading them all again at the flush
    // misses the cache of a small device. Not kept for page copies and blurs.
    GsAlphaRange vertexAlpha{255u, 0u};
    // The live target is read by the sampler alone, see simplifyReads.
    bool plainRead = false;
    // Stores the alpha of the batch before it, see alphaPass.
    bool alphaHalf = false;

    // Everything except the vertex range; two consecutive primitives with the
    // same answer here can share one draw call. One that needs a snapshot of
    // its own starts a new batch.
    bool sameStateAs(const DrawBatch &other) const {
        return !other.snapshot && blur == 0u && other.blur == 0u && snapshotOf == other.snapshotOf && clampedTail == other.clampedTail &&
               source == other.source &&
               color == other.color && depth == other.depth &&
               pipeline == other.pipeline && texture == other.texture && sampler == other.sampler &&
               usesBlendConstant == other.usesBlendConstant &&
               blendConstant == other.blendConstant &&
               scissor.x == other.scissor.x && scissor.y == other.scissor.y &&
               scissor.w == other.scissor.w && scissor.h == other.scissor.h &&
               std::memcmp(&vertexUniforms, &other.vertexUniforms,
                           sizeof(vertexUniforms)) == 0 &&
               std::memcmp(&fragmentUniforms, &other.fragmentUniforms,
                           sizeof(fragmentUniforms)) == 0;
    }
};

// One of a run, where it is.
struct RunPrimitive {
    std::span<const GSVertex> vertices;
    uint8_t vertexCount;
};

// `Primitive` is a GSPrimitiveBatch or a RunPrimitive.
template <typename Primitive>
GsRegion primitiveBounds(const Primitive &batch, const GSContext &context) {
    const GsRegion scissor{context.scissor.x0, context.scissor.y0,
                          context.scissor.x1 + 1u, context.scissor.y1 + 1u};
    const float offsetX = static_cast<float>(context.xyoffset.ofx) / 16.0f;
    const float offsetY = static_cast<float>(context.xyoffset.ofy) / 16.0f;
    float minX = batch.vertices[0].x - offsetX, maxX = minX;
    float minY = batch.vertices[0].y - offsetY, maxY = minY;
    for (uint8_t i = 0u; i < batch.vertexCount; ++i) {
        const float x = batch.vertices[i].x - offsetX;
        const float y = batch.vertices[i].y - offsetY;
        if (!std::isfinite(x) || !std::isfinite(y))
            return scissor;
        minX = std::min(minX, x);
        minY = std::min(minY, y);
        maxX = std::max(maxX, x);
        maxY = std::max(maxY, y);
    }
    // Include point/line expansion and fractional edges at every render scale.
    auto clipped = [](float value, uint32_t low, uint32_t high) {
        return static_cast<uint32_t>(std::clamp(value, static_cast<float>(low),
                                               static_cast<float>(high)));
    };
    return {clipped(std::floor(minX) - 1.0f, scissor.x0, scissor.x1),
            clipped(std::floor(minY) - 1.0f, scissor.y0, scissor.y1),
            clipped(std::ceil(maxX) + 1.0f, scissor.x0, scissor.x1),
            clipped(std::ceil(maxY) + 1.0f, scissor.y0, scissor.y1)};
}

// True for a triangle that lies between the pixels of its target. At half the
// size that is up to half of what DQ8 draws: a hero some way off has thousands
// of triangles, and each took a place in the vertex buffer and a turn of the
// GPU for nothing. `offset` and `scale` turn a GS position into one where the
// centres of the target's pixels are whole numbers.
// The three corners are given in that way, see samplePosition().
inline bool missesPixels(const float (&x)[3], const float (&y)[3]) {
    // The GPU rounds positions to 1/16 of a pixel or finer. Whatever comes this
    // near to a centre is left to it.
    constexpr float kNear = 0.035f;
    // More pixels to look at than this, and it hardly ever misses them all.
    constexpr float kMostSpan = 3.0f;
    const float left = std::min(std::min(x[0], x[1]), x[2]) - kNear, right = std::max(std::max(x[0], x[1]), x[2]) + kNear;
    const float top = std::min(std::min(y[0], y[1]), y[2]) - kNear, bottom = std::max(std::max(y[0], y[1]), y[2]) + kNear;
    // Also where one of them is not a number.
    if (!(right - left < kMostSpan) || !(bottom - top < kMostSpan) || !(std::fabs(left) < 8192.0f) || !(std::fabs(top) < 8192.0f))
        return false;
    const float firstX = std::ceil(left), firstY = std::ceil(top);
    if (firstX > right || firstY > bottom)
        return true;
    float dx[3], dy[3], slack[3];
    const float area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
    const float sign = area < 0.0f ? -1.0f : 1.0f;
    for (uint32_t i = 0u; i < 3u; ++i) {
        const uint32_t next = i == 2u ? 0u : i + 1u;
        dx[i] = (x[next] - x[i]) * sign;
        dy[i] = (y[next] - y[i]) * sign;
        slack[i] = -kNear * (std::fabs(dx[i]) + std::fabs(dy[i]));
    }
    for (float py = firstY; py <= bottom; py += 1.0f) {
        for (float px = firstX; px <= right; px += 1.0f) {
            const auto inside = [&](uint32_t i) { return dx[i] * (py - y[i]) - dy[i] * (px - x[i]) >= slack[i]; };
            if (inside(0u) && inside(1u) && inside(2u))
                return false;
        }
    }
    return true;
}

// The same of corners as submitTriangles() has them: x and y for this in the
// upper half of each, and the least and the most of the three.
inline bool missesPixels(const __m128 (&corner)[3], __m128 low, __m128 high) {
    const __m128 near = _mm_set1_ps(0.035f), magnitude = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
    const __m128 from = _mm_sub_ps(low, near), to = _mm_add_ps(high, near);
    const __m128 small = _mm_and_ps(_mm_cmplt_ps(_mm_sub_ps(to, from), _mm_set1_ps(3.0f)),
                                    _mm_cmplt_ps(_mm_and_ps(from, magnitude), _mm_set1_ps(8192.0f)));
    if (!simdAll(_mm_movehl_ps(small, small)))
        return false;
    const __m128 first = _mm_ceil_ps(from), beyond = _mm_cmpgt_ps(first, to);
    if (simdAny(_mm_movehl_ps(beyond, beyond)))
        return true;
    const __m128 pairs = _mm_unpackhi_ps(corner[0], corner[1]);
    const __m128 x = _mm_shuffle_ps(pairs, corner[2], _MM_SHUFFLE(2, 2, 1, 0));
    const __m128 y = _mm_shuffle_ps(pairs, corner[2], _MM_SHUFFLE(3, 3, 3, 2));
    const __m128 sidesX = _mm_sub_ps(_mm_shuffle_ps(x, x, _MM_SHUFFLE(0, 0, 2, 1)), x);
    const __m128 sidesY = _mm_sub_ps(_mm_shuffle_ps(y, y, _MM_SHUFFLE(0, 0, 2, 1)), y);
    // Twice the area, from the first and the last side; its sign on all.
    const __m128 crossed = _mm_mul_ps(_mm_shuffle_ps(sidesX, sidesX, _MM_SHUFFLE(0, 0, 0, 2)),
                                      _mm_shuffle_ps(sidesY, sidesY, _MM_SHUFFLE(2, 2, 2, 0)));
    const __m128 area = _mm_sub_ps(crossed, _mm_shuffle_ps(crossed, crossed, _MM_SHUFFLE(1, 1, 1, 1)));
    const __m128 sign = _mm_and_ps(_mm_cmplt_ps(_mm_shuffle_ps(area, area, 0), _mm_setzero_ps()), _mm_set1_ps(-0.0f));
    const __m128 dx = _mm_xor_ps(sidesX, sign), dy = _mm_xor_ps(sidesY, sign);
    const __m128 slack = _mm_mul_ps(_mm_set1_ps(-0.035f), _mm_add_ps(_mm_and_ps(dx, magnitude), _mm_and_ps(dy, magnitude)));
    const __m128 one = _mm_set1_ps(1.0f);
    const __m128 firstX = _mm_shuffle_ps(first, first, _MM_SHUFFLE(2, 2, 2, 2)), endX = _mm_shuffle_ps(to, to, _MM_SHUFFLE(2, 2, 2, 2));
    const __m128 endY = _mm_shuffle_ps(to, to, _MM_SHUFFLE(3, 3, 3, 3));
    for (__m128 py = _mm_shuffle_ps(first, first, _MM_SHUFFLE(3, 3, 3, 3)); _mm_comile_ss(py, endY); py = _mm_add_ps(py, one)) {
        const __m128 row = _mm_mul_ps(dx, _mm_sub_ps(py, y));
        for (__m128 px = firstX; _mm_comile_ss(px, endX); px = _mm_add_ps(px, one))
            // The fourth is the third again.
            if (simdAll(_mm_cmpge_ps(_mm_sub_ps(row, _mm_mul_ps(dy, _mm_sub_ps(px, x))), slack)))
                return false;
    }
    return true;
}

inline float samplePosition(float position, float offset, float scale) {
    return (position - offset + 0.5f) * scale - 0.5f;
}

template <typename Primitive>
bool missesPixels(const Primitive &triangle, float offsetX, float offsetY, float scale) {
    float x[3], y[3];
    for (uint32_t i = 0u; i < 3u; ++i) {
        x[i] = samplePosition(triangle.vertices[i].x, offsetX, scale);
        y[i] = samplePosition(triangle.vertices[i].y, offsetY, scale);
    }
    return missesPixels(x, y);
}

GsRegion primitiveBounds(const GSPrimitiveBatch &batch) {
    return primitiveBounds(batch, batch.state.context);
}

// The alpha of all a primitive's pixels, or -1 if they differ.
template <typename Primitive>
int constantAlpha(const Primitive &batch, const GSPrimReg &prim) {
    const uint8_t a = batch.vertices[batch.vertexCount - 1u].a;
    const bool constant = !prim.iip || prim.type == GS_PRIM_SPRITE ||
        std::all_of(batch.vertices.begin(), batch.vertices.begin() + batch.vertexCount,
                    [a](const GSVertex &v) { return v.a == a; });
    return constant ? a : -1;
}

GsRegion opaqueSpriteBounds(const GSPrimitiveBatch &batch, const GsSurface &surface,
                            const GsTestState &test) {
    const auto &state = batch.state;
    const auto &context = state.context;
    if (!surface.scale.native() || surface.psm != GS_PSM_CT32 ||
        state.prim.type != GS_PRIM_SPRITE || batch.vertexCount != 2u ||
        state.prim.tme || state.prim.abe ||
        context.frame.fbmsk != 0u || test.destinationAlphaTestEnabled ||
        (test.alphaTestEnabled && test.alphaTest != kAlphaAlways) ||
        (test.depthTestEnabled && test.depthTest != kDepthAlways))
        return {};

    const double x0 = batch.vertices[0].x - context.xyoffset.ofx / 16.0;
    const double y0 = batch.vertices[0].y - context.xyoffset.ofy / 16.0;
    const double x1 = batch.vertices[1].x - context.xyoffset.ofx / 16.0;
    const double y1 = batch.vertices[1].y - context.xyoffset.ofy / 16.0;
    for (double value : {x0, y0, x1, y1})
        if (!std::isfinite(value) || std::floor(value) != value) return {};
    auto clipped = [](double value, uint32_t low, uint32_t high) {
        return static_cast<uint32_t>(std::clamp(value, double(low), double(high)));
    };
    return {clipped(std::min(x0, x1), context.scissor.x0, context.scissor.x1 + 1u),
            clipped(std::min(y0, y1), context.scissor.y0, context.scissor.y1 + 1u),
            clipped(std::max(x0, x1), context.scissor.x0, context.scissor.x1 + 1u),
            clipped(std::max(y0, y1), context.scissor.y0, context.scissor.y1 + 1u)};
}

// A sprite that writes every bit of its pixels and passes every test.
bool overwritesPixels(const GSPrimitiveBatch &batch, const GsSurface &surface, const GsTestState &test) {
    const auto &state = batch.state;
    return state.prim.type == GS_PRIM_SPRITE && batch.vertexCount == 2u && !state.prim.abe &&
           state.context.frame.fbmsk == 0u && surface.psm == GS_PSM_CT32 && !test.destinationAlphaTestEnabled &&
           (!test.alphaTestEnabled || test.alphaTest == kAlphaAlways) &&
           (!test.depthTestEnabled || test.depthTest == kDepthAlways);
}

// The whole pixels under a sprite that overwritesPixels(), in a target of this
// scale.
GsRegion replacedRegion(const GSPrimitiveBatch &batch, GsScale scale) {
    const auto &context = batch.state.context;
    const auto span = [scale](double a, double b, uint32_t low, uint32_t high, uint32_t &first, uint32_t &end) {
        if (!std::isfinite(a) || !std::isfinite(b))
            return false;
        double from = std::min(a, b), to = std::max(a, b);
        if (scale.whole() == 1u) {
            // The pixels of the target whose middle it covers, as drawnPixels()
            // has them: DQ8 moves its copies of the screen half a pixel to the
            // side. One that the GPU's rounding could leave out does not count.
            constexpr double kNear = 1.0 / 16.0;
            const auto covered = [scale](double edge, double near) {
                const double pixel = (std::clamp(edge, -1.0, 4096.0) + 0.5) * scale.factor() - 0.5;
                const double next = std::ceil(pixel == std::floor(pixel) ? pixel : pixel + near);
                return double(scale.firstHeld(static_cast<uint32_t>(std::max(next, 0.0))));
            };
            from = covered(from, kNear);
            to = covered(to, -kNear);
        }
        first = static_cast<uint32_t>(std::ceil(std::clamp(from, double(low), double(high))));
        end = static_cast<uint32_t>(std::floor(std::clamp(to, double(low), double(high))));
        return first < end;
    };
    const double offsetX = context.xyoffset.ofx / 16.0, offsetY = context.xyoffset.ofy / 16.0;
    uint32_t x0 = 0u, x1 = 0u, y0 = 0u, y1 = 0u;
    if (span(batch.vertices[0].x - offsetX, batch.vertices[1].x - offsetX, context.scissor.x0,
             context.scissor.x1 + 1u, x0, x1) &&
        span(batch.vertices[0].y - offsetY, batch.vertices[1].y - offsetY, context.scissor.y0,
             context.scissor.y1 + 1u, y0, y1))
        return {x0, y0, x1, y1};
    return {};
}

// Whether the draw leaves nothing of what the surface shows: one sprite over
// all of it that writes every bit and passes every test, and takes nothing
// from the surface's own pages.
bool replacesSurface(const GSPrimitiveBatch &batch, const GsSurface &surface, const GsTestState &test) {
    const auto &state = batch.state;
    const auto &context = state.context;
    if (!overwritesPixels(batch, surface, test))
        return false;
    if (context.scissor.x0 != 0u || context.scissor.y0 != 0u || context.scissor.x1 + 1u < surface.width ||
        context.scissor.y1 + 1u < surface.height)
        return false;
    const double offsetX = context.xyoffset.ofx / 16.0, offsetY = context.xyoffset.ofy / 16.0;
    const auto [left, right] = std::minmax(batch.vertices[0].x - offsetX, batch.vertices[1].x - offsetX);
    const auto [top, bottom] = std::minmax(batch.vertices[0].y - offsetY, batch.vertices[1].y - offsetY);
    if (!(left <= 0.0 && top <= 0.0 && right >= surface.width && bottom >= surface.height))
        return false;
    if (!state.prim.tme)
        return true;
    if (gsIsIndexedPsm(context.tex0.psm))
        return false;
    GsPageSet read;
    gsMarkPages(read, context.tex0.tbp0, std::max<uint32_t>(context.tex0.tbw, 1u), context.tex0.psm,
                state.textureWidth + 1u, state.textureHeight + 1u); // filtering reaches one further
    return (read & surface.pages).none();
}

template <typename Primitive>
bool samplesFitSurface(const Primitive &batch, const GSDrawState &state, const GsSurface &surface,
                       GsRegion *coverage = nullptr, double *lastRowWeight = nullptr) {
    if (!coverage && state.textureWidth <= surface.width && state.textureHeight <= surface.height)
        return true;
    if (!state.prim.fst)
        return false;
    const auto clamp = gsDecodeClamp(state.context.clamp);
    if (clamp.wrapU > kWrapClamp || clamp.wrapV > kWrapClamp)
        return false;
    double minU = batch.vertices[0].u / 16.0, maxU = minU;
    double minV = batch.vertices[0].v / 16.0, maxV = minV;
    for (uint8_t i = 1u; i < batch.vertexCount; ++i) {
        minU = std::min(minU, batch.vertices[i].u / 16.0);
        maxU = std::max(maxU, batch.vertices[i].u / 16.0);
        minV = std::min(minV, batch.vertices[i].v / 16.0);
        maxV = std::max(maxV, batch.vertices[i].v / 16.0);
    }
    // How the fragment shader samples at a scale above 1: a draw on the
    // native grid samples each GS pixel at its own position, as the GS does;
    // any other bilinear draw filters the target's physical texels. A reduced
    // target is judged by what the GS samples: its own samples lie between.
    const double scale = surface.scale.whole();
    const uint32_t framePsm = state.context.frame.psm;
    const bool nativeGrid = scale > 1.0 &&
        (!state.linearFilter || framePsm == GS_PSM_CT16 || framePsm == GS_PSM_CT16S);
    const bool physicalTaps = scale > 1.0 && state.linearFilter && !nativeGrid;
    double nativeMinU = minU, nativeMaxU = maxU, nativeMinV = minV, nativeMaxV = maxV;
    if (state.prim.type == GS_PRIM_SPRITE) {
        // Sprite edges are exclusive. Check the samples actually covered,
        // including subpixels at higher scales, rather than the unused far edge.
        // The vertex shader moves geometry half a host pixel, so host pixel h
        // is covered from h = ceil(x * scale) and samples GS position h / scale.
        const auto &a = batch.vertices[0];
        const auto &b = batch.vertices[1];
        auto range = [&](double p0, double p1, double t0, double t1, uint32_t clip0, uint32_t clip1,
                         double &lo, double &hi, double &nativeLo, double &nativeHi) {
            if (p0 == p1 || !std::isfinite(p0) || !std::isfinite(p1)) return false;
            const double first = std::max(std::ceil(std::min(p0, p1) * scale), clip0 * scale);
            const double last = std::min(std::ceil(std::max(p0, p1) * scale) - 1.0,
                                         (clip1 + 1.0) * scale - 1.0);
            if (first > last) return false;
            auto sample = [&](double pixel) {
                const double position = nativeGrid ? std::floor(pixel / scale) : pixel / scale;
                return t0 + (t1 - t0) * (position - p0) / (p1 - p0);
            };
            lo = std::min(sample(first), sample(last));
            hi = std::max(sample(first), sample(last));
            // Where the GS's own samples end, at each covered GS pixel's
            // position: a bound the upscaled sub-pixels past it may clamp to.
            const auto native = [&](double pixel) {
                return t0 + (t1 - t0) * (std::floor(pixel / scale) - p0) / (p1 - p0);
            };
            nativeLo = std::min(native(first), native(last));
            nativeHi = std::max(native(first), native(last));
            return true;
        };
        const auto &c = state.context;
        if (!range(a.x - c.xyoffset.ofx / 16.0, b.x - c.xyoffset.ofx / 16.0,
                   a.u / 16.0, b.u / 16.0, c.scissor.x0, c.scissor.x1, minU, maxU, nativeMinU, nativeMaxU) ||
            !range(a.y - c.xyoffset.ofy / 16.0, b.y - c.xyoffset.ofy / 16.0,
                   a.v / 16.0, b.v / 16.0, c.scissor.y0, c.scissor.y1, minV, maxV, nativeMinV, nativeMaxV))
            return false;
    }
    auto fits = [&](double lo, double hi, double nativeLo, double nativeHi, uint32_t size,
                    uint32_t extent, GsWrapMode mode, uint32_t &first, uint32_t &end) {
        if (physicalTaps) {
            // The two physical texels about position * scale - 0.5, as GS
            // texels. A 1:1 copy lands exactly on a texel, leaving the next
            // one no weight: not a tap.
            lo = std::floor(std::floor(lo * scale - 0.5) / scale);
            hi = std::floor(std::ceil(hi * scale - 0.5 - 1.0 / 256.0) / scale);
            // Sub-pixels past the GS's last sample can reach a texel beyond
            // the target the GS never reads. The shader clamps them to the
            // bound texture, so they only count when the GS's own taps
            // already leave the target.
            if (std::floor(nativeLo - 0.5) >= 0.0)
                lo = std::max(lo, 0.0);
            if (std::ceil(nativeHi - 0.5) < extent)
                hi = std::min(hi, double(extent) - 1.0);
        } else if (state.linearFilter) {
            lo = std::floor(lo - 0.5);
            hi = std::ceil(hi - 0.5);
        } else {
            // The shader's point-sample bias.
            lo = std::floor(lo);
            hi = std::floor(hi + 1.0 / 256.0);
        }
        if (mode == kWrapClamp) {
            lo = std::clamp(lo, 0.0, double(size - 1u));
            hi = std::clamp(hi, 0.0, double(size - 1u));
        } else {
            if (std::floor(lo / size) != std::floor(hi / size)) {
                lo = 0.0;
                hi = size - 1u;
            } else {
                const double wrap = std::floor(lo / size) * size;
                lo -= wrap;
                hi -= wrap;
            }
        }
        first = uint32_t(lo);
        end = uint32_t(hi) + 1u;
        return lo >= 0.0 && hi < extent;
    };
    GsRegion taps;
    const bool fitsU = fits(minU, maxU, nativeMinU, nativeMaxU, std::max<uint16_t>(state.textureWidth, 1u),
                           surface.width, clamp.wrapU, taps.x0, taps.x1);
    const bool fitsV = fits(minV, maxV, nativeMinV, nativeMaxV, std::max<uint16_t>(state.textureHeight, 1u),
                           surface.height, clamp.wrapV, taps.y0, taps.y1);
    if (coverage) *coverage = taps;
    if (lastRowWeight)
        *lastRowWeight = state.linearFilter && scale == 1.0 ? (maxV - 0.5) - std::floor(maxV - 0.5) : 1.0;
    return fitsU && fitsV;
}

bool samplesFitSurface(const GSPrimitiveBatch &batch, const GsSurface &surface,
                       GsRegion *coverage = nullptr, double *lastRowWeight = nullptr) {
    return samplesFitSurface(batch, batch.state, surface, coverage, lastRowWeight);
}

// The pixels a draw can write: exact for a sprite up to scale 1, where the vertex
// shader's half-pixel shift covers [ceil(x0), ceil(x1)) as samplesFitSurface
// assumes, and padded like primitiveBounds otherwise.
template <typename Primitive>
GsRegion drawnPixels(const Primitive &batch, const GSDrawState &state, GsScale scale) {
    const GSContext &context = state.context;
    if (scale.whole() > 1u || state.prim.type != GS_PRIM_SPRITE || batch.vertexCount != 2u)
        return primitiveBounds(batch, context);
    const double offsetX = context.xyoffset.ofx / 16.0, offsetY = context.xyoffset.ofy / 16.0;
    const double x0 = batch.vertices[0].x - offsetX, x1 = batch.vertices[1].x - offsetX;
    const double y0 = batch.vertices[0].y - offsetY, y1 = batch.vertices[1].y - offsetY;
    for (double value : {x0, x1, y0, y1})
        if (!std::isfinite(value))
            return primitiveBounds(batch, context);
    auto span = [scale](double a, double b, uint32_t low, uint32_t high, uint32_t &first, uint32_t &end) {
        // In a reduced target, the GS pixels held by the ones it covers.
        const auto covered = [scale, low, high](double edge) {
            if (scale.reduced())
                edge = scale.firstHeld(static_cast<uint32_t>(
                    std::ceil(std::max((std::clamp(edge, -1.0, 4096.0) + 0.5) * scale.factor() - 0.5, 0.0))));
            return static_cast<uint32_t>(std::clamp(std::ceil(edge), double(low), double(high)));
        };
        first = covered(std::min(a, b));
        end = covered(std::max(a, b));
    };
    GsRegion region;
    span(x0, x1, context.scissor.x0, context.scissor.x1 + 1u, region.x0, region.x1);
    span(y0, y1, context.scissor.y0, context.scissor.y1 + 1u, region.y0, region.y1);
    return region;
}

bool canSnapshotFeedback(const GSPrimitiveBatch &batch, const GsSurface &surface,
                          FeedbackPadding &padding) {
    padding = {};
    if (surface.psm != GS_PSM_CT32 && surface.psm != GS_PSM_CT16 &&
        surface.psm != GS_PSM_CT16S) return false;
    if (samplesFitSurface(batch, surface)) return true;
    GsRegion taps;
    samplesFitSurface(batch, surface, &taps, &padding.bottomWeight);
    // The glow of a lamp, moved and shrunk a little each time it is drawn over
    // itself, reads up to four rows past the bottom of the screen.
    // DQ8_GFX_ONE_TAIL_ROW=1 reads the whole target back for those, as before.
    static const uint32_t rows = std::getenv("DQ8_GFX_ONE_TAIL_ROW") ? 1u : 8u;
    const uint32_t mostRows = surface.psm == GS_PSM_CT32 ? rows : 1u;
    if (taps.empty() || taps.x1 > surface.width + 1u ||
        taps.y1 > surface.height + mostRows) return false;
    const bool rightColumn = taps.x1 > surface.width;
    const bool bottomRow = taps.y1 > surface.height;
    if (rightColumn) {
        if (surface.psm != GS_PSM_CT32 || surface.width != surface.bufferWidth * 64u ||
            surface.height < 32u || surface.height % 32u != 0u) return false;
        // CT32 pages are 64x32. At the complete GS row pitch, (width,y)
        // aliases (0,y+32): most padding belongs to the live GPU source.
        // Only the last page row lies outside that source and can use VRAM.
        padding.rightColumn = true;
        padding.uploads[0] = {surface.width, surface.height - 32u,
                             surface.width + 1u, surface.height};
    }
    if (bottomRow)
        padding.uploads[1] = {0u, surface.height, surface.width + uint32_t(rightColumn),
                             taps.y1 > surface.height + 1u ? surface.height + mostRows : taps.y1};
    GsPageSet tailPages;
    for (const auto &region : padding.uploads)
        gsMarkPages(tailPages, surface.base, surface.bufferWidth, surface.psm,
                    region.width(), region.height(), region.x0, region.y0);
    // CPU-supplied padding must not alias any live source page, even when
    // the GS address wraps around VRAM or the base is inside a page.
    if ((tailPages & surface.pages).any()) return false;
    return true;
}

// DQ8_GFX_TRACE_BATCHES prints one line per draw call: which target, which
// pipeline state, how much geometry. The question it answers is "why is this
// buffer empty" -- either nothing targets it, or something does and is being
// rejected by a test.
bool batchTraceEnabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("DQ8_GFX_TRACE_BATCHES");
        return value != nullptr && *value != '\0';
    }();
    return enabled;
}

} // namespace

struct SdlGpuBackend::Impl {
    mutable std::mutex mutex;
    SdlGpuDevice device;
    GsVram vram;
    std::unique_ptr<GsTransferEngine> transfer;
    GSTransferCommand transferCommand{};
    bool patchingHostWrite = false;
    uint64_t primitivesSubmitted = 0u;
    uint64_t hostWriteStart = 0u; // its value when the open CT32 write began
    // A host write that can be patched into the targets block by block once all
    // of it is here; its first fragments wait in blockPayload.
    bool blockWrite = false;
    std::vector<uint8_t> blockPayload;
    // A host write that skipped resolving the pages it covers is still arriving.
    bool coveredTransferOpen = false;

    // Counts the open covered host write if something meets it before its last
    // pixel, once; called before a draw or another transfer.
    void noteTransferInterrupted() {
        finishBlockWrite();
        if (!coveredTransferOpen)
            return;
        coveredTransferOpen = false;
        const GSTransferSnapshot state = transfer ? transfer->snapshot() : GSTransferSnapshot{};
        if (state.direction == 0u && state.copiedPixels < state.totalPixels)
            ++stats.interruptedCoveredTransfers;
    }
    std::unique_ptr<GsTargetCache> targets;
    std::unique_ptr<GsTextureCache> textures;

    // Each vertex once, however many triangles share it: nearly all of the 3D
    // comes in strips, and what is written here is copied once more on its way.
    GsGpuVertices vertices;
    GsGpuIndices indices; // three for each triangle

    // A batch's vertices in the order they are drawn, from one of them on.
    struct Corners {
        const GsGpuVertex *vertices;
        const uint32_t *indices;
        const GsGpuVertex &operator[](uint32_t corner) const { return vertices[indices[corner]]; }
        Corners from(uint32_t index) const { return {vertices, indices + index}; }
    };
    Corners corners() const { return {vertices.data(), indices.data()}; }
    // Those of the flush under way, once uploadVertices() has let go of them.
    Corners sent{};
    std::vector<DrawBatch> batches;
    // The pages the queued batches write, in total and per target: every
    // primitive asks whether queued draws touch what it reads or writes, and
    // scanning hundreds of batches for each one was a tenth of the worker.
    struct PendingTarget {
        const GsSurface *color;
        GsPageSet pages;
    };
    GsPageSet pendingPages{};
    std::vector<PendingTarget> pendingTargets;
    // Every page of every surface the queued batches draw into, test depth
    // against or sample: while a write to local memory stays clear of them,
    // the queue can wait. pendingHighPages: those of the surfaces that have
    // the fourth byte of each word, which is where the game keeps textures
    // under its depth buffer.
    GsPageSet pendingSurfacePages{}, pendingHighPages{};
    void noteSurfacePages(const GsSurface &surface, const GsPageSet &pages) {
        pendingSurfacePages |= pages;
        if ((gsByteLanes(surface.psm) & kGsHighByte) != 0u)
            pendingHighPages |= pages;
    }
    // Changes when the queue empties, for the texture cache to know which
    // textures the queued batches hold.
    uint64_t queueSerial = 1u;
    void notePending(const GsSurface *color, const GsPageSet &pages) {
        pendingPages |= pages;
        for (auto &target : pendingTargets) {
            if (target.color == color) {
                target.pages |= pages;
                return;
            }
        }
        pendingTargets.push_back({color, pages});
    }
    void clearBatches() {
        batches.clear();
        counts.open = counts.known = false;
        blurLayers.clear();
        pendingPages.reset();
        pendingTargets.clear();
        pendingSurfacePages.reset();
        pendingHighPages.reset();
        ++queueSerial;
    }

    std::vector<GsBlurUniforms> blurLayers;

    // One or the other, see verticesFromStaging().
    SDL_GPUBuffer *vertexBuffer = nullptr;
    SDL_GPUTransferBuffer *vertexStaging = nullptr;
    SdlGpuDevice::UploadBuffers vertexUploads{2u * 1024u * 1024u, 80u * 1024u * 1024u, {}, 0u, 0u};
    uint32_t vertexBufferCapacity = 0u;
    // Each flush appends its vertices after the last one's.
    uint32_t vertexBufferUsed = 0u;
    uint32_t indicesAfter = 0u; // bytes from the first vertex to the first index
    bool shortIndices = false;
    SDL_GPUTexture *dummyTexture = nullptr;
    // Snapshot textures, one per size. Copies into them cycle, so each draw
    // keeps the snapshot it sampled while later ones are taken.
    struct FeedbackTexture {
        uint32_t width, height;
        SDL_GPUTexture *texture;
    };
    std::vector<FeedbackTexture> feedbackTextures;
    // What the feedback batches at the end of the queue have drawn since their
    // snapshot. A draw that reads none of it can share that snapshot.
    GsRegion feedbackWritten;

    // Set when this backend owns the window. Present() then composes into the
    // swapchain instead of handing pixels back through host memory.
    SDL_Window *window = nullptr;
    // Staging for the fallback path, where the frame had to be composed on the
    // CPU and has to get back onto the GPU to be shown.
    SDL_GPUTexture *presentUpload = nullptr;
    uint32_t presentUploadWidth = 0u;
    uint32_t presentUploadHeight = 0u;
    struct PresentationSlot {
        SDL_GPUTexture *texture = nullptr;
        uint32_t width = 0u, height = 0u;
        GpuSubmissionFence prepared, displayed;
        bool leased = false;
        // The texture is a render target's own, of this size (see lendPicture).
        bool lent = false;
        uint32_t textureWidth = 0u, textureHeight = 0u;
    };
    struct PresentationPool {
        std::mutex mutex;
        std::condition_variable available;
        // The frontend keeps up to seven pictures on their way to the window,
        // which shows one more.
        std::array<PresentationSlot, 8> slots{};
        bool closing = false;
    };
    struct PreparedFrame final : GSPreparedPresentation {
        std::shared_ptr<PresentationPool> pool;
        size_t slot;
        GpuSubmitter *submitter;
        PresentationFrame frame;
        bool haveFrame = false, gsActive = false, download = false;
        PreparedFrame(std::shared_ptr<PresentationPool> pool, size_t slot, GpuSubmitter &submitter)
            : pool(std::move(pool)), slot(slot), submitter(&submitter) {}
        bool Ready() const override {
            // Closing: the submitter may be gone, and showing it says so.
            std::lock_guard lock(pool->mutex);
            return pool->closing || submitter->done(pool->slots[slot].prepared);
        }
        ~PreparedFrame() override {
            std::lock_guard lock(pool->mutex);
            pool->slots[slot].leased = false;
            pool->available.notify_one();
        }
    };
    std::shared_ptr<PresentationPool> presentationPool = std::make_shared<PresentationPool>();
    PresentationSlot *preparingSlot = nullptr;
    // Worker-only aliases into the slot currently being prepared.
    SDL_GPUTexture *presentSource = nullptr;
    uint32_t presentSourceWidth = 0u;
    uint32_t presentSourceHeight = 0u;
    bool windowCloseRequested = false;
    SdlPadInput pad;

    // Window-thread state: the overlay, how the picture is fitted, and the
    // textures the fitting and captures need.
    SdlGpuOverlay *overlay = nullptr;
    bool overlayCaptured = false;
    SdlGpuDisplayOptions displayOptions{};
    SDL_GPUPresentMode appliedPresentMode = SDL_GPU_PRESENTMODE_VSYNC;
    SdlGpuBackend::GameWidescreenQuery widescreenQuery = nullptr;
    size_t lastDisplayedSlot = SIZE_MAX;
    // Anything shown, and the last frame the game itself presented.
    std::chrono::steady_clock::time_point lastShown{};
    std::chrono::steady_clock::time_point lastGameFrame{};
    SdlGpuRect lastRect{};
    struct ScratchTexture {
        SDL_GPUTexture *texture = nullptr;
        uint32_t width = 0u, height = 0u;
        SDL_GPUTextureFormat format = SDL_GPU_TEXTUREFORMAT_INVALID;
    };
    ScratchTexture sharpTexture, compositeTexture, captureTexture;
    struct CaptureRequest {
        bool withOverlay = false;
        SdlGpuCaptureCallback done;
    };
    std::vector<CaptureRequest> captureRequests;
    std::string lastWindowError;
    // In percent of the GS's own resolution.
    std::atomic<uint32_t> requestedScale{0u};
    std::atomic<uint32_t> activeScale{100u};
    // Removes the PS2's one-line display blend; read by the composing thread.
    // DQ8_GFX_REMOVE_LINE_BLEND sets it for the trace replay, which has no menu.
    // Whether the filter reads the picture of a target from its own texture.
    std::atomic<bool> lendPictures{true};
    std::atomic<bool> removeLineBlend{std::getenv("DQ8_GFX_REMOVE_LINE_BLEND") != nullptr};
    uint64_t previousPresentDraws = 0u;
    uint64_t previousPresentTransfers = 0u;
    uint64_t titlePresents = 0u;
    uint64_t titleActiveFrames = 0u;
    uint64_t titleCompletedStart = 0u;
    bool nativeCaptureAttempted = false;
    uint32_t nativeCaptureNumber = 0u;
    SdlGpuBackend::CompletedRenderCounter completedRenderCounter = nullptr;
    std::chrono::steady_clock::time_point titleSampleStart{};

    GsScale scale;

    // Below the GS's resolution only the 3D is worth sparing: text and menus
    // lose too much. DQ8 draws its picture into one buffer, 3D first and then
    // the 2D, and copies it to the one displayed. So the picture goes back to
    // full size where the 2D starts, and the copy takes the size of the
    // picture. Where that is, the frame before tells: after its last draw with
    // a depth test. A frame that turns out different only shows its text as
    // blurred as its 3D once. DQ8_GFX_SHARP_2D=0 leaves everything reduced.
    static constexpr float kLargePiece = 128.0f * 128.0f; // in pixels of the GS
    struct PictureFrame {
        bool had3d = false;
        uint32_t starts = 0u; // runs of 2D pieces that came after 3D
        uint32_t pieces = 0u; // in the last one
        bool large = false;   // one of them fills much of the picture
    };
    bool sharp2d = [] {
        const char *value = std::getenv("DQ8_GFX_SHARP_2D");
        return !value || std::strcmp(value, "0") != 0;
    }();
    bool displayKnown = false, pictureKnown = false;
    uint32_t displayBase = 0u, pictureBase = 0u;
    PictureFrame frameBefore, frameNow;
    bool pictureShown = false; // copied to the display: the next draw starts a frame
    bool after3d = false;
    // Its reduced texture has yet to take over the picture, unless the draw
    // about to be queued wipes it.
    GsSurface *unfilled = nullptr;

    SdlGpuStats stats{};
    std::string lastError;

    // Wall time spent inside backend entry points, so a slow frame can be
    // attributed to the renderer or to everything else -- guest code, the GIF
    // frontend, the movie decoder -- without a profiler.
    uint64_t backendNanos = 0u;
    std::atomic<uint64_t> displayNanos{0u};

    // Only the stats report reads the total, and two clock reads per command
    // cost the worker a couple of percent.
    struct ScopedTimer {
        uint64_t &sink;
        bool timed = statsInterval() != 0u;
        std::chrono::steady_clock::time_point start =
            timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        explicit ScopedTimer(uint64_t &target) : sink(target) {}
        ~ScopedTimer() {
            if (!timed)
                return;
            sink += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start)
                    .count());
        }
    };
    struct DisplayTimer {
        std::atomic<uint64_t> &sink;
        std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        explicit DisplayTimer(std::atomic<uint64_t> &sink) : sink(sink) {}
        ~DisplayTimer() {
            sink.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count()), std::memory_order_relaxed);
        }
    };

    bool setError(std::string message) {
        lastError = std::move(message);
        return false;
    }

    // -----------------------------------------------------------------
    // Local-memory synchronisation
    // -----------------------------------------------------------------

    // Draws are deferred, so anything that touches local memory has to land
    // them first: otherwise a transfer would overwrite a region whose pending
    // draws had not happened yet, and the draws would then be applied on top.
    // `psm` is the format local memory is accessed through.
    bool settleFor(const GsPageSet &pages, uint32_t psm, bool hostWrite = false, const GsPageSet &covered = {}) {
        if (!flushDrawsUsing(pages, gsByteLanes(psm)))
            return false;
        std::string error;
        if (!(hostWrite ? targets->resolveForHostWrite(pages, error, covered, psm)
                        : targets->resolve(pages, error, gsByteLanes(psm))))
            return setError(std::move(error));
        return true;
    }

    // Flushes when the queue involves any surface over these pages. Each flush
    // ends a render pass, and DQ8 sends textures between the draws of a frame.
    // `lanes`: the bytes of each word that change (gsByteLanes).
    bool flushDrawsUsing(const GsPageSet &pages, uint32_t lanes = kGsAllBytes) {
        static const bool anyByte = std::getenv("DQ8_GFX_FLUSH_ANY_BYTE") != nullptr;
        if (lanes == kGsHighByte && !anyByte && (pendingHighPages & pages).none())
            return true;
        return (pendingSurfacePages & pages).none() || flushDraws();
    }

    bool settleAll() {
        finishBlockWrite();
        if (!flushDraws())
            return false;
        std::string error;
        if (!targets->resolveAll(error))
            return setError(std::move(error));
        return true;
    }

    static GsRegion writtenRegion(const GSTransferCommand &command) {
        const uint32_t x = command.trxpos.dsax, y = command.trxpos.dsay;
        return {x, y, x + command.trxreg.rrw, y + command.trxreg.rrh};
    }

    void receiveBlockWrite(const uint8_t *data, uint32_t sizeBytes) {
        const uint32_t psm = transferCommand.bitbltbuf.dpsm;
        const uint32_t dbp = transferCommand.bitbltbuf.dbp, dbw = transferCommand.bitbltbuf.dbw;
        const GsRegion written = writtenRegion(transferCommand);
        const uint64_t bits = psm == GS_PSM_T4 ? 4u : psm == GS_PSM_T8 ? 8u : 16u;
        const uint64_t needed = (uint64_t(written.width()) * written.height() * bits + 7u) / 8u;
        if (!blockPayload.empty() || sizeBytes < needed) {
            blockPayload.insert(blockPayload.end(), data, data + sizeBytes);
            if (blockPayload.size() < needed)
                return;
            data = blockPayload.data();
            sizeBytes = static_cast<uint32_t>(blockPayload.size());
        }
        GsPageSet pages, covered;
        gsMarkPages(pages, dbp, dbw, psm, written.width(), written.height(), written.x0, written.y0);
        gsMarkCoveredPages(covered, dbp, dbw, psm, written.width(), written.height(), written.x0, written.y0);
        blockWrite = false;
        // Nothing has drawn or written since the transfer began, see
        // finishBlockWrite, so the targets can still take it as patches.
        patchingHostWrite = true;
        transfer->upload(data, sizeBytes);
        patchingHostWrite = false;
        targets->patchHostBlocks(pages, covered, psm, dbp, dbw, written);
        if (textures) {
            GSTransferSnapshot before, after;
            before.direction = after.direction = 0u;
            before.totalPixels = after.totalPixels = after.copiedPixels = written.width() * written.height();
            textures->nameUpload(transferCommand, before, after, data, sizeBytes, nullptr);
        }
        blockPayload.clear();
    }

    // Something meets the held write before its last fragment: put in what has
    // arrived, and let the rest go the ordinary way.
    void finishBlockWrite() {
        if (!blockWrite)
            return;
        blockWrite = false;
        const GSBitBltBuf &blt = transferCommand.bitbltbuf;
        const GsRegion written = writtenRegion(transferCommand);
        GsPageSet pages;
        gsMarkPages(pages, blt.dbp, blt.dbw, blt.dpsm, written.width(), written.height(), written.x0, written.y0);
        if (settleFor(pages, blt.dpsm, true) && !blockPayload.empty())
            transfer->upload(blockPayload.data(), static_cast<uint32_t>(blockPayload.size()));
        blockPayload.clear();
    }

    // True when a queued batch draws into any of these pages, so their content
    // is not yet in the render target -- let alone in local memory.
    bool pendingDrawsTouch(const GsPageSet &pages) const {
        return (pendingPages & pages).any();
    }

    bool pendingDrawsTouchOthers(const GsPageSet &pages, const GsSurface *surface) const {
        for (const auto &target : pendingTargets) {
            if (target.color != surface && (target.pages & pages).any())
                return true;
        }
        return false;
    }

    // A local-to-local transfer between CT32 render targets, done on the GPU.
    // The CPU path reads both targets back -- a stall each, and at any
    // scale but 1 a resampling -- and DQ8 copies 8-bit texture strips inside its
    // character layer for every frame of a dialogue close-up. The swizzle
    // tables say which source byte lands in which destination byte; the GPU
    // applies that per sub-sample plane. Anything else keeps the CPU path.
    bool gpuLocalCopy(const GSTransferCommand &command) {
        static const bool disabled = std::getenv("DQ8_GFX_CPU_LOCAL_COPY") != nullptr;
        const GSBitBltBuf &blt = command.bitbltbuf;
        const uint32_t psm = blt.spsm & 0x3fu;
        if (disabled || command.direction != 2u || psm != (blt.dpsm & 0x3fu))
            return false;
        uint32_t bytesPerPixel = 0u;
        switch (psm) {
        case GS_PSM_T8: bytesPerPixel = 1u; break;
        case GS_PSM_CT16:
        case GS_PSM_CT16S: bytesPerPixel = 2u; break;
        case GS_PSM_CT24: bytesPerPixel = 3u; break;
        case GS_PSM_CT32: bytesPerPixel = 4u; break;
        default: return false;
        }
        const uint32_t width = command.trxreg.rrw, height = command.trxreg.rrh;
        if (width == 0u || height == 0u || width * height > 512u * 512u)
            return false;
        const uint32_t sbw = std::max<uint32_t>(blt.sbw, 1u), dbw = std::max<uint32_t>(blt.dbw, 1u);
        GsPageSet sourcePages, destinationPages;
        gsMarkPages(sourcePages, blt.sbp, sbw, psm, width, height, command.trxpos.ssax, command.trxpos.ssay);
        gsMarkPages(destinationPages, blt.dbp, dbw, psm, width, height, command.trxpos.dsax, command.trxpos.dsay);
        GsSurface *from = targets->nativeOwner(sourcePages, true);
        GsSurface *to = targets->nativeOwner(destinationPages, true);
        if (!from || !to || from->scale != to->scale || !from->texture || !to->texture)
            return false;

        constexpr uint32_t kGsVramBytes = 4u * 1024u * 1024u;
        auto address = [psm](uint32_t base, uint32_t bw, uint32_t x, uint32_t y) {
            switch (psm) {
            case GS_PSM_T8: return GSPSMT8::addrPSMT8(base, bw, x, y);
            case GS_PSM_CT16: return GSPSMCT16::addrPSMCT16(base, bw, x, y);
            case GS_PSM_CT16S: return GSPSMCT16::addrPSMCT16S(base, bw, x, y);
            default: return GSPSMCT32::addrPSMCT32(base, bw, x, y);
            }
        };
        // Where each word of a page sits in a CT32 page: the inverse swizzle.
        static const std::array<uint16_t, 2048> wordPixel = [] {
            std::array<uint16_t, 2048> table{};
            for (uint32_t y = 0u; y < 32u; ++y)
                for (uint32_t x = 0u; x < 64u; ++x)
                    table[GSPSMCT32::addrPSMCT32(0u, 1u, x, y) >> 2u] = static_cast<uint16_t>(x | (y << 8u));
            return table;
        }();
        // A byte address as (pixel, byte) of a CT32 surface covering whole pages.
        auto place = [](const GsSurface &surface, uint32_t byteAddress, uint32_t &x, uint32_t &y) {
            const uint32_t page = (byteAddress >> 13u) % kGsPageCount;
            const uint32_t relative = (page + kGsPageCount - (surface.base >> 5u)) % kGsPageCount;
            const uint16_t pixel = wordPixel[(byteAddress & 8191u) >> 2u];
            x = (relative % surface.bufferWidth) * 64u + (pixel & 0xffu);
            y = (relative / surface.bufferWidth) * 32u + (pixel >> 8u);
            return x < surface.width && y < surface.height;
        };

        struct Byte {
            uint32_t x, y, byte, code;
        };
        std::vector<Byte> bytes;
        std::vector<uint32_t> sourceAddresses, destinationAddresses;
        bytes.reserve(size_t(width) * height * bytesPerPixel);
        GsRegion box{~0u, ~0u, 0u, 0u};
        for (uint32_t row = 0u; row < height; ++row) {
            for (uint32_t column = 0u; column < width; ++column) {
                const uint32_t source = address(blt.sbp, sbw, command.trxpos.ssax + column, command.trxpos.ssay + row);
                const uint32_t destination = address(blt.dbp, dbw, command.trxpos.dsax + column, command.trxpos.dsay + row);
                for (uint32_t i = 0u; i < bytesPerPixel; ++i) {
                    const uint32_t sourceByte = (source + i) & (kGsVramBytes - 1u);
                    const uint32_t destinationByte = (destination + i) & (kGsVramBytes - 1u);
                    uint32_t sx, sy, dx, dy;
                    if (!place(*from, sourceByte, sx, sy) || !place(*to, destinationByte, dx, dy))
                        return false;
                    bytes.push_back({dx, dy, destinationByte & 3u,
                                     0x80000000u | ((sourceByte & 3u) << 24u) | (sy << 12u) | sx});
                    sourceAddresses.push_back(sourceByte);
                    destinationAddresses.push_back(destinationByte);
                    box.x0 = std::min(box.x0, dx);
                    box.y0 = std::min(box.y0, dy);
                    box.x1 = std::max(box.x1, dx + 1u);
                    box.y1 = std::max(box.y1, dy + 1u);
                }
            }
        }
        // Overlapping ranges depend on the GS's scan order; the CPU follows it.
        std::sort(sourceAddresses.begin(), sourceAddresses.end());
        for (uint32_t destination : destinationAddresses)
            if (std::binary_search(sourceAddresses.begin(), sourceAddresses.end(), destination))
                return false;

        std::string error;
        if (!targets->refresh(*from, error) || (to != from && !targets->refresh(*to, error)))
            return setError(std::move(error));
        std::vector<uint32_t> mapping(size_t(box.width()) * box.height() * 4u, 0u);
        for (const Byte &byte : bytes)
            mapping[(size_t(byte.y - box.y0) * box.width() + (byte.x - box.x0)) * 4u + byte.byte] = byte.code;
        const SDL_Rect rect{int(box.x0), int(box.y0), int(box.width()), int(box.height())};
        if (!targets->ownTexture(*to, true, error))
            return setError(std::move(error));
        if (!device.localCopy(from->texture, to->texture, to->width, to->height, to->scale, rect, mapping, error))
            return setError(std::move(error));
        targets->markDrawn(*to, box);
        // Other views of those pages are stale now; the destination keeps them.
        targets->invalidate(destinationPages, true);
        if (textures)
            textures->invalidate(destinationPages, GsTextureCache::InvalidationSource::Draw);
        ++stats.gpuLocalCopies;
        return true;
    }

    // A write to local memory invalidates both caches: a render target holding
    // that region is now stale, and so is any texture built from it.
    void invalidatePages(const GsPageSet &pages, uint32_t psm) {
        if (!patchingHostWrite)
            targets->invalidate(pages, false, gsByteLanes(psm));
        if (textures)
            textures->invalidate(pages, GsTextureCache::InvalidationSource::HostWrite, gsByteLanes(psm));
    }

    // -----------------------------------------------------------------
    // Primitive assembly
    // -----------------------------------------------------------------

    static GsGpuVertex makeVertex(const GSVertex &vertex,
                                  const GSDrawState &state,
                                  float offsetX,
                                  float offsetY,
                                  float depthScale) {
        GsGpuVertex out{};
        out.x = vertex.x - offsetX;
        out.y = vertex.y - offsetY;
        out.z = std::clamp(static_cast<float>(vertex.z * depthScale), 0.0f, 1.0f);
        out.q = vertex.q;
        if (state.prim.fst) {
            // UV is a 1/16-texel fixed-point pair.
            out.s = static_cast<float>(vertex.u) / 16.0f;
            out.t = static_cast<float>(vertex.v) / 16.0f;
        } else {
            out.s = vertex.s;
            out.t = vertex.t;
        }
        out.r = vertex.r;
        out.g = vertex.g;
        out.b = vertex.b;
        out.a = vertex.a;
        out.fog = vertex.fog;
        return out;
    }

    void appendSprite(const GsGpuVertex &v0, const GsGpuVertex &v1) {
        // A sprite takes its colour, depth and fog from the second vertex;
        // only position and texture coordinates come from both.
        GsGpuVertex corner = v1;
        const float x0 = std::min(v0.x, v1.x);
        const float x1 = std::max(v0.x, v1.x);
        const float y0 = std::min(v0.y, v1.y);
        const float y1 = std::max(v0.y, v1.y);
        const float s0 = (v0.x <= v1.x) ? v0.s : v1.s;
        const float s1 = (v0.x <= v1.x) ? v1.s : v0.s;
        const float t0 = (v0.y <= v1.y) ? v0.t : v1.t;
        const float t1 = (v0.y <= v1.y) ? v1.t : v0.t;

        GsGpuVertex a = corner, b = corner, c = corner, d = corner;
        a.x = x0; a.y = y0; a.s = s0; a.t = t0;
        b.x = x1; b.y = y0; b.s = s1; b.t = t0;
        c.x = x1; c.y = y1; c.s = s1; c.t = t1;
        d.x = x0; d.y = y1; d.s = s0; d.t = t1;
        appendQuad(a, b, c, d);
    }

    void appendQuad(const GsGpuVertex &a, const GsGpuVertex &b, const GsGpuVertex &c, const GsGpuVertex &d) {
        const uint32_t at = static_cast<uint32_t>(vertices.size());
        for (const GsGpuVertex *vertex : {&a, &b, &c, &d})
            vertices.push_back(*vertex);
        for (const uint32_t corner : {0u, 1u, 2u, 0u, 2u, 3u})
            indices.push_back(at + corner);
    }

    void appendLine(const GsGpuVertex &v0, const GsGpuVertex &v1, float thickness) {
        float dx = v1.x - v0.x;
        float dy = v1.y - v0.y;
        const float length = std::sqrt(dx * dx + dy * dy);
        if (length < 1.0e-6f) {
            GsGpuVertex a = v0, b = v0, c = v0, d = v0;
            b.x += thickness;
            c.x += thickness;
            c.y += thickness;
            d.y += thickness;
            appendQuad(a, b, c, d);
            return;
        }
        // Half a pixel either side of the centre line.
        const float nx = -dy / length * 0.5f * thickness;
        const float ny = dx / length * 0.5f * thickness;
        GsGpuVertex a = v0, b = v0, c = v1, d = v1;
        a.x = v0.x + nx;
        a.y = v0.y + ny;
        b.x = v0.x - nx;
        b.y = v0.y - ny;
        c.x = v1.x - nx;
        c.y = v1.y - ny;
        d.x = v1.x + nx;
        d.y = v1.y + ny;
        appendQuad(a, b, c, d);
    }

    // How thick points and lines are in a target of this scale, see appendPrimitive().
    static float thicknessAt(GsScale scale) {
        return static_cast<float>(1.0 / std::min(scale.factor(), 1.0));
    }

    // Expands one GS primitive into triangles. Points and lines become thin
    // quads rather than host points and lines, whose rasterisation rules and
    // width limits vary by driver. `thickness` is theirs in GS pixels: one, or
    // a whole pixel of a reduced target, which would lose thinner ones.
    void appendPrimitive(const GSPrimitiveBatch &batch,
                         float offsetX,
                         float offsetY,
                         float depthScale,
                         float thickness) {
        const GSDrawState &state = batch.state;
        auto convert = [&](const GSVertex &vertex) {
            return makeVertex(vertex, state, offsetX, offsetY, depthScale);
        };

        switch (state.prim.type) {
        case GS_PRIM_POINT: {
            const GsGpuVertex v = convert(batch.vertices[0]);
            GsGpuVertex a = v, b = v, c = v, d = v;
            a.x = std::floor(v.x);
            a.y = std::floor(v.y);
            b.x = a.x + thickness;
            b.y = a.y;
            c.x = a.x + thickness;
            c.y = a.y + thickness;
            d.x = a.x;
            d.y = a.y + thickness;
            appendQuad(a, b, c, d);
            break;
        }
        case GS_PRIM_LINE:
        case GS_PRIM_LINESTRIP:
            appendLine(convert(batch.vertices[0]), convert(batch.vertices[1]), thickness);
            break;
        case GS_PRIM_TRIANGLE:
        case GS_PRIM_TRISTRIP:
        case GS_PRIM_TRIFAN:
            for (uint32_t corner = 0u; corner < 3u; ++corner) {
                indices.push_back(static_cast<uint32_t>(vertices.size()));
                vertices.push_back(convert(batch.vertices[corner]));
            }
            break;
        case GS_PRIM_SPRITE:
            appendSprite(convert(batch.vertices[0]), convert(batch.vertices[1]));
            break;
        default:
            break;
        }
    }

    // -----------------------------------------------------------------
    // Batching
    // -----------------------------------------------------------------

    SDL_GPUTexture *feedbackTextureFor(uint32_t width, uint32_t height, std::string &error) {
        for (const FeedbackTexture &feedback : feedbackTextures)
            if (feedback.width == width && feedback.height == height)
                return feedback.texture;
        SDL_GPUTextureCreateInfo info{};
        info.type = SDL_GPU_TEXTURETYPE_2D;
        info.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        info.width = width;
        info.height = height;
        info.layer_count_or_depth = 1u;
        info.num_levels = 1u;
        info.sample_count = SDL_GPU_SAMPLECOUNT_1;
        info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
        SDL_GPUTexture *texture = SDL_CreateGPUTexture(device.handle(), &info);
        if (!texture) {
            error = std::string("SDL_CreateGPUTexture(feedback): ") + SDL_GetError();
            return nullptr;
        }
        feedbackTextures.push_back({width, height, texture});
        return texture;
    }

    // True when the snapshot the batch before this one draws from serves this
    // draw too.
    bool sharesSnapshot(const DrawBatch &draw, const GsRegion &reads, const FeedbackPadding &padding,
                        const GsRegion &writes) const {
        if (batches.empty())
            return false;
        const DrawBatch &previous = batches.back();
        if (previous.snapshotOf != draw.snapshotOf || previous.clampedTail != draw.clampedTail ||
            previous.color != draw.color)
            return false;
        // Nothing draws into another target meanwhile.
        if (draw.snapshotOf != draw.color)
            return true;
        // The padding column repeats the target's first one.
        if (!reads.intersects(feedbackWritten) && !(padding.rightColumn && !feedbackWritten.empty()))
            return true;
        return sameBlurLayer(draw, previous, reads, writes);
    }

    // DQ8 blurs by drawing a buffer over itself a few pixels off, one layer
    // after another, each layer cut into strips. A strip samples a few columns
    // of the strip before it, already blended on the GS; taking a copy of the
    // buffer per strip for those cost the forest over a hundred render passes a
    // frame. All strips of a layer read the buffer as the layer found it
    // instead. Exact copies through a CT16 view keep the strict order.
    bool sameBlurLayer(const DrawBatch &draw, const DrawBatch &previous, const GsRegion &reads,
                       const GsRegion &writes) const {
        constexpr uint32_t kMaxOffset = 12u;
        if (exactFeedback() || draw.color->psm != GS_PSM_CT32 || writes.intersects(feedbackWritten) ||
            draw.pipeline.blendEnabled == 0u)
            return false;
        GsPipelineKey pipeline = previous.pipeline;
        pipeline.shaderVariant = draw.pipeline.shaderVariant;
        if (!(pipeline == draw.pipeline) || previous.usesBlendConstant != draw.usesBlendConstant ||
            previous.blendConstant != draw.blendConstant)
            return false;
        const uint32_t width = std::min(reads.x1, feedbackWritten.x1) - std::max(reads.x0, feedbackWritten.x0);
        const uint32_t height = std::min(reads.y1, feedbackWritten.y1) - std::max(reads.y0, feedbackWritten.y0);
        return !reads.intersects(feedbackWritten) || width <= kMaxOffset || height <= kMaxOffset;
    }

    // DQ8_GFX_EXACT_FEEDBACK=1: draws that sample their own target see every
    // earlier draw into it, and texels past its edge always come from memory.
    static bool exactFeedback() {
        static const bool exact = std::getenv("DQ8_GFX_EXACT_FEEDBACK") != nullptr;
        return exact;
    }

    // The texels of a surface a draw samples from its snapshot, without the
    // padding past its edge.
    static GsRegion snapshotTexels(const GSPrimitiveBatch &batch, const GsSurface &surface) {
        GsRegion taps;
        samplesFitSurface(batch, surface, &taps);
        taps.x1 = std::min(taps.x1, surface.width);
        taps.y1 = std::min(taps.y1, surface.height);
        return taps.empty() ? surface.wholeRegion() : taps;
    }

    static GsPageSet paddingPages(const GsSurface &surface, const FeedbackPadding &padding) {
        GsPageSet pages;
        for (const auto &region : padding.uploads)
            gsMarkPages(pages, surface.base, surface.bufferWidth, surface.psm,
                        region.width(), region.height(), region.x0, region.y0);
        return pages;
    }

    // Can the flush find the texels past a target's edge without waiting for
    // the GPU? They come from local memory, or from the CT32 target holding
    // those pages. `clamped`: neither, but the draw is a CT16 channel shuffle
    // that weighs the row past the last by an eighth at most; the edge row
    // stands in, instead of a readback of the pages after it.
    bool prepareTail(GsSurface &surface, FeedbackPadding &padding, bool &clamped, GsPageSet &tailPages) {
        tailPages = paddingPages(surface, padding);
        if (tailPages.none())
            return true;
        if (pendingDrawsTouch(tailPages) && !flushDraws())
            return false;
        for (uint32_t page = 0u; page < kGsPageCount; ++page) {
            if (!tailPages.test(page))
                continue;
            GsPageSet one;
            one.set(page);
            if (!targets->ownsAny(one))
                continue;
            GsSurface *owner = targets->nativeOwner(one, true);
            if (surface.psm == GS_PSM_CT32 && owner && owner->scale == surface.scale) {
                std::string error;
                if (owner->currentIn(one))
                    continue;
                if (!flushDraws() || !targets->refresh(*owner, error))
                    return false;
            } else if (surface.psm != GS_PSM_CT32 && padding.bottomWeight <= 0.125 && !exactFeedback()) {
                clamped = true;
            } else {
                return false;
            }
        }
        if (clamped) {
            padding = {};
            tailPages.reset();
        }
        return true;
    }

    // Copies a surface into its snapshot texture, after everything recorded so
    // far: the texels in `region` (all of them when empty) and the padding.
    // Padding regions are in GS pixels; a scaled snapshot holds them at the
    // target's own scale.
    SDL_GPUTexture *recordSnapshot(const GsSurface &surface, const GsRegion &region,
                                   const FeedbackPadding &padding, std::string &error) {
        const GsScale scale = surface.scale;
        const uint32_t sourceWidth = scale.size(surface.width), sourceHeight = scale.size(surface.height);
        const auto scaled = [scale](const GsRegion &gs) {
            return GsRegion{scale.edge(gs.x0), scale.edge(gs.y0), scale.edge(gs.x1), scale.edge(gs.y1)};
        };
        uint32_t width = sourceWidth, height = sourceHeight;

        // The padding in pieces of one page, from the target that holds the
        // page or from local memory.
        struct Piece {
            GsRegion region, texels;
            const GsSurface *owner = nullptr;
            uint32_t ownerX = 0u, ownerY = 0u;
            uint32_t offset = 0u;
        };
        std::vector<Piece> pieces;
        uint32_t uploadBytes = 0u;
        const GsPageExtent extent = gsPageExtent(surface.psm);
        for (const auto &tail : padding.uploads) {
            if (tail.empty())
                continue;
            width = std::max(width, scale.edge(tail.x1));
            height = std::max(height, scale.edge(tail.y1));
            for (uint32_t y = tail.y0; y < tail.y1;) {
                const uint32_t endY = std::min(tail.y1, (y / extent.height + 1u) * extent.height);
                for (uint32_t x = tail.x0; x < tail.x1;) {
                    const uint32_t endX = std::min(tail.x1, (x / extent.width + 1u) * extent.width);
                    Piece piece{{x, y, endX, endY}};
                    piece.texels = scaled(piece.region);
                    // Thinner than a reduced target's pixel: the shader keeps
                    // to the edge row or column instead.
                    if (piece.texels.empty()) {
                        x = endX;
                        continue;
                    }
                    GsPageSet page;
                    gsMarkPages(page, surface.base, surface.bufferWidth, surface.psm, endX - x, endY - y, x, y);
                    if (surface.psm == GS_PSM_CT32 && page.count() == 1u) {
                        const GsSurface *owner = targets->nativeOwner(page, true);
                        if (owner && owner->scale == surface.scale) {
                            uint32_t number = 0u;
                            while (!page.test(number))
                                ++number;
                            const uint32_t relative = (number + kGsPageCount - (owner->base >> 5u)) % kGsPageCount;
                            piece.owner = owner;
                            piece.ownerX = (relative % owner->bufferWidth) * 64u + x % 64u;
                            piece.ownerY = (relative / owner->bufferWidth) * 32u + y % 32u;
                        }
                    }
                    if (!piece.owner) {
                        piece.offset = uploadBytes;
                        uploadBytes += (piece.texels.width() * piece.texels.height() * 4u + 255u) & ~255u;
                    }
                    pieces.push_back(piece);
                    x = endX;
                }
                y = endY;
            }
        }
        SdlGpuDevice::Staging upload;
        if (uploadBytes != 0u) {
            if (!device.beginStaging(uploadBytes, upload)) {
                error = std::string("upload staging(feedback tail): ") + SDL_GetError();
                return nullptr;
            }
            std::vector<uint32_t> wide;
            for (const Piece &piece : pieces) {
                if (piece.owner)
                    continue;
                wide.resize(piece.texels.width());
                vram.settleToRead(surface.psm, surface.base, surface.bufferWidth, scale.gsPixel(piece.texels.x0),
                                  scale.gsPixel(piece.texels.y0), scale.gsPixel(piece.texels.x1 - 1u) + 1u,
                                  scale.gsPixel(piece.texels.y1 - 1u) + 1u);
                for (uint32_t y = piece.texels.y0; y < piece.texels.y1; ++y) {
                    for (uint32_t x = piece.texels.x0; x < piece.texels.x1; ++x) {
                        uint32_t color = vram.read(surface.psm, surface.base, surface.bufferWidth,
                                                   scale.gsPixel(x), scale.gsPixel(y));
                        if (surface.psm != GS_PSM_CT32) {
                            const uint32_t r = color & 31u, g = (color >> 5u) & 31u, b = (color >> 10u) & 31u;
                            color = ((r << 3u) | (r >> 2u)) | (((g << 3u) | (g >> 2u)) << 8u) |
                                    (((b << 3u) | (b >> 2u)) << 16u) | ((color & 0x8000u) << 16u);
                        }
                        wide[x - piece.texels.x0] = color;
                    }
                    // Built aside and only written out: the upload buffer is
                    // write-combined, and reading a row back out of it is slow.
                    std::memcpy(upload.data + piece.offset + size_t(y - piece.texels.y0) * wide.size() * 4u,
                                wide.data(), wide.size() * 4u);
                }
            }
            device.endStaging(upload);
        }

        SDL_GPUTexture *snapshot = feedbackTextureFor(width, height, error);
        if (!snapshot) {
            if (upload.buffer)
                device.releaseStaging(upload);
            return nullptr;
        }
        GpuCommands *copy = gpu::BeginCopyPass(device.commands());
        SDL_GPUTextureLocation source{}, destination{};
        source.texture = surface.texture;
        destination.texture = snapshot;
        // Only the texels the sharing draws sample (DQ8's blur strips read a
        // band of the frame, and the whole target was copied for each pass:
        // ~25 MB of copies per frame in the forest). The rest of the snapshot
        // is never read. DQ8_GFX_FEEDBACK_WHOLE=1 copies the whole target.
        static const bool whole = std::getenv("DQ8_GFX_FEEDBACK_WHOLE") != nullptr;
        uint32_t x0 = 0u, y0 = 0u, x1 = sourceWidth, y1 = sourceHeight;
        if (!whole && !region.empty()) {
            // A filtered draw reaches one texel of a reduced target further.
            const uint32_t margin = scale.reduced() ? 1u : 0u;
            const GsRegion read = scaled(region);
            x0 = std::min(read.x0 - std::min(read.x0, margin), sourceWidth);
            y0 = std::min(read.y0 - std::min(read.y0, margin), sourceHeight);
            x1 = std::min(read.x1 + margin, sourceWidth);
            y1 = std::min(read.y1 + margin, sourceHeight);
        }
        if (x0 >= x1 || y0 >= y1) {
            x0 = y0 = 0u;
            x1 = sourceWidth;
            y1 = sourceHeight;
        }
        source.x = destination.x = x0;
        source.y = destination.y = y0;
        // Cycled, so draws already recorded keep the snapshot they read; the
        // copies after it add to the same version.
        gpu::CopyTextureToTexture(copy, &source, &destination, x1 - x0, y1 - y0, 1u, true);
        const uint32_t pageHeight = scale.size(32u);
        if (padding.rightColumn && !scale.reduced() && sourceHeight > pageHeight) {
            source.x = 0u;
            source.y = pageHeight;
            destination.x = sourceWidth;
            destination.y = 0u;
            gpu::CopyTextureToTexture(copy, &source, &destination, scale.whole(), sourceHeight - pageHeight, 1u, false);
        }
        for (const Piece &piece : pieces) {
            const GsRegion &tail = piece.texels;
            if (piece.owner) {
                SDL_GPUTextureLocation from{};
                from.texture = piece.owner->texture;
                from.x = scale.edge(piece.ownerX);
                from.y = scale.edge(piece.ownerY);
                destination.x = tail.x0;
                destination.y = tail.y0;
                gpu::CopyTextureToTexture(copy, &from, &destination, tail.width(), tail.height(), 1u, false);
                continue;
            }
            SDL_GPUTextureTransferInfo from{};
            from.transfer_buffer = upload.buffer;
            from.offset = upload.offset + piece.offset;
            from.pixels_per_row = tail.width();
            from.rows_per_layer = tail.height();
            SDL_GPUTextureRegion to{};
            to.texture = snapshot;
            to.x = tail.x0;
            to.y = tail.y0;
            to.w = tail.width();
            to.h = tail.height();
            to.d = 1u;
            gpu::UploadToTexture(copy, &from, &to, false);
        }
        gpu::EndCopyPass(copy);
        if (upload.buffer)
            device.releaseStaging(upload);
        ++stats.feedbackCopies;
        return snapshot;
    }

    // A snapshot for one draw, taken now: for sources the queue cannot wait on
    // because their texels past the edge need a readback.
    SDL_GPUTexture *snapshotFeedback(GsSurface &surface, std::string &error,
                                     const FeedbackPadding &padding, const GsRegion &reads) {
        if (!flushDraws() || !targets->refresh(surface, error))
            return nullptr;
        if (!targets->resolve(paddingPages(surface, padding), error))
            return nullptr;
        return recordSnapshot(surface, reads, padding, error);
    }

    bool rescale(GsSurface &surface, GsScale wanted, bool wiped = false) {
        std::string error;
        if (!flushDraws())
            return false;
        const bool late = wiped && surface.cpuPatches.empty() && surface.needsUpload.empty() && !surface.undefined;
        if (!targets->rescale(surface, wanted, !late, error))
            return setError(std::move(error));
        if (late)
            unfilled = &surface;
        return true;
    }

    // Before each draw while the 3D is reduced: gives the picture the size this
    // draw should find.
    void followPicture(const GSPrimitiveBatch &batch) {
        const GSContext &context = batch.state.context;
        const uint32_t base = context.frame.fbp << 5u;
        const bool fromTarget = batch.state.prim.tme && !gsIsIndexedPsm(context.tex0.psm);
        if (displayKnown && base == displayBase) {
            GsSurface *const picture = fromTarget
                ? targets->sampleCandidate(context.tex0.tbp0, context.tex0.psm, context.tex0.tbw) : nullptr;
            if (!picture || picture->base == base)
                return;
            if (!pictureShown) {
                frameBefore = frameNow;
                frameNow = {};
                pictureShown = true;
                after3d = false;
            }
            pictureKnown = true;
            pictureBase = picture->base;
            GsSurface *const display = targets->findColorSurface(base, context.frame.psm);
            if (display && display->scale != picture->scale)
                rescale(*display, picture->scale);
            return;
        }
        if (!pictureKnown || base != pictureBase)
            return;
        GsSurface *const picture = targets->findColorSurface(base, context.frame.psm);
        if (!picture)
            return;
        if (pictureShown) {
            pictureShown = false;
            if (frameBefore.had3d && picture->scale != scale)
                rescale(*picture, scale, true);
        }
        const GsTestState test = gsDecodeTest(context.test);
        if (gsIsDepthPsm(context.zbuf.psm) && test.depthTestEnabled && test.depthTest > kDepthAlways) {
            frameNow.had3d = after3d = true;
            frameNow.pieces = 0u;
            frameNow.large = false;
            if (picture->scale != scale)
                rescale(*picture, scale);
            return;
        }
        // A piece of 2D: a sprite with a texture of its own, not a copy of
        // something drawn.
        if (!batch.state.prim.tme || batch.state.prim.type != GS_PRIM_SPRITE ||
            (fromTarget && targets->sampleCandidate(context.tex0.tbp0, context.tex0.psm, context.tex0.tbw)))
            return;
        if (after3d) {
            ++frameNow.starts;
            after3d = false;
        }
        ++frameNow.pieces;
        // A help page is a single picture, its text included.
        const GSVertex &a = batch.vertices[0], &b = batch.vertices[1];
        if (std::fabs((b.x - a.x) * (b.y - a.y)) >= kLargePiece)
            frameNow.large = true;
        // The forest ends in a lone 6x6 sprite without any text.
        if (picture->scale == scale && frameNow.starts >= frameBefore.starts &&
            (frameBefore.pieces > 2u || frameBefore.large)) {
            rescale(*picture, GsScale{});
        }
    }

    // Whether filtering this primitive's texture never reads below its first
    // `rows` rows.
    template <typename Primitive>
    static bool samplesFirstRows(const Primitive &batch, const GSDrawState &state, uint32_t rows) {
        return samplesFirstRows(batch, state, gsDecodeClamp(state.context.clamp), rows);
    }

    template <typename Primitive>
    static bool samplesFirstRows(const Primitive &batch, const GSDrawState &state, const GsClampState &wrap, uint32_t rows) {
        if (wrap.wrapV > kWrapClamp)
            return wrap.wrapV == kWrapRegionClamp && wrap.maxV < rows;
        for (uint8_t i = 0u; i < batch.vertexCount; ++i) {
            const GSVertex &vertex = batch.vertices[i];
            float v = static_cast<float>(vertex.v) / 16.0f;
            if (!state.prim.fst) {
                if (!(vertex.q > 0.0f))
                    return false;
                v = vertex.t / vertex.q * static_cast<float>(state.textureHeight);
            }
            // The row above the first one is the last one when it repeats.
            if (!(v + 1.0f <= static_cast<float>(rows)) || (wrap.wrapV == kWrapRepeat && !(v >= 0.5f)))
                return false;
        }
        return true;
    }

    void submit(const GSPrimitiveBatch &batch) {
        if (!repeats(batch.state) || !submitRepeat(batch))
            submitWhole(batch);
    }

    // DQ8 sets some scissors one pixel past the buffer (0..512) without
    // drawing there. That pixel lies in other pages, and a target holding
    // it could not be tracked page by page.
    static uint32_t neededEnd(uint32_t scissorEnd, uint32_t drawnEnd) {
        return scissorEnd % 32u == 1u && drawnEnd < scissorEnd && scissorEnd > 1u ? scissorEnd - 1u : scissorEnd;
    }

    // DQ8_GFX_COPY_PAGES=1: with copy commands instead, to compare.
    bool drawsPageCopies() const {
        static const bool off = std::getenv("DQ8_GFX_COPY_PAGES") != nullptr;
        return !off && device.specialisedShaders();
    }

    std::vector<GsPageCopy> pageCopies;

    // Draws the pages the target takes over from others: a batch per source.
    void queuePageCopies(GsSurface &color) {
        for (size_t i = 0u; i < pageCopies.size();) {
            GsSurface *const source = pageCopies[i].source;
            DrawBatch draw{};
            draw.color = &color;
            draw.source = source;
            draw.pageCopy = true;
            draw.sampler = device.sampler();
            draw.pipeline.colorFormat = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
            draw.pipeline.depthFormat = device.depthFormat();
            draw.pipeline.shaderVariant = GsShaderVariant::kPageCopy;
            draw.fragmentUniforms.control[0] = kFragFlagTme;
            draw.vertexUniforms.targetSize[0] = static_cast<float>(color.width);
            draw.vertexUniforms.targetSize[1] = static_cast<float>(color.height);
            draw.vertexUniforms.targetSize[2] = 1.0f / static_cast<float>(color.width);
            draw.vertexUniforms.targetSize[3] = 1.0f / static_cast<float>(color.height);
            draw.vertexUniforms.adjust[2] = kClipYDirection;
            draw.scissor = {0, 0, static_cast<int>(color.scale.size(color.width)),
                            static_cast<int>(color.scale.size(color.height))};
            draw.firstIndex = static_cast<uint32_t>(indices.size());
            const float factor = static_cast<float>(color.scale.factor());
            for (; i < pageCopies.size() && pageCopies[i].source == source; ++i) {
                const GsPageCopy &copy = pageCopies[i];
                const GsRegion to{copy.toX, copy.toY, copy.toX + copy.width, copy.toY + copy.height};
                const GsRegion from{copy.fromX, copy.fromY, copy.fromX + copy.width, copy.fromY + copy.height};
                const auto corner = [&](bool right, bool bottom) {
                    GsGpuVertex vertex;
                    vertex.x = static_cast<float>(right ? to.x1 : to.x0);
                    vertex.y = static_cast<float>(bottom ? to.y1 : to.y0);
                    vertex.s = static_cast<float>(right ? from.x1 : from.x0) * factor;
                    vertex.t = static_cast<float>(bottom ? from.y1 : from.y0) * factor;
                    return vertex;
                };
                appendQuad(corner(false, false), corner(true, false), corner(true, true), corner(false, true));
                draw.written.merge(to);
                draw.sourceReads.merge(from);
                gsMarkPages(draw.writtenPages, color.base, color.bufferWidth, color.psm, to.width(), to.height(),
                            to.x0, to.y0);
            }
            draw.indexCount = static_cast<uint32_t>(indices.size()) - draw.firstIndex;
            // Of the source just the pages it reads: they are the same ones.
            noteSurfacePages(color, color.pages | draw.writtenPages);
            notePending(&color, draw.writtenPages);
            batches.push_back(draw);
        }
    }

    void submitWhole(const GSPrimitiveBatch &batch) {
        repeat.valid = false;
        closeCounts();
        counts.known = false;
        ++stats.primitivesSubmitted;
        ++primitivesSubmitted;
        noteTransferInterrupted();
        if (!device.valid() || !vram.attached() || batch.vertexCount == 0u)
            return;

        const GSDrawState &state = batch.state;
        const GSContext &context = state.context;
        if (context.scissor.x0 > context.scissor.x1 ||
            context.scissor.y0 > context.scissor.y1)
            return;
        if (!gsIsColorFramePsm(context.frame.psm))
            return;

        const uint32_t piecesBefore = frameNow.pieces;
        if (sharp2d && scale.reduced())
            followPicture(batch);
        const bool pieceOf2d = frameNow.pieces > piecesBefore;
        const GsSurface *const existing = targets->findColorSurface(context.frame.fbp << 5u, context.frame.psm);
        const GsRegion written = drawnPixels(batch, state, existing ? existing->scale : targets->scale());
        if (written.empty())
            return;

        const uint32_t neededWidth = neededEnd(static_cast<uint32_t>(context.scissor.x1) + 1u, written.x1);
        const uint32_t neededHeight = neededEnd(static_cast<uint32_t>(context.scissor.y1) + 1u, written.y1);

        std::string error;
        GsSurface *color = targets->acquire(context.frame.fbp << 5u, context.frame.fbw,
                                            context.frame.psm, false, neededWidth,
                                            neededHeight, error);
        if (!color) {
            setError(std::move(error));
            return;
        }

        // Distinct FRAME views can name the same GS pages. Finish the old
        // view before importing its pixels into the new one.
        const bool pendingAlias = pendingDrawsTouchOthers(color->pages, color);
        if (pendingAlias && !flushDraws())
            return;
        const GsTestState test = gsDecodeTest(context.test);
        pageCopies.clear();
        static const bool importAlways = std::getenv("DQ8_GFX_IMPORT_ALWAYS") != nullptr;
        if (importAlways || !replacesSurface(batch, *color, test) || !targets->takeOver(*color)) {
            if (!targets->prepareColorView(*color, error, drawsPageCopies() ? &pageCopies : nullptr)) {
                setError(std::move(error));
                return;
            }
        }
        if (!pageCopies.empty())
            queuePageCopies(*color);

        // Inactive depth must not grow/discard a live surface during colour-only passes.
        const bool wantsDepth = gsIsDepthPsm(context.zbuf.psm) && test.depthTestEnabled &&
            (!context.zbuf.zmask || test.depthTest != kDepthAlways);
        GsSurface *depth = nullptr;
        if (wantsDepth) {
            depth = targets->acquire(context.zbuf.zbp << 5u, context.frame.fbw,
                                     context.zbuf.psm, true, neededWidth,
                                     neededHeight, error);
            if (!depth) {
                setError(std::move(error));
                return;
            }
            if (depth->scale != color->scale) {
                // Only the 2D over a full-size picture gets here, and it passes
                // every test. What it would store is of use to nobody, but it
                // may be wiping the depth for 3D still to come.
                if (test.depthTest == kDepthAlways) {
                    if (!frameNow.had3d)
                        depth->undefined = true;
                    depth = nullptr;
                } else if (!rescale(*depth, color->scale)) {
                    return;
                }
            }
        }

        DrawBatch draw{};
        draw.color = color;
        draw.depth = depth;
        draw.written = written;
        draw.overwritten = opaqueSpriteBounds(batch, *color, test);
        gsMarkPages(draw.writtenPages, color->base, color->bufferWidth, color->psm,
                    written.width(), written.height(), written.x0, written.y0);

        GsAlphaState alpha = gsDecodeAlpha(context.alpha);
        // A constant factor leaves the shader free to store the original alpha.
        int fixedAlpha = kAlphaUnused;
        if (!device.framebufferFetch() && state.prim.abe && alpha.c == kBlendAlphaSource &&
            (!state.prim.tme || !context.tex0.tcc)) {
            fixedAlpha = constantAlpha(batch, state.prim);
            if (fixedAlpha >= 0 && fixedAlpha <= 0x80) {
                alpha.c = kBlendAlphaFixed;
                alpha.fix = static_cast<uint8_t>(fixedAlpha);
            }
        }
        const GsBlendTranslation blend = gsTranslateBlend(alpha, state.prim.abe);
        const bool framebufferFetch = device.framebufferFetch();
        if (!framebufferFetch && blend.enabled && !blend.exact)
            ++stats.inexactBlends;
        if (!framebufferFetch && state.colclamp == 0u)
            ++stats.disabledColorClamps;
        if (!framebufferFetch && test.destinationAlphaTestEnabled)
            ++stats.destinationAlphaTests;
        if (test.alphaTestEnabled && test.alphaFail != kAfailKeep)
            ++stats.alphaFailModes;

        bool partialMask = false;
        uint8_t writeMask = colorWriteMaskFromFbmsk(context.frame.fbmsk, partialMask);
        if (!framebufferFetch && partialMask)
            ++stats.partialChannelMasks;

        // The GS blend factor is A/128 while the host reads the emitted alpha
        // as A/255, so the shader scales it. That makes the stored alpha wrong,
        // which only matters if the alpha channel is written at all -- so it is
        // dropped from the write mask instead. Framebuffer fetch avoids this
        // fallback limitation, including later effects which sample alpha.
        if (!framebufferFetch && blend.enabled && alpha.c == kBlendAlphaDest)
            ++stats.destinationAlphaFactors;
        const bool scaleAlpha = !framebufferFetch && blend.enabled && alpha.c == kBlendAlphaSource;
        // Those draws still write their alpha on the GS, and games read it
        // back: DQ8 draws its characters into a layer whose alpha becomes the
        // shadow mask. A second pass over the same primitives stores it.
        const bool alphaPass = scaleAlpha && (writeMask & SDL_GPU_COLORCOMPONENT_A) != 0u;
        if (scaleAlpha) {
            writeMask &= static_cast<uint8_t>(~SDL_GPU_COLORCOMPONENT_A);
            // Alpha above 0x80 asks for a blend factor greater than one, which
            // a fixed-point attachment cannot carry.
            for (uint8_t index = 0u; index < batch.vertexCount; ++index) {
                if (batch.vertices[index].a > 0x80u) {
                    ++stats.saturatedBlendFactors;
                    break;
                }
            }
        }

        draw.pipeline.colorFormat = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        draw.pipeline.depthFormat = device.depthFormat();
        draw.pipeline.hasDepth = depth != nullptr ? 1u : 0u;
        draw.pipeline.depthCompare =
            static_cast<uint8_t>(gsTranslateDepthCompare(test.depthTest, test.depthTestEnabled));
        draw.pipeline.depthWrite = (depth != nullptr && !context.zbuf.zmask) ? 1u : 0u;
        draw.pipeline.colorWriteMask = writeMask;
        draw.pipeline.blendEnabled = !framebufferFetch && blend.enabled ? 1u : 0u;
        draw.pipeline.sourceFactor = static_cast<uint8_t>(blend.sourceFactor);
        draw.pipeline.destinationFactor = static_cast<uint8_t>(blend.destinationFactor);
        draw.pipeline.blendOperation = static_cast<uint8_t>(blend.operation);
        draw.usesBlendConstant = !framebufferFetch && blend.usesConstant;
        draw.blendConstant = framebufferFetch ? 0.0f : blend.constant;
        draw.fragmentUniforms.blend[0] = uint32_t(context.alpha & 0xffu) |
            (uint32_t((context.alpha >> 32u) & 0xffu) << 8u);
        draw.fragmentUniforms.blend[1] = context.frame.fbmsk;
        draw.fragmentUniforms.blend[2] = uint32_t(context.test);
        draw.fragmentUniforms.blend[3] = (state.prim.abe ? 1u : 0u) |
            (state.colclamp ? 2u : 0u) | (state.pabe ? 4u : 0u) |
            ((context.fba & 1u) ? 8u : 0u) | (uint32_t(context.frame.psm) << 8u);

        draw.vertexUniforms.targetSize[0] = static_cast<float>(color->width);
        draw.vertexUniforms.targetSize[1] = static_cast<float>(color->height);
        draw.vertexUniforms.targetSize[2] = 1.0f / static_cast<float>(color->width);
        draw.vertexUniforms.targetSize[3] = 1.0f / static_cast<float>(color->height);
        // In GS pixels, before the viewport scales them: half a host pixel,
        // so GS pixel p covers exactly host pixels [p*scale, (p+1)*scale) and
        // its sample point lands on the first of them. Half a GS pixel would
        // be right only at 1x; above it every primitive, and every copy DQ8
        // makes of the frame, sat half a native pixel off. Below 1x it is
        // half a GS pixel again: a host pixel is then sampled in the middle
        // of the GS samples it stands for, which leaves a copy between two
        // reduced targets exact, filtered or not.
        const float sampleOffset = kSampleOffset / static_cast<float>(color->scale.whole());
        draw.vertexUniforms.adjust[0] = sampleOffset;
        draw.vertexUniforms.adjust[1] = sampleOffset;
        draw.vertexUniforms.adjust[2] = kClipYDirection;

        uint32_t control = 0u;
        if (state.prim.fge)
            control |= kFragFlagFge;
        if (test.alphaTestEnabled)
            control |= kFragFlagAte;

        float textureWidth = 1.0f;
        float textureHeight = 1.0f;
        bool feedbackCopied = false;
        bool fromCache = false;
        uint32_t rowsSent = 0u;
        bool rowsSuffice = false;
        GsClampState clampState{};
        draw.texture = dummyTexture;
        draw.sampler = device.sampler();
        GsPageSet tailPages;
        bool hardwareSampling = false;
        // A CT16 target takes bit-exact copies of reinterpreted pixels, which
        // filtering would blend. Any other 2D draw into a reduced target is
        // filtered even when the GS would not: point sampling would drop whole
        // columns of the text.
        const bool reducedCopy = color->scale.reduced() &&
            (color->psm == GS_PSM_CT16 || color->psm == GS_PSM_CT16S);
        const bool linearFilter = color->scale.reduced() && state.prim.fst ? !reducedCopy : state.linearFilter;
        float textureScale = 1.0f;
        if (state.prim.tme) {
            ++stats.texturedPrimitives;

            // A texture read of a region a render target already holds can
            // bind that target instead of resolving it to local memory and
            // rebuilding a native-resolution copy. It is the common case for
            // render-to-texture, and at a render scale above 1 it is also the
            // more accurate one: the copy would be downsampled.
            //
            // Not when it is the target being drawn into -- reading and
            // writing one attachment in a single draw is undefined.
            SDL_GPUTexture *texture = nullptr;
            GsSurface *sampled = nullptr;
            FeedbackPadding feedbackPadding;
            rowsSent = textures->rowsSent(state);
            rowsSuffice = rowsSent != 0u && samplesFirstRows(batch, state, rowsSent);
            if (rowsSuffice)
                textures->loadOnly(rowsSent);
            const GsPageSet sourcePages = textures->sourcePagesFor(state);
            // A live target that owes nothing to local memory needs no flush:
            // draws queued into it stay ahead of this one within the flush. The
            // target being drawn into is read through a snapshot taken there.
            GsSurface *const candidate = gsIsIndexedPsm(context.tex0.psm) ? nullptr
                : targets->sampleCandidate(context.tex0.tbp0, context.tex0.psm, context.tex0.tbw);
            // Judged by the texels it samples: a texture's declared size often
            // reaches past the target into the next one, where DQ8 draws.
            const auto pagesRead = [&](GsPageSet &pages) {
                GsRegion taps;
                if (!samplesFitSurface(batch, *candidate, &taps) || taps.empty())
                    return false;
                gsMarkPages(pages, candidate->base, candidate->bufferWidth, candidate->psm,
                            taps.width(), taps.height(), taps.x0, taps.y0);
                return true;
            };
            const auto othersTouch = [&] {
                if (!pendingDrawsTouchOthers(sourcePages, candidate))
                    return false;
                GsPageSet pages;
                return !pagesRead(pages) || pendingDrawsTouchOthers(pages, candidate);
            };
            // Just as well by them: the small copy of the screen DQ8 makes in
            // the corner of a buffer goes by the name of a whole screen.
            GsPageSet stale;
            const auto current = [&] {
                if (candidate->currentIn(sourcePages))
                    return true;
                GsPageSet pages;
                if (candidate == color || !candidate->cpuPatches.empty() || !candidate->pageWise() || !pagesRead(pages))
                    return false;
                stale = pages & candidate->stalePages & ~candidate->ownedPages;
                return !targets->ownsAny(stale);
            };
            const bool inOrder = candidate && current() && !othersTouch();
            // Those nothing queued draws in can come from local memory now.
            stale &= ~pendingPages;
            if (inOrder && stale.any() && !targets->refresh(*candidate, error, &stale)) {
                setError(std::move(error));
                return;
            }
            if (inOrder && candidate != color && samplesFitSurface(batch, *candidate)) {
                sampled = candidate;
            } else if (inOrder && canSnapshotFeedback(batch, *candidate, feedbackPadding) &&
                       prepareTail(*candidate, feedbackPadding, draw.clampedTail, tailPages)) {
                draw.snapshotOf = candidate;
            } else {
                if (pendingDrawsTouch(sourcePages) && !flushDraws())
                    return;
                if (!gsIsIndexedPsm(context.tex0.psm)) {
                    sampled = targets->findSampleSource(context.tex0.tbp0, context.tex0.psm,
                                                        context.tex0.tbw, sourcePages);
                }
            }
            const bool directSample = sampled && sampled != color && samplesFitSurface(batch, *sampled);
            // Only the pages of the texture are current so far.
            if (sampled && !directSample && !sampled->needsUpload.empty() && !targets->refresh(*sampled, error)) {
                setError(std::move(error));
                return;
            }
            // Current now, so the queue can take its snapshot as well.
            if (sampled && !directSample && sampled->cpuPatches.empty() && sampled->needsUpload.empty() &&
                canSnapshotFeedback(batch, *sampled, feedbackPadding) &&
                prepareTail(*sampled, feedbackPadding, draw.clampedTail, tailPages)) {
                draw.snapshotOf = sampled;
                sampled = nullptr;
            }
            const bool copyFeedback = sampled && !directSample &&
                canSnapshotFeedback(batch, *sampled, feedbackPadding);
            // Live targets have not passed through texture-cache TEXA expansion.
            const auto liveTargetTexa = [&] {
                if (context.tex0.psm == GS_PSM_CT24 || context.tex0.psm == GS_PSM_CT16 ||
                    context.tex0.psm == GS_PSM_CT16S) {
                    draw.fragmentUniforms.misc[2] = context.tex0.psm == GS_PSM_CT24 ? 1.0f : 2.0f;
                    draw.fragmentUniforms.misc[3] = static_cast<float>(
                        uint32_t(state.texa.ta0) | (uint32_t(state.texa.ta1) << 8u) |
                        (state.texa.aem ? 0x10000u : 0u));
                    draw.textureAlpha = {state.texa.ta0, state.texa.ta0};
                    if (state.texa.aem)
                        draw.textureAlpha.merge({0u, 0u});
                    if (context.tex0.psm != GS_PSM_CT24)
                        draw.textureAlpha.merge({state.texa.ta1, state.texa.ta1});
                }
            };
            if (draw.snapshotOf) {
                if (draw.snapshotOf == color)
                    ++stats.textureFeedbackHazards;
                else
                    ++stats.texturesFromLiveTargets;
                // Bound at the flush, once the snapshot is taken.
                texture = dummyTexture;
                // The strips of one blur or channel-shuffle pass mostly read
                // pixels no earlier strip of the pass has drawn, so they can
                // share one snapshot, and then one draw call.
                const GsRegion reads = snapshotTexels(batch, *draw.snapshotOf);
                draw.snapshot = !sharesSnapshot(draw, reads, feedbackPadding, written);
                DrawBatch *taker = &draw;
                if (!draw.snapshot) {
                    size_t index = batches.size() - 1u;
                    while (!batches[index].snapshot)
                        --index;
                    taker = &batches[index];
                }
                taker->snapshotRegion.merge(reads);
                taker->snapshotPadding.merge(feedbackPadding);
                textureScale = static_cast<float>(draw.snapshotOf->scale.shaderCode());
                liveTargetTexa();
            } else if (directSample) {
                texture = sampled->texture;
                draw.source = sampled;
                if (!samplesFitSurface(batch, *sampled, &draw.sourceReads) || draw.sourceReads.empty())
                    draw.sourceReads = sampled->wholeRegion();
                textureScale = static_cast<float>(sampled->scale.shaderCode());
                ++stats.texturesFromLiveTargets;
                liveTargetTexa();
            } else if (copyFeedback) {
                if (sampled == color)
                    ++stats.textureFeedbackHazards;
                else
                    ++stats.texturesFromLiveTargets;
                texture = snapshotFeedback(*sampled, error, feedbackPadding,
                                           snapshotTexels(batch, *sampled));
                if (!texture) {
                    if (!error.empty())
                        setError(std::move(error));
                    return;
                }
                feedbackCopied = true;
                textureScale = static_cast<float>(sampled->scale.shaderCode());
                liveTargetTexa();
            } else {
                if (sampled == color && sampled != nullptr)
                    ++stats.textureFeedbackHazards;

                // Two reasons a queued batch has to land before a texture is
                // built. Building one reads local memory, so anything still
                // queued that draws into the region it reads owes it content.
                // And a full cache clears itself on the next miss, which would
                // leave every queued batch holding a released texture.
                // Nor may a texture the queue holds take new contents.
                std::string textureError;
                if (!batches.empty() &&
                    (textures->evictionImminent(state) || pendingDrawsTouch(textures->sourcePagesFor(state)) ||
                     textures->changeAffectsQueue(state, queueSerial, textureError))) {
                    if (!flushDraws())
                        return;
                }

                texture = textures->acquire(state, queueSerial, textureError);
                if (!texture && !textureError.empty())
                    setError(std::move(textureError));
                if (texture)
                    draw.textureAlpha = textures->acquiredAlpha();
                fromCache = texture && !candidate && !sampled;
                // A cached texture is exactly the GS's (a power of two each
                // way), so a host sampler wraps and filters it like the GS.
                // Region wrap modes and scaled 2D draws stay in the shader.
                const GsClampState wrap = gsDecodeClamp(context.clamp);
                hardwareSampling = texture && device.specialisedShaders() && (linearFilter || pointSampling()) &&
                    wrap.wrapU <= kWrapClamp && wrap.wrapV <= kWrapClamp &&
                    !(state.prim.fst && color->scale.whole() > 1u);
                if (hardwareSampling)
                    draw.sampler = device.filteringSampler(wrap.wrapU == kWrapRepeat, wrap.wrapV == kWrapRepeat, linearFilter);
            }

            if (texture) {
                control |= kFragFlagTme;
                if (state.prim.fst)
                    control |= kFragFlagFst;
                if (context.tex0.tcc != 0u)
                    control |= kFragFlagTcc;
                if (linearFilter)
                    control |= kFragFlagLinear;
                // A sprite's UVs can span a texel more than its pixels (DQ8's
                // font: 23 texels over 22 pixels), so the GS never reaches the
                // last one. Sampling between native pixels would, and pull in
                // the neighbouring glyph as thin lines and dots.
                // Draws into a CT16 view are channel shuffles: bit-exact
                // copies of reinterpreted pixels. Filtering between native
                // pixels would blend neighbouring halfwords, so they sample
                // on the native grid too, bilinear or not.
                if (state.prim.fst && color->scale.whole() > 1u &&
                    (!state.linearFilter || color->psm == GS_PSM_CT16 || color->psm == GS_PSM_CT16S))
                    control |= kFragFlagNativeGrid |
                               (color->scale.shaderCode() << kFragTargetScaleShift);
                textureWidth = static_cast<float>(std::max<uint16_t>(state.textureWidth, 1u));
                textureHeight = static_cast<float>(std::max<uint16_t>(state.textureHeight, 1u));
                clampState = gsDecodeClamp(context.clamp);
                draw.texture = texture;
            } else {
                // A texture that cannot be built leaves the primitive drawing
                // with vertex colour alone rather than dropping it, so the
                // geometry stays visible and the count says how often.
                ++stats.untranslatedTextures;
            }
        }

        draw.fragmentUniforms.control[0] = control;
        draw.fragmentUniforms.control[1] = static_cast<uint32_t>(test.alphaTest);
        draw.fragmentUniforms.control[2] = context.tex0.tfx;
        draw.fragmentUniforms.control[3] = static_cast<uint32_t>(clampState.wrapU) |
                                           (static_cast<uint32_t>(clampState.wrapV) << 2u);
        draw.fragmentUniforms.fog[0] = static_cast<float>(state.fogR) / 255.0f;
        draw.fragmentUniforms.fog[1] = static_cast<float>(state.fogG) / 255.0f;
        draw.fragmentUniforms.fog[2] = static_cast<float>(state.fogB) / 255.0f;
        draw.fragmentUniforms.fog[3] = static_cast<float>(test.alphaReference) / 255.0f;
        draw.fragmentUniforms.textureSize[0] = textureWidth;
        draw.fragmentUniforms.textureSize[1] = textureHeight;
        draw.fragmentUniforms.textureSize[2] = 1.0f / textureWidth;
        draw.fragmentUniforms.textureSize[3] = 1.0f / textureHeight;
        draw.fragmentUniforms.region[0] = static_cast<float>(clampState.minU);
        draw.fragmentUniforms.region[1] = static_cast<float>(clampState.maxU);
        draw.fragmentUniforms.region[2] = static_cast<float>(clampState.minV);
        draw.fragmentUniforms.region[3] = static_cast<float>(clampState.maxV);
        draw.fragmentUniforms.misc[0] = scaleAlpha ? (255.0f / 128.0f) : 1.0f;
        draw.fragmentUniforms.misc[1] = textureScale;
        if (device.specialisedShaders())
            draw.pipeline.shaderVariant = gsShaderVariant(draw.fragmentUniforms, hardwareSampling);

        const GsScale targetScale = color->scale;
        draw.scissor.x = static_cast<int>(targetScale.edge(context.scissor.x0));
        draw.scissor.y = static_cast<int>(targetScale.edge(context.scissor.y0));
        draw.scissor.w = static_cast<int>(targetScale.edge(context.scissor.x1 + 1u)) - draw.scissor.x;
        draw.scissor.h = static_cast<int>(targetScale.edge(context.scissor.y1 + 1u)) - draw.scissor.y;
        if (draw.scissor.w == 0 || draw.scissor.h == 0)
            return;

        const float offsetX = static_cast<float>(context.xyoffset.ofx) / 16.0f;
        const float offsetY = static_cast<float>(context.xyoffset.ofy) / 16.0f;
        const float depthScale =
            1.0f / static_cast<float>(depthMaximumForPsm(context.zbuf.psm));

        const size_t verticesBefore = vertices.size();
        const uint32_t firstIndex = static_cast<uint32_t>(indices.size());
        appendPrimitive(batch, offsetX, offsetY, depthScale,
                        thicknessAt(color->scale));
        const uint32_t added = static_cast<uint32_t>(indices.size()) - firstIndex;
        if (added == 0u)
            return;
        for (size_t i = verticesBefore; i < vertices.size(); ++i)
            draw.vertexAlpha.merge({vertices[i].a, vertices[i].a});

        ++stats.primitivesDrawn;
        stats.trianglesDrawn += added / 3u;

        // The alpha half of a source-alpha blend: the same primitives with
        // blending off, writing exact alpha only, where the colour pass wrote.
        // Colour blending here never reads destination alpha, so drawing all
        // the colour and then all the alpha matches the GS's per-primitive
        // order; with depth write off and the test widened to equality, each
        // pixel takes the alpha of the primitive that won it.
        DrawBatch alphaDraw;
        if (alphaPass) {
            alphaDraw = draw;
            alphaDraw.alphaHalf = true;
            alphaDraw.pipeline.blendEnabled = 0u;
            alphaDraw.pipeline.colorWriteMask = SDL_GPU_COLORCOMPONENT_A;
            alphaDraw.pipeline.depthWrite = 0u;
            if (alphaDraw.pipeline.depthCompare == SDL_GPU_COMPAREOP_GREATER) {
                alphaDraw.pipeline.depthCompare = SDL_GPU_COMPAREOP_GREATER_OR_EQUAL;
                ++stats.widenedAlphaReplays;
            } else if (alphaDraw.pipeline.depthCompare == SDL_GPU_COMPAREOP_LESS) {
                alphaDraw.pipeline.depthCompare = SDL_GPU_COMPAREOP_LESS_OR_EQUAL;
                ++stats.widenedAlphaReplays;
            }
            alphaDraw.usesBlendConstant = false;
            alphaDraw.blendConstant = 0.0f;
            alphaDraw.fragmentUniforms.misc[0] = 1.0f;
            alphaDraw.overwritten = {};
            alphaDraw.snapshot = false;
        }

        noteSurfacePages(*color, color->pages);
        if (depth)
            noteSurfacePages(*depth, depth->pages);
        if (draw.source)
            noteSurfacePages(*draw.source, draw.source->pages);
        if (draw.snapshotOf)
            noteSurfacePages(*draw.snapshotOf, draw.snapshotOf->pages | tailPages);

        if (!alphaPass && !color->needsUpload.empty() && draw.source != color && draw.snapshotOf != color &&
            overwritesPixels(batch, *color, test)) {
            draw.overwrites = true;
            draw.replaces(replacedRegion(batch, color->scale));
        }

        // Merge into the open batch when nothing about the state changed. The
        // frontend hands over one primitive at a time, so without this every
        // triangle would be its own draw call. A colour/alpha pair grows as a
        // pair.
        const size_t open = batches.size();
        if (alphaPass && open >= 2u && batches[open - 2u].sameStateAs(draw) &&
            batches[open - 1u].sameStateAs(alphaDraw)) {
            for (size_t index = open - 2u; index < open; ++index) {
                batches[index].indexCount += added;
                batches[index].vertexAlpha.merge(draw.vertexAlpha);
                batches[index].written.merge(draw.written);
                batches[index].sourceReads.merge(draw.sourceReads);
                batches[index].writtenPages |= draw.writtenPages;
            }
            notePending(draw.color, draw.writtenPages);
        } else if (!alphaPass && open >= 1u && batches.back().sameStateAs(draw)) {
            batches.back().indexCount += added;
            batches.back().vertexAlpha.merge(draw.vertexAlpha);
            batches.back().written.merge(draw.written);
            batches.back().sourceReads.merge(draw.sourceReads);
            batches.back().writtenPages |= draw.writtenPages;
            batches.back().replaces(draw.replacedLast);
            batches.back().overwrites = batches.back().overwrites && draw.overwrites;
            notePending(draw.color, draw.writtenPages);
        } else {
            notePending(draw.color, draw.writtenPages);
            draw.firstIndex = firstIndex;
            draw.indexCount = added;
            batches.push_back(draw);
            ++stats.batches;
            if (alphaPass) {
                alphaDraw.firstIndex = firstIndex;
                alphaDraw.indexCount = added;
                batches.push_back(alphaDraw);
                ++stats.batches;
            }
        }
        if (draw.snapshot)
            feedbackWritten.clear();
        if (draw.snapshotOf == color)
            feedbackWritten.merge(written);
        // Copy and consume the snapshot before another submission can change its source.
        if (feedbackCopied)
            flushDraws();
        else
            rememberForRepeats(batch, draw, alphaPass, state.prim.tme && !fromCache, neededWidth, neededHeight,
                               fixedAlpha, rowsSent, rowsSuffice, pieceOf2d);
    }

    // -----------------------------------------------------------------
    // Triangles, lines and sprites with the state of the one before
    // -----------------------------------------------------------------

    static constexpr int kAlphaUnused = -2;

    // What the last triangle found out about its state. While nothing but
    // triangles with the same state follow, and none of the few answers that
    // depend on their vertices changes, they go straight into the same batch.
    // Whatever else this backend is asked to do ends it.
    static constexpr uint32_t kNotKept = ~0u;
    struct Repeat {
        bool valid = false;
        bool pair = false; // colour and alpha batches, see alphaPass
        // Where the second and third vertex of the last triangle are in
        // `vertices`, if they are: a strip goes on with them.
        uint32_t kept[2] = {kNotKept, kNotKept};
        void forgetKept() { kept[0] = kept[1] = kNotKept; }
        GSDrawState state{};
        GsPageSet sourcePages{};
        uint32_t neededWidth = 0u, neededHeight = 0u;
        int fixedAlpha = kAlphaUnused;
        uint32_t rowsSent = 0u;
        bool rowsSuffice = false;
        uint32_t corners = 3u; // two: sprites and lines
        bool line = false;
        float thickness = 1.0f;     // of the lines
        bool pieceOf2d = false; // see followPicture
        // The live target they sample, nullptr for a texture of the cache, and
        // whether it is all of it that any of them may read.
        const GsSurface *source = nullptr;
        bool readsWhole = false;
        // Sprites that leave nothing of what is under them: one that covers all
        // of the target takes it over, see replacesSurface().
        const GsSurface *plainOver = nullptr;
        GsScale scale;
        float offsetX = 0.0f, offsetY = 0.0f, depthScale = 0.0f;
        float sampleScale = 0.0f; // for missesPixels(), 0: not known
        // The pages of the target, to mark those a triangle touches.
        GsPageExtent page{};
        uint32_t firstPage = 0u, pagesPerRow = 1u;
        size_t pending = 0u; // the target's place in pendingTargets
    };
    Repeat repeat;

    void rememberForRepeats(const GSPrimitiveBatch &batch, const DrawBatch &draw, bool pair, bool otherTexture,
                            uint32_t neededWidth, uint32_t neededHeight, int fixedAlpha, uint32_t rowsSent,
                            bool rowsSuffice, bool pieceOf2d) {
        static const bool off = std::getenv("DQ8_GFX_NO_REPEATS") != nullptr;
        const GSDrawState &state = batch.state;
        const bool triangle = batch.vertexCount == 3u && state.prim.type >= GS_PRIM_TRIANGLE && state.prim.type <= GS_PRIM_TRIFAN;
        // The text, copies of the screen a strip at a time, and plain rectangles.
        const bool sprite = batch.vertexCount == 2u && state.prim.type == GS_PRIM_SPRITE;
        // These could replace what was there, which matters while something of
        // it has yet to come.
        const bool plain = sprite && !(state.prim.tme && state.prim.abe);
        // The black outlines of the characters.
        const bool line = batch.vertexCount == 2u && (state.prim.type == GS_PRIM_LINE || state.prim.type == GS_PRIM_LINESTRIP);
        if (off || (!triangle && !sprite && !line) ||
            (otherTexture && !draw.source) || draw.snapshotOf || batches.empty() || (draw.color->base & 31u) != 0u ||
            (plain && (!draw.color->needsUpload.empty() || draw.overwrites)))
            return;
        repeat.sourcePages.reset();
        if (state.prim.tme) {
            repeat.sourcePages = textures->sourcePagesFor(state);
            if (draw.source) {
                // The next one reads it as it is too, whatever its vertices:
                // queued draws into it come before, those into others do not
                // reach it.
                const GSTex0Reg &tex0 = state.context.tex0;
                static const bool alone = std::getenv("DQ8_GFX_SOURCES_ALONE") != nullptr;
                if (alone || draw.source == draw.color || gsIsIndexedPsm(tex0.psm) ||
                    targets->sampleCandidate(tex0.tbp0, tex0.psm, tex0.tbw) != draw.source ||
                    !draw.source->currentIn(repeat.sourcePages) ||
                    pendingDrawsTouchOthers(repeat.sourcePages, draw.source))
                    return;
            } else if (pendingDrawsTouch(repeat.sourcePages)) {
                return; // The next one has to wait for what is queued.
            }
        }
        repeat.source = draw.source;
        repeat.readsWhole = draw.source && !state.prim.fst;
        repeat.plainOver = plain ? draw.color : nullptr;
        repeat.page = gsPageExtent(draw.color->psm);
        if (!repeat.page.valid())
            return;
        repeat.pending = 0u;
        while (repeat.pending < pendingTargets.size() && pendingTargets[repeat.pending].color != draw.color)
            ++repeat.pending;
        if (repeat.pending == pendingTargets.size())
            return;
        repeat.pair = pair;
        repeat.forgetKept();
        std::memcpy(&repeat.state, &state, sizeof(state));
        repeat.neededWidth = neededWidth;
        repeat.neededHeight = neededHeight;
        repeat.fixedAlpha = fixedAlpha;
        repeat.rowsSent = rowsSent;
        repeat.rowsSuffice = rowsSuffice;
        repeat.corners = batch.vertexCount;
        repeat.line = line;
        repeat.thickness = thicknessAt(draw.color->scale);
        repeat.pieceOf2d = pieceOf2d;
        repeat.scale = draw.color->scale;
        repeat.offsetX = static_cast<float>(state.context.xyoffset.ofx) / 16.0f;
        repeat.offsetY = static_cast<float>(state.context.xyoffset.ofy) / 16.0f;
        repeat.sampleScale = repeat.scale.whole() > 1u ? 0.0f : static_cast<float>(repeat.scale.factor());
        repeat.depthScale = 1.0f / static_cast<float>(depthMaximumForPsm(state.context.zbuf.psm));
        repeat.firstPage = draw.color->base >> 5u;
        repeat.pagesPerRow = std::max<uint32_t>(std::max<uint32_t>(draw.color->bufferWidth, 1u) * 64u /
                                                    repeat.page.width, 1u);
        repeat.valid = true;
    }

    bool repeats(const GSDrawState &state) const {
        return repeat.valid && std::memcmp(&repeat.state, &state, sizeof(state)) == 0;
    }

    // One more triangle with repeat.state. False, with nothing done, if it
    // has to go the long way after all. `goesOn`: its first two vertices are
    // the last two of the primitive before.
    template <typename Primitive>
    bool submitRepeat(const Primitive &triangle, bool goesOn = false) {
        if (!repeat.valid || triangle.vertexCount != repeat.corners || counts.open)
            return false;
        const GSContext &context = repeat.state.context;
        static const bool all = std::getenv("DQ8_GFX_ALL_TRIANGLES") != nullptr;
        const bool missed = repeat.corners == 3u && repeat.sampleScale != 0.0f && !all &&
                            missesPixels(triangle, repeat.offsetX, repeat.offsetY, repeat.sampleScale);
        const GsRegion written = missed ? GsRegion{} : drawnPixels(triangle, repeat.state, repeat.scale);
        if (written.empty()) {
            ++stats.primitivesSubmitted;
            ++primitivesSubmitted;
            repeat.kept[0] = goesOn ? repeat.kept[1] : kNotKept;
            repeat.kept[1] = kNotKept;
            return true;
        }
        if (neededEnd(context.scissor.x1 + 1u, written.x1) != repeat.neededWidth ||
            neededEnd(context.scissor.y1 + 1u, written.y1) != repeat.neededHeight ||
            (repeat.fixedAlpha != kAlphaUnused &&
             constantAlpha(triangle, repeat.state.prim) != repeat.fixedAlpha) ||
            (repeat.rowsSent != 0u &&
             samplesFirstRows(triangle, repeat.state, repeat.rowsSent) != repeat.rowsSuffice) ||
            (repeat.plainOver && written.contains(repeat.plainOver->wholeRegion())))
            return false;
        GsRegion reads;
        if (repeat.source && !repeat.readsWhole) {
            if (!samplesFitSurface(triangle, repeat.state, *repeat.source))
                return false;
            if (!samplesFitSurface(triangle, repeat.state, *repeat.source, &reads) || reads.empty())
                reads = repeat.source->wholeRegion();
        }
        ++stats.primitivesSubmitted;
        ++primitivesSubmitted;
        ++stats.primitivesDrawn;
        const uint32_t added = repeat.corners == 2u ? 6u : 3u;
        stats.trianglesDrawn += repeat.corners == 2u ? 2u : 1u;
        if (repeat.state.prim.tme)
            ++stats.texturedPrimitives;
        if (repeat.pieceOf2d)
            ++frameNow.pieces;

        GsAlphaRange alpha{255u, 0u};
        for (uint32_t i = repeat.corners == 2u && !repeat.line ? 1u : 0u; i < repeat.corners; ++i)
            alpha.merge({triangle.vertices[i].a, triangle.vertices[i].a});
        const auto convert = [&](const GSVertex &vertex) {
            return makeVertex(vertex, repeat.state, repeat.offsetX, repeat.offsetY, repeat.depthScale);
        };
        if (repeat.line) {
            appendLine(convert(triangle.vertices[0]), convert(triangle.vertices[1]), repeat.thickness);
        } else if (repeat.corners == 2u) {
            appendSprite(convert(triangle.vertices[0]), convert(triangle.vertices[1]));
        } else {
            if (!goesOn)
                repeat.forgetKept();
            const uint32_t corner[3] = {repeat.kept[0], repeat.kept[1], kNotKept};
            for (uint32_t i = 0u; i < 3u; ++i) {
                indices.push_back(corner[i] != kNotKept ? corner[i] : static_cast<uint32_t>(vertices.size()));
                if (corner[i] == kNotKept)
                    vertices.push_back(convert(triangle.vertices[i]));
            }
            repeat.kept[0] = indices[indices.size() - 2u];
            repeat.kept[1] = indices.back();
        }

        DrawBatch &last = batches.back();
        DrawBatch *const first = repeat.pair ? &last - 1 : nullptr;
        last.indexCount += added;
        last.vertexAlpha.merge(alpha);
        last.written.merge(written);
        last.sourceReads.merge(reads);
        if (first) {
            first->indexCount += added;
            first->vertexAlpha.merge(alpha);
            first->written.merge(written);
            first->sourceReads.merge(reads);
        }
        markDrawnPages(last, first, written.x0 / repeat.page.width, (written.x1 - 1u) / repeat.page.width,
                       written.y0 / repeat.page.height, (written.y1 - 1u) / repeat.page.height);
        return true;
    }

    // As gsMarkPages does, but nearly always they are marked already. Columns
    // and rows of pages of the target, the last ones included.
    void markDrawnPages(DrawBatch &last, DrawBatch *first, uint32_t firstColumn, uint32_t lastColumn,
                        uint32_t firstRow, uint32_t lastRow) {
        for (uint32_t row = firstRow; row <= lastRow; ++row) {
            for (uint32_t column = firstColumn; column <= lastColumn; ++column) {
                const uint32_t page = (repeat.firstPage + row * repeat.pagesPerRow + column) % kGsPageCount;
                if (last.writtenPages.test(page))
                    continue;
                last.writtenPages.set(page);
                if (first)
                    first->writtenPages.set(page);
                pendingPages.set(page);
                pendingTargets[repeat.pending].pages.set(page);
                // The next one would read what is queued.
                if (repeat.sourcePages.test(page))
                    repeat.valid = false;
            }
        }
    }

    // The two states a shadow volume goes back and forth between (see
    // countsInto): each change would be a primitive on the long way and a batch
    // of its own, a thousand times in a picture of the first town. While
    // `open`, the last two batches are theirs, each with room for kMaxRun
    // indices, and `repeat` is that of `kinds[current]`.
    struct CountPair {
        bool known = false;
        bool open = false;
        uint32_t current = 0u;
        Repeat other;
        DrawBatch kinds[2];
    };
    CountPair counts;
    uint64_t flushes = 0u;

    void openCounts() {
        closeCounts();
        for (DrawBatch &kind : counts.kinds) {
            kind.firstIndex = static_cast<uint32_t>(indices.size());
            indices.resize(indices.size() + kMaxRun);
            batches.push_back(kind);
            ++stats.batches;
        }
        counts.open = true;
        repeat.forgetKept();
    }

    // Leaves no empty batch, and the indices of the last one at the end:
    // the next primitive may go on with it.
    void closeCounts() {
        if (!std::exchange(counts.open, false))
            return;
        const DrawBatch second = batches.back();
        batches.pop_back();
        if (batches.back().indexCount == 0u)
            batches.pop_back();
        if (second.indexCount != 0u)
            batches.push_back(second);
        // At least the two batches that made them known are still before them.
        indices.resize(batches.back().firstIndex + batches.back().indexCount);
    }

    // Whether the state is that of the other kind; from here on it is `repeat`'s.
    bool swapCounts(const GSDrawState &state) {
        if (!counts.known || !repeat.valid || std::memcmp(&counts.other.state, &state, sizeof(state)) != 0)
            return false;
        std::swap(repeat, counts.other);
        counts.current ^= 1u;
        repeat.forgetKept();
        if (!counts.open)
            openCounts();
        return true;
    }

    // The long way for a triangle that may turn out to be of the other kind
    // than those before it.
    void submitOtherCount(const GSPrimitiveBatch &batch) {
        const auto counting = [&] {
            const DrawBatch &last = batches.back();
            return repeat.valid && !repeat.pair && repeat.corners == 3u && countsInto(last) && !last.overwrites &&
                   last.overwritten.empty() && last.replacedLast.empty();
        };
        // The same but for the blend.
        const GSDrawState &before = repeat.state;
        const size_t alphaAt = offsetof(GSDrawState, context) + offsetof(GSContext, alpha);
        const size_t alphaEnd = alphaAt + sizeof(before.context.alpha);
        const auto bytes = [](const GSDrawState &state) { return reinterpret_cast<const char *>(&state); };
        if (counts.open || !counting() || std::memcmp(bytes(before), bytes(batch.state), alphaAt) != 0 ||
            std::memcmp(bytes(before) + alphaEnd, bytes(batch.state) + alphaEnd, sizeof(before) - alphaEnd) != 0) {
            submitWhole(batch);
            return;
        }
        counts.other = repeat;
        counts.kinds[0] = batches.back();
        const size_t batchesBefore = batches.size();
        const uint64_t flushesBefore = flushes;
        submitWhole(batch);
        if (flushes != flushesBefore || batches.size() != batchesBefore + 1u || !counting() ||
            batches.back().color != counts.kinds[0].color || batches.back().depth != counts.kinds[0].depth)
            return;
        counts.kinds[1] = batches.back();
        for (DrawBatch &kind : counts.kinds) {
            kind.indexCount = 0u;
            kind.written.clear();
            kind.writtenPages.reset();
            kind.vertexAlpha = {255u, 0u};
        }
        counts.current = 1u;
        counts.known = true;
    }

    static bool sameVertex(const GSVertex &one, const GSVertex &other) {
        static_assert(offsetof(GSVertex, y) == offsetof(GSVertex, x) + 4u);
        constexpr size_t kFrom = offsetof(GSVertex, z), kBytes = offsetof(GSVertex, fog) + sizeof(GSVertex::fog) - kFrom;
        uint64_t place, otherPlace;
        std::memcpy(&place, &one.x, sizeof(place));
        std::memcpy(&otherPlace, &other.x, sizeof(otherPlace));
        return place == otherPlace && std::memcmp(reinterpret_cast<const char *>(&one) + kFrom,
                                                  reinterpret_cast<const char *>(&other) + kFrom, kBytes) == 0;
    }

    // submitRepeat() for the triangles of a run from `i` on, with all that is
    // the same for each of them worked out once and what a strip's triangles
    // share kept. Returns the first one that has to go the long way, that
    // comes after the repeats ended, or that found the room of openCounts()
    // taken.
    size_t submitTriangles(const GSRunPrimitives &primitives, size_t i) {
        static const bool everyTriangle = std::getenv("DQ8_GFX_ALL_TRIANGLES") != nullptr;
        const GSDrawState &state = repeat.state;
        const GSContext &context = state.context;
        const GSVertex *const all = primitives.vertices;
        const float offsetX = repeat.offsetX, offsetY = repeat.offsetY, sampleScale = repeat.sampleScale;
        const bool skipsMissed = sampleScale != 0.0f && !everyTriangle;
        const uint32_t endX = context.scissor.x1 + 1u, endY = context.scissor.y1 + 1u;
        const bool checksAlpha = repeat.fixedAlpha != kAlphaUnused, checksRows = repeat.rowsSent != 0u;
        const GsClampState wrap = gsDecodeClamp(context.clamp);
        // The sizes of a page are powers of two.
        const uint32_t pageWidth = repeat.page.width, pageHeight = repeat.page.height;
        const int pageShiftX = std::countr_zero(pageWidth), pageShiftY = std::countr_zero(pageHeight);

        DrawBatch &last = counts.open ? batches[batches.size() - 2u + counts.current] : batches.back();
        DrawBatch *const pair = repeat.pair ? &last - 1 : nullptr;
        // Regions are x0, y0 and the negatives of x1, y1: the least of two of
        // them holds both.
        const auto reach = [](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
            return _mm_setr_ps(static_cast<float>(x0), static_cast<float>(y0), -static_cast<float>(x1), -static_cast<float>(y1));
        };
        const auto regionOf = [](__m128 region) {
            alignas(16) int32_t side[4];
            _mm_store_si128(reinterpret_cast<__m128i *>(side), _mm_cvttps_epi32(region));
            return GsRegion{static_cast<uint32_t>(side[0]), static_cast<uint32_t>(side[1]),
                            static_cast<uint32_t>(-side[2]), static_cast<uint32_t>(-side[3])};
        };
        const __m128 widest = reach(context.scissor.x0, context.scissor.y0, endX, endY);
        const __m128 narrowest = reach(endX, endY, context.scissor.x0, context.scissor.y0);
        // Ends that ask for the same size of the target, see neededEnd().
        const __m128 anySide = _mm_setr_ps(1.0f, 1.0f, 0.0f, 0.0f), always = _mm_cmpgt_ps(anySide, _mm_setzero_ps());
        const auto endsFrom = [](uint32_t scissorEnd, uint32_t needed) { // the least x1 or y1
            return neededEnd(scissorEnd, 0u) == needed ? 0u : neededEnd(scissorEnd, scissorEnd) == needed ? scissorEnd : ~0u;
        };
        const auto endsTo = [](uint32_t scissorEnd, uint32_t needed) { // the greatest
            return neededEnd(scissorEnd, scissorEnd) == needed ? scissorEnd : scissorEnd - 1u;
        };
        const __m128 leastEnds = reach(0u, 0u, endsFrom(endX, repeat.neededWidth), endsFrom(endY, repeat.neededHeight));
        const __m128 mostEnds = reach(0u, 0u, endsTo(endX, repeat.neededWidth), endsTo(endY, repeat.neededHeight));
        __m128 written = narrowest; // of all these triangles
        GsAlphaRange alpha{255u, 0u};
        // The pages that the triangle before marked.
        __m128 marked = _mm_set1_ps(std::numeric_limits<float>::max());
        size_t used = counts.open ? last.firstIndex + last.indexCount : indices.size();
        size_t end = vertices.size(); // of those made
        const size_t before = used, start = i;
        // As many as can come, to look at the size once.
        if (!counts.open)
            indices.resize(used + (primitives.count - i) * 3u);
        vertices.resize(end + (primitives.count - i) * 3u);
        const size_t room = counts.open ? last.firstIndex + size_t(kMaxRun) : indices.size();

        // makeVertex() of a corner that place() has seen.
        const bool texels = state.prim.fst;
        const double depthScale = static_cast<double>(repeat.depthScale);
        const auto convertRest = [&](GsGpuVertex &out, const GSVertex &vertex) {
            const float depth = static_cast<float>(vertex.z * depthScale);
            out.z = depth < 1.0f ? (depth > 0.0f ? depth : 0.0f) : 1.0f;
            out.q = vertex.q;
            if (texels) {
                out.s = static_cast<float>(vertex.u) / 16.0f;
                out.t = static_cast<float>(vertex.v) / 16.0f;
            } else {
                std::memcpy(&out.s, &vertex.s, 2u * sizeof(float));
            }
            std::memcpy(&out.r, &vertex.r, 4u);
            const uint32_t fog = vertex.fog; // and nothing in the unused ones
            std::memcpy(&out.fog, &fog, sizeof(fog));
        };
        const auto convert = [&](GsGpuVertex &out, const GSVertex &vertex, __m128 corner) {
            _mm_storel_epi64(reinterpret_cast<__m128i *>(&out.x), _mm_castps_si128(corner));
            convertRest(out, vertex);
        };
        GsGpuVertex *const made = vertices.data();
        uint32_t *const madeIndices = indices.data();
        // Of a corner: its place in GS pixels of the target, and the same as
        // missesPixels() wants it.
        const __m128 offset = _mm_setr_ps(offsetX, offsetY, offsetX, offsetY);
        const __m128 scale = _mm_setr_ps(1.0f, 1.0f, sampleScale, sampleScale), half = _mm_setr_ps(0.0f, 0.0f, 0.5f, 0.5f);
        const __m128 ends = _mm_setr_ps(0.0f, 0.0f, -0.0f, -0.0f), one = _mm_set1_ps(1.0f);
        const auto place = [&](const GSVertex &vertex) {
            static_assert(offsetof(GSVertex, y) == offsetof(GSVertex, x) + 4u);
            const __m128 position = _mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(&vertex.x)));
            const __m128 from = _mm_sub_ps(_mm_movelh_ps(position, position), offset);
            return _mm_sub_ps(_mm_mul_ps(_mm_add_ps(from, half), scale), half);
        };
        __m128 corners[3];
        bool placed = false;
        uint32_t kept[2] = {repeat.kept[0], repeat.kept[1]};
        // Of one that draws nothing the next can still use the second vertex.
        uint32_t beforeAt = kNotKept; // the first vertex of the one before, if it is drawn
        const auto leaveOut = [&](bool goesOn) {
            beforeAt = kNotKept;
            kept[0] = goesOn ? kept[1] : kNotKept;
            kept[1] = kNotKept;
        };
        // Four triangles at a time while there is nothing odd about them: most
        // of a crowded picture is so far away that a third of it falls between
        // the pixels, and asking that of one after the other was a branch the
        // processor could not guess. Whatever is odd stops here and is left to
        // the loop below.
        static const bool oneByOne = std::getenv("DQ8_GFX_TRIANGLE_LOOP") != nullptr; // to compare
        bool regular = skipsMissed && !oneByOne;
        constexpr size_t kTogether = GsTrianglePlaces::kTriangles;
        constexpr uint32_t kTogetherVertices = GsTrianglePlaces::kVertices;
        const float sides[4] = {static_cast<float>(context.scissor.x0), static_cast<float>(context.scissor.y0),
                                static_cast<float>(endX), static_cast<float>(endY)};
        // leastEnds and mostEnds again.
        const float leastX = -static_cast<float>(endsFrom(endX, repeat.neededWidth)), mostX = -static_cast<float>(endsTo(endX, repeat.neededWidth));
        const float leastY = -static_cast<float>(endsFrom(endY, repeat.neededHeight)), mostY = -static_cast<float>(endsTo(endY, repeat.neededHeight));
        const bool sameEnds = leastX == 0.0f && leastY == 0.0f && mostX == -sides[2] && mostY == -sides[3];
        // The pages marked since the start, a bit for each column by row, and the
        // first and last column and row of those in `marked`. Triangles here and
        // there would mark the same ones again and again.
        uint32_t markedRows[64] = {};
        uint32_t markedPages[4] = {~0u, 0u, ~0u, 0u};
        const auto columnBits = [](uint32_t first, uint32_t last) { return (2u << last) - (1u << first); };
        const auto rowsHave = [&](uint32_t firstRow, uint32_t lastRow, uint32_t columns) {
            uint32_t all = columns;
            for (uint32_t row = firstRow; row <= lastRow; ++row)
                all &= markedRows[row];
            return all == columns;
        };
        const auto markPagesOf = [&](__m128 region) {
            const GsRegion bounds = regionOf(region);
            uint32_t pageX0 = bounds.x0 >> pageShiftX, pageX1 = (bounds.x1 - 1u) >> pageShiftX;
            uint32_t pageY0 = bounds.y0 >> pageShiftY, pageY1 = (bounds.y1 - 1u) >> pageShiftY;
            if (pageX1 < 31u && pageY1 < 64u) {
                const uint32_t columns = columnBits(pageX0, pageX1);
                if (rowsHave(pageY0, pageY1, columns))
                    return;
                for (uint32_t row = pageY0; row <= pageY1; ++row)
                    markedRows[row] |= columns;
                markDrawnPages(last, pair, pageX0, pageX1, pageY0, pageY1);
                // Together with those before, if the ones in between are marked.
                const uint32_t allX0 = std::min(pageX0, markedPages[0]), allX1 = std::max(pageX1, markedPages[1]);
                const uint32_t allY0 = std::min(pageY0, markedPages[2]), allY1 = std::max(pageY1, markedPages[3]);
                if (rowsHave(allY0, allY1, columnBits(allX0, allX1))) {
                    pageX0 = allX0;
                    pageX1 = allX1;
                    pageY0 = allY0;
                    pageY1 = allY1;
                }
                markedPages[0] = pageX0;
                markedPages[1] = pageX1;
                markedPages[2] = pageY0;
                markedPages[3] = pageY1;
            } else {
                markDrawnPages(last, pair, pageX0, pageX1, pageY0, pageY1);
            }
            marked = reach(pageX0 * pageWidth, pageY0 * pageHeight, (pageX1 + 1u) * pageWidth, (pageY1 + 1u) * pageHeight);
        };
        // By side, x0, y0 and the negatives of x1 and y1.
        const __m128 farthest = _mm_set1_ps(std::numeric_limits<float>::max());
        __m128 leastSides[4] = {farthest, farthest, farthest, farthest};
        constexpr uint32_t kNoPlace = 0x80000000u;
        GsTrianglePlaces places;
        // Of the colours of the vertices made; the alpha is the last byte.
        __m128i leastColor = _mm_set1_epi8(-1), mostColor = _mm_setzero_si128();
        const auto noteColor = [&](const GSVertex &vertex) {
            const __m128i color = _mm_loadu_si32(&vertex.r);
            leastColor = _mm_min_epu8(leastColor, color);
            mostColor = _mm_max_epu8(mostColor, color);
        };
        while (regular && i < primitives.count && repeat.valid && used != room) {
            // As many as fit. Each comes after the one before.
            const uint32_t *const firsts = primitives.firsts + i;
            const uint32_t from = firsts[0];
            size_t many = std::min({primitives.count - i, (room - used) / 3u, size_t(kTogether)});
            while (firsts[many - 1u] - from > kTogetherVertices - 3u)
                --many;
            const uint32_t spanned = firsts[many - 1u] - from + 3u;
            if (!places.take(all + from, spanned, offsetX, offsetY))
                break; // something is not a number
            std::fill_n(places.made, spanned, kNotKept);
            // The places of the one before and, if it was drawn, of it again.
            uint32_t previous = i != 0u ? firsts[-1] - from : kNoPlace;
            uint32_t beforeHere = beforeAt != kNotKept ? previous : kNoPlace;
            if (i != 0u && previous == ~0u) {
                places.made[0] = kept[0];
                places.made[1] = kept[1];
            }
            size_t next = 0u;
            while (next < many && regular && repeat.valid) {
                const size_t lanes = std::min<size_t>(many - next, 4u);
                uint32_t at[4];
                if (lanes == 4u) {
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(at),
                                     _mm_sub_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(firsts + next)),
                                                   _mm_set1_epi32(static_cast<int32_t>(from))));
                } else {
                    for (size_t lane = 0u; lane < 4u; ++lane)
                        at[lane] = firsts[next + std::min(lane, lanes - 1u)] - from;
                }
                __m128 x[3], y[3];
                places.corners(at, x, y);
                const __m128 left = _mm_min_ps(_mm_min_ps(x[0], x[1]), x[2]), right = _mm_max_ps(_mm_max_ps(x[0], x[1]), x[2]);
                const __m128 top = _mm_min_ps(_mm_min_ps(y[0], y[1]), y[2]), bottom = _mm_max_ps(_mm_max_ps(y[0], y[1]), y[2]);
                // The region of each, as below: the ends are negatives.
                const auto side = [&](__m128 value, float least, float greatest) {
                    return _mm_min_ps(_mm_max_ps(_mm_sub_ps(_mm_floor_ps(value), one), _mm_set1_ps(least)), _mm_set1_ps(greatest));
                };
                const __m128 minus = _mm_set1_ps(-0.0f);
                const __m128 x0 = side(left, sides[0], sides[2]), x1 = side(_mm_xor_ps(right, minus), -sides[2], -sides[0]);
                const __m128 y0 = side(top, sides[1], sides[3]), y1 = side(_mm_xor_ps(bottom, minus), -sides[3], -sides[1]);
                const __m128 inside = _mm_and_ps(_mm_cmplt_ps(_mm_add_ps(x0, x1), _mm_setzero_ps()),
                                                 _mm_cmplt_ps(_mm_add_ps(y0, y1), _mm_setzero_ps()));
                __m128 drawn = _mm_andnot_ps(missPixels(x, y, left, right, top, bottom, sampleScale), inside);
                uint32_t bits = simdLanes(drawn) & ((1u << lanes) - 1u);
                if (bits == 0u) {
                    next += lanes;
                    previous = at[3];
                    continue;
                }
                if (!sameEnds) {
                    const __m128 fits = _mm_and_ps(_mm_and_ps(_mm_cmple_ps(x1, _mm_set1_ps(leastX)), _mm_cmpge_ps(x1, _mm_set1_ps(mostX))),
                                                   _mm_and_ps(_mm_cmple_ps(y1, _mm_set1_ps(leastY)), _mm_cmpge_ps(y1, _mm_set1_ps(mostY))));
                    if ((bits & ~simdLanes(fits)) != 0u) {
                        regular = false;
                        break;
                    }
                }
                const __m128 within = _mm_and_ps(
                    _mm_and_ps(_mm_cmpge_ps(x0, _mm_shuffle_ps(marked, marked, _MM_SHUFFLE(0, 0, 0, 0))),
                               _mm_cmpge_ps(y0, _mm_shuffle_ps(marked, marked, _MM_SHUFFLE(1, 1, 1, 1)))),
                    _mm_and_ps(_mm_cmpge_ps(x1, _mm_shuffle_ps(marked, marked, _MM_SHUFFLE(2, 2, 2, 2))),
                               _mm_cmpge_ps(y1, _mm_shuffle_ps(marked, marked, _MM_SHUFFLE(3, 3, 3, 3)))));
                const uint32_t toMark = simdAll(within) ? 0u : ~simdLanes(within);
                size_t end4 = lanes; // those done
                do {
                    const uint32_t lane = static_cast<uint32_t>(std::countr_zero(bits));
                    const uint32_t place = at[lane];
                    if (lane != 0u)
                        previous = at[lane - 1u];
                    const GSVertex *const v = all + from + place;
                    if (checksAlpha || checksRows) {
                        const RunPrimitive triangle{{v, 3u}, 3u};
                        if ((checksAlpha && constantAlpha(triangle, state.prim) != repeat.fixedAlpha) ||
                            (checksRows && samplesFirstRows(triangle, state, wrap, repeat.rowsSent) != repeat.rowsSuffice)) {
                            regular = false;
                            end4 = lane;
                            break;
                        }
                    }
                    uint32_t *const out = madeIndices + used;
                    uint32_t *const known = places.made + place;
                    // Loose ones, as VU1 clips them, repeat two of the one before.
                    if (place != previous + 1u && previous == beforeHere && previous != kNoPlace) {
                        const GSVertex *const other = v - (place - previous);
                        for (uint32_t corner = 0u; corner < 3u; ++corner)
                            for (uint32_t same = 0u; same < 3u; ++same)
                                if (sameVertex(v[corner], other[same])) {
                                    known[corner] = out[int(same) - 3];
                                    break;
                                }
                    }
                    beforeHere = place;
                    if (used == before)
                        for (uint32_t corner = 0u; corner < 3u; ++corner)
                            noteColor(v[corner]);
                    for (uint32_t corner = 0u; corner < 3u; ++corner) {
                        uint32_t index = known[corner];
                        if (index == kNotKept) {
                            GsGpuVertex &vertex = made[end];
                            vertex.x = places.x[place + corner];
                            vertex.y = places.y[place + corner];
                            convertRest(vertex, v[corner]);
                            noteColor(v[corner]);
                            index = static_cast<uint32_t>(end++);
                            known[corner] = index;
                        }
                        out[corner] = index;
                    }
                    used += 3u;
                    if ((toMark >> lane & 1u) != 0u) {
                        alignas(16) float side4[4][4];
                        _mm_store_ps(side4[0], x0);
                        _mm_store_ps(side4[1], y0);
                        _mm_store_ps(side4[2], x1);
                        _mm_store_ps(side4[3], y1);
                        markPagesOf(_mm_setr_ps(side4[0][lane], side4[1][lane], side4[2][lane], side4[3][lane]));
                        if (!repeat.valid) {
                            end4 = lane + 1u;
                            break;
                        }
                    }
                    bits &= bits - 1u;
                } while (bits != 0u);
                if (end4 != lanes) {
                    const __m128 lane = _mm_setr_ps(0.0f, 1.0f, 2.0f, 3.0f);
                    drawn = _mm_and_ps(drawn, _mm_cmplt_ps(lane, _mm_set1_ps(static_cast<float>(end4))));
                }
                // Of those drawn alone, the least of each side.
                const auto least = [&](__m128 &side, __m128 values) {
                    side = _mm_min_ps(side, _mm_or_ps(_mm_and_ps(drawn, values), _mm_andnot_ps(drawn, farthest)));
                };
                least(leastSides[0], x0);
                least(leastSides[1], y0);
                least(leastSides[2], x1);
                least(leastSides[3], y1);
                next += end4;
                if (end4 != 0u)
                    previous = at[end4 - 1u];
            }
            if (next != 0u) {
                const uint32_t last = firsts[next - 1u] - from;
                kept[0] = places.made[last + 1u];
                kept[1] = places.made[last + 2u];
                i += next;
                beforeAt = beforeHere == last ? from + last : kNotKept;
            }
        }
        _MM_TRANSPOSE4_PS(leastSides[0], leastSides[1], leastSides[2], leastSides[3]);
        for (const __m128 region : leastSides)
            written = _mm_min_ps(written, region);
        if (used != before)
            alpha.merge({static_cast<uint8_t>(static_cast<uint32_t>(_mm_cvtsi128_si32(leastColor)) >> 24u),
                         static_cast<uint8_t>(static_cast<uint32_t>(_mm_cvtsi128_si32(mostColor)) >> 24u)});
        for (; i < primitives.count && repeat.valid && used != room; ++i) {
            const uint32_t first = primitives.firsts[i];
            const GSVertex *const v = all + first;
            const bool goesOn = i != 0u && first == primitives.firsts[i - 1u] + 1u;
            // A few on: they come from another core.
            _mm_prefetch(reinterpret_cast<const char *>(v + 8), _MM_HINT_T0);
            if (goesOn && placed) {
                corners[0] = corners[1];
                corners[1] = corners[2];
            } else {
                corners[0] = place(v[0]);
                corners[1] = place(v[1]);
            }
            corners[2] = place(v[2]);
            placed = true;
            // Something is not a number: as seldom as that.
            const __m128 sum = _mm_add_ps(_mm_add_ps(corners[0], corners[1]), corners[2]);
            if (!simdAll(_mm_cmpeq_ps(_mm_sub_ps(sum, sum), _mm_setzero_ps())))
                break;
            const __m128 low = _mm_min_ps(_mm_min_ps(corners[0], corners[1]), corners[2]);
            const __m128 high = _mm_max_ps(_mm_max_ps(corners[0], corners[1]), corners[2]);
            if (skipsMissed && missesPixels(corners, low, high)) {
                leaveOut(goesOn);
                continue;
            }
            // See primitiveBounds(). The floor of a negative is its ceiling's.
            __m128 region = _mm_floor_ps(_mm_xor_ps(_mm_movelh_ps(low, high), ends));
            region = _mm_min_ps(_mm_max_ps(_mm_sub_ps(region, one), widest), narrowest);
            const __m128 sizes = _mm_add_ps(region, _mm_shuffle_ps(region, region, _MM_SHUFFLE(1, 0, 3, 2)));
            const __m128 fits = _mm_or_ps(_mm_and_ps(_mm_cmple_ps(region, leastEnds), _mm_cmpge_ps(region, mostEnds)), always);
            if (!simdAll(_mm_and_ps(_mm_cmplt_ps(sizes, _mm_setzero_ps()), fits))) {
                if (!simdAll(_mm_cmplt_ps(sizes, _mm_setzero_ps()))) {
                    leaveOut(goesOn);
                    continue;
                }
                break;
            }
            const RunPrimitive triangle{{v, 3u}, 3u};
            if ((checksAlpha && constantAlpha(triangle, state.prim) != repeat.fixedAlpha) ||
                (checksRows && samplesFirstRows(triangle, state, wrap, repeat.rowsSent) != repeat.rowsSuffice))
                break;

            uint32_t *const out = madeIndices + used;
            out[0] = goesOn ? kept[0] : kNotKept;
            out[1] = goesOn ? kept[1] : kNotKept;
            out[2] = kNotKept;
            // Loose ones, as VU1 clips them, repeat two of the one before.
            if (!goesOn && beforeAt != kNotKept)
                for (uint32_t corner = 0u; corner < 3u; ++corner)
                    for (uint32_t other = 0u; other < 3u; ++other)
                        if (sameVertex(v[corner], all[beforeAt + other])) {
                            out[corner] = out[int(other) - 3];
                            break;
                        }
            beforeAt = first;
            for (uint32_t corner = 0u; corner < 3u; ++corner) {
                if (out[corner] != kNotKept)
                    continue;
                convert(made[end], v[corner], corners[corner]);
                out[corner] = static_cast<uint32_t>(end++);
                alpha.merge({v[corner].a, v[corner].a});
            }
            // The others came with one before; not of these, for the first.
            if (used == before)
                for (uint32_t corner = 0u; corner < 2u; ++corner)
                    alpha.merge({v[corner].a, v[corner].a});
            kept[0] = out[1];
            kept[1] = out[2];
            used += 3u;
            written = _mm_min_ps(written, region);

            if (simdAll(_mm_cmpge_ps(region, marked)))
                continue;
            markPagesOf(region);
        }
        if (!counts.open)
            indices.resize(used);
        vertices.resize(end);
        repeat.kept[0] = kept[0];
        repeat.kept[1] = kept[1];

        const uint32_t added = static_cast<uint32_t>(used - before), triangles = added / 3u;
        stats.primitivesSubmitted += i - start;
        primitivesSubmitted += i - start;
        stats.primitivesDrawn += triangles;
        stats.trianglesDrawn += triangles;
        if (state.prim.tme)
            stats.texturedPrimitives += triangles;
        if (repeat.pieceOf2d)
            frameNow.pieces += triangles;
        for (DrawBatch *batch : {&last, pair}) {
            if (!batch || added == 0u)
                continue;
            batch->indexCount += added;
            batch->vertexAlpha.merge(alpha);
            batch->written.merge(regionOf(written));
        }
        return i;
    }

    // submitRepeat() for the lines of a run from `i` on, for those that have no
    // texture: the ink around DQ8's characters is thousands of them. Returns the
    // first one that has to go the long way or that comes after the repeats ended.
    size_t submitLines(const GSRunPrimitives &primitives, size_t i) {
        const GSDrawState &state = repeat.state;
        const GSContext &context = state.context;
        const uint32_t endX = context.scissor.x1 + 1u, endY = context.scissor.y1 + 1u;
        const uint32_t pageWidth = repeat.page.width, pageHeight = repeat.page.height;
        DrawBatch &last = batches.back();
        DrawBatch *const pair = repeat.pair ? &last - 1 : nullptr;
        // Regions are x0, y0 and the negatives of x1, y1, as in submitTriangles().
        const auto reach = [](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
            return _mm_setr_ps(static_cast<float>(x0), static_cast<float>(y0), -static_cast<float>(x1), -static_cast<float>(y1));
        };
        const auto regionOf = [](__m128 region) {
            alignas(16) int32_t side[4];
            _mm_store_si128(reinterpret_cast<__m128i *>(side), _mm_cvttps_epi32(region));
            return GsRegion{static_cast<uint32_t>(side[0]), static_cast<uint32_t>(side[1]),
                            static_cast<uint32_t>(-side[2]), static_cast<uint32_t>(-side[3])};
        };
        const __m128 widest = reach(context.scissor.x0, context.scissor.y0, endX, endY);
        const __m128 narrowest = reach(endX, endY, context.scissor.x0, context.scissor.y0);
        const bool sameEnds = neededEnd(endX, 0u) == neededEnd(endX, endX) && neededEnd(endY, 0u) == neededEnd(endY, endY);
        const __m128 offset = _mm_setr_ps(repeat.offsetX, repeat.offsetY, repeat.offsetX, repeat.offsetY);
        const __m128 ends = _mm_setr_ps(0.0f, 0.0f, -0.0f, -0.0f), one = _mm_set1_ps(1.0f);
        const float thickness = repeat.thickness;
        const double depthScale = static_cast<double>(repeat.depthScale);
        __m128 written = narrowest, marked = _mm_set1_ps(std::numeric_limits<float>::max());
        uint32_t leastAlpha = 255u, mostAlpha = 0u;

        const size_t start = i, before = indices.size(), firstVertex = vertices.size();
        vertices.resize(firstVertex + (primitives.count - i) * 4u);
        indices.resize(before + (primitives.count - i) * 6u);
        GsGpuVertex *out = vertices.data() + firstVertex;
        uint32_t *index = indices.data() + before;
        uint32_t at = static_cast<uint32_t>(firstVertex);
        for (; i < primitives.count && repeat.valid; ++i) {
            const GSVertex *const v = primitives.vertices + primitives.firsts[i];
            _mm_prefetch(reinterpret_cast<const char *>(v + 8), _MM_HINT_T0);
            const __m128 places =
                _mm_sub_ps(_mm_castpd_ps(_mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(&v[0].x))),
                                                      reinterpret_cast<const double *>(&v[1].x))), offset);
            if (!simdAll(_mm_cmpeq_ps(_mm_sub_ps(places, places), _mm_setzero_ps())))
                break; // something is not a number
            const __m128 swapped = _mm_shuffle_ps(places, places, _MM_SHUFFLE(1, 0, 3, 2));
            const __m128 low = _mm_min_ps(places, swapped), high = _mm_max_ps(places, swapped);
            __m128 region = _mm_floor_ps(_mm_xor_ps(_mm_movelh_ps(low, high), ends));
            region = _mm_min_ps(_mm_max_ps(_mm_sub_ps(region, one), widest), narrowest);
            const __m128 sizes = _mm_add_ps(region, _mm_shuffle_ps(region, region, _MM_SHUFFLE(1, 0, 3, 2)));
            if (!simdAll(_mm_cmplt_ps(sizes, _mm_setzero_ps())))
                continue; // off the screen
            if (!sameEnds) {
                const GsRegion bounds = regionOf(region);
                if (neededEnd(endX, bounds.x1) != repeat.neededWidth || neededEnd(endY, bounds.y1) != repeat.neededHeight)
                    break;
            }
            alignas(16) float place[4];
            _mm_store_ps(place, places);
            const float dx = place[2] - place[0], dy = place[3] - place[1];
            const float length = std::sqrt(dx * dx + dy * dy);
            if (length < 1.0e-6f)
                break; // a point
            const RunPrimitive line{{v, 2u}, 2u};
            if (repeat.fixedAlpha != kAlphaUnused && constantAlpha(line, state.prim) != repeat.fixedAlpha)
                break;
            // As appendLine() does.
            const float nx = -dy / length * 0.5f * thickness;
            const float ny = dx / length * 0.5f * thickness;
            for (uint32_t corner = 0u; corner < 2u; ++corner) {
                GsGpuVertex vertex = makeVertex(v[corner], state, 0.0f, 0.0f, 0.0f);
                const float depth = static_cast<float>(v[corner].z * depthScale);
                vertex.z = depth < 1.0f ? (depth > 0.0f ? depth : 0.0f) : 1.0f;
                const float x = place[corner * 2u], y = place[corner * 2u + 1u];
                vertex.x = corner == 0u ? x + nx : x - nx;
                vertex.y = corner == 0u ? y + ny : y - ny;
                out[corner * 2u] = vertex;
                vertex.x = corner == 0u ? x - nx : x + nx;
                vertex.y = corner == 0u ? y - ny : y + ny;
                out[corner * 2u + 1u] = vertex;
                leastAlpha = std::min<uint32_t>(leastAlpha, v[corner].a);
                mostAlpha = std::max<uint32_t>(mostAlpha, v[corner].a);
            }
            out += 4;
            index[0] = at;
            index[1] = at + 1u;
            index[2] = at + 2u;
            index[3] = at;
            index[4] = at + 2u;
            index[5] = at + 3u;
            index += 6;
            at += 4u;
            written = _mm_min_ps(written, region);
            if (simdAll(_mm_cmpge_ps(region, marked)))
                continue;
            const GsRegion bounds = regionOf(region);
            const uint32_t pageX0 = bounds.x0 / pageWidth, pageX1 = (bounds.x1 - 1u) / pageWidth;
            const uint32_t pageY0 = bounds.y0 / pageHeight, pageY1 = (bounds.y1 - 1u) / pageHeight;
            markDrawnPages(last, pair, pageX0, pageX1, pageY0, pageY1);
            marked = reach(pageX0 * pageWidth, pageY0 * pageHeight, (pageX1 + 1u) * pageWidth, (pageY1 + 1u) * pageHeight);
        }
        const uint32_t lines = (at - static_cast<uint32_t>(firstVertex)) / 4u, added = lines * 6u;
        vertices.resize(at);
        indices.resize(before + added);
        stats.primitivesSubmitted += i - start;
        primitivesSubmitted += i - start;
        stats.primitivesDrawn += lines;
        stats.trianglesDrawn += lines * 2u;
        if (repeat.pieceOf2d)
            frameNow.pieces += lines;
        for (DrawBatch *batch : {&last, pair}) {
            if (!batch || added == 0u)
                continue;
            batch->indexCount += added;
            batch->vertexAlpha.merge({static_cast<uint8_t>(leastAlpha), static_cast<uint8_t>(mostAlpha)});
            batch->written.merge(regionOf(written));
        }
        return i;
    }

    // For submitLines(). DQ8_GFX_LINE_LOOP=1: one by one, to compare.
    bool plainLines() const {
        static const bool off = std::getenv("DQ8_GFX_LINE_LOOP") != nullptr;
        return repeat.valid && repeat.line && !counts.open && !repeat.state.prim.tme && !repeat.source &&
               repeat.rowsSent == 0u && !repeat.plainOver && !off;
    }

    bool countsFull() const {
        return counts.open && batches[batches.size() - 2u + counts.current].indexCount == kMaxRun;
    }

    // DQ8_GFX_ONE_BY_ONE=1: every triangle on its own, to compare.
    static bool triangleRuns() {
        static const bool off = std::getenv("DQ8_GFX_ONE_BY_ONE") != nullptr;
        return !off;
    }

    void submitRun(const GSDrawState &state, const GSRunPrimitives &primitives) {
        const GSVertex *const all = primitives.vertices;
        const uint32_t corners = primitives.corners;
        const bool triangles = corners == 3u && triangleRuns();
        bool known = repeats(state) || (triangles && swapCounts(state));
        bool copied = false;
        for (size_t i = 0u; i < primitives.count; ++i) {
            if (triangles && known && repeat.valid && repeat.corners == 3u && (!repeat.source || repeat.readsWhole)) {
                i = submitTriangles(primitives, i);
                while (i < primitives.count && repeat.valid && countsFull()) {
                    openCounts();
                    i = submitTriangles(primitives, i);
                }
                if (i == primitives.count)
                    break;
            }
            if (corners == 2u && known && plainLines()) {
                i = submitLines(primitives, i);
                if (i == primitives.count)
                    break;
            }
            const uint32_t first = primitives.firsts[i];
            const bool goesOn = i != 0u && corners == 3u && first == primitives.firsts[i - 1u] + 1u;
            if (known && submitRepeat(RunPrimitive{{all + first, corners}, static_cast<uint8_t>(corners)}, goesOn))
                continue;
            // Off the screen, while none before it has been drawn: the first one
            // has done all that is left to do with such a state.
            if (triangles && copied && !repeat.valid &&
                primitiveBounds(RunPrimitive{{all + first, corners}, static_cast<uint8_t>(corners)}, state.context).empty()) {
                ++stats.primitivesSubmitted;
                ++primitivesSubmitted;
                continue;
            }
            std::copy_n(all + first, corners, runBatch.vertices.begin());
            runBatch.vertexCount = static_cast<uint8_t>(corners);
            if (!std::exchange(copied, true))
                std::memcpy(&runBatch.state, &state, sizeof(state));
            if (triangles && !known)
                submitOtherCount(runBatch);
            else
                submitWhole(runBatch);
            known = repeat.valid;
        }
    }
    GSPrimitiveBatch runBatch{};

    // -----------------------------------------------------------------
    // Submission
    // -----------------------------------------------------------------

    void clearVertices() {
        vertices.clear();
        indices.clear();
    }

    // Puts the queued vertices in the vertex buffer, the indices after them,
    // and says where the vertices start.
    bool uploadVertices(uint32_t &firstByte) {
        const uint32_t vertexBytes = static_cast<uint32_t>(vertices.size() * sizeof(GsGpuVertex));
        const uint32_t indexBytes = static_cast<uint32_t>(indices.size() * gsIndexSize(vertices.size()));
        const uint32_t bytes = vertexBytes + indexBytes;
        indicesAfter = vertexBytes;
        shortIndices = gsIndexSize(vertices.size()) == sizeof(uint16_t);
        sent = corners();
        if (verticesFromStaging()) {
            SdlGpuDevice::Staging staging;
            if (!device.reserve(vertexUploads, bytes, sizeof(GsGpuVertex), staging))
                return setError(std::string("SDL_MapGPUTransferBuffer(vertices): ") + SDL_GetError());
            // Vulkan keeps the buffer mapped, and it is not used again before
            // the GPU has finished with this work.
            device.copyVertices(vertices, indices, staging.data);
            device.endStaging(staging);
            vertexStaging = staging.buffer;
            firstByte = staging.offset;
            return true;
        }
        // A full one makes way for another. Cycling it would move the draws noted
        // down so far to the new storage too.
        if (vertexBufferUsed + bytes > vertexBufferCapacity) {
            releaseVertexBuffer();
            SDL_GPUBufferCreateInfo info{};
            info.usage = SDL_GPU_BUFFERUSAGE_VERTEX | SDL_GPU_BUFFERUSAGE_INDEX;
            info.size = std::max<uint32_t>(bytes, 2u * 1024u * 1024u);
            vertexBuffer = SDL_CreateGPUBuffer(device.handle(), &info);
            if (!vertexBuffer)
                return setError(std::string("SDL_CreateGPUBuffer(vertices): ") + SDL_GetError());
            vertexBufferCapacity = info.size;
        }
        firstByte = vertexBufferUsed;
        vertexBufferUsed += bytes;
        // They go up before everything the open command buffer holds, so a
        // flush needs no copy between its render passes.
        SdlGpuDevice::Staging staging;
        if (!device.beginStaging(bytes, staging))
            return setError(std::string("upload staging(vertices): ") + SDL_GetError());
        std::memcpy(staging.data, vertices.data(), vertexBytes);
        gsWriteIndices(staging.data + vertexBytes, indices, vertices.size());
        device.endStaging(staging);
        GpuCommands *copy = device.earlyUploads();
        const SDL_GPUTransferBufferLocation source{staging.buffer, staging.offset};
        const SDL_GPUBufferRegion destination{vertexBuffer, firstByte, bytes};
        gpu::UploadToBuffer(copy, &source, &destination, false);
        device.releaseStaging(staging);
        return true;
    }

    // The project's SDL can draw from an upload buffer as it is: the copy into
    // a vertex buffer is one more job for the GPU, and on a handheld both are
    // the same memory. DQ8_GFX_COPY_VERTICES=1: with the copy.
    bool verticesFromStaging() const {
#if defined(SDL_DQ8_GPU_EXTENSIONS) && SDL_DQ8_GPU_EXTENSIONS >= 4
        static const bool off = std::getenv("DQ8_GFX_COPY_VERTICES") != nullptr;
        return !off && device.driverName() == "vulkan";
#else
        return false;
#endif
    }

    void releaseVertexBuffer() {
        if (vertexBuffer)
            device.release(vertexBuffer);
        device.releaseBuffers(vertexUploads);
        vertexBuffer = nullptr;
        vertexStaging = nullptr;
        vertexBufferCapacity = vertexBufferUsed = 0u;
    }

    // One render pass of a flush: batches [first, end) into `color`.
    struct PassPlan {
        size_t first = 0u, end = 0u;
        GsSurface *color = nullptr;
        GsSurface *depth = nullptr;
        // Everything the batches can touch, in GS pixels.
        GsRegion area;
        // More targets of the same size: all or none.
        std::array<SDL_GPUTexture *, GsPipelineKey::kPassAttachments - 1u> others{};
        // What they hold matters; else see spareLoadOp().
        bool keepsOthers = false;
    };
    std::vector<PassPlan> passes;

    // Targets that live for one flush, all the same to the GS.
    struct SpareTarget {
        uint32_t width, height;
        SDL_GPUTexture *texture;
        bool taken;
    };
    std::vector<SpareTarget> spareTargets;

    // Nobody reads a spare target where it was not wiped first, so it needs no
    // start. Clearing it would be dear: when the pass does not cover all of the
    // target, the PowerVR driver compiles shaders again to end it, 5 ms a time.
    // DQ8_GFX_SPARE=clear|load: to compare; "marked" clears to a colour that
    // shows if somebody does read one.
    static SDL_GPULoadOp spareLoadOp() {
        static const char *const mode = std::getenv("DQ8_GFX_SPARE");
        if (!mode)
            return SDL_GPU_LOADOP_DONT_CARE;
        return std::strcmp(mode, "load") == 0 ? SDL_GPU_LOADOP_LOAD : SDL_GPU_LOADOP_CLEAR;
    }

    SDL_GPUTexture *spareTarget(uint32_t width, uint32_t height) {
        for (SpareTarget &spare : spareTargets) {
            if (!spare.taken && spare.width == width && spare.height == height) {
                spare.taken = true;
                return spare.texture;
            }
        }
        SDL_GPUTextureCreateInfo info{};
        info.type = SDL_GPU_TEXTURETYPE_2D;
        info.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        info.width = width;
        info.height = height;
        info.layer_count_or_depth = 1u;
        info.num_levels = 1u;
        info.sample_count = SDL_GPU_SAMPLECOUNT_1;
        info.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
        SDL_GPUTexture *texture = SDL_CreateGPUTexture(device.handle(), &info);
        if (texture)
            spareTargets.push_back({width, height, texture, true});
        return texture;
    }

    // A blur that writes every pixel of its target needs no copy of it: it can
    // be drawn into another texture, which then is the target's.
    bool redrawsWhole(const PassPlan &plan) const {
        const DrawBatch &batch = batches[plan.first];
        static const bool off = std::getenv("DQ8_GFX_COPY_PAGES") != nullptr;
        return !off && batch.blur != 0u && batch.snapshot && batch.snapshotOf == plan.color && batch.snapshotPadding.empty() &&
               plan.end == plan.first + 1u && !plan.others[0] && !plan.depth && batch.indexCount == 6u &&
               batch.pipeline.blendEnabled == 0u && batch.pipeline.colorWriteMask == 0xfu &&
               batch.written.contains(plan.color->wholeRegion()) && batch.scissor.x == 0 && batch.scissor.y == 0 &&
               batch.scissor.w >= int(plan.color->scale.size(plan.color->width)) &&
               batch.scissor.h >= int(plan.color->scale.size(plan.color->height));
    }

    // Gives the pass's target a texture of its own to draw into, and returns
    // the one with what was there.
    SDL_GPUTexture *drawElsewhere(const PassPlan &plan) {
        GsSurface &surface = *plan.color;
        const uint32_t width = surface.scale.size(surface.width), height = surface.scale.size(surface.height);
        const bool lent = device.lent(surface.texture);
        SDL_GPUTexture *const fresh = lent ? device.colorTexture(width, height) : spareTarget(width, height);
        if (!fresh)
            return nullptr;
        SDL_GPUTexture *const old = std::exchange(surface.texture, fresh);
        // Whoever reads it keeps it for longer than this flush.
        if (lent)
            device.letGo(old);
        for (SpareTarget &spare : spareTargets) {
            if (spare.texture == fresh) {
                spare.texture = old;
                spare.taken = false;
            }
        }
        for (PassPlan &later : passes)
            for (SDL_GPUTexture *&other : later.others)
                if (other == old)
                    other = fresh;
        return old;
    }

    // The GS pixels a pass wipes before it draws anything else into them:
    // plain sprites side by side, at the start of its first batch, not counting
    // the pages it brings from elsewhere.
    GsRegion wipedFirst(const PassPlan &plan) const {
        size_t first = plan.first;
        while (first < plan.end && batches[first].pageCopy)
            ++first;
        if (first == plan.end)
            return {};
        const DrawBatch &batch = batches[first];
        const GsPipelineKey &key = batch.pipeline;
        if (batch.blur != 0u || (batch.fragmentUniforms.control[0] & (kFragFlagTme | kFragFlagFge | kFragFlagAte)) != 0u ||
            key.blendEnabled != 0u || key.colorWriteMask != 0xfu ||
            (key.hasDepth != 0u && key.depthCompare != SDL_GPU_COMPAREOP_ALWAYS))
            return {};
        double x0 = 0.0, y0 = 0.0, x1 = 0.0, y1 = 0.0;
        for (uint32_t i = 0u; i + 6u <= batch.indexCount; i += 6u) {
            const Corners v = corners().from(batch.firstIndex + i);
            // As quad() lays out a sprite.
            if (v[1].x != v[2].x || v[1].y != v[0].y || v[5].x != v[0].x || v[5].y != v[2].y)
                break;
            if (i == 0u)
                x0 = v[0].x, y0 = v[0].y, x1 = v[2].x, y1 = v[2].y;
            else if (v[0].x == x1 && v[0].y == y0 && v[2].y == y1)
                x1 = v[2].x;
            else
                break;
        }
        const double factor = batch.color->scale.factor();
        const SDL_Rect &clip = batch.scissor;
        x0 = std::max(x0, clip.x / factor), x1 = std::min(x1, (clip.x + clip.w) / factor);
        y0 = std::max(y0, clip.y / factor), y1 = std::min(y1, (clip.y + clip.h) / factor);
        if (!(x1 > x0) || !(y1 > y0))
            return {};
        return {uint32_t(std::ceil(x0)), uint32_t(std::ceil(y0)), uint32_t(std::ceil(x1)), uint32_t(std::ceil(y1))};
    }

    // Whether the sprites of a batch leave none of the region out, be it with
    // one or with several that meet where they like: DQ8 scrolls a texture
    // through a small target as two or four of them. For a few only.
    static bool coversAll(const DrawBatch &batch, const Corners &all, const GsRegion &region) {
        constexpr uint32_t kMost = 6u;
        const uint32_t count = batch.indexCount / 6u;
        if (count == 0u || count > kMost || batch.indexCount % 6u != 0u || region.empty())
            return false;
        struct Box {
            double x0, y0, x1, y1;
        };
        const double factor = batch.color->scale.factor();
        const SDL_Rect &clip = batch.scissor;
        const Box whole{std::max<double>(region.x0, 0.0), std::max<double>(region.y0, 0.0), double(region.x1), double(region.y1)};
        std::array<Box, kMost> boxes;
        std::array<double, 2u * kMost + 2u> xs, ys;
        size_t edges = 0u;
        const auto edge = [&](double x, double y) {
            xs[edges] = std::clamp(x, whole.x0, whole.x1);
            ys[edges++] = std::clamp(y, whole.y0, whole.y1);
        };
        edge(whole.x0, whole.y0);
        edge(whole.x1, whole.y1);
        for (uint32_t i = 0u; i < count; ++i) {
            const Corners v = all.from(batch.firstIndex + i * 6u);
            // As quad() lays out a sprite.
            if (v[1].x != v[2].x || v[1].y != v[0].y || v[5].x != v[0].x || v[5].y != v[2].y)
                return false;
            Box &box = boxes[i];
            box = {std::max<double>(std::min(v[0].x, v[2].x), clip.x / factor), std::max<double>(std::min(v[0].y, v[2].y), clip.y / factor),
                   std::min<double>(std::max(v[0].x, v[2].x), (clip.x + clip.w) / factor),
                   std::min<double>(std::max(v[0].y, v[2].y), (clip.y + clip.h) / factor)};
            edge(box.x0, box.y0);
            edge(box.x1, box.y1);
        }
        std::sort(xs.begin(), xs.begin() + edges);
        std::sort(ys.begin(), ys.begin() + edges);
        // Every cell between the edges has to lie in one of them.
        for (size_t row = 0u; row + 1u < edges; ++row) {
            for (size_t column = 0u; column + 1u < edges; ++column) {
                const Box cell{xs[column], ys[row], xs[column + 1u], ys[row + 1u]};
                if (!(cell.x0 < cell.x1) || !(cell.y0 < cell.y1))
                    continue;
                if (std::none_of(boxes.begin(), boxes.begin() + count, [&](const Box &box) {
                        return box.x0 <= cell.x0 && box.y0 <= cell.y0 && box.x1 >= cell.x1 && box.y1 >= cell.y1;
                    }))
                    return false;
            }
        }
        return true;
    }

    // Whether a pass starts by drawing over all of its target, so that what was
    // there need not be read back; `depthToo`: over all of the depths as well.
    bool drawsOverAll(const PassPlan &plan, bool &depthToo) const {
        depthToo = plan.depth != nullptr;
        const GsRegion whole = plan.color->wholeRegion();
        GsRegion covered;
        for (size_t index = plan.first; index < plan.end && !plan.others[0]; ++index) {
            const DrawBatch &batch = batches[index];
            const GsPipelineKey &key = batch.pipeline;
            if (batch.indexCount == 0u)
                continue;
            if (batch.blur != 0u || (batch.fragmentUniforms.control[0] & kFragFlagAte) != 0u || key.blendEnabled != 0u ||
                key.colorWriteMask != 0xfu || (batch.depth && key.depthCompare != SDL_GPU_COMPAREOP_ALWAYS))
                return false;
            depthToo = depthToo && batch.depth && key.depthWrite != 0u;
            if (index == plan.first && coversAll(batch, sent, whole)) {
                depthToo = depthToo && plan.depth->width == plan.color->width && plan.depth->height == plan.color->height;
                return true;
            }
            const double factor = plan.color->scale.factor();
            const SDL_Rect &clip = batch.scissor;
            for (uint32_t i = 0u; i + 6u <= batch.indexCount; i += 6u) {
                const Corners v = sent.from(batch.firstIndex + i);
                // As quad() lays out a sprite.
                if (v[1].x != v[2].x || v[1].y != v[0].y || v[5].x != v[0].x || v[5].y != v[2].y)
                    return false;
                const double x0 = std::max<double>(v[0].x, clip.x / factor), x1 = std::min<double>(v[2].x, (clip.x + clip.w) / factor);
                const double y0 = std::max<double>(v[0].y, clip.y / factor), y1 = std::min<double>(v[2].y, (clip.y + clip.h) / factor);
                if (!(x1 > x0) || !(y1 > y0))
                    return false;
                const GsRegion drawn{uint32_t(std::ceil(x0)), uint32_t(std::ceil(y0)), uint32_t(std::ceil(x1)), uint32_t(std::ceil(y1))};
                const bool beside = drawn.x0 == covered.x1 && drawn.y0 == covered.y0 && drawn.y1 == covered.y1;
                const bool below = drawn.y0 == covered.y1 && drawn.x0 == covered.x0 && drawn.x1 == covered.x1;
                if (!covered.empty() && !beside && !below)
                    return false;
                covered.merge(drawn);
                if (covered.contains(whole)) {
                    depthToo = depthToo && plan.depth->width == plan.color->width && plan.depth->height == plan.color->height;
                    return true;
                }
            }
        }
        return false;
    }

    // Whether a target that holds these regions has room for one more. Not too
    // near: a pixel of a reduced target is several of the GS's, and a copy that
    // filters looks at the next one.
    static bool fitsBeside(const std::vector<GsRegion> &held, const GsRegion &region) {
        constexpr uint32_t kApart = 8u;
        static const bool alone = std::getenv("DQ8_GFX_OWN_LAYERS") != nullptr; // the old way, to compare
        return std::all_of(held.begin(), held.end(), [&](const GsRegion &other) {
            return !alone && (region.x0 >= other.x1 + kApart || other.x0 >= region.x1 + kApart ||
                              region.y0 >= other.y1 + kApart || other.y0 >= region.y1 + kApart);
        });
    }

    // Fewer passes through several targets at once. DQ8 draws each character
    // into one layer, copies it onto the picture and wipes the layer for the
    // next one: two passes each, eleven times over in the forest. The
    // characters test each other's depth but read nothing of the picture, so
    // they are drawn first, each into the layer as ever and also into one of
    // three targets of the pass, which those share that spare each other's copy;
    // then all the copies, each from its own.
    // The other case is a row of small targets drawn one after another.
    // DQ8_GFX_ONE_TARGET=1: none of this.
    bool gatherLayers() {
        static const bool off = std::getenv("DQ8_GFX_ONE_TARGET") != nullptr;
        if (off || !device.specialisedShaders() || exactFeedback() || passes.size() < 2u)
            return true;
        constexpr size_t kOthers = GsPipelineKey::kPassAttachments - 1u;
        for (SpareTarget &spare : spareTargets)
            spare.taken = false;

        std::vector<DrawBatch> ordered;
        std::vector<PassPlan> plans;
        ordered.reserve(batches.size());
        const auto take = [&](const PassPlan &plan) {
            ordered.insert(ordered.end(), batches.begin() + plan.first, batches.begin() + plan.end);
        };
        const auto plain = [&](const PassPlan &plan) {
            return plan.color->texture != nullptr &&
                   std::all_of(batches.begin() + plan.first, batches.begin() + plan.end, [](const DrawBatch &batch) {
                       return batch.blur == 0u && !batch.snapshotOf &&
                              batch.pipeline.colorFormat == SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
                   });
        };
        const auto reads = [&](const PassPlan &plan, const GsSurface *surface) {
            return std::any_of(batches.begin() + plan.first, batches.begin() + plan.end,
                               [surface](const DrawBatch &batch) { return batch.source == surface; });
        };
        const auto sameSize = [](const GsSurface *a, const GsSurface *b) {
            return a->width == b->width && a->height == b->height && a->scale == b->scale;
        };

        for (size_t at = 0u; at < passes.size();) {
            const PassPlan &first = passes[at];
            // Layer and copy, layer and copy... `pairs` of them.
            size_t pairs = 0u;
            if (at + 3u < passes.size() && passes[at + 1u].color != first.color) {
                GsSurface *const layer = first.color, *const picture = passes[at + 1u].color;
                const GsSurface *depth = nullptr;
                // Where the copies so far test the depth, or change it: the
                // characters drawn before them must do neither.
                std::vector<GsRegion> depthOfCopies;
                for (size_t i = at; i + 1u < passes.size(); i += 2u) {
                    const PassPlan &draws = passes[i], &copies = passes[i + 1u];
                    if (draws.color != layer || copies.color != picture || !plain(draws) || !plain(copies) ||
                        reads(draws, layer) || reads(draws, picture) || reads(copies, picture) || !reads(copies, layer) ||
                        (draws.depth && depth && draws.depth != depth) || !fitsBeside(depthOfCopies, draws.area))
                        break;
                    if (draws.depth)
                        depth = draws.depth;
                    ++pairs;
                    for (size_t b = copies.first; b < copies.end; ++b)
                        if (batches[b].depth && batches[b].indexCount != 0u)
                            depthOfCopies.push_back(batches[b].written);
                    // The copy reads more of the layer than was drawn anew, or
                    // tests other depths than the characters.
                    const GsRegion wiped = wipedFirst(draws);
                    if ((copies.depth && copies.depth != depth) || !std::all_of(batches.begin() + copies.first, batches.begin() + copies.end,
                                                     [&](const DrawBatch &batch) {
                                                         return batch.source != layer || wiped.contains(batch.sourceReads);
                                                     }))
                        break;
                }
            }
            if (pairs >= 2u) {
                std::vector<SDL_GPUTexture *> own(pairs);
                // What the copies read, and whether nothing goes over it later
                // on: then it can be read where it was drawn, as that of the
                // last one always can.
                std::vector<GsRegion> read(pairs), later;
                std::vector<bool> stays(pairs);
                for (size_t pair = pairs; pair-- > 0u;) {
                    const PassPlan &copies = passes[at + 2u * pair + 1u];
                    for (size_t b = copies.first; b < copies.end; ++b)
                        if (batches[b].source == first.color)
                            read[pair].merge(batches[b].sourceReads);
                    stays[pair] = fitsBeside(later, read[pair]);
                    later.push_back(passes[at + 2u * pair].area);
                }
                std::vector<size_t> left(pairs), next;
                std::iota(left.begin(), left.end(), size_t{0u});
                while (!left.empty()) {
                    PassPlan plan{ordered.size(), 0u, first.color, nullptr, {}};
                    for (SDL_GPUTexture *&other : plan.others) {
                        other = spareTarget(first.color->scale.size(first.color->width),
                                            first.color->scale.size(first.color->height));
                        if (!other)
                            return setError(std::string("SDL_CreateGPUTexture(layer): ") + SDL_GetError());
                    }
                    // What will be read of each of the pass's own targets. DQ8
                    // wipes far more than it copies, and every character finds
                    // its part wiped: another may go over all but those.
                    std::array<std::vector<GsRegion>, kOthers> held;
                    // Those of a later pass, which nobody they touch overtakes.
                    std::vector<GsRegion> waiting;
                    next.clear();
                    for (const size_t pair : left) {
                        const PassPlan &draws = passes[at + 2u * pair];
                        size_t target = 0u;
                        while (!stays[pair] && target < kOthers && !fitsBeside(held[target], draws.area))
                            ++target;
                        if (target == kOthers || !fitsBeside(waiting, draws.area)) {
                            waiting.push_back(draws.area);
                            next.push_back(pair);
                            continue;
                        }
                        if (!stays[pair]) {
                            held[target].push_back(read[pair]);
                            own[pair] = plan.others[target];
                        }
                        const size_t from = ordered.size();
                        take(draws);
                        for (size_t k = from; k < ordered.size(); ++k) {
                            ordered[k].pipeline.manyTargets = 1u;
                            ordered[k].pipeline.secondTarget = own[pair] ? uint8_t(target + 1u) : uint8_t(0u);
                        }
                        if (draws.depth)
                            plan.depth = draws.depth;
                        plan.area.merge(draws.area);
                    }
                    plan.end = ordered.size();
                    plans.push_back(plan);
                    left.swap(next);
                }
                PassPlan plan{ordered.size(), 0u, passes[at + 1u].color, nullptr, {}};
                for (size_t pair = 0u; pair < pairs; ++pair) {
                    const PassPlan &copies = passes[at + 2u * pair + 1u];
                    const size_t from = ordered.size();
                    take(copies);
                    for (size_t k = from; k < ordered.size(); ++k)
                        if (ordered[k].source == first.color)
                            ordered[k].sourceCopy = own[pair];
                    if (copies.depth)
                        plan.depth = copies.depth;
                    plan.area.merge(copies.area);
                }
                plan.end = ordered.size();
                plans.push_back(plan);
                at += 2u * pairs;
                continue;
            }

            size_t row = 0u;
            while (row < GsPipelineKey::kPassAttachments && at + row < passes.size()) {
                const PassPlan &plan = passes[at + row];
                if (plan.depth || !plain(plan) || !sameSize(plan.color, first.color))
                    break;
                bool apart = true;
                for (size_t k = 0u; k < row; ++k)
                    apart = apart && passes[at + k].color != plan.color && !reads(plan, passes[at + k].color) &&
                            !reads(passes[at + k], plan.color);
                if (!apart)
                    break;
                ++row;
            }
            PassPlan plan = first;
            plan.first = ordered.size();
            take(first);
            if (row >= 2u) {
                plan.keepsOthers = true;
                std::string error;
                for (size_t k = 1u; k < row; ++k)
                    if (!targets->ownTexture(*passes[at + k].color, true, error))
                        return setError(std::move(error));
                for (size_t k = 0u; k < kOthers; ++k) {
                    plan.others[k] = k + 1u < row ? passes[at + k + 1u].color->texture
                                                  : spareTarget(first.color->scale.size(first.color->width),
                                                                first.color->scale.size(first.color->height));
                    if (!plan.others[k])
                        return setError(std::string("SDL_CreateGPUTexture(layer): ") + SDL_GetError());
                }
                for (DrawBatch *batch = &ordered[plan.first]; batch != ordered.data() + ordered.size(); ++batch)
                    batch->pipeline.manyTargets = 1u;
                for (size_t k = 1u; k < row; ++k) {
                    const size_t from = ordered.size();
                    take(passes[at + k]);
                    for (size_t b = from; b < ordered.size(); ++b) {
                        ordered[b].pipeline.manyTargets = 1u;
                        ordered[b].pipeline.secondTarget = uint8_t(k);
                        ordered[b].pipeline.firstTarget = 0u;
                    }
                    plan.area.merge(passes[at + k].area);
                }
                at += row;
            } else {
                ++at;
            }
            plan.end = ordered.size();
            plans.push_back(plan);
        }
        batches = std::move(ordered);
        passes = std::move(plans);
        return true;
    }

    // Cuts the queue into as few passes as its order allows. A batch without
    // depth joins one that has it (testing nothing, writing nothing): DQ8
    // clears a layer without depth and then draws into it with depth.
    void planPasses() {
        passes.clear();
        const auto depthFits = [](const GsSurface *depth, const GsSurface *color) {
            return !depth || (depth->width >= color->width && depth->height >= color->height);
        };
        for (size_t i = 0u; i < batches.size(); ++i) {
            const DrawBatch &batch = batches[i];
            PassPlan *open = passes.empty() ? nullptr : &passes.back();
            const bool joins = open && !batch.snapshot && open->color == batch.color &&
                (open->depth == batch.depth ||
                 ((!open->depth || !batch.depth) &&
                  depthFits(open->depth ? open->depth : batch.depth, batch.color)));
            if (!joins) {
                passes.push_back({i, i, batch.color, batch.depth, {}});
                open = &passes.back();
            }
            if (batch.depth)
                open->depth = batch.depth;
            open->end = i + 1u;
            open->area.merge(batch.written);
        }
        // Pages brought from another target only to be wiped.
        for (PassPlan &plan : passes) {
            if (!batches[plan.first].pageCopy)
                continue;
            const GsRegion wiped = wipedFirst(plan);
            plan.area.clear();
            for (size_t i = plan.first; i < plan.end; ++i) {
                if (batches[i].pageCopy && wiped.contains(batches[i].written))
                    batches[i].indexCount = 0u;
                else
                    plan.area.merge(batches[i].written);
            }
        }
    }

    // DQ8 counts shadow volumes into a layer's colour: a triangle adds one, the
    // next takes one away, hundreds of times over. Neither kind reads anything
    // the other changes but the count itself, so runs of them are gathered into
    // one draw of each. A 0..255 count that starts mid-range could only come
    // out different by reaching an end of the range, so a run adds or takes no
    // more than kMaxRun at a time. Most come gathered already, see CountPair.
    static constexpr uint32_t kMaxRun = 64u * 3u;
    static bool countsInto(const DrawBatch &batch) {
        const GsPipelineKey &key = batch.pipeline;
        return key.blendEnabled != 0u && key.depthWrite == 0u && !batch.source && !batch.snapshotOf &&
               (batch.fragmentUniforms.control[0] & (kFragFlagTme | kFragFlagFge)) == 0u &&
               key.sourceFactor != SDL_GPU_BLENDFACTOR_ZERO &&
               key.destinationFactor == SDL_GPU_BLENDFACTOR_ONE &&
               (key.blendOperation == SDL_GPU_BLENDOP_ADD || key.blendOperation == SDL_GPU_BLENDOP_REVERSE_SUBTRACT);
    }

    static void prefetch(const void *address) {
#if defined(__GNUC__)
        __builtin_prefetch(address);
#else
        (void)address;
#endif
    }

    void gatherCounts() {
        size_t out = 0u;
        for (size_t i = 0u; i < batches.size();) {
            // A run: batches of exactly two states, nothing else between them.
            // The alpha they store must be the same throughout, since the last
            // one drawn is the one that stays.
            size_t end = i;
            const uint8_t alpha = countsInto(batches[i]) ? batches[i].vertexAlpha.least : uint8_t(0u);
            const auto sameAlpha = [&](const DrawBatch &batch) {
                return batch.vertexAlpha.least == alpha && batch.vertexAlpha.most == alpha;
            };
            const DrawBatch *kinds[2] = {};
            uint32_t vertexCounts[2] = {};
            const auto kindOf = [&](const DrawBatch &batch) {
                for (int kind = 0; kind < 2; ++kind) {
                    if (!kinds[kind] || kinds[kind]->sameStateAs(batch))
                        return kind;
                }
                return -1;
            };
            for (; end < batches.size() && countsInto(batches[end]) && sameAlpha(batches[end]); ++end) {
                const int kind = kindOf(batches[end]);
                if (kind < 0 || vertexCounts[kind] + batches[end].indexCount > kMaxRun)
                    break;
                if (!kinds[kind])
                    kinds[kind] = &batches[end];
                vertexCounts[kind] += batches[end].indexCount;
            }
            if (end - i <= 2u) {
                const size_t keep = std::max(end, i + 1u);
                for (; i < keep; ++i, ++out)
                    if (out != i)
                        batches[out] = batches[i];
                continue;
            }
            DrawBatch gathered[2];
            for (int kind = 0; kind < 2 && kinds[kind]; ++kind) {
                gathered[kind] = *kinds[kind];
                gathered[kind].firstIndex = static_cast<uint32_t>(indices.size());
                gathered[kind].indexCount = 0u;
                gathered[kind].writtenPages.reset();
                gathered[kind].written.clear();
                for (size_t k = i; k < end; ++k) {
                    if (!kinds[kind]->sameStateAs(batches[k]))
                        continue;
                    // Cold by now, in pieces of a few triangles: ask for the next ones.
                    if (k + 2u < end)
                        prefetch(&indices[batches[k + 2u].firstIndex]);
                    const size_t to = indices.size();
                    indices.resize(to + batches[k].indexCount);
                    std::copy_n(indices.data() + batches[k].firstIndex, batches[k].indexCount, indices.data() + to);
                    gathered[kind].indexCount += batches[k].indexCount;
                    gathered[kind].written.merge(batches[k].written);
                    gathered[kind].writtenPages |= batches[k].writtenPages;
                }
            }
            const int count = kinds[1] ? 2 : 1;
            for (int kind = 0; kind < count; ++kind)
                batches[out++] = gathered[kind];
            i = end;
        }
        batches.resize(out);
    }

    // One layer of a blur (see sameBlurLayer): sprites side by side that add
    // the target to itself, all moved and dimmed alike.
    struct BlurLayer {
        double x0, y0, x1, y1;     // of the sprites, before the scissor
        double s0, t0, s1, t1;     // texels at those corners
        float color[4];
        SDL_Rect clip;             // in texture pixels

        // The sprite goes on where the layer ends. Corners are given to a
        // sixteenth of a texel.
        bool extend(const BlurLayer &sprite) {
            const double slope = (s1 - s0) / (x1 - x0), next = (sprite.s1 - sprite.s0) / (sprite.x1 - sprite.x0);
            if (sprite.x0 != x1 || sprite.s0 != s1 || sprite.y0 != y0 || sprite.y1 != y1 || sprite.t0 != t0 ||
                sprite.t1 != t1 || std::abs(slope - next) * (sprite.x1 - sprite.x0) > 0.13 ||
                !std::equal(color, color + 4, sprite.color) || !SDL_RectsEqual(&clip, &sprite.clip))
                return false;
            x1 = sprite.x1;
            s1 = sprite.s1;
            return true;
        }

        GsBlurUniforms::Layer uniforms(double factor) const {
            const double scaleX = (s1 - s0) / (x1 - x0), scaleY = (t1 - t0) / (y1 - y0);
            // A position is the middle of a texture pixel, in GS pixels.
            return {{float(scaleX), float(scaleY), float(s0 - scaleX * x0), float(t0 - scaleY * y0)},
                    {float(std::max(x0, clip.x / factor - 0.5)), float(std::max(y0, clip.y / factor - 0.5)),
                     float(std::min(x1, (clip.x + clip.w) / factor - 0.5)),
                     float(std::min(y1, (clip.y + clip.h) / factor - 0.5))},
                    {color[0], color[1], color[2], color[3]}};
        }
    };

    // Adds a batch's sprites to the layers before it, or to new ones. False:
    // it is something else.
    bool readBlurLayers(const DrawBatch &batch, std::vector<BlurLayer> &layers) const {
        const GsPipelineKey &key = batch.pipeline;
        const uint32_t *control = batch.fragmentUniforms.control;
        constexpr uint32_t kFlags = kFragFlagTme | kFragFlagFst | kFragFlagTcc | kFragFlagLinear;
        if (!batch.color || batch.snapshotOf != batch.color || batch.clampedTail || batch.color->psm != GS_PSM_CT32 ||
            batch.color->scale.whole() != 1u || batch.depth || key.blendEnabled == 0u || key.colorWriteMask != 0xfu ||
            key.blendOperation != SDL_GPU_BLENDOP_ADD || key.destinationFactor != SDL_GPU_BLENDFACTOR_ONE ||
            (key.sourceFactor != SDL_GPU_BLENDFACTOR_ONE && key.sourceFactor != SDL_GPU_BLENDFACTOR_CONSTANT_COLOR) ||
            (control[0] & 127u) != kFlags || control[2] != kTexModulate || batch.fragmentUniforms.misc[2] != 0.0f ||
            batch.indexCount == 0u || batch.indexCount % 6u != 0u)
            return false;
        const float dim = (batch.usesBlendConstant ? batch.blendConstant : 1.0f) / 128.0f;
        const size_t before = layers.size();
        BlurLayer open = layers.empty() ? BlurLayer{} : layers.back();
        for (uint32_t i = 0u; i < batch.indexCount; i += 6u) {
            const Corners v = corners().from(batch.firstIndex + i);
            const GsGpuVertex &a = v[0], &b = v[2];
            const BlurLayer sprite{a.x, a.y, b.x, b.y, a.s, a.t, b.s, b.t,
                                   {b.r * dim, b.g * dim, b.b * dim, b.a / 128.0f}, batch.scissor};
            // A triangle pair of something else has its corners elsewhere.
            if (v[1].x != b.x || v[1].y != a.y ||
                !(b.x - a.x >= 1.0f) || !(b.y - a.y >= 1.0f)) {
                layers.resize(before);
                if (before != 0u)
                    layers.back() = open;
                return false;
            }
            if (layers.empty() || !layers.back().extend(sprite))
                layers.push_back(sprite);
        }
        return true;
    }

    // Draws up to GsBlurUniforms::kMaxLayers layers of a blur in one pass
    // (gs_blur_taps.frag) instead of one pass and one copy of the target each:
    // the forest's glow has twenty and its shadows six. DQ8_GFX_BLUR_LAYERS=n:
    // at most n in a pass, 1 for the passes one by one.
    void gatherBlurs() {
        static const uint32_t most = [] {
            const char *value = std::getenv("DQ8_GFX_BLUR_LAYERS");
            return value ? static_cast<uint32_t>(std::clamp(std::atoi(value), 1, int(GsBlurUniforms::kMaxLayers)))
                         : GsBlurUniforms::kMaxLayers;
        }();
        if (!device.specialisedShaders() || exactFeedback() || most < 2u)
            return;
        size_t out = 0u;
        std::vector<BlurLayer> layers;
        for (size_t i = 0u; i < batches.size();) {
            layers.clear();
            size_t end = i;
            const DrawBatch &first = batches[i];
            while (end < batches.size() && batches[end].color == first.color && readBlurLayers(batches[end], layers))
                ++end;
            // Their passes take the batches' place. Shared evenly, every pass has two layers or more, except three
            // layers two at a time.
            const size_t passCount = (layers.size() + most - 1u) / most;
            if (layers.size() < 2u || passCount > end - i || (most == 2u && layers.size() % 2u != 0u)) {
                const size_t keep = std::max(end, i + 1u);
                for (; i < keep; ++i, ++out)
                    if (out != i)
                        batches[out] = batches[i];
                continue;
            }
            // One batch stands for them all until they are told apart.
            DrawBatch whole = first;
            whole.snapshot = true;
            whole.snapshotRegion = first.color->wholeRegion();
            for (size_t k = i + 1u; k < end; ++k) {
                whole.written.merge(batches[k].written);
                whole.writtenPages |= batches[k].writtenPages;
                whole.snapshotPadding.merge(batches[k].snapshotPadding);
            }
            // What follows may have shared the last layer's copy.
            if (end < batches.size() && !batches[end].snapshot && batches[end].snapshotOf == whole.snapshotOf) {
                batches[end].snapshot = true;
                batches[end].snapshotRegion = whole.snapshotRegion;
                batches[end].snapshotPadding = whole.snapshotPadding;
            }
            size_t next = 0u;
            for (size_t pass = 0u; pass < passCount; ++pass) {
                const size_t count = (layers.size() - next + passCount - pass - 1u) / (passCount - pass);
                DrawBatch merged = whole;
                merged.fragmentUniforms = {};
                GsBlurUniforms uniforms;
                float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
                for (size_t k = 0u; k < count; ++k) {
                    const auto &layer = uniforms.layers[k] = layers[next + k].uniforms(whole.color->scale.factor());
                    x0 = std::min(x0, layer.area[0]), y0 = std::min(y0, layer.area[1]);
                    x1 = std::max(x1, layer.area[2]), y1 = std::max(y1, layer.area[3]);
                }
                next += count;
                blurLayers.push_back(uniforms);
                merged.blur = static_cast<uint32_t>(blurLayers.size());
                merged.pipeline = {};
                merged.pipeline.colorFormat = whole.pipeline.colorFormat;
                merged.pipeline.depthFormat = whole.pipeline.depthFormat;
                merged.pipeline.depthCompare = SDL_GPU_COMPAREOP_ALWAYS;
                merged.pipeline.sourceFactor = SDL_GPU_BLENDFACTOR_ONE;
                merged.pipeline.destinationFactor = SDL_GPU_BLENDFACTOR_ZERO;
                merged.pipeline.blendOperation = SDL_GPU_BLENDOP_ADD;
                merged.pipeline.shaderVariant = GsShaderVariant::kBlurTaps | static_cast<uint32_t>(count) |
                    (merged.color->scale.shaderCode() << GsShaderVariant::kSourceScaleShift);
                merged.usesBlendConstant = false;
                merged.sampler = device.filteringSampler(false, false);
                merged.firstIndex = static_cast<uint32_t>(indices.size());
                merged.indexCount = 6u;
                const auto corner = [](float x, float y) {
                    GsGpuVertex vertex{};
                    vertex.x = vertex.s = x;
                    vertex.y = vertex.t = y;
                    return vertex;
                };
                appendQuad(corner(x0, y0), corner(x1, y0), corner(x1, y1), corner(x0, y1));
                batches[out++] = merged;
            }
            i = end;
        }
        batches.resize(out);
    }

    // The picture gets its pixels back after all.
    bool fillPicture() {
        GsSurface *const surface = std::exchange(unfilled, nullptr);
        std::string error;
        return !surface || targets->fillFromOther(*surface, error) || setError(std::move(error));
    }

    // The alpha the pixels of a batch come out with, 0..255. False: anything.
    bool drawnAlpha(const DrawBatch &batch, float &least, float &most) const {
        const uint32_t control = batch.fragmentUniforms.control[0], function = batch.fragmentUniforms.control[2];
        const bool textured = (control & kFragFlagTme) != 0u;
        const bool textureOnly = textured && (control & kFragFlagTcc) != 0u &&
                                 (function == kTexDecal || function == kTexHighlight2);
        least = batch.vertexAlpha.least;
        most = batch.vertexAlpha.most;
        if (!textured || (control & kFragFlagTcc) == 0u)
            return true;
        const float textureLeast = batch.textureAlpha.least, textureMost = batch.textureAlpha.most;
        if (textureOnly) {
            least = textureLeast;
            most = textureMost;
        } else if (function == kTexModulate) {
            least = std::min(least * textureLeast / 128.0f, 255.0f);
            most = std::min(most * textureMost / 128.0f, 255.0f);
        } else {
            return false;
        }
        return true;
    }

    // DQ8_GFX_SHADER_READS=1: the shader looks up the texels of live targets and
    // of point-sampled draws itself, to compare.
    static bool pointSampling() {
        static const bool off = std::getenv("DQ8_GFX_SHADER_READS") != nullptr;
        return !off;
    }

    // DQ8 puts its picture together from layers with sprites, which read a
    // target through the shader's own wrapping and filtering: dozens of
    // instructions a pixel and four texels. Where every sample of a batch lies
    // inside what it may read, the sampler finds the same by itself; and where
    // each lies on the middle of a pixel of the target, one texel is all.
    void simplifyReads(DrawBatch &batch) const {
        const GsSurface *const read = batch.snapshotOf ? batch.snapshotOf : batch.source;
        const uint32_t *const control = batch.fragmentUniforms.control;
        constexpr uint32_t kNeeded = kFragFlagTme | kFragFlagLinear;
        const float format = batch.fragmentUniforms.misc[2];
        if (!read || batch.blur != 0u || batch.pageCopy || (control[0] & (kNeeded | kFragFlagNativeGrid)) != kNeeded ||
            format > 1.0f || read->scale.factor() > 1.0 || batch.color->scale.factor() > 1.0 || batch.indexCount == 0u ||
            float(read->scale.shaderCode()) != batch.fragmentUniforms.misc[1])
            return;
        const double from = read->scale.factor(), to = batch.color->scale.factor();
        // The first and last pixel of the target that the shader's wrapping
        // leaves alone. It clamps at the edges of the target as the sampler does.
        double least[2], most[2];
        const uint32_t held[2] = {read->scale.size(read->width), read->scale.size(read->height)};
        bool anywhere = true, repeats[2] = {};
        for (uint32_t axis = 0u; axis < 2u; ++axis) {
            const uint32_t wrap = (control[3] >> (2u * axis)) & 3u;
            const float *const region = &batch.fragmentUniforms.region[2u * axis];
            least[axis] = wrap == kWrapRegionClamp ? region[0] * from : 0.0;
            most[axis] = (wrap == kWrapRegionClamp ? region[1] + 1.0 : double(batch.fragmentUniforms.textureSize[axis])) * from - 1.0;
            if (wrap == kWrapRegionRepeat)
                return;
            if (wrap == kWrapClamp) {
                least[axis] = -std::numeric_limits<double>::infinity();
                if (batch.source && most[axis] + 1.0 >= held[axis])
                    most[axis] = std::numeric_limits<double>::infinity();
            } else if (wrap == kWrapRepeat && batch.source && most[axis] + 1.0 == held[axis]) {
                repeats[axis] = true;
                least[axis] = -std::numeric_limits<double>::infinity();
                most[axis] = std::numeric_limits<double>::infinity();
            }
            anywhere = anywhere && std::isinf(least[axis]) && std::isinf(most[axis]);
        }
        constexpr double kNear = 1.0 / 64.0;
        const int clipStart[2] = {batch.scissor.x, batch.scissor.y};
        const int clipEnd[2] = {batch.scissor.x + batch.scissor.w, batch.scissor.y + batch.scissor.h};
        const bool sprites = (control[0] & kFragFlagFst) != 0u && batch.indexCount % 6u == 0u;
        // What lies between the corners of a triangle is read from between
        // theirs, with Q too as long as it is positive.
        for (uint32_t i = 0u; !sprites && !anywhere && i < batch.indexCount; ++i) {
            const GsGpuVertex &v = corners()[batch.firstIndex + i];
            const bool divided = (control[0] & kFragFlagFst) == 0u;
            if (divided && !(v.q > 1.0e-8f))
                return;
            const double texel[2] = {divided ? double(v.s) / v.q * batch.fragmentUniforms.textureSize[0] : v.s,
                                     divided ? double(v.t) / v.q * batch.fragmentUniforms.textureSize[1] : v.t};
            for (uint32_t axis = 0u; axis < 2u; ++axis)
                if (!(texel[axis] * from - 0.5 >= least[axis]) || !(texel[axis] * from - 0.5 <= most[axis]))
                    return;
        }
        bool aligned = sprites;
        for (uint32_t i = 0u; sprites && i < batch.indexCount; i += 6u) {
            const Corners v = corners().from(batch.firstIndex + i);
            // As quad() lays out a sprite.
            if (v[1].x != v[2].x || v[1].y != v[0].y || v[5].x != v[0].x || v[5].y != v[2].y || v[1].s != v[2].s ||
                v[1].t != v[0].t || v[5].s != v[0].s || v[5].t != v[2].t) {
                if (!anywhere)
                    return;
                aligned = false;
                break;
            }
            const double start[2] = {v[0].x, v[0].y}, end[2] = {v[2].x, v[2].y};
            const double texel[2] = {v[0].s, v[0].t}, texelEnd[2] = {v[2].s, v[2].t};
            bool drawn = true;
            double low[2], high[2];
            for (uint32_t axis = 0u; axis < 2u; ++axis) {
                if (!(end[axis] != start[axis])) {
                    drawn = false;
                    break;
                }
                const double shift = batch.vertexUniforms.adjust[axis];
                const double first = std::max<double>(std::ceil((std::min(start[axis], end[axis]) + shift) * to - 0.5), clipStart[axis]);
                const double last = std::min<double>(std::ceil((std::max(start[axis], end[axis]) + shift) * to - 0.5), clipEnd[axis]) - 1.0;
                if (first > last) {
                    drawn = false;
                    break;
                }
                const double step = (texelEnd[axis] - texel[axis]) / (end[axis] - start[axis]);
                const auto sample = [&](double pixel) {
                    return (texel[axis] + ((pixel + 0.5) / to - shift - start[axis]) * step) * from - 0.5;
                };
                low[axis] = std::min(sample(first), sample(last));
                high[axis] = std::max(sample(first), sample(last));
                aligned = aligned && std::abs(low[axis] - std::round(low[axis])) <= kNear &&
                          std::abs(high[axis] - std::round(high[axis])) <= kNear &&
                          std::abs(high[axis] - low[axis] - (last - first)) <= kNear;
            }
            if (!drawn)
                continue;
            for (uint32_t axis = 0u; axis < 2u; ++axis)
                if (!(low[axis] >= least[axis] - kNear) || !(high[axis] <= most[axis] + kNear))
                    return;
        }
        batch.plainRead = true;
        if (aligned)
            batch.fragmentUniforms.control[0] &= ~kFragFlagLinear;
        batch.sampler = device.filteringSampler(repeats[0], repeats[1], !aligned && format == 0.0f);
        if (format != 0.0f) {
            const uint32_t texa = static_cast<uint32_t>(batch.fragmentUniforms.misc[3]);
            batch.fragmentUniforms.region[0] = static_cast<float>(texa & 255u) / 255.0f;
            batch.fragmentUniforms.region[1] = (texa & 0x10000u) != 0u ? 1.0f : 0.0f;
        }
        batch.pipeline.shaderVariant = gsShaderVariant(batch.fragmentUniforms, true);
    }

    // Spares the GPU what the alpha of a batch makes needless: a test that
    // always passes, a blend that leaves nothing of what was there, and the
    // second pass over the pixels when the first can store the alpha too.
    void simplifyBlends() {
        static const bool off = std::getenv("DQ8_GFX_ALPHA_PASSES") != nullptr;
        if (off || device.framebufferFetch() || !device.specialisedShaders())
            return;
        size_t out = 0u;
        for (size_t i = 0u; i < batches.size(); ++i) {
            DrawBatch &batch = batches[i];
            const bool pair = i + 1u < batches.size() && batches[i + 1u].alphaHalf;
            GsPipelineKey &key = batch.pipeline;
            uint32_t *const control = batch.fragmentUniforms.control;
            const bool tested = (control[0] & kFragFlagAte) != 0u && control[1] != kAlphaAlways;
            // The specialised shader has none of it.
            if (control[1] == kAlphaAlways)
                control[0] &= ~kFragFlagAte;
            const bool sourceAlpha = key.blendEnabled != 0u && key.sourceFactor == SDL_GPU_BLENDFACTOR_SRC_ALPHA &&
                                     key.blendOperation == SDL_GPU_BLENDOP_ADD;
            float least = 0.0f, most = 255.0f;
            if (batch.blur == 0u && !batch.pageCopy && (tested || sourceAlpha) && drawnAlpha(batch, least, most)) {
                const float reference = std::round(batch.fragmentUniforms.fog[3] * 255.0f);
                if (tested && ((control[1] == kAlphaGEqual && least >= reference) ||
                               (control[1] == kAlphaGreater && least >= reference + 1.0f)))
                    control[0] &= ~kFragFlagAte;
                if (sourceAlpha && least >= 128.0f && key.destinationFactor == SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA) {
                    key.blendEnabled = 0u;
                    key.sourceFactor = SDL_GPU_BLENDFACTOR_ONE;
                    key.destinationFactor = SDL_GPU_BLENDFACTOR_ZERO;
                    batch.fragmentUniforms.misc[0] = 1.0f;
                    if (pair)
                        key.colorWriteMask |= SDL_GPU_COLORCOMPONENT_A;
                } else if (pair && sourceAlpha && most <= 128.0f) {
                    key.blendEnabled = GsPipelineKey::kBlendStoringAlpha;
                    key.colorWriteMask |= SDL_GPU_COLORCOMPONENT_A;
                    batch.usesBlendConstant = true;
                    batch.blendConstant = 128.0f / 255.0f;
                }
                key.shaderVariant = gsShaderVariant(batch.fragmentUniforms,
                                                    (key.shaderVariant & GsShaderVariant::kHardwareSampling) != 0u);
            }
            if (pointSampling())
                simplifyReads(batch);
            const bool one = pair && (key.colorWriteMask & SDL_GPU_COLORCOMPONENT_A) != 0u;
            if (out != i)
                batches[out] = batch;
            ++out;
            if (one)
                ++i;
        }
        batches.resize(out);
    }

    bool flushDraws() {
        repeat.valid = false;
        closeCounts();
        counts.known = false;
        ++flushes;
        if (batches.empty()) {
            clearVertices();
            return fillPicture();
        }
        if (!device.valid())
            return setError("SDL GPU device is not available");

        // The spare ones are taken again.
        device.passingTargets().clear();
        simplifyBlends();
        // Every target must agree with local memory before it is drawn into.
        std::string error;
        for (DrawBatch &batch : batches) {
            if (&batch + 2 < batches.data() + batches.size()) {
                const auto *const later = reinterpret_cast<const char *>(&batch + 2);
                prefetch(later);
                prefetch(later + offsetof(DrawBatch, written));
                prefetch(later + offsetof(DrawBatch, source));
                prefetch(later + offsetof(DrawBatch, pageCopy));
            }
            // The first queued primitive can replace every pixel an upload would supply.
            if (batch.color && (batch.overwritten.contains(batch.color->needsUpload) ||
                                (batch.overwrites && !batch.color->needsUpload.empty() &&
                                 coversAll(batch, corners(), batch.color->needsUpload))))
                batch.color->nothingStale();
            else if (batch.color && batch.color->pageWise())
                batch.color->stalePages &= ~batch.replacedPages;
            if (batch.color && !targets->refresh(*batch.color, error, &batch.writtenPages))
                return setError(std::move(error));
            // The pages it takes are the source's own, whatever else of the source is stale.
            if (batch.pageCopy)
                continue;
            // A sampled target that grew since the batch was queued reloads here too.
            if (batch.source) {
                GsPageSet read;
                gsMarkPages(read, batch.source->base, batch.source->bufferWidth, batch.source->psm,
                            batch.sourceReads.width(), batch.sourceReads.height(),
                            batch.sourceReads.x0, batch.sourceReads.y0);
                if (!targets->refresh(*batch.source, error, &read))
                    return setError(std::move(error));
            }
            if (batch.snapshotOf && !targets->refresh(*batch.snapshotOf, error))
                return setError(std::move(error));
        }

        GpuCommands *commands = device.commands();
        gatherCounts();
        gatherBlurs();
        planPasses();
        // The queue was empty when the picture lost its pixels.
        if (unfilled && passes.front().color == unfilled && wipedFirst(passes.front()).contains(unfilled->wholeRegion()))
            unfilled = nullptr;
        if (!fillPicture())
            return false;
        if (!gatherLayers())
            return false;
        uint32_t firstVertexByte = 0u;
        if (!uploadVertices(firstVertexByte))
            return false;

        GpuCommands *pass = nullptr;
        GsPageSet drawnPages, drawnColorPages;

        auto endPass = [&]() {
            if (pass) {
                gpu::EndRenderPass(pass);
                pass = nullptr;
            }
        };

        // What the pass has set already: most draws share it with the one
        // before, and the driver takes its time over each call.
        struct {
            SDL_GPUGraphicsPipeline *pipeline = nullptr;
            const DrawBatch *scissor = nullptr, *vertexUniforms = nullptr, *fragmentUniforms = nullptr;
        } set;

        // The snapshot the batches of a pass share.
        SDL_GPUTexture *snapshotTexture = nullptr;
        for (PassPlan &plan : passes)
        for (size_t index = plan.first; index < plan.end; ++index) {
            const DrawBatch &batch = batches[index];
            if (index == plan.first) {
                endPass();
                const bool redrawn = redrawsWhole(plan);
                if (redrawn) {
                    snapshotTexture = drawElsewhere(plan);
                    if (!snapshotTexture)
                        return setError(std::string("SDL_CreateGPUTexture(blur): ") + SDL_GetError());
                } else if (batch.snapshot) {
                    snapshotTexture = recordSnapshot(*batch.snapshotOf, batch.snapshotRegion,
                                                     batch.snapshotPadding, error);
                    if (!snapshotTexture)
                        return setError(std::move(error));
                }
                SDL_GPUColorTargetInfo colorInfo[GsPipelineKey::kPassAttachments]{};
                bool depthToo = false;
                const bool drawnOver = !redrawn && drawsOverAll(plan, depthToo);
                if (!targets->ownTexture(*plan.color, !drawnOver, error))
                    return setError(std::move(error));
                colorInfo[0].texture = plan.color->texture;
                colorInfo[0].load_op = redrawn ? SDL_GPU_LOADOP_DONT_CARE : drawnOver ? spareLoadOp() : SDL_GPU_LOADOP_LOAD;
                colorInfo[0].store_op = SDL_GPU_STOREOP_STORE;
                for (size_t k = 0u; k < plan.others.size(); ++k) {
                    colorInfo[k + 1u].texture = plan.others[k];
                    colorInfo[k + 1u].load_op = plan.keepsOthers ? SDL_GPU_LOADOP_LOAD : spareLoadOp();
                    colorInfo[k + 1u].store_op = SDL_GPU_STOREOP_STORE;
                    static const char *const mode = std::getenv("DQ8_GFX_SPARE");
                    if (mode && std::strcmp(mode, "marked") == 0)
                        colorInfo[k + 1u].clear_color = {1.0f, 0.0f, 1.0f, 1.0f};
                }
                colorInfo[0].clear_color = {1.0f, 0.0f, 1.0f, 1.0f}; // see spareLoadOp

                SDL_GPUDepthStencilTargetInfo depthInfo{};
                const bool clearsDepth = plan.depth && plan.depth->undefined;
                if (plan.depth) {
                    depthInfo.texture = plan.depth->texture;
                    // A depth surface is never read back from local memory, so
                    // the first pass that touches one starts it at the far
                    // plane: GS Z counts up towards the viewer.
                    depthInfo.load_op = clearsDepth ? SDL_GPU_LOADOP_CLEAR
                                        : drawnOver && depthToo ? spareLoadOp() : SDL_GPU_LOADOP_LOAD;
                    depthInfo.clear_depth = 0.0f;
                    depthInfo.store_op = SDL_GPU_STOREOP_STORE;
                    depthInfo.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE;
                    depthInfo.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;
                    plan.depth->undefined = false;
                }

                // A clear has to reach the whole surface.
                const GsScale targetScale = plan.color->scale;
                if (!clearsDepth)
                    device.limitNextPass(targetScale.edge(plan.area.x0), targetScale.edge(plan.area.y0),
                                         targetScale.edge(plan.area.x1), targetScale.edge(plan.area.y1));
                pass = gpu::BeginRenderPass(commands, colorInfo,
                                              plan.others[0] ? GsPipelineKey::kPassAttachments : 1u, plan.depth ? &depthInfo : nullptr);
                set = {};
                ++stats.renderPasses;
                if (batchTraceEnabled())
                    std::fprintf(stderr, "[pass] target=%05x psm=%02x depth=%s area=(%u,%u %ux%u) batches=%zu%s\n",
                                 plan.color->base, plan.color->psm, plan.depth ? "yes" : "no", plan.area.x0,
                                 plan.area.y0, plan.area.width(), plan.area.height(), plan.end - plan.first,
                                 batch.snapshot ? " snapshot" : "");

                SDL_GPUViewport viewport{};
                viewport.x = 0.0f;
                viewport.y = 0.0f;
                viewport.w = static_cast<float>(batch.color->width * targetScale.factor());
                viewport.h = static_cast<float>(batch.color->height * targetScale.factor());
                viewport.min_depth = 0.0f;
                viewport.max_depth = 1.0f;
                gpu::SetViewport(pass, &viewport);

                // An upload buffer is bound as if it were a vertex buffer.
                const SDL_GPUBufferBinding binding{
                    vertexStaging ? reinterpret_cast<SDL_GPUBuffer *>(vertexStaging) : vertexBuffer, firstVertexByte};
                gpu::BindVertexBuffers(pass, 0u, &binding, 1u);
                gpu::BindIndexBuffer(pass, {binding.buffer, firstVertexByte + indicesAfter},
                                     shortIndices ? SDL_GPU_INDEXELEMENTSIZE_16BIT : SDL_GPU_INDEXELEMENTSIZE_32BIT);
            }
            SDL_GPUTexture *sampledTexture = batch.snapshotOf ? snapshotTexture
                : batch.sourceCopy ? batch.sourceCopy
                : batch.source ? batch.source->texture : batch.texture;
            if (batch.indexCount == 0u)
                continue;
            if (batch.plainRead) {
                const GsSurface &read = batch.snapshotOf ? *batch.snapshotOf : *batch.source;
                uint32_t width = read.scale.size(read.width), height = read.scale.size(read.height);
                for (const FeedbackTexture &feedback : feedbackTextures)
                    if (feedback.texture == sampledTexture)
                        width = feedback.width, height = feedback.height;
                float *const size = batches[index].fragmentUniforms.textureSize;
                size[2] = static_cast<float>(read.scale.factor() / width);
                size[3] = static_cast<float>(read.scale.factor() / height);
            }
            GsPipelineKey pipelineKey = batch.pipeline;
            if (plan.depth && !batch.depth) {
                pipelineKey.hasDepth = 1u;
                pipelineKey.depthCompare = SDL_GPU_COMPAREOP_ALWAYS;
                pipelineKey.depthWrite = 0u;
            }

            SDL_GPUGraphicsPipeline *pipeline = device.pipeline(pipelineKey, error);
            if (!pipeline) {
                endPass();
                return setError(std::move(error));
            }
            if (set.pipeline != pipeline)
                gpu::BindGraphicsPipeline(pass, pipeline);
            set.pipeline = pipeline;
            if (!set.scissor || std::memcmp(&set.scissor->scissor, &batch.scissor, sizeof(batch.scissor)) != 0)
                gpu::SetScissor(pass, &batch.scissor);
            set.scissor = &batch;
            if (batch.usesBlendConstant) {
                const SDL_FColor constant{batch.blendConstant, batch.blendConstant,
                                          batch.blendConstant, batch.blendConstant};
                gpu::SetBlendConstants(pass, constant);
            }

            const SDL_GPUTextureSamplerBinding textureBinding{
                sampledTexture ? sampledTexture : dummyTexture, batch.sampler};
            gpu::BindFragmentSamplers(pass, 0u, &textureBinding, 1u);

            if (!set.vertexUniforms ||
                std::memcmp(&set.vertexUniforms->vertexUniforms, &batch.vertexUniforms, sizeof(batch.vertexUniforms)) != 0)
                gpu::PushVertexUniformData(commands, 0u, &batch.vertexUniforms,
                                             sizeof(batch.vertexUniforms));
            set.vertexUniforms = &batch;
            if (batch.blur != 0u) {
                gpu::PushFragmentUniformData(commands, 0u, &blurLayers[batch.blur - 1u], sizeof(GsBlurUniforms));
                set.fragmentUniforms = nullptr;
            } else {
                if (!set.fragmentUniforms || std::memcmp(&set.fragmentUniforms->fragmentUniforms, &batch.fragmentUniforms,
                                                         sizeof(batch.fragmentUniforms)) != 0)
                    gpu::PushFragmentUniformData(commands, 0u, &batch.fragmentUniforms,
                                                   sizeof(batch.fragmentUniforms));
                set.fragmentUniforms = &batch;
            }
            gpu::DrawIndexedPrimitives(pass, batch.indexCount, 1u, batch.firstIndex, 0, 0u);
            ++stats.drawCalls;

            if (batchTraceEnabled()) {
                std::fprintf(
                    stderr,
                    "[batch] target=%05x psm=%02x %ux%u depth=%s verts=%u tme=%d "
                    "ate=%d atst=%u aref=%.0f tfx=%u blend=%d src=%u dst=%u op=%u "
                    "mask=%x zcmp=%u zwrite=%d scissor=(%d,%d %dx%d) shader=%08x from=%s\n",
                    batch.color->base, batch.color->psm, batch.color->width,
                    batch.color->height, batch.depth ? "yes" : "no", batch.indexCount,
                    (batch.fragmentUniforms.control[0] & kFragFlagTme) != 0u,
                    (batch.fragmentUniforms.control[0] & kFragFlagAte) != 0u,
                    batch.fragmentUniforms.control[1],
                    batch.fragmentUniforms.fog[3] * 255.0f,
                    batch.fragmentUniforms.control[2], batch.pipeline.blendEnabled,
                    batch.pipeline.sourceFactor, batch.pipeline.destinationFactor,
                    batch.pipeline.blendOperation, batch.pipeline.colorWriteMask,
                    batch.pipeline.depthCompare, batch.pipeline.depthWrite,
                    batch.scissor.x, batch.scissor.y, batch.scissor.w, batch.scissor.h, batch.pipeline.shaderVariant,
                    batch.snapshotOf ? "snapshot" : batch.source ? "target" : "texture");
            }

            // Known to the target since they were queued, and not news to a
            // texture made from them.
            if (batch.pageCopy)
                continue;
            targets->markDrawn(*batch.color, batch.written);
            (gsByteLanes(batch.color->psm) == kGsColorBytes ? drawnColorPages : drawnPages) |= batch.writtenPages;
        }

        endPass();
        for (const SpareTarget &spare : spareTargets)
            device.passingTargets().push_back(spare.texture);
        device.noteUse(vertexUploads);
        if (!device.finishCommands(static_cast<uint32_t>(batches.size())))
            return setError(std::string("SDL_SubmitGPUCommandBuffer(draw): ") + SDL_GetError());
        clearBatches();
        clearVertices();

        // Drawing into a render target changes what a texture built from that
        // region should contain. Without this the cache keeps serving the copy
        // it made earlier, which is how a render-to-texture blit ends up
        // showing the frame before last -- or, on the first frame, nothing.
        if (textures && drawnPages.any())
            textures->invalidate(drawnPages, GsTextureCache::InvalidationSource::Draw);
        if (textures && drawnColorPages.any())
            textures->invalidate(drawnColorPages, GsTextureCache::InvalidationSource::Draw, kGsColorBytes);
        return true;
    }

    bool clearSurface(GsSurface &surface, float r, float g, float b, float a) {
        std::string error;
        if (!targets->ownTexture(surface, false, error))
            return setError(std::move(error));
        GpuCommands *commands = device.commands();
        SDL_GPUColorTargetInfo info{};
        info.texture = surface.texture;
        info.load_op = SDL_GPU_LOADOP_CLEAR;
        info.store_op = SDL_GPU_STOREOP_STORE;
        info.clear_color = SDL_FColor{r, g, b, a};
        GpuCommands *pass = gpu::BeginRenderPass(commands, &info, 1u, nullptr);
        gpu::EndRenderPass(pass);
        if (!device.finishCommands())
            return setError(std::string("SDL_SubmitGPUCommandBuffer(clear): ") + SDL_GetError());
        // A clear covers the whole surface and supersedes any pending upload.
        surface.nothingStale();
        surface.cpuPatches.clear();
        targets->markDrawn(surface, surface.wholeRegion());
        return true;
    }

    // -----------------------------------------------------------------
    // Presentation
    // -----------------------------------------------------------------

    // Reads one CRT read circuit into a tightly packed RGBA8 image at `factor`
    // times its GS size. Preferring the render target over local memory is
    // what makes 4K real: nothing is downsampled on the way to the screen.
    void readCircuit(const GSPresentationRequest &request,
                     const GsDisplaySetup &setup,
                     bool halfHeightSource,
                     bool allowPreferred,
                     GsScale factor,
                     std::vector<uint8_t> &out,
                     uint32_t &sourceFbp,
                     bool &usedPreferred) {
        const uint32_t width = factor.size(setup.width);
        const uint32_t height = factor.size(setup.height);
        out.assign(static_cast<size_t>(width) * height * 4u, 0u);

        uint32_t sourceBase = setup.fbp << 5u;
        uint32_t sourceWidth = setup.fbw;
        uint32_t sourcePsm = setup.psm;
        uint32_t originX = setup.originX;
        uint32_t originY = setup.originY;
        sourceFbp = setup.fbp;
        usedPreferred = false;

        // The frontend can point at the context frame that actually holds the
        // image when the CRTC's own DISPFB has not caught up.
        if (allowPreferred && request.hasPreferredSource &&
            request.preferredDestFbp == setup.fbp &&
            gsIsColorFramePsm(request.preferredSource.psm)) {
            sourceBase = request.preferredSource.fbp;
            sourceWidth = std::max<uint32_t>(request.preferredSource.fbw, 1u);
            sourcePsm = request.preferredSource.psm;
            originX = 0u;
            originY = 0u;
            sourceFbp = request.preferredSource.fbp;
            usedPreferred = true;
        }
        if (!gsIsColorFramePsm(sourcePsm))
            return;

        // FFMD=1 reads a half-height buffer, so each source row covers two
        // output rows.
        auto nativeRowFor = [&](uint32_t y) {
            const uint32_t nativeY = factor.gsPixel(y);
            return originY + (halfHeightSource ? nativeY / 2u : nativeY);
        };
        // Output row y maps to native row y/factor; the sub-row index is kept
        // so an enlarged source contributes all of its detail.
        auto sourceRowFor = [&](uint32_t y) {
            return factor.reduced() ? factor.holder(nativeRowFor(y))
                                    : nativeRowFor(y) * factor.times + y % factor.times;
        };

        // DQ8_GFX_PRESENT_FROM_MEMORY forces the local-memory path, which is
        // what the software backend reads. It answers "is the difference in
        // what was drawn, or in how it was read back for display" in one run.
        static const bool forceMemoryPath = [] {
            const char *value = std::getenv("DQ8_GFX_PRESENT_FROM_MEMORY");
            return value != nullptr && *value != '\0';
        }();

        GsSurface *surface = forceMemoryPath
                                 ? nullptr
                                 : targets->findColorSurface(sourceBase, sourcePsm);
        std::string refreshError;
        if (surface && !targets->refreshDeferred(*surface, refreshError))
            surface = nullptr;
        // Host transfers can replace a cached target without another draw.
        // Read local memory until that target has consumed the new pixels.
        if (surface && !surface->undefined && surface->scale == factor &&
            surface->needsUpload.empty()) {
            std::vector<uint8_t> scaled;
            std::string error;
            if (downloadSurfaceScaled(*surface, scaled, error)) {
                const uint32_t scaledWidth = factor.size(surface->width);
                const uint32_t scaledHeight = factor.size(surface->height);
                for (uint32_t y = 0u; y < height; ++y) {
                    const uint32_t sourceRow = sourceRowFor(y);
                    if (sourceRow >= scaledHeight)
                        break;
                    uint8_t *destination = out.data() + static_cast<size_t>(y) * width * 4u;
                    const uint8_t *source =
                        scaled.data() + static_cast<size_t>(sourceRow) * scaledWidth * 4u;
                    for (uint32_t x = 0u; x < width; ++x) {
                        const uint32_t sourceColumn = factor.edge(originX) + x;
                        if (sourceColumn >= scaledWidth)
                            break;
                        std::memcpy(destination + x * 4u, source + sourceColumn * 4u, 4u);
                        // A render target is RGBA8 whatever it represents, so
                        // it still carries the alpha the draws wrote. The GS
                        // buffer it stands for may have nowhere to keep that:
                        // CT24 has no alpha at all, and CT16 has one bit. The
                        // PCRTC blends the two circuits using this value, so
                        // handing it the leftover would tint every pixel the
                        // buffer's own format would have discarded.
                        destination[x * 4u + 3u] =
                            displayAlphaForPsm(sourcePsm, destination[x * 4u + 3u]);
                    }
                }
                return;
            }
            setError(std::move(error));
        }

        // Nothing owns the buffer on the GPU -- it was filled by transfers,
        // which is exactly how DQ8 shows a movie frame. Make sure any target
        // that owns part of it has resolved, then read local memory.
        GsPageSet pages;
        gsMarkPages(pages, sourceBase, sourceWidth, sourcePsm,
                    originX + setup.width, originY + setup.height);
        std::string error;
        if (!targets->resolve(pages, error, gsByteLanes(sourcePsm)))
            setError(std::move(error));
        vram.settle(pages);

        for (uint32_t y = 0u; y < height; ++y) {
            const uint32_t sourceRow = nativeRowFor(y);
            uint8_t *destination = out.data() + static_cast<size_t>(y) * width * 4u;
            for (uint32_t x = 0u; x < width; ++x) {
                const uint32_t value =
                    vram.read(sourcePsm, sourceBase, sourceWidth, originX + factor.gsPixel(x), sourceRow);
                unpackDisplayColor(sourcePsm, value, destination + x * 4u);
            }
        }
    }

    // What alpha a display buffer of this PSM can actually hold.
    static uint8_t displayAlphaForPsm(uint32_t psm, uint8_t stored) {
        switch (psm & 0x3fu) {
        case GS_PSM_CT24:
            return 0u;
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
            // One bit, expanded the way the GS reads it back.
            return (stored >= 0x80u) ? 0x80u : 0u;
        case GS_PSM_CT32:
        default:
            return stored;
        }
    }

    // Alpha is kept, not forced opaque: the PCRTC blends the two read circuits
    // using circuit 1's alpha, so it is still live data at this point.
    static void unpackDisplayColor(uint32_t psm, uint32_t value, uint8_t *rgba) {
        if ((psm & 0x3fu) == GS_PSM_CT16 || (psm & 0x3fu) == GS_PSM_CT16S) {
            const uint32_t r = value & 31u;
            const uint32_t g = (value >> 5u) & 31u;
            const uint32_t b = (value >> 10u) & 31u;
            rgba[0] = static_cast<uint8_t>((r << 3u) | (r >> 2u));
            rgba[1] = static_cast<uint8_t>((g << 3u) | (g >> 2u));
            rgba[2] = static_cast<uint8_t>((b << 3u) | (b >> 2u));
            rgba[3] = ((value & 0x8000u) != 0u) ? 0x80u : 0u;
        } else {
            rgba[0] = static_cast<uint8_t>(value);
            rgba[1] = static_cast<uint8_t>(value >> 8u);
            rgba[2] = static_cast<uint8_t>(value >> 16u);
            rgba[3] = (psm & 0x3fu) == GS_PSM_CT24
                          ? 0u
                          : static_cast<uint8_t>(value >> 24u);
        }
    }

    static uint8_t blendCircuitChannel(uint8_t source, uint8_t destination, uint32_t factor) {
        const int delta = static_cast<int>(source) - static_cast<int>(destination);
        const int result = static_cast<int>(destination) +
                           (delta * static_cast<int>(factor)) / 255;
        return static_cast<uint8_t>(std::clamp(result, 0, 255));
    }

    bool downloadSurfaceScaled(GsSurface &surface,
                               std::vector<uint8_t> &out,
                               std::string &error) {
        return targets->download(surface, out, error);
    }

    // DQ8_GFX_STATS_EVERY=N prints a counter delta every N presented frames.
    // The movie path is transfer-dominated rather than draw-dominated, so
    // "how many transfers per frame and how long did the frame take" is the
    // question a profile of the whole process answers badly.
    void reportStats() {
        const uint32_t interval = statsInterval();
        if (interval == 0u || (stats.presents % interval) != 0u)
            return;

        using Clock = std::chrono::steady_clock;
        static Clock::time_point last = Clock::now();
        static SdlGpuStats previous{};
        static bool primed = false;
        const Clock::time_point now = Clock::now();
        const double seconds = std::chrono::duration<double>(now - last).count();
        last = now;
        // The first call establishes the baseline; reporting it would divide by
        // the time since this function was first entered, which is zero.
        if (!primed) {
            primed = true;
            previous = stats;
            return;
        }

        const auto delta = [](uint64_t a, uint64_t b) { return a - b; };
        static uint64_t previousBackendNanos = 0u;
        const uint64_t totalBackendNanos = backendNanos + displayNanos.load(std::memory_order_relaxed);
        const double backendSeconds =
            static_cast<double>(totalBackendNanos - previousBackendNanos) / 1e9;
        previousBackendNanos = totalBackendNanos;

        // The frontend's total includes the backend calls it makes, so its own
        // share is the difference.
        static uint64_t previousFrontendNanos = 0u;
        static uint64_t previousFrontendPackets = 0u;
        const uint64_t frontendNanos =
            g_gsFrontendPacketNanos.load(std::memory_order_relaxed);
        const uint64_t frontendPackets =
            g_gsFrontendPacketCount.load(std::memory_order_relaxed);
        // The two totals are accumulated on different threads, so the
        // subtraction can land slightly negative on a quiet interval.
        const double frontendSeconds = std::max(
            0.0, static_cast<double>(frontendNanos - previousFrontendNanos) / 1e9 - backendSeconds);
        previousFrontendNanos = frontendNanos;

        // The native image-upload path is where DQ8's movie tiles arrive: one
        // DMA chain per 16x16 tile, never touching processGIFPacket.
        static uint64_t previousUploadNanos = 0u;
        static uint64_t previousUploadCount = 0u;
        const uint64_t uploadNanos = g_gsUploadNativeNanos.load(std::memory_order_relaxed);
        const uint64_t uploadCount = g_gsUploadNativeCount.load(std::memory_order_relaxed);
        const double uploadSeconds =
            static_cast<double>(uploadNanos - previousUploadNanos) / 1e9;
        previousUploadNanos = uploadNanos;

        // The movie path. get-picture contains write-frame, so the difference
        // is decode; demux is the ring feed that precedes both.
        auto sample = [&seconds](std::atomic<uint64_t> &nanos, std::atomic<uint64_t> &count,
                                 uint64_t &previousNanos, uint64_t &outCount) {
            (void)seconds;
            const uint64_t currentNanos = nanos.load(std::memory_order_relaxed);
            outCount = count.load(std::memory_order_relaxed);
            const double elapsed = static_cast<double>(currentNanos - previousNanos) / 1e9;
            previousNanos = currentNanos;
            return elapsed;
        };
        static uint64_t previousGetPictureNanos = 0u, previousGetPictureCount = 0u;
        static uint64_t previousWriteFrameNanos = 0u, previousWriteFrameCount = 0u;
        static uint64_t previousDemuxNanos = 0u, previousDemuxCount = 0u;
        uint64_t getPictureCount = 0u, writeFrameCount = 0u, demuxCount = 0u;
        const double getPictureSeconds =
            sample(g_mpegGetPictureNanos, g_mpegGetPictureCount, previousGetPictureNanos, getPictureCount);
        const double writeFrameSeconds =
            sample(g_mpegWriteFrameNanos, g_mpegWriteFrameCount, previousWriteFrameNanos, writeFrameCount);
        const double demuxSeconds =
            sample(g_mpegDemuxNanos, g_mpegDemuxCount, previousDemuxNanos, demuxCount);
        static uint64_t previousRefusedCount = 0u;
        const uint64_t refusedCount = g_mpegDemuxRefusedCount.load(std::memory_order_relaxed);
        static uint64_t previousDispatchCount = 0u;
        const uint64_t dispatchCount = g_eeGuestDispatchCount.load(std::memory_order_relaxed);
        static uint64_t previousThrowCount = 0u;
        const uint64_t throwCount = g_eeTransferThrowCount.load(std::memory_order_relaxed);
        static uint64_t previousSuspendCount = 0u;
        const uint64_t suspendCount = g_eeTransferSuspendCount.load(std::memory_order_relaxed);
        static uint64_t previousRunLoopCount = 0u;
        const uint64_t runLoopCount = g_eeRunLoopIterations.load(std::memory_order_relaxed);
        static uint64_t previousRunLoopResumeCount = 0u;
        const uint64_t runLoopResumeCount = g_eeRunLoopResumeCount.load(std::memory_order_relaxed);
        static uint64_t previousPumpCount = 0u;
        const uint64_t pumpCount = g_eeProcessPendingEventsCount.load(std::memory_order_relaxed);
        static uint64_t previousEnterGuestCount = 0u;
        const uint64_t enterGuestCount = g_eeEnterGuestCount.load(std::memory_order_relaxed);

        std::fprintf(stderr,
                     "[gfx] %.1f fps (backend %.0f%% of wall) over %u frames | transfers=%llu (%llu KiB, "
                     "%llu forced flushes) draws=%llu passes=%llu | resolves=%llu "
                     "(%llu Kpx) refreshes=%llu (%llu Kpx) | tex builds=%llu "
                     "(%llu Ktexels) bound-live=%llu feedback-copies=%llu | tex-inval draw=%llu write=%llu | "
                     "partial-updates=%llu (%llu Ktexels) | gif packets=%llu frontend=%.0f%% | "
                     "native-uploads=%llu upload-path=%.0f%%\n"
                     "  movie: get-picture=%llu (%.0f%%) write-frame=%llu (%.0f%%) "
                     "demux=%llu (%.0f%%) refused=%llu es-buffer-peak=%lluKiB | threads: demux=%u get-picture=%u"
                     " | ee-dispatches=%llu (%llu/frame) throws=%llu\n"
                     "  sched: loop=%llu (%.0f/s) resumes=%llu pumps=%llu enter-guest=%llu suspends=%llu"
                     " | presents native=%llu composed=%llu gpu-composed=%llu dual-circuit=%llu"
                     " | widened-alpha-replays=%llu interrupted-covered-transfers=%llu\n",
                     seconds > 0.0 ? static_cast<double>(interval) / seconds : 0.0,
                     seconds > 0.0 ? (backendSeconds / seconds) * 100.0 : 0.0,
                     interval,
                     static_cast<unsigned long long>(delta(stats.transfersBegun, previous.transfersBegun)),
                     static_cast<unsigned long long>(delta(stats.transferBytes, previous.transferBytes) / 1024u),
                     static_cast<unsigned long long>(delta(stats.transferFlushes, previous.transferFlushes)),
                     static_cast<unsigned long long>(delta(stats.drawCalls, previous.drawCalls)),
                     static_cast<unsigned long long>(delta(stats.renderPasses, previous.renderPasses)),
                     static_cast<unsigned long long>(delta(targetStats().colorResolves, previous.colorResolves)),
                     static_cast<unsigned long long>(delta(targetStats().resolvedPixels, previous.resolvedPixels) / 1024u),
                     static_cast<unsigned long long>(delta(targetStats().colorRefreshes, previous.colorRefreshes)),
                     static_cast<unsigned long long>(delta(targetStats().refreshedPixels, previous.refreshedPixels) / 1024u),
                     static_cast<unsigned long long>(delta(textureStats().builds, previous.textureBuilds)),
                     static_cast<unsigned long long>(delta(textureStats().texelsExpanded, previous.texelsExpanded) / 1024u),
                     static_cast<unsigned long long>(delta(stats.texturesFromLiveTargets, previous.texturesFromLiveTargets)),
                     static_cast<unsigned long long>(delta(stats.feedbackCopies, previous.feedbackCopies)),
                     static_cast<unsigned long long>(delta(textureStats().invalidationsFromDraw, previous.textureInvalidationsFromDraw)),
                     static_cast<unsigned long long>(delta(textureStats().invalidationsFromHostWrite, previous.textureInvalidationsFromHostWrite)),
                     static_cast<unsigned long long>(delta(textureStats().partialUpdates, previous.texturePartialUpdates)),
                     static_cast<unsigned long long>(delta(textureStats().texelsUpdated, previous.texelsUpdated) / 1024u),
                     static_cast<unsigned long long>(frontendPackets - previousFrontendPackets),
                     seconds > 0.0 ? (frontendSeconds / seconds) * 100.0 : 0.0,
                     static_cast<unsigned long long>(uploadCount - previousUploadCount),
                     seconds > 0.0 ? (uploadSeconds / seconds) * 100.0 : 0.0,
                     static_cast<unsigned long long>(getPictureCount - previousGetPictureCount),
                     seconds > 0.0 ? (getPictureSeconds / seconds) * 100.0 : 0.0,
                     static_cast<unsigned long long>(writeFrameCount - previousWriteFrameCount),
                     seconds > 0.0 ? (writeFrameSeconds / seconds) * 100.0 : 0.0,
                     static_cast<unsigned long long>(demuxCount - previousDemuxCount),
                     seconds > 0.0 ? (demuxSeconds / seconds) * 100.0 : 0.0,
                     static_cast<unsigned long long>(refusedCount - previousRefusedCount),
                     static_cast<unsigned long long>(
                         g_mpegPendingEsPeakBytes.load(std::memory_order_relaxed) / 1024u),
                     g_mpegDemuxThreadId.load(std::memory_order_relaxed),
                     g_mpegGetPictureThreadId.load(std::memory_order_relaxed),
                     static_cast<unsigned long long>(dispatchCount - previousDispatchCount),
                     static_cast<unsigned long long>((dispatchCount - previousDispatchCount) /
                                                     std::max<uint32_t>(1u, interval)),
                     static_cast<unsigned long long>(throwCount - previousThrowCount),
                     static_cast<unsigned long long>(runLoopCount - previousRunLoopCount),
                     seconds > 0.0 ? static_cast<double>(runLoopCount - previousRunLoopCount) / seconds : 0.0,
                     static_cast<unsigned long long>(runLoopResumeCount - previousRunLoopResumeCount),
                     static_cast<unsigned long long>(pumpCount - previousPumpCount),
                     static_cast<unsigned long long>(enterGuestCount - previousEnterGuestCount),
                     static_cast<unsigned long long>(suspendCount - previousSuspendCount),
                     static_cast<unsigned long long>(stats.nativePresents),
                     static_cast<unsigned long long>(stats.composedPresents),
                     static_cast<unsigned long long>(stats.gpuComposedPresents),
                     static_cast<unsigned long long>(stats.secondaryDisplayCircuits),
                     static_cast<unsigned long long>(stats.widenedAlphaReplays),
                     static_cast<unsigned long long>(stats.interruptedCoveredTransfers));

        previous = stats;
        previous.textureInvalidationsFromDraw = textureStats().invalidationsFromDraw;
        previous.textureInvalidationsFromHostWrite = textureStats().invalidationsFromHostWrite;
        previous.texturePartialUpdates = textureStats().partialUpdates;
        previous.texelsUpdated = textureStats().texelsUpdated;
        previousRefusedCount = refusedCount;
        previousDispatchCount = dispatchCount;
        previousThrowCount = throwCount;
        previousSuspendCount = suspendCount;
        previousRunLoopCount = runLoopCount;
        previousRunLoopResumeCount = runLoopResumeCount;
        previousPumpCount = pumpCount;
        previousEnterGuestCount = enterGuestCount;
        previousFrontendPackets = frontendPackets;
        previousUploadCount = uploadCount;
        previousGetPictureCount = getPictureCount;
        previousWriteFrameCount = writeFrameCount;
        previousDemuxCount = demuxCount;
        previous.colorResolves = targetStats().colorResolves;
        previous.resolvedPixels = targetStats().resolvedPixels;
        previous.colorRefreshes = targetStats().colorRefreshes;
        previous.refreshedPixels = targetStats().refreshedPixels;
        previous.textureBuilds = textureStats().builds;
        previous.texelsExpanded = textureStats().texelsExpanded;
    }

    const GsTargetCacheStats &targetStats() const {
        static const GsTargetCacheStats empty{};
        return targets ? targets->stats() : empty;
    }
    const GsTextureCacheStats &textureStats() const {
        static const GsTextureCacheStats empty{};
        return textures ? textures->stats() : empty;
    }

    std::shared_ptr<PreparedFrame> leasePresentation() {
        std::unique_lock lock(presentationPool->mutex);
        const auto waitStart = std::chrono::steady_clock::now();
        presentationPool->available.wait(lock, [&] {
            return presentationPool->closing || std::any_of(presentationPool->slots.begin(),
                presentationPool->slots.end(), [](const auto &slot) { return !slot.leased; });
        });
        gpuSubmissionTimes().pictures.fetch_add(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waitStart).count(),
            std::memory_order_relaxed);
        if (presentationPool->closing)
            throw std::runtime_error("SDL GPU presentation cancelled");
        size_t selected = presentationPool->slots.size();
        for (size_t index = 0; index < presentationPool->slots.size(); ++index) {
            auto &slot = presentationPool->slots[index];
            if (slot.leased) continue;
            if (selected == presentationPool->slots.size()) selected = index;
            if (device.submitter().done(slot.prepared) && device.submitter().done(slot.displayed)) {
                selected = index;
                break;
            }
        }
        auto result = std::make_shared<PreparedFrame>(presentationPool, selected, device.submitter());
        presentationPool->slots[selected].leased = true;
        return result;
    }

    void retirePresentationFences(PresentationSlot &slot) {
        for (auto *fence : {&slot.prepared, &slot.displayed}) {
            if (!device.submitter().settle(*fence))
                throw std::runtime_error(std::string("SDL_WaitForGPUFences(presentation): ") + SDL_GetError());
        }
    }

    // Gives a target's texture back. The GPU has finished with the slot.
    void returnPicture(PresentationSlot &slot) {
        if (!slot.lent)
            return;
        device.giveBack(slot.texture, slot.textureWidth, slot.textureHeight);
        slot.texture = presentSource = nullptr;
        slot.lent = false;
    }

    // Shows a target from its own texture, which saves drawing it into another
    // one: the target goes on in a new texture (GsTargetCache::ownTexture), and
    // DQ8 draws over all of the picture it showed last anyway.
    // DQ8_GFX_LEND_PICTURE=0: the copy, to compare.
    bool lendPicture(const GsSurface &surface, uint32_t width, uint32_t height) {
        PresentationSlot &slot = *preparingSlot;
        SDL_GPUTexture *const texture = surface.texture;
        device.lend(texture);
        returnPicture(slot);
        if (slot.texture)
            device.release(slot.texture);
        slot.texture = texture;
        presentSource = nullptr;
        slot.lent = true;
        slot.width = width;
        slot.height = height;
        slot.textureWidth = surface.scale.size(surface.width);
        slot.textureHeight = surface.scale.size(surface.height);
        if (!device.submitCommands(&slot.prepared))
            return setError(std::string("SDL_SubmitGPUCommandBufferAndAcquireFence(display): ") + SDL_GetError());
        return true;
    }

    // The pixels of a slot, opaque as a composed picture is.
    bool downloadPicture(const PresentationSlot &slot, std::vector<uint8_t> &pixels, std::string &error) {
        if (!device.downloadTexture(slot.texture, slot.width, slot.height, pixels, error))
            return false;
        if (slot.lent)
            for (size_t alpha = 3u; alpha < pixels.size(); alpha += 4u)
                pixels[alpha] = 0xffu;
        return true;
    }

    // A leased texture cannot be overwritten until both its CPU ticket and
    // all GPU reads are finished. A render target's own is not written to
    // until it is given back.
    bool ensurePresentSource(uint32_t width, uint32_t height) {
        returnPicture(*preparingSlot);
        if (presentSource != nullptr && presentSourceWidth == width &&
            presentSourceHeight == height)
            return true;
        if (presentSource)
            device.release(presentSource);
        presentSource = nullptr;
        preparingSlot->texture = nullptr;

        SDL_GPUTextureCreateInfo info{};
        info.type = SDL_GPU_TEXTURETYPE_2D;
        info.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        info.width = width;
        info.height = height;
        info.layer_count_or_depth = 1u;
        info.num_levels = 1u;
        info.sample_count = SDL_GPU_SAMPLECOUNT_1;
        info.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
        presentSource = SDL_CreateGPUTexture(device.handle(), &info);
        if (!presentSource)
            return setError(std::string("SDL_CreateGPUTexture(present source): ") + SDL_GetError());
        presentSourceWidth = width;
        presentSourceHeight = height;
        preparingSlot->texture = presentSource;
        preparingSlot->width = width;
        preparingSlot->height = height;
        return true;
    }

    // GPU-side copy of a render target into the present source. No swapchain,
    // no wait, so this is safe to do while holding the backend lock.
    bool copyToPresentSource(SDL_GPUTexture *source, uint32_t width, uint32_t height) {
        if (!ensurePresentSource(width, height))
            return false;
        GpuCommands *commands = device.commands();
        SDL_GPUBlitInfo blit{};
        blit.source.texture = source;
        blit.source.w = width;
        blit.source.h = height;
        blit.destination.texture = presentSource;
        blit.destination.w = width;
        blit.destination.h = height;
        blit.load_op = SDL_GPU_LOADOP_DONT_CARE;
        blit.filter = SDL_GPU_FILTER_NEAREST;
        gpu::BlitTexture(commands, &blit);
        if (!device.submitCommands(&preparingSlot->prepared))
            return setError(std::string("SDL_SubmitGPUCommandBufferAndAcquireFence(present copy): ") + SDL_GetError());
        return true;
    }

    bool ensureScratch(ScratchTexture &scratch, uint32_t width, uint32_t height,
                       SDL_GPUTextureFormat format) {
        if (scratch.texture && scratch.width == width && scratch.height == height &&
            scratch.format == format)
            return true;
        releaseScratch(scratch);
        SDL_GPUTextureCreateInfo info{};
        info.type = SDL_GPU_TEXTURETYPE_2D;
        info.format = format;
        info.width = width;
        info.height = height;
        info.layer_count_or_depth = 1u;
        info.num_levels = 1u;
        info.sample_count = SDL_GPU_SAMPLECOUNT_1;
        info.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
        scratch.texture = SDL_CreateGPUTexture(device.handle(), &info);
        if (!scratch.texture)
            return false;
        scratch.width = width;
        scratch.height = height;
        scratch.format = format;
        return true;
    }

    void releaseScratch(ScratchTexture &scratch) {
        if (scratch.texture)
            device.release(scratch.texture);
        scratch = {};
    }

    static void blitRegion(SDL_GPUCommandBuffer *commands, SDL_GPUTexture *source, SdlGpuRect from,
                           SDL_GPUTexture *destination, SdlGpuRect to, SDL_GPUFilter filter,
                           SDL_GPULoadOp loadOp) {
        SDL_GPUBlitInfo blit{};
        blit.source.texture = source;
        blit.source.x = from.x;
        blit.source.y = from.y;
        blit.source.w = from.width;
        blit.source.h = from.height;
        blit.destination.texture = destination;
        blit.destination.x = to.x;
        blit.destination.y = to.y;
        blit.destination.w = to.width;
        blit.destination.h = to.height;
        blit.load_op = loadOp;
        blit.clear_color = SDL_FColor{0.0f, 0.0f, 0.0f, 1.0f};
        blit.filter = filter;
        SDL_BlitGPUTexture(commands, &blit);
    }

    // The game picture into `target` at `rect`. CLEAR, not LOAD: the bars
    // around it have to be painted, and swapchain images are recycled.
    void drawPicture(SDL_GPUCommandBuffer *commands, const PresentationSlot &slot,
                     SDL_GPUTexture *target, SdlGpuRect rect) {
        SDL_GPUTexture *source = slot.texture;
        uint32_t width = slot.width;
        uint32_t height = slot.height;
        const SDL_GPUTextureFormat format = SDL_GetGPUSwapchainTextureFormat(device.handle(), window);
        // A target's texture may be larger than the picture, and its alpha is the
        // game's, neither of which a blit minds. Whole multiples come out here
        // as with nearest, and a factor of 1 is a bilinear blit.
        if (slot.lent && displayOptions.filter != SdlGpuFilter::Nearest) {
            const bool sharp = displayOptions.filter == SdlGpuFilter::Sharp;
            const uint32_t factorX = sharp ? (rect.width + width - 1u) / width : 1u;
            const uint32_t factorY = sharp ? (rect.height + height - 1u) / height : 1u;
            if (device.drawSharp(commands, source, slot.textureWidth, slot.textureHeight, width, height, factorX, factorY,
                                 target, format, rect))
                return;
        }
        SDL_GPUFilter filter = SDL_GPU_FILTER_LINEAR;
        if (displayOptions.filter == SdlGpuFilter::Nearest) {
            filter = SDL_GPU_FILTER_NEAREST;
        } else if (displayOptions.filter == SdlGpuFilter::Sharp) {
            if (rect.width % width == 0u && rect.height % height == 0u) {
                filter = SDL_GPU_FILTER_NEAREST;
            } else if (rect.width > width || rect.height > height) {
                // A fractional nearest scale duplicates some columns and not
                // others, which shreds one-pixel font stems. Nearest to the
                // whole multiple above the output, then bilinear down to it.
                // Per axis: with one factor, a picture stretched more across
                // than down has its bilinear pass shrink rows below half.
                constexpr uint32_t kLimit = 8192u;
                const auto factorFor = [](uint32_t output, uint32_t size) {
                    return std::max(1u, static_cast<uint32_t>(std::ceil(double(output) / size)));
                };
                const uint32_t factorX = factorFor(rect.width, width);
                const uint32_t factorY = factorFor(rect.height, height);
                // DQ8_GFX_SHARP_PASSES=2: the way below, to compare.
                static const bool twoPasses = [] {
                    const char *value = std::getenv("DQ8_GFX_SHARP_PASSES");
                    return value && value[0] == '2';
                }();
                if (!twoPasses && device.drawSharp(commands, source, width, height, width, height, factorX, factorY,
                                                   target, format, rect))
                    return;
                if (width * factorX <= kLimit && height * factorY <= kLimit &&
                    ensureScratch(sharpTexture, width * factorX, height * factorY,
                                  SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM)) {
                    blitRegion(commands, source, {0u, 0u, width, height}, sharpTexture.texture,
                               {0u, 0u, width * factorX, height * factorY}, SDL_GPU_FILTER_NEAREST,
                               SDL_GPU_LOADOP_DONT_CARE);
                    source = sharpTexture.texture;
                    width *= factorX;
                    height *= factorY;
                }
            }
        }
        blitRegion(commands, source, {0u, 0u, width, height}, target, rect, filter,
                   SDL_GPU_LOADOP_CLEAR);
    }

    void clearTarget(SDL_GPUCommandBuffer *commands, SDL_GPUTexture *target) {
        SDL_GPUColorTargetInfo info{};
        info.texture = target;
        info.load_op = SDL_GPU_LOADOP_CLEAR;
        info.store_op = SDL_GPU_STOREOP_STORE;
        info.clear_color = SDL_FColor{0.0f, 0.0f, 0.0f, 1.0f};
        if (SDL_GPURenderPass *pass = SDL_BeginGPURenderPass(commands, &info, 1u, nullptr))
            SDL_EndGPURenderPass(pass);
    }

    int gameWidescreen() const { return widescreenQuery ? widescreenQuery() : -1; }

    void applyPresentMode() {
        if (displayOptions.presentMode == appliedPresentMode)
            return;
        SDL_GPUPresentMode mode = displayOptions.presentMode;
        if (!SDL_WindowSupportsGPUPresentMode(device.handle(), window, mode))
            mode = SDL_GPU_PRESENTMODE_VSYNC;
        if (SDL_SetGPUSwapchainParameters(device.handle(), window, SDL_GPU_SWAPCHAINCOMPOSITION_SDR, mode))
            appliedPresentMode = displayOptions.presentMode;
    }

    // Fits a frame into the window, draws the overlay over it, and serves any
    // pending capture. A null slot shows the overlay over black.
    //
    // Called with the backend lock released: acquiring a swapchain texture
    // waits for the display, and holding the lock across that wait blocks
    // every Submit and transfer the EE thread makes for the whole frame.
    bool showInWindow(PresentationSlot *slot, std::string &error) {
        if (!window || (slot && !slot->texture))
            return true;
        const auto fail = [&](const char *context) {
            error = std::string(context) + SDL_GetError();
            return false;
        };
        if (slot && !device.submitter().settle(slot->displayed))
            return fail("SDL_WaitForGPUFences(previous display): ");
        applyPresentMode();

        const GpuSubmissionPermit permit;
        SDL_GPUCommandBuffer *commands = SDL_AcquireGPUCommandBuffer(device.handle());
        if (!commands)
            return fail("SDL_AcquireGPUCommandBuffer(present): ");

        SDL_GPUTexture *swapchain = nullptr;
        uint32_t swapchainWidth = 0u;
        uint32_t swapchainHeight = 0u;
        const auto start = std::chrono::steady_clock::now();
        if (!SDL_WaitAndAcquireGPUSwapchainTexture(commands, window, &swapchain,
                                                   &swapchainWidth, &swapchainHeight)) {
            SDL_CancelGPUCommandBuffer(commands);
            return fail("SDL_WaitAndAcquireGPUSwapchainTexture: ");
        }
        gpuSubmissionTimes().acquiring.fetch_add(nanosSince(start), std::memory_order_relaxed);
        // Also when minimised, so an idle overlay does not retry every pump.
        lastShown = std::chrono::steady_clock::now();
        if (!swapchain || swapchainWidth == 0u || swapchainHeight == 0u) {
            // Minimised or otherwise unavailable this frame; nothing to show.
            if (!SDL_SubmitGPUCommandBuffer(commands))
                return fail("SDL_SubmitGPUCommandBuffer(minimized): ");
            return true;
        }
        const SdlGpuRect whole{0u, 0u, swapchainWidth, swapchainHeight};

        // A capture composes off screen first, since a swapchain image cannot
        // be read back.
        SDL_GPUTexture *target = swapchain;
        std::optional<CaptureRequest> capture;
        if (!captureRequests.empty() &&
            ensureScratch(compositeTexture, swapchainWidth, swapchainHeight,
                          SDL_GetGPUSwapchainTextureFormat(device.handle(), window))) {
            capture = std::move(captureRequests.front());
            captureRequests.erase(captureRequests.begin());
            target = compositeTexture.texture;
        }

        SdlGpuRect rect{};
        if (slot) {
            rect = sdlGpuDisplayRect(displayOptions, slot->width, slot->height, swapchainWidth,
                                     swapchainHeight, gameWidescreen());
            drawPicture(commands, *slot, target, rect);
        } else {
            clearTarget(commands, target);
        }
        lastRect = rect;

        SdlGpuRect captured{};
        const auto copyOut = [&](SdlGpuRect from) {
            if (from.width != 0u && ensureScratch(captureTexture, from.width, from.height,
                                                  SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM)) {
                captured = {0u, 0u, from.width, from.height};
                blitRegion(commands, target, from, captureTexture.texture, captured,
                           SDL_GPU_FILTER_NEAREST, SDL_GPU_LOADOP_DONT_CARE);
            }
        };
        if (capture && !capture->withOverlay)
            copyOut(rect);
        if (overlay)
            overlay->render(commands, target, swapchainWidth, swapchainHeight);
        if (capture && capture->withOverlay)
            copyOut(whole);
        if (target != swapchain)
            blitRegion(commands, target, whole, swapchain, whole, SDL_GPU_FILTER_NEAREST,
                       SDL_GPU_LOADOP_DONT_CARE);

        SDL_GPUFence *displayed = SDL_SubmitGPUCommandBufferAndAcquireFence(commands);
        if (!displayed)
            return fail("SDL_SubmitGPUCommandBufferAndAcquireFence(present): ");
        if (slot)
            slot->displayed.fence = displayed;
        else
            SDL_ReleaseGPUFence(device.handle(), displayed);

        if (capture) {
            SdlGpuCapture result;
            std::string captureError;
            if (captured.width != 0u &&
                device.downloadTexture(captureTexture.texture, captured.width, captured.height,
                                       result.rgba, captureError)) {
                result.width = captured.width;
                result.height = captured.height;
            } else {
                std::fprintf(stderr, "[gfx] capture failed: %s\n",
                             captureError.empty() ? "nothing on screen" : captureError.c_str());
                result.rgba.clear();
            }
            if (capture->done)
                capture->done(std::move(result));
        }
        return true;
    }

    // Shows the last frame again under a fresh overlay, while the game shows
    // none: paused, loading, or not started yet.
    void refreshWindow() {
        PresentationSlot *slot = nullptr;
        {
            std::lock_guard lock(presentationPool->mutex);
            if (presentationPool->closing)
                return;
            if (lastDisplayedSlot < presentationPool->slots.size()) {
                PresentationSlot &candidate = presentationPool->slots[lastDisplayedSlot];
                // Leased means a new frame is on its way into it.
                if (candidate.leased)
                    return;
                if (candidate.texture) {
                    candidate.leased = true;
                    slot = &candidate;
                }
            }
        }
        std::string error;
        const bool shown = showInWindow(slot, error);
        if (slot) {
            std::lock_guard lock(presentationPool->mutex);
            slot->leased = false;
            presentationPool->available.notify_one();
        }
        if (!shown && error != lastWindowError)
            std::fprintf(stderr, "[gfx] window refresh: %s\n", error.c_str());
        lastWindowError = shown ? std::string() : error;
    }

    // Applied at the start of a presentation, an ordered point in the GS
    // command stream, so no draw of the frame in progress sees half a change.
    // Depth is never read back, so depth targets start clean at the new size.
    void applyRequestedScale() {
        const uint32_t requested = requestedScale.exchange(0u, std::memory_order_acq_rel);
        const GsScale wanted = GsScale::fromPercent(requested);
        if (requested == 0u || !targets || wanted == scale)
            return;
        if (!flushDraws())
            return;
        std::string error;
        if (!targets->resolveAll(error)) {
            std::fprintf(stderr, "[gfx] internal resolution stays at %u%%: %s\n", scale.percent(), error.c_str());
            return;
        }
        targets->setScale(wanted);
        scale = targets->scale();
        device.prepareKnownPipelines(scale);
        activeScale.store(scale.percent(), std::memory_order_release);
        std::fprintf(stderr, "[gfx] internal resolution %u%%\n", scale.percent());
    }

    // Uploads a CPU-composed frame into the present source. Only used when the
    // frame could not be taken straight from a render target.
    bool showHostPixels(const PresentationFrame &frame) {
        if (frame.pixels.empty() || frame.width == 0u || frame.height == 0u)
            return true;
        if (!ensurePresentSource(frame.width, frame.height))
            return false;

        SDL_GPUDevice *handle = device.handle();
        if (presentUpload == nullptr || presentUploadWidth != frame.width ||
            presentUploadHeight != frame.height) {
            if (presentUpload)
                device.release(presentUpload);
            SDL_GPUTextureCreateInfo info{};
            info.type = SDL_GPU_TEXTURETYPE_2D;
            info.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
            info.width = frame.width;
            info.height = frame.height;
            info.layer_count_or_depth = 1u;
            info.num_levels = 1u;
            info.sample_count = SDL_GPU_SAMPLECOUNT_1;
            info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COLOR_TARGET;
            presentUpload = SDL_CreateGPUTexture(handle, &info);
            if (!presentUpload)
                return setError(std::string("SDL_CreateGPUTexture(present): ") + SDL_GetError());
            presentUploadWidth = frame.width;
            presentUploadHeight = frame.height;
        }

        const size_t bytes = static_cast<size_t>(frame.width) * frame.height * 4u;
        SdlGpuDevice::Staging staging;
        if (!device.beginStaging(static_cast<uint32_t>(bytes), staging))
            return setError(std::string("upload staging(present): ") + SDL_GetError());
        std::memcpy(staging.data, frame.pixels.data(), bytes);
        device.endStaging(staging);

        GpuCommands *commands = device.commands();
        GpuCommands *copy = gpu::BeginCopyPass(commands);
        SDL_GPUTextureTransferInfo source{};
        source.transfer_buffer = staging.buffer;
        source.offset = staging.offset;
        source.pixels_per_row = frame.width;
        source.rows_per_layer = frame.height;
        SDL_GPUTextureRegion destination{};
        destination.texture = presentUpload;
        destination.w = frame.width;
        destination.h = frame.height;
        destination.d = 1u;
        gpu::UploadToTexture(copy, &source, &destination, false);
        gpu::EndCopyPass(copy);
        device.releaseStaging(staging);
        if (!device.finishCommands())
            return setError(std::string("SDL_SubmitGPUCommandBuffer(present upload): ") + SDL_GetError());

        return copyToPresentSource(presentUpload, frame.width, frame.height);
    }

    // Both composition stages run on the producer; window presentation only
    // reads the completed slot and never touches mutable GS state.
    struct PresentStage {
        bool haveFrame = false;
        bool gsActive = false;
        bool native = false;
        bool download = false;
        bool dualCircuit = false;
        GsPmodeState pmode{};
        GsDisplaySetup circuit1{}, circuit2{};
        uint32_t bgcolor = 0u;
        std::vector<uint8_t> crt1;
        std::vector<uint8_t> crt2;
        PresentationFrame frame{};
        GsScale scale; // of the frame
    };

    bool acquireGpuComposition(const GSPresentationRequest &request, const GsPmodeState &pmode,
                               const GsDisplaySetup &circuit1, const GsDisplaySetup &circuit2,
                               bool halfHeightSource, GsScale factor, PresentStage &stage) {
        const char *disabled = std::getenv("DQ8_GFX_DISABLE_GPU_COMPOSE");
        const char *fromMemory = std::getenv("DQ8_GFX_PRESENT_FROM_MEMORY");
        if ((disabled && *disabled && std::strcmp(disabled, "0") != 0) ||
            (fromMemory && *fromMemory) || !gsIsColorFramePsm(circuit1.psm) ||
            !gsIsColorFramePsm(circuit2.psm))
            return false;
        GsSurface *surface1 = targets->findColorSurface(circuit1.fbp << 5u, circuit1.psm);
        GsSurface *surface2 = targets->findColorSurface(circuit2.fbp << 5u, circuit2.psm);
        std::string error;
        const auto valid = [&](GsSurface *surface) {
            return surface && targets->refreshDeferred(*surface, error) && !surface->undefined && surface->scale == factor &&
                   surface->needsUpload.empty() && surface->cpuPatches.empty();
        };
        // Mirror readCircuit's valid texture view without changing ownership or
        // importing CPU pixels. Pending transfers and aliases use its fallback.
        if (!valid(surface1) || !valid(surface2) || !device.ensureDisplayComposition())
            return false;
        const uint32_t width = factor.size(std::max(circuit1.width, circuit2.width));
        const uint32_t height = factor.size(std::max(circuit1.height, circuit2.height));
        GsDisplayUniforms uniforms{};
        uniforms.control[0] = factor.shaderCode();
        uniforms.control[1] = halfHeightSource;
        uniforms.control[2] = pmode.useFixedAlpha;
        uniforms.control[3] = pmode.blendWithBackground;
        const auto configure = [factor](uint32_t (&out)[4], const GsDisplaySetup &circuit) {
            out[0] = circuit.originX;
            out[1] = circuit.originY;
            out[2] = factor.size(circuit.width);
            out[3] = factor.size(circuit.height);
        };
        configure(uniforms.circuit1, circuit1);
        configure(uniforms.circuit2, circuit2);
        uniforms.format[0] = circuit1.psm;
        uniforms.format[1] = circuit2.psm;
        uniforms.format[2] = pmode.fixedAlpha;
        uniforms.format[3] = static_cast<uint32_t>(request.bgcolor);
        uniforms.sizes[0] = factor.size(surface1->width);
        uniforms.sizes[1] = factor.size(surface1->height);
        uniforms.sizes[2] = factor.size(surface2->width);
        uniforms.sizes[3] = factor.size(surface2->height);
        static const bool mayLend = [] {
            const char *value = std::getenv("DQ8_GFX_LEND_PICTURE");
            return !value || std::strcmp(value, "0") != 0;
        }() && (SDL_GetGPUShaderFormats(device.handle()) & SDL_GPU_SHADERFORMAT_SPIRV) != 0;
        SDL_Rect part{};
        if (mayLend && lendPictures.load(std::memory_order_relaxed) && surface1 == surface2 && device.copiesDisplay(uniforms, width, height, part) && part.x == 0 && part.y == 0) {
            if (!lendPicture(*surface1, width, height))
                return false;
            ++stats.lentPresents;
        } else if (!ensurePresentSource(width, height)) {
            return false;
        } else if (!device.composeDisplay(surface1->texture, surface2->texture, presentSource,
                                   width, height, uniforms, preparingSlot->prepared, error)) {
            setError(std::move(error));
            return false;
        }
        PresentationFrame &frame = stage.frame;
        frame.width = width;
        frame.height = height;
        frame.displayFbp = frame.sourceFbp = circuit1.fbp;
        if (!window || gsScreenshotEnabled()) {
            // The display consumer can read its immutable slot after later GS
            // work has started, without observing either live display circuit.
            stage.download = true;
            frame.mode = GSPresentationMode::HostPixels;
            frame.rowPitchBytes = width * 4u;
        } else {
            frame.mode = GSPresentationMode::BackendNative;
            frame.rowPitchBytes = 0u;
            ++stats.nativePresents;
        }
        ++stats.gpuComposedPresents;
        stage.native = true;
        stage.haveFrame = true;
        return true;
    }

    // --- small reads of the depth buffer (gs_depth_probe.h) ---

    struct DepthRead {
        SDL_GPUTransferBuffer *buffer = nullptr;
        bool sent = false;      // its answer has not been read yet
        uint64_t serial = 0u;   // of the work that has the copy
        GSDepthProbes::Place place;
        GsScale scale;
        uint32_t psm = 0u;      // of the surface
        uint32_t firstX = 0u, firstY = 0u, width = 0u, height = 0u; // in texture pixels
        uint32_t bytes = 0u;
        uint64_t picture = 0u;
    };
    // The answers take a picture or two; when all are under way, a read is
    // left out.
    std::array<DepthRead, 16u> depthReads;
    uint32_t nextDepthRead = 0u; // the oldest

    // Copies what a read of the depth buffer asks for, for later. False when it
    // is one that somebody waits for.
    bool probeDepth(const GSTransferCommand &command) {
        const GSDepthProbes::Place place{command.bitbltbuf.sbp, command.bitbltbuf.sbw, command.bitbltbuf.spsm,
                                         command.trxpos.ssax, command.trxpos.ssay,
                                         command.trxreg.rrw, command.trxreg.rrh};
        if (!gsDepthProbes().takes(place) || !gsDepthProbes().take(place))
            return false;
        answerDepthReads();
        if (!flushDraws())
            return true;
        DepthRead &read = depthReads[nextDepthRead];
        const GsSurface *const surface = targets->findDepthSurface(place.base, std::max(place.bufferWidth, 1u));
        if (read.sent || !surface || place.x + place.width > surface->width || place.y + place.height > surface->height)
            return true;

        const GsScale by = surface->scale;
        const uint32_t lastX = by.size(surface->width) - 1u, lastY = by.size(surface->height) - 1u;
        read.firstX = std::min(by.holder(place.x), lastX);
        read.firstY = std::min(by.holder(place.y), lastY);
        read.width = std::min(by.holder(place.x + place.width - 1u), lastX) - read.firstX + 1u;
        read.height = std::min(by.holder(place.y + place.height - 1u), lastY) - read.firstY + 1u;
        const uint32_t bytes = read.width * read.height * uint32_t(sizeof(float));
        if (read.bytes < bytes) {
            if (read.buffer)
                device.release(read.buffer);
            SDL_GPUTransferBufferCreateInfo info{};
            info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
            info.size = bytes;
            read.buffer = SDL_CreateGPUTransferBuffer(device.handle(), &info);
            read.bytes = read.buffer ? bytes : 0u;
            if (!read.buffer)
                return true;
        }

        GpuCommands *const copy = gpu::BeginCopyPass(device.commands());
        SDL_GPUTextureRegion source{};
        source.texture = surface->texture;
        source.x = read.firstX;
        source.y = read.firstY;
        source.w = read.width;
        source.h = read.height;
        source.d = 1u;
        SDL_GPUTextureTransferInfo destination{};
        destination.transfer_buffer = read.buffer;
        destination.pixels_per_row = read.width;
        destination.rows_per_layer = read.height;
        gpu::DownloadFromTexture(copy, &source, &destination);
        gpu::EndCopyPass(copy);

        read.sent = true;
        read.serial = device.serial();
        read.place = place;
        read.scale = by;
        read.psm = surface->psm;
        read.picture = stats.presents;
        nextDepthRead = (nextDepthRead + 1u) % depthReads.size();
        return true;
    }

    // Hands on the ones the GPU has finished.
    void answerDepthReads() {
        for (size_t i = 0u; i < depthReads.size(); ++i) {
            DepthRead &read = depthReads[(nextDepthRead + i) % depthReads.size()];
            if (!read.sent)
                continue;
            if (read.serial >= device.serial() || read.serial > device.submitter().finished())
                return; // nor have the later ones
            read.sent = false;
            const auto *const depth =
                static_cast<const float *>(SDL_MapGPUTransferBuffer(device.handle(), read.buffer, false));
            if (!depth)
                continue;
            const double most = depthMaximumForPsm(read.psm);
            std::array<uint32_t, GSDepthProbes::kMostPixels> words{};
            for (uint32_t pixel = 0u; pixel < read.place.width * read.place.height; ++pixel) {
                const uint32_t x = read.scale.holder(read.place.x + pixel % read.place.width) - read.firstX;
                const uint32_t y = read.scale.holder(read.place.y + pixel / read.place.width) - read.firstY;
                const float value = depth[std::min(y, read.height - 1u) * read.width + std::min(x, read.width - 1u)];
                words[pixel] = uint32_t(std::clamp(double(value), 0.0, 1.0) * most + 0.5);
            }
            SDL_UnmapGPUTransferBuffer(device.handle(), read.buffer);
            gsDepthProbes().answer(read.place, words, read.picture);
        }
    }

    void acquirePresentation(const GSPresentationRequest &request, PresentStage &stage) {
        PresentationFrame &frame = stage.frame;
        ++stats.presents;
        if (!flushDraws() || !device.valid())
            return;
        stage.gsActive = stats.drawCalls != previousPresentDraws ||
                         stats.transferBytes != previousPresentTransfers;
        previousPresentDraws = stats.drawCalls;
        previousPresentTransfers = stats.transferBytes;

        const GsPmodeState pmode = gsDecodePmode(request.pmode);
        const GsSmode2State smode2 = gsDecodeSmode2(request.smode2);
        const bool halfHeightSource = smode2.interlaced && smode2.frameMode;

        GsDisplaySetup circuit1 =
            gsDecodeDisplay(request.dispfb1, request.display1, pmode.enableCircuit1);
        const GsDisplaySetup circuit2 =
            gsDecodeDisplay(request.dispfb2, request.display2, pmode.enableCircuit2);
        // DQ8 shows the same buffer on both circuits a line apart and blends
        // them 50/50, which hid interlace flicker on a TV. On a progressive
        // display it only blurs, by a native line at every internal scale.
        // Reading both at one origin leaves the blend a no-op. A reduced target
        // has no line to spare: the next one is two of the GS's away.
        if ((removeLineBlend.load(std::memory_order_relaxed) || scale.reduced()) && circuit1.valid && circuit2.valid &&
            circuit1.fbp == circuit2.fbp && circuit1.psm == circuit2.psm &&
            circuit1.fbw == circuit2.fbw && circuit1.originX == circuit2.originX &&
            (circuit1.originY == circuit2.originY + 1u || circuit2.originY == circuit1.originY + 1u))
            circuit1.originY = circuit2.originY;
        if (!circuit1.valid && !circuit2.valid)
            return;
        if (circuit1.valid && circuit2.valid)
            ++stats.secondaryDisplayCircuits;

        const GsDisplaySetup &shown = circuit1.valid ? circuit1 : circuit2;
        displayKnown = true;
        displayBase = shown.fbp << 5u;
        const GsSurface *const shownSurface = targets->findColorSurface(displayBase, shown.psm);
        const GsScale factor = stage.scale = shownSurface ? shownSurface->scale : scale;
        frame.mode = GSPresentationMode::HostPixels;

        if (circuit1.valid && circuit2.valid &&
            acquireGpuComposition(request, pmode, circuit1, circuit2, halfHeightSource, factor, stage))
            return;

        // The path that makes owning the window worth it: when a single read
        // circuit is showing a buffer a render target still holds, the frame is
        // already on the GPU at full scale and goes straight to the swapchain.
        // No readback, no CPU compose, no upload.
        // Screenshots read the CPU-composed frame, which this path skips.
        if (window != nullptr && !gsScreenshotEnabled() && circuit1.valid != circuit2.valid) {
            const GsDisplaySetup &only = circuit1.valid ? circuit1 : circuit2;
            GsSurface *surface = targets->findColorSurface(only.fbp << 5u, only.psm);
            std::string error;
            if (surface != nullptr && targets->refreshDeferred(*surface, error) && !surface->undefined && surface->scale == factor &&
                surface->needsUpload.empty() && surface->cpuPatches.empty() &&
                only.originX == 0u && only.originY == 0u &&
                !halfHeightSource) {
                frame.width = factor.size(only.width);
                frame.height = factor.size(only.height);
                frame.rowPitchBytes = 0u;
                frame.displayFbp = only.fbp;
                frame.sourceFbp = only.fbp;
                frame.mode = GSPresentationMode::BackendNative;
                ++stats.nativePresents;
                copyToPresentSource(surface->texture, factor.size(surface->width),
                                    factor.size(surface->height));
                stage.native = true;
                stage.haveFrame = true;
                return;
            }
        }

        if (circuit1.valid && circuit2.valid) {
            uint32_t fbp1 = 0u, fbp2 = 0u;
            bool preferred1 = false, preferred2 = false;
            // Neither circuit takes the preferred-source override when both are
            // live; it exists to rescue a single stale DISPFB.
            readCircuit(request, circuit1, halfHeightSource, false, factor, stage.crt1, fbp1, preferred1);
            readCircuit(request, circuit2, halfHeightSource, false, factor, stage.crt2, fbp2, preferred2);

            frame.width = factor.size(std::max(circuit1.width, circuit2.width));
            frame.height = factor.size(std::max(circuit1.height, circuit2.height));
            frame.rowPitchBytes = frame.width * 4u;
            frame.displayFbp = circuit1.fbp;
            frame.sourceFbp = fbp1;
        } else {
            const GsDisplaySetup &primary = circuit1.valid ? circuit1 : circuit2;
            uint32_t sourceFbp = 0u;
            bool usedPreferred = false;
            readCircuit(request, primary, halfHeightSource, true, factor, frame.pixels,
                        sourceFbp, usedPreferred);
            frame.width = factor.size(primary.width);
            frame.height = factor.size(primary.height);
            frame.rowPitchBytes = frame.width * 4u;
            frame.displayFbp = primary.fbp;
            frame.sourceFbp = sourceFbp;
            frame.usedPreferred = usedPreferred;
        }

        stage.pmode = pmode;
        stage.circuit1 = circuit1;
        stage.circuit2 = circuit2;
        stage.bgcolor = request.bgcolor;
        stage.dualCircuit = circuit1.valid && circuit2.valid;
        stage.haveFrame = true;
    }

    void updatePerformanceTitle(bool gsActive) {
        static const bool enabled = [] {
            const char *value = std::getenv("DQ8_GFX_SHOW_FPS");
            return value && std::strcmp(value, "0") != 0;
        }();
        if (!enabled || !window)
            return;
        const auto now = std::chrono::steady_clock::now();
        if (titleSampleStart == std::chrono::steady_clock::time_point{}) {
            titleSampleStart = now;
            titleCompletedStart = completedRenderCounter ? completedRenderCounter() : 0u;
            return;
        }
        ++titlePresents;
        titleActiveFrames += gsActive ? 1u : 0u;
        const double seconds = std::chrono::duration<double>(now - titleSampleStart).count();
        if (seconds < 2.0)
            return;
        char title[128];
        double renders = -1.0;
        if (completedRenderCounter) {
            const uint64_t completed = completedRenderCounter();
            renders = completed >= titleCompletedStart
                ? (completed - titleCompletedStart) / seconds : 0.0;
            std::snprintf(title, sizeof(title), "DQ8Recomp | %.1f render FPS | SDL GPU %.1f presents/s",
                          renders, titlePresents / seconds);
            titleCompletedStart = completed;
        } else {
            std::snprintf(title, sizeof(title), "DQ8Recomp | SDL GPU: %.1f presents/s (%.1f active/s)",
                          titlePresents / seconds, titleActiveFrames / seconds);
        }
        SDL_SetWindowTitle(window, title);
        if (renders >= 0.0) {
            std::fprintf(stderr, "[present] %.2f fps, %.2f GS-active/s, %.2f renders/s over %.3f s\n",
                         titlePresents / seconds, titleActiveFrames / seconds, renders, seconds);
        } else {
            std::fprintf(stderr, "[present] %.2f fps, %.2f GS-active/s over %.3f s\n",
                         titlePresents / seconds, titleActiveFrames / seconds, seconds);
        }
        titleSampleStart = now;
        titlePresents = titleActiveFrames = 0u;
    }

    void capturePresentedFrame(const PresentationSlot &slot, uint64_t tick) {
        static const char *path = std::getenv("DQ8_GFX_NATIVE_CAPTURE");
        static const bool series = std::getenv("DQ8_GFX_NATIVE_CAPTURE_SERIES") != nullptr;
        if (!path || !*path || (nativeCaptureAttempted && !series) || !slot.texture)
            return;
        const std::string trigger = std::string(path) + ".trigger";
        FILE *request = std::fopen(trigger.c_str(), "rb");
        if (!request)
            return;
        std::fclose(request);
        nativeCaptureAttempted = true;
        std::string output = path;
        if (series) {
            // Consume each request before readback so it cannot capture every frame.
            if (std::remove(trigger.c_str()) != 0)
                return;
            output += "." + std::to_string(++nativeCaptureNumber) + ".bmp";
        }

        // Read the leased snapshot that was actually displayed, after submission.
        // A one-shot request keeps readback stalls outside steady FPS measurements.
        std::vector<uint8_t> pixels;
        std::string error;
        if (downloadPicture(slot, pixels, error)) {
            std::unique_ptr<SDL_Surface, decltype(&SDL_DestroySurface)> surface(
                SDL_CreateSurfaceFrom(slot.width, slot.height, SDL_PIXELFORMAT_RGBA32,
                                      pixels.data(), slot.width * 4u), SDL_DestroySurface);
            if (surface && SDL_SaveBMP(surface.get(), output.c_str())) {
                std::fprintf(stderr, "[native-capture] %s %ux%u tick=%llu completed=%llu\n",
                             output.c_str(), slot.width, slot.height,
                             static_cast<unsigned long long>(tick),
                             static_cast<unsigned long long>(completedRenderCounter ? completedRenderCounter() : 0u));
                return;
            }
            error = SDL_GetError();
        }
        std::fprintf(stderr, "[native-capture] failed: %s\n", error.c_str());
    }

    void finishPresentation(PresentStage &stage) {
        PresentationFrame &frame = stage.frame;
        if (!stage.haveFrame || stage.native)
            return;

        if (stage.dualCircuit) {
            const GsPmodeState &pmode = stage.pmode;
            const GsDisplaySetup &circuit1 = stage.circuit1;
            const GsDisplaySetup &circuit2 = stage.circuit2;
            const GsScale factor = stage.scale;

            // Background, then circuit 2, then circuit 1 blended over the top.
            const uint8_t background[3] = {static_cast<uint8_t>(stage.bgcolor),
                                           static_cast<uint8_t>(stage.bgcolor >> 8u),
                                           static_cast<uint8_t>(stage.bgcolor >> 16u)};
            frame.pixels.assign(static_cast<size_t>(frame.rowPitchBytes) * frame.height, 0u);
            for (uint32_t y = 0u; y < frame.height; ++y) {
                uint8_t *row = frame.pixels.data() + static_cast<size_t>(y) * frame.rowPitchBytes;
                for (uint32_t x = 0u; x < frame.width; ++x) {
                    row[x * 4u] = background[0];
                    row[x * 4u + 1u] = background[1];
                    row[x * 4u + 2u] = background[2];
                    row[x * 4u + 3u] = pmode.fixedAlpha;
                }
            }

            const uint32_t width2 = factor.size(circuit2.width);
            const uint32_t height2 = factor.size(circuit2.height);
            if (!pmode.blendWithBackground) {
                for (uint32_t y = 0u; y < std::min(height2, frame.height); ++y) {
                    std::memcpy(frame.pixels.data() + static_cast<size_t>(y) * frame.rowPitchBytes,
                                stage.crt2.data() + static_cast<size_t>(y) * width2 * 4u,
                                std::min(width2, frame.width) * 4u);
                }
            }

            const uint32_t width1 = factor.size(circuit1.width);
            const uint32_t height1 = factor.size(circuit1.height);
            for (uint32_t y = 0u; y < std::min(height1, frame.height); ++y) {
                const uint8_t *source = stage.crt1.data() + static_cast<size_t>(y) * width1 * 4u;
                uint8_t *destination = frame.pixels.data() +
                                       static_cast<size_t>(y) * frame.rowPitchBytes;
                for (uint32_t x = 0u; x < std::min(width1, frame.width); ++x) {
                    // MMOD picks ALP over circuit 1's own alpha; the doubling
                    // is the GS's /128 alpha convention again.
                    const uint32_t blendFactor =
                        pmode.useFixedAlpha
                            ? pmode.fixedAlpha
                            : std::min<uint32_t>(255u, static_cast<uint32_t>(source[x * 4u + 3u]) * 2u);
                    for (int channel = 0; channel < 3; ++channel) {
                        destination[x * 4u + channel] = blendCircuitChannel(
                            source[x * 4u + channel], destination[x * 4u + channel], blendFactor);
                    }
                    if (!pmode.alphaFromCircuit2)
                        destination[x * 4u + 3u] = source[x * 4u + 3u];
                }
            }
        }

        // The screen has no alpha channel; everything above needed it live.
        for (size_t offset = 3u; offset < frame.pixels.size(); offset += 4u)
            frame.pixels[offset] = 0xffu;

        // Composed on the CPU, but this backend still owns the window, so it
        // shows the frame itself rather than handing it back.
        if (window != nullptr) {
            ++stats.composedPresents;
            showHostPixels(frame);
            // Normally the pixels are dead once shown. While screenshots are on
            // the runtime wants them too, and it is this path -- not the native
            // one -- that it latches from.
            if (!gsScreenshotEnabled()) {
                frame.pixels.clear();
                frame.rowPitchBytes = 0u;
                frame.mode = GSPresentationMode::BackendNative;
            }
        }
    }

    bool pumpEvents() {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT ||
                event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED)
                windowCloseRequested = true;
            if (overlay && overlay->handleEvent(event))
                continue;
            // Hotplug always reaches the pad; input only while the game has it.
            const bool hotplug = event.type == SDL_EVENT_GAMEPAD_ADDED ||
                                 event.type == SDL_EVENT_GAMEPAD_REMOVED;
            if (hotplug || !overlay || !overlay->capturesInput())
                pad.handleEvent(event);
        }
        const bool captured = overlay && overlay->capturesInput();
        if (overlayCaptured && !captured)
            pad.suppressHeld();
        overlayCaptured = captured;
        pad.poll(SDL_GetKeyboardState(nullptr), SDL_GetKeyboardFocus() == window && !captured);
        // Only once the game has stopped presenting: between its own frames a
        // refresh would double the presents and could hold the next one up.
        const auto now = std::chrono::steady_clock::now();
        if (overlay && overlay->wantsFrames() && now - lastGameFrame >= std::chrono::milliseconds(50) &&
            now - lastShown >= std::chrono::milliseconds(15))
            refreshWindow();
        return !windowCloseRequested;
    }

    bool createDummyTexture() {
        SDL_GPUTextureCreateInfo info{};
        info.type = SDL_GPU_TEXTURETYPE_2D;
        info.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        info.width = 1u;
        info.height = 1u;
        info.layer_count_or_depth = 1u;
        info.num_levels = 1u;
        info.sample_count = SDL_GPU_SAMPLECOUNT_1;
        info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
        dummyTexture = SDL_CreateGPUTexture(device.handle(), &info);
        if (!dummyTexture)
            return setError(std::string("SDL_CreateGPUTexture(placeholder): ") + SDL_GetError());
        return true;
    }
};

SdlGpuBackend::SdlGpuBackend() : m_impl(std::make_unique<Impl>()) {}

SdlGpuBackend::~SdlGpuBackend() {
    CancelPreparedPresentations();
    if (m_impl->device.valid()) {
        gsDepthProbes().serve(false);
        gsDepthProbes().forget();
        for (const auto &read : m_impl->depthReads)
            if (read.buffer) m_impl->device.release(read.buffer);
        m_impl->device.submitCommands();
        for (auto &slot : m_impl->presentationPool->slots) {
            for (auto *fence : {&slot.prepared, &slot.displayed})
                m_impl->device.submitter().settle(*fence);
            m_impl->returnPicture(slot);
            if (slot.texture) m_impl->device.release(slot.texture);
            slot.texture = nullptr;
        }
        m_impl->textures.reset();
        m_impl->targets.reset();
        m_impl->releaseVertexBuffer();
        if (m_impl->dummyTexture)
            m_impl->device.release(m_impl->dummyTexture);
        for (const auto &spare : m_impl->spareTargets)
            m_impl->device.release(spare.texture);
        m_impl->spareTargets.clear();
        for (const auto &feedback : m_impl->feedbackTextures)
            m_impl->device.release(feedback.texture);
        if (m_impl->presentUpload)
            m_impl->device.release(m_impl->presentUpload);
        for (auto *scratch : {&m_impl->sharpTexture, &m_impl->compositeTexture, &m_impl->captureTexture})
            m_impl->releaseScratch(*scratch);
        if (m_impl->window) {
            SDL_ReleaseWindowFromGPUDevice(m_impl->device.handle(), m_impl->window);
            SDL_DestroyWindow(m_impl->window);
            m_impl->window = nullptr;
        }
    }
    m_impl->device.destroy();
}

void SdlGpuBackend::Initialize(uint8_t *vram, uint32_t vramSize) {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    m_impl->vram.attach(vram, vramSize);
    m_impl->transferCommand = {};
    m_impl->patchingHostWrite = false;
    m_impl->blockWrite = false;
    m_impl->blockPayload.clear();
    m_impl->transfer = std::make_unique<GsTransferEngine>(m_impl->vram);
    m_impl->transfer->allowHolding(std::getenv("DQ8_GFX_WRITE_UPLOADS") == nullptr);
    m_impl->transfer->setResolveHook([impl = m_impl.get()](const GsPageSet &pages) {
        const GSTransferCommand &command = impl->transferCommand;
        const GSBitBltBuf &blt = command.bitbltbuf;
        if (command.direction != 2u || blt.spsm == blt.dpsm) {
            impl->settleFor(pages, blt.spsm);
            return;
        }
        // A local copy also asks for the pages it writes, and there only for
        // the bytes of its other format. DQ8 puts the faces of a conversation
        // together in the top bytes of the picture it draws: no reason to
        // fetch the picture.
        GsPageSet read, written;
        gsMarkPages(read, blt.sbp, std::max<uint32_t>(blt.sbw, 1u), blt.spsm, command.trxreg.rrw,
                    command.trxreg.rrh, command.trxpos.ssax, command.trxpos.ssay);
        gsMarkPages(written, blt.dbp, std::max<uint32_t>(blt.dbw, 1u), blt.dpsm, command.trxreg.rrw,
                    command.trxreg.rrh, command.trxpos.dsax, command.trxpos.dsay);
        impl->settleFor(read, blt.spsm);
        impl->settleFor(written, blt.dpsm);
    });
    m_impl->transfer->setInvalidateHook([impl = m_impl.get()](const GsPageSet &pages) {
        impl->invalidatePages(pages, impl->transferCommand.bitbltbuf.dpsm);
    });
    if (!m_impl->targets)
        m_impl->targets = std::make_unique<GsTargetCache>(m_impl->device, m_impl->vram);
    if (!m_impl->textures)
        m_impl->textures = std::make_unique<GsTextureCache>(m_impl->device, m_impl->vram,
                                                            *m_impl->targets);
    gsDepthProbes().serve(m_impl->device.valid() && m_impl->device.depthFormat() == SDL_GPU_TEXTUREFORMAT_D32_FLOAT);
    m_impl->targets->setScale(m_impl->scale);
    m_impl->unfilled = nullptr;
    m_impl->targets->reset();
    m_impl->textures->reset();
}

void SdlGpuBackend::Reset() {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    m_impl->clearBatches();
    m_impl->clearVertices();
    m_impl->transferCommand = {};
    m_impl->patchingHostWrite = false;
    m_impl->blockWrite = false;
    m_impl->blockPayload.clear();
    if (m_impl->vram.attached())
        m_impl->vram.settleAll();
    if (m_impl->transfer)
        m_impl->transfer->reset();
    if (m_impl->textures)
        m_impl->textures->reset();
    m_impl->unfilled = nullptr;
    if (m_impl->targets)
        m_impl->targets->reset();
}

void SdlGpuBackend::Submit(const GSPrimitiveBatch &batch) {
    std::lock_guard lock(m_impl->mutex);
    Impl::ScopedTimer timer(m_impl->backendNanos);
    m_impl->submit(batch);
}

void SdlGpuBackend::SubmitMany(const GSPrimitiveBatch *const *batches, size_t count) {
    std::lock_guard lock(m_impl->mutex);
    Impl::ScopedTimer timer(m_impl->backendNanos);
    for (size_t i = 0; i < count; ++i)
        m_impl->submit(*batches[i]);
}

void SdlGpuBackend::SubmitRun(const GSDrawState &state, const GSRunPrimitives &primitives) {
    std::lock_guard lock(m_impl->mutex);
    Impl::ScopedTimer timer(m_impl->backendNanos);
    m_impl->submitRun(state, primitives);
}

void SdlGpuBackend::BeginTransfer(const GSTransferCommand &command) {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    if (!m_impl->transfer)
        return;
    Impl::ScopedTimer timer(m_impl->backendNanos);
    ++m_impl->stats.transfersBegun;
    m_impl->noteTransferInterrupted();
    if (command.direction == 1u && m_impl->probeDepth(command))
        return;
    if (command.direction == 2u) {
        GsPageSet sourcePages;
        gsMarkPages(sourcePages, command.bitbltbuf.sbp,
                    std::max<uint32_t>(command.bitbltbuf.sbw, 1u), command.bitbltbuf.spsm,
                    command.trxreg.rrw, command.trxreg.rrh,
                    command.trxpos.ssax, command.trxpos.ssay);
        GsPageSet pages = sourcePages;
        gsMarkPages(pages, command.bitbltbuf.dbp,
                    std::max<uint32_t>(command.bitbltbuf.dbw, 1u), command.bitbltbuf.dpsm,
                    command.trxreg.rrw, command.trxreg.rrh,
                    command.trxpos.dsax, command.trxpos.dsay);
        if (!m_impl->flushDrawsUsing(pages)) return;
        if (m_impl->gpuLocalCopy(command)) {
            m_impl->transferCommand = command;
            return;
        }
    }
    if (command.direction == 0u || command.direction == 2u) {
        GsPageSet pages;
        gsMarkPages(pages, command.bitbltbuf.dbp,
                    std::max<uint32_t>(command.bitbltbuf.dbw, 1u),
                    command.bitbltbuf.dpsm,
                    command.trxreg.rrw, command.trxreg.rrh,
                    command.trxpos.dsax, command.trxpos.dsay);
        if ((m_impl->pendingSurfacePages & pages).any())
            ++m_impl->stats.transferFlushes;
        if (!m_impl->flushDrawsUsing(pages, command.direction == 0u ? gsByteLanes(command.bitbltbuf.dpsm)
                                                                    : kGsAllBytes)) return;
        m_impl->blockWrite = command.direction == 0u &&
            m_impl->targets->canPatchHostBlocks(pages, command.bitbltbuf.dpsm, command.bitbltbuf.dbp,
                                                command.bitbltbuf.dbw, Impl::writtenRegion(command));
        if (!m_impl->blockWrite &&
            (command.direction != 0u || command.bitbltbuf.dpsm != GS_PSM_CT32 ||
             !m_impl->targets->canPatchHostWrite(pages))) {
            GsPageSet covered;
            gsMarkCoveredPages(covered, command.bitbltbuf.dbp,
                               std::max<uint32_t>(command.bitbltbuf.dbw, 1u),
                               command.bitbltbuf.dpsm, command.trxreg.rrw, command.trxreg.rrh,
                               command.trxpos.dsax, command.trxpos.dsay);
            if (!m_impl->settleFor(pages, command.bitbltbuf.dpsm, true, covered)) return;
            m_impl->coveredTransferOpen = command.direction == 0u && covered.any();
        }
    }
    m_impl->transferCommand = command;
    m_impl->transfer->begin(command);
    if (const auto changed = m_impl->vram.held().copiedTo(); changed && m_impl->textures)
        m_impl->textures->nameHeld(*changed);
}

void SdlGpuBackend::UploadImage(const uint8_t *data, uint32_t sizeBytes) {
    upload(data, sizeBytes, {});
}

void SdlGpuBackend::UploadImageOwned(std::vector<uint8_t> &bytes) {
    upload(bytes.data(), static_cast<uint32_t>(bytes.size()), {.vector = &bytes});
}

void SdlGpuBackend::UploadImageKept(const GSKeptBytes &bytes) {
    upload(bytes.data, bytes.size, {.kept = &bytes});
}

void SdlGpuBackend::upload(const uint8_t *data, uint32_t sizeBytes, const GsPayloadOwner &owner) {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    Impl::ScopedTimer timer(m_impl->backendNanos);
    m_impl->stats.transferBytes += sizeBytes;
    if (!m_impl->transfer) return;
    if (m_impl->blockWrite) {
        if (data && sizeBytes != 0u)
            m_impl->receiveBlockWrite(data, sizeBytes);
        return;
    }
    const auto before = m_impl->transfer->snapshot();
    const auto &command = m_impl->transferCommand;
    GsPageSet pages;
    if (before.direction == 0u && before.totalPixels != 0u &&
        command.bitbltbuf.dpsm == GS_PSM_CT32 && data && sizeBytes != 0u) {
        gsMarkPages(pages, command.bitbltbuf.dbp,
                    std::max<uint32_t>(command.bitbltbuf.dbw, 1u), GS_PSM_CT32,
                    command.trxreg.rrw, command.trxreg.rrh,
                    command.trxpos.dsax, command.trxpos.dsay);
        // Draws can occur between IMAGE fragments, so recheck ownership at
        // each payload before any CPU bytes change.
        if (!m_impl->flushDrawsUsing(pages)) return;
        m_impl->patchingHostWrite = m_impl->targets->canPatchHostWrite(pages);
        GsPageSet covered;
        gsMarkCoveredPages(covered, command.bitbltbuf.dbp,
                           std::max<uint32_t>(command.bitbltbuf.dbw, 1u), GS_PSM_CT32,
                           command.trxreg.rrw, command.trxreg.rrh,
                           command.trxpos.dsax, command.trxpos.dsay);
        if (!m_impl->patchingHostWrite) {
            if (!m_impl->settleFor(pages, GS_PSM_CT32, true, covered)) return;
            m_impl->coveredTransferOpen = m_impl->coveredTransferOpen || covered.any();
        }
    }
    m_impl->transfer->upload(data, sizeBytes, owner);
    if (m_impl->textures && data && sizeBytes != 0u)
        m_impl->textures->nameUpload(command, before, m_impl->transfer->snapshot(), data, sizeBytes, owner.kept);
    if (m_impl->coveredTransferOpen) {
        const auto state = m_impl->transfer->snapshot();
        m_impl->coveredTransferOpen = state.direction == 0u && state.copiedPixels < state.totalPixels;
    }
    if (m_impl->patchingHostWrite) {
        const auto after = m_impl->transfer->snapshot();
        // Pages written whole, with nothing drawn since the first fragment,
        // belong to local memory again: the targets that own them are what an
        // earlier picture left there, and textures read back out of those
        // would lose the name they came with.
        if (before.copiedPixels == 0u)
            m_impl->hostWriteStart = m_impl->primitivesSubmitted;
        GsPageSet whole;
        if (after.copiedPixels == before.totalPixels && m_impl->hostWriteStart == m_impl->primitivesSubmitted)
            gsMarkCoveredPages(whole, command.bitbltbuf.dbp, std::max<uint32_t>(command.bitbltbuf.dbw, 1u),
                               GS_PSM_CT32, command.trxreg.rrw, command.trxreg.rrh,
                               command.trxpos.dsax, command.trxpos.dsay);
        if (after.copiedPixels > before.copiedPixels)
            m_impl->targets->patchHostWrite(pages, whole, command.bitbltbuf.dbp,
                std::max<uint32_t>(command.bitbltbuf.dbw, 1u),
                command.trxpos.dsax, command.trxpos.dsay, command.trxreg.rrw,
                before.copiedPixels, after.copiedPixels);
        m_impl->patchingHostWrite = false;
    }
}

void SdlGpuBackend::Flush() {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    m_impl->flushDraws();
}

void SdlGpuBackend::TextureFlush() {
    // The texture cache is keyed on local-memory ranges and invalidated by the
    // transfers that write them, so an explicit TEXFLUSH has nothing to do.
}

void SdlGpuBackend::Sync(GSSyncReason reason) {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    switch (reason) {
    case GSSyncReason::LocalToHost:
    case GSSyncReason::DebugReadback:
    case GSSyncReason::Reset:
        m_impl->settleAll();
        break;
    case GSSyncReason::Finish:
    case GSSyncReason::Presentation:
    default:
        m_impl->flushDraws();
        break;
    }
}

PresentationFrame SdlGpuBackend::Present(const GSPresentationRequest &request) {
    return DisplayPreparedPresentation(PreparePresentation(request));
}

GSPresentationTicket SdlGpuBackend::PreparePresentation(const GSPresentationRequest &request) {
    auto prepared = m_impl->leasePresentation();
    prepared->sourceVsyncTick = request.vsyncTick;
    auto &slot = prepared->pool->slots[prepared->slot];
    Impl::PresentStage stage;
    {
        std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
        Impl::ScopedTimer timer(m_impl->backendNanos);
        m_impl->retirePresentationFences(slot);
        m_impl->preparingSlot = &slot;
        struct ClearPreparingSlot {
            Impl &impl;
            ~ClearPreparingSlot() { impl.preparingSlot = nullptr; }
        } clearPreparingSlot{*m_impl};
        m_impl->presentSource = slot.texture;
        m_impl->presentSourceWidth = slot.width;
        m_impl->presentSourceHeight = slot.height;
        m_impl->reportStats();
        m_impl->lastError.clear();
        m_impl->finishBlockWrite();
        m_impl->answerDepthReads();
        m_impl->applyRequestedScale();
        m_impl->acquirePresentation(request, stage);
        m_impl->finishPresentation(stage);
        // Whatever the presentation itself did not submit; a frame's work
        // never waits for the next one.
        if (m_impl->device.valid() && !m_impl->device.submitCommands())
            m_impl->setError(std::string("SDL_SubmitGPUCommandBuffer(frame): ") + SDL_GetError());
        m_impl->device.keepPipelines();
        if (m_impl->textures && m_impl->batches.empty())
            m_impl->textures->endFrame();
        if (!m_impl->lastError.empty())
            throw std::runtime_error(m_impl->lastError);
    }
    prepared->haveFrame = stage.haveFrame;
    prepared->gsActive = stage.gsActive;
    prepared->download = stage.download;
    prepared->frame = std::move(stage.frame);
    return prepared;
}

PresentationFrame SdlGpuBackend::DisplayPreparedPresentation(const GSPresentationTicket &ticket) {
    const auto *prepared = dynamic_cast<const Impl::PreparedFrame *>(ticket.get());
    if (!prepared || prepared->pool != m_impl->presentationPool)
        throw std::invalid_argument("SDL GPU presentation ticket belongs to another backend");
    Impl::DisplayTimer timer(m_impl->displayNanos);
    {
        std::lock_guard lock(prepared->pool->mutex);
        if (prepared->pool->closing)
            throw std::runtime_error("SDL GPU presentation cancelled");
    }
    auto &slot = prepared->pool->slots[prepared->slot];
    if (prepared->haveFrame && m_impl->window != nullptr) {
        if (!m_impl->device.submitter().wait(slot.prepared))
            throw std::runtime_error(std::string("SDL_WaitForGPUFences(snapshot): ") + SDL_GetError());
        std::string error;
        const auto start = std::chrono::steady_clock::now();
        if (!m_impl->showInWindow(&slot, error))
            throw std::runtime_error(error);
        gpuSubmissionTimes().shown.fetch_add(1u, std::memory_order_relaxed);
        gpuSubmissionTimes().showing.fetch_add(nanosSince(start), std::memory_order_relaxed);
        m_impl->lastDisplayedSlot = prepared->slot;
        m_impl->lastGameFrame = m_impl->lastShown;
        m_impl->updatePerformanceTitle(prepared->gsActive);
    }
    PresentationFrame frame = prepared->frame;
    if (prepared->download) {
        std::string error;
        if (!m_impl->downloadPicture(slot, frame.pixels, error))
            throw std::runtime_error(error);
    }
    if (prepared->haveFrame)
        m_impl->capturePresentedFrame(slot, prepared->sourceVsyncTick);
    return frame;
}

void SdlGpuBackend::settleForExit() {
    settleGpuForExit(m_impl->device.handle());
}

void SdlGpuBackend::CancelPreparedPresentations() noexcept {
    std::lock_guard lock(m_impl->presentationPool->mutex);
    m_impl->presentationPool->closing = true;
    m_impl->presentationPool->available.notify_all();
}

bool SdlGpuBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba) {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    if (!m_impl->device.valid() || !gsIsColorFramePsm(context.frame.psm))
        return false;
    if (!m_impl->flushDraws())
        return false;

    std::string error;
    GsSurface *surface = m_impl->targets->acquire(
        context.frame.fbp << 5u, context.frame.fbw, context.frame.psm, false,
        static_cast<uint32_t>(context.scissor.x1) + 1u,
        static_cast<uint32_t>(context.scissor.y1) + 1u, error);
    if (!surface || !m_impl->targets->prepareColorView(*surface, error)) {
        m_impl->setError(std::move(error));
        return false;
    }
    return m_impl->clearSurface(*surface,
                                static_cast<float>(rgba & 0xffu) / 255.0f,
                                static_cast<float>((rgba >> 8u) & 0xffu) / 255.0f,
                                static_cast<float>((rgba >> 16u) & 0xffu) / 255.0f,
                                static_cast<float>((rgba >> 24u) & 0xffu) / 255.0f);
}

uint32_t SdlGpuBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    if (!m_impl->transfer)
        return 0u;
    return m_impl->transfer->consumeLocalToHost(dst, maxBytes);
}

uint32_t SdlGpuBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw,
                                 uint32_t x, uint32_t y) const {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    GsPageSet pages;
    gsMarkPages(pages, base, bw, psm, x + 1u, y + 1u);
    m_impl->finishBlockWrite();
    m_impl->settleFor(pages, psm);
    m_impl->vram.settle(pages);
    return m_impl->vram.read(psm, base, bw, x, y);
}

void SdlGpuBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw,
                              uint32_t x, uint32_t y, uint32_t value) {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    GsPageSet pages;
    gsMarkPages(pages, base, bw, psm, x + 1u, y + 1u);
    m_impl->finishBlockWrite();
    m_impl->settleFor(pages, psm, true);
    m_impl->vram.settle(pages);
    m_impl->vram.write(psm, base, bw, x, y, value);
    m_impl->invalidatePages(pages, psm);
}

void SdlGpuBackend::SnapshotVram(std::vector<uint8_t> &out) const {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    m_impl->settleAll();
    m_impl->vram.settleAll();
    out.assign(m_impl->vram.data(), m_impl->vram.data() + m_impl->vram.size());
}

GSTransferSnapshot SdlGpuBackend::GetTransferSnapshot() const {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    if (!m_impl->transfer)
        return {};
    return m_impl->transfer->snapshot();
}

void SdlGpuBackend::setCompletedRenderCounter(CompletedRenderCounter counter) {
    m_impl->completedRenderCounter = counter;
    m_impl->titleSampleStart = {};
    m_impl->titlePresents = m_impl->titleActiveFrames = 0u;
}

void SdlGpuBackend::setResolutionPercent(uint32_t percent) {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    m_impl->flushDraws();
    std::string error;
    m_impl->scale = GsScale::fromPercent(percent);
    if (m_impl->targets) {
        m_impl->targets->resolveAll(error);
        m_impl->targets->setScale(m_impl->scale);
    }
    if (m_impl->device.valid())
        m_impl->device.prepareKnownPipelines(m_impl->scale);
    m_impl->activeScale.store(m_impl->scale.percent(), std::memory_order_release);
}

uint32_t SdlGpuBackend::resolutionPercent() const {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    return m_impl->scale.percent();
}

void SdlGpuBackend::requestResolutionPercent(uint32_t percent) {
    m_impl->requestedScale.store(std::max(percent, 1u), std::memory_order_release);
}

uint32_t SdlGpuBackend::activeResolutionPercent() const {
    return m_impl->activeScale.load(std::memory_order_acquire);
}

void SdlGpuBackend::setGameWidescreenQuery(GameWidescreenQuery query) {
    m_impl->widescreenQuery = query;
}

int SdlGpuBackend::gameWidescreen() const {
    return m_impl->gameWidescreen();
}

void SdlGpuBackend::setOverlay(SdlGpuOverlay *overlay) {
    m_impl->overlay = overlay;
    m_impl->overlayCaptured = false;
}

void SdlGpuBackend::setDisplayOptions(const SdlGpuDisplayOptions &options) {
    m_impl->displayOptions = options;
    m_impl->removeLineBlend.store(options.removeLineBlend, std::memory_order_relaxed);
    m_impl->lendPictures.store(options.filter == SdlGpuFilter::Sharp, std::memory_order_relaxed);
}

const SdlGpuDisplayOptions &SdlGpuBackend::displayOptions() const {
    return m_impl->displayOptions;
}

bool SdlGpuBackend::supportsPresentMode(SDL_GPUPresentMode mode) const {
    return m_impl->window &&
           SDL_WindowSupportsGPUPresentMode(m_impl->device.handle(), m_impl->window, mode);
}

SDL_Window *SdlGpuBackend::window() const {
    return m_impl->window;
}

SDL_GPUDevice *SdlGpuBackend::gpuDevice() const {
    return m_impl->device.handle();
}

SDL_GPUTextureFormat SdlGpuBackend::windowTextureFormat() const {
    return m_impl->window ? SDL_GetGPUSwapchainTextureFormat(m_impl->device.handle(), m_impl->window)
                          : SDL_GPU_TEXTUREFORMAT_INVALID;
}

SdlPadInput &SdlGpuBackend::padInput() {
    return m_impl->pad;
}

SdlGpuRect SdlGpuBackend::displayRect() const {
    return m_impl->lastRect;
}

void SdlGpuBackend::requestCapture(bool withOverlay, SdlGpuCaptureCallback done) {
    m_impl->captureRequests.push_back({withOverlay, std::move(done)});
}

bool SdlGpuBackend::openWindow(const char *title, uint32_t width, uint32_t height,
                               std::string &error) {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    if (!m_impl->device.valid()) {
        error = "SDL GPU device is not available";
        return false;
    }
    if (m_impl->window != nullptr)
        return true;

    if (width == 0u || height == 0u) {
        // 4:3, at the largest whole multiple of the GS height that leaves
        // room on the desktop.
        SDL_Rect usable{0, 0, 1280, 960};
        SDL_GetDisplayUsableBounds(SDL_GetPrimaryDisplay(), &usable);
        const uint32_t multiple = std::max<uint32_t>(
            1u, static_cast<uint32_t>(usable.h * 0.85 / 448.0));
        height = 448u * multiple;
        width = height * 4u / 3u;
    }
    // High pixel density: on a scaled desktop the swapchain is then as many
    // pixels as the window covers, rather than its logical size stretched by
    // the compositor, which would shrink a high internal resolution and blur
    // what is left.
    m_impl->window = SDL_CreateWindow(title, static_cast<int>(width), static_cast<int>(height),
                                      SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!m_impl->window) {
        error = std::string("SDL_CreateWindow: ") + SDL_GetError();
        return false;
    }
    setWindowIcon(m_impl->window);
    // Handhelds (PS2X_FULLSCREEN=1, as the software window uses): the whole
    // screen from the start.
    if (const char *full = std::getenv("PS2X_FULLSCREEN"); full && full[0] == '1')
        SDL_SetWindowFullscreen(m_impl->window, true);
    if (!SDL_ClaimWindowForGPUDevice(m_impl->device.handle(), m_impl->window)) {
        error = std::string("SDL_ClaimWindowForGPUDevice: ") + SDL_GetError();
        SDL_DestroyWindow(m_impl->window);
        m_impl->window = nullptr;
        return false;
    }
    SDL_ShowWindow(m_impl->window);
    SDL_RaiseWindow(m_impl->window);
    std::string inputError;
    if (!m_impl->pad.initialize(inputError))
        std::fprintf(stderr, "[pad] %s; keyboard remains available\n", inputError.c_str());
    return true;
}

bool SdlGpuBackend::hasWindow() const {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    return m_impl->window != nullptr;
}

// Window thread only, like everything the window and pad touch, so neither
// takes the backend lock: the overlay calls back into the backend from here.
bool SdlGpuBackend::pumpEvents() {
    if (!m_impl->window)
        return true;
    return m_impl->pumpEvents();
}

void SdlGpuBackend::hostPadState(uint32_t &held, uint32_t &pressed, uint32_t &sticks) const {
    m_impl->pad.read(held, pressed, sticks);
}

bool SdlGpuBackend::deviceReady() const {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    return m_impl->device.valid();
}

std::string SdlGpuBackend::driverName() const {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    return m_impl->device.driverName();
}

std::string SdlGpuBackend::videoDriverName() const {
    const char *driver = SDL_GetCurrentVideoDriver();
    return driver != nullptr ? driver : "none";
}

std::string SdlGpuBackend::lastError() const {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    return m_impl->lastError;
}

SdlGpuStats SdlGpuBackend::stats() const {
    std::lock_guard lock(m_impl->mutex);
    SdlGpuStats result = m_impl->stats;
    if (m_impl->targets) {
        const GsTargetCacheStats &cache = m_impl->targets->stats();
        result.colorResolves = cache.colorResolves;
        result.colorRefreshes = cache.colorRefreshes;
        result.resolvedPixels = cache.resolvedPixels;
        result.refreshedPixels = cache.refreshedPixels;
        result.surfacesCreated = cache.surfacesCreated;
    }
    if (m_impl->textures) {
        const GsTextureCacheStats &cache = m_impl->textures->stats();
        result.textureLookups = cache.lookups;
        result.textureHits = cache.hits;
        result.textureBuilds = cache.builds;
        result.textureInvalidations = cache.invalidations;
        result.textureEvictions = cache.evictions;
        result.texelsExpanded = cache.texelsExpanded;
        result.texturePartialUpdates = cache.partialUpdates;
        result.texelsUpdated = cache.texelsUpdated;
        result.textureContentHits = cache.contentHits;
        result.texturesNamedByUpload = cache.namedByUpload;
        result.textureWholeReads = cache.wholeReads;
        result.texelsUploaded = cache.texelsUploaded;
        result.texturesFromRenderTargets = cache.renderTargetSources;
    }
    const GsHeldWriteStats &uploads = m_impl->vram.held().stats();
    result.heldUploadBytes = uploads.heldBytes;
    result.landedUploadBytes = uploads.landedBytes + uploads.partBytes;
    result.droppedUploadBytes = uploads.droppedBytes;
    result.pipelinesCreated = m_impl->device.pipelineCount();
    return result;
}

void SdlGpuBackend::resetStats() {
    std::lock_guard lock(m_impl->mutex);
    m_impl->repeat.valid = false;
    m_impl->stats = {};
    if (m_impl->targets)
        m_impl->targets->resetStats();
    if (m_impl->textures)
        m_impl->textures->resetStats();
}

std::unique_ptr<SdlGpuBackend> createSdlGpuBackend(std::string &error) {
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
        error = std::string("SDL_InitSubSystem(video): ") + SDL_GetError();
        return nullptr;
    }
    auto backend = std::make_unique<SdlGpuBackend>();
    if (!backend->m_impl->device.create(error))
        return nullptr;
    if (!backend->m_impl->createDummyTexture()) {
        error = backend->m_impl->lastError;
        return nullptr;
    }
    backend->m_impl->targets = std::make_unique<GsTargetCache>(
        backend->m_impl->device, backend->m_impl->vram);
    backend->m_impl->textures = std::make_unique<GsTextureCache>(
        backend->m_impl->device, backend->m_impl->vram, *backend->m_impl->targets);
    return backend;
}

} // namespace dq8::gfx
