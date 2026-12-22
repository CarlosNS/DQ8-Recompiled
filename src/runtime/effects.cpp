#include "effects.h"

#include "game_addresses.h"
#include "ps2_runtime.h"

#include <atomic>
#include <cstddef>
#include <iterator>
#include <utility>

namespace dq8 {
namespace {

std::atomic<bool> g_simple{false};
constexpr size_t kEffectCount = std::size(addr::kPictureEffects);
PS2Runtime::RecompiledFunction g_effects[kEffectCount] = {};
PS2Runtime::RecompiledFunction g_listObjects = nullptr;
PS2Runtime::RecompiledFunction g_drawScreen = nullptr;
// Executor thread only: how many objects show the copy of the screen that is
// about to be made.
uint32_t g_copyUsers = 0u;

void returnToCaller(R5900Context *ctx) {
    setReturnU32(ctx, 0u);
    ctx->pc = getRegU32(ctx, 31);
}

// Each of them only draws, and answers nothing.
template <size_t Index>
void drawEffect(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) {
    if (g_simple.load(std::memory_order_relaxed))
        returnToCaller(ctx);
    else
        g_effects[Index](rdram, ctx, runtime);
}

void listObjects(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) {
    const bool forCopy = getRegU32(ctx, 31) == addr::kScreenCopyListed;
    g_listObjects(rdram, ctx, runtime);
    if (forCopy)
        g_copyUsers = ctx->pc == addr::kScreenCopyListed ? getRegU32(ctx, 2) : 1u;
}

void drawScreen(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) {
    if (getRegU32(ctx, 31) == addr::kScreenCopyDrawn && g_copyUsers == 0u && g_simple.load(std::memory_order_relaxed))
        returnToCaller(ctx);
    else
        g_drawScreen(rdram, ctx, runtime);
}

template <size_t... Index>
bool replaceEffects(PS2Runtime &runtime, std::index_sequence<Index...>) {
    return ((g_effects[Index] = runtime.lookupFunction(addr::kPictureEffects[Index]),
             runtime.replaceFunction(addr::kPictureEffects[Index], &drawEffect<Index>)) &&
            ...);
}

} // namespace

bool effectsOptionKnown() { return addr::kPictureEffects[0] != 0u; }

bool installEffectsOption(PS2Runtime &runtime) {
    if (g_listObjects)
        return true;
    if (!effectsOptionKnown() || !runtime.hasFunction(addr::kListObjects) || !runtime.hasFunction(addr::kDrawScreen))
        return false;
    for (const uint32_t address : addr::kPictureEffects)
        if (!runtime.hasFunction(address))
            return false;
    g_listObjects = runtime.lookupFunction(addr::kListObjects);
    g_drawScreen = runtime.lookupFunction(addr::kDrawScreen);
    return replaceEffects(runtime, std::make_index_sequence<kEffectCount>{}) &&
           runtime.replaceFunction(addr::kListObjects, &listObjects) &&
           runtime.replaceFunction(addr::kDrawScreen, &drawScreen);
}

void setSimpleEffects(bool simple) { g_simple.store(simple, std::memory_order_relaxed); }

} // namespace dq8
