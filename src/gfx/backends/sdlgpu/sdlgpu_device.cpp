#include "gfx/backends/sdlgpu/sdlgpu_device.h"

#include <cstdio>

#include "gs_blur_taps.frag.spv.h"
#include "gs_page_copy.frag.spv.h"
#include "gs_page_copy.frag.second.spv.h"
#include "gs_draw.frag.special.spv.h"
#include "gs_draw.frag.special.second.spv.h"
#include "gs_draw.frag.spv.h"
#include "gs_draw.vert.special.spv.h"
#include "gs_draw.vert.spv.h"
#include "gs_index8.frag.spv.h"
#include "gs_local_copy.frag.spv.h"
#include "gs_reinterpret.frag.spv.h"
#include "gs_reinterpret.vert.spv.h"
#ifdef DQ8_GFX_HAS_MSL
#include "gs_draw.frag.msl.h"
#include "gs_draw.frag.fetch.msl.h"
#include "gs_draw.vert.msl.h"
#include "gs_index8.frag.msl.h"
#include "gs_local_copy.frag.msl.h"
#include "gs_reinterpret.frag.msl.h"
#include "gs_reinterpret.vert.msl.h"
#endif
#include "runtime/gs/ps2_gs_psmct32.h"
#include "runtime/gs/ps2_gs_psmt8.h"

#include <SDL3/SDL_hints.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace dq8::gfx {

namespace {

// The GS blend equation is linear in Cs and Cd, so each operand's coefficient
// is `constant + factor * C` with constant in {0, 1} and factor in {-1, 0, 1}.
struct Coefficient {
    int constant = 0;
    int factor = 0;

    bool isZero() const { return constant == 0 && factor == 0; }
    bool isNegative() const { return constant == 0 && factor < 0; }
    // (1 + C) has no blend-factor equivalent.
    bool isExpressible() const { return !(constant == 1 && factor > 0); }
};

Coefficient coefficientFor(const GsAlphaState &alpha, GsBlendColor operand) {
    Coefficient result{};
    if (alpha.d == operand)
        result.constant = 1;
    if (alpha.a == operand)
        result.factor += 1;
    if (alpha.b == operand)
        result.factor -= 1;
    return result;
}

// Maps |coefficient| onto a blend factor. The sign is carried by the blend
// operation, so only the magnitude is encoded here.
SDL_GPUBlendFactor factorFor(const Coefficient &coefficient, GsBlendAlpha c) {
    if (coefficient.isZero())
        return SDL_GPU_BLENDFACTOR_ZERO;
    if (coefficient.factor == 0)
        return SDL_GPU_BLENDFACTOR_ONE;

    const bool oneMinus = coefficient.constant == 1;
    switch (c) {
    case kBlendAlphaSource:
        return oneMinus ? SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA
                        : SDL_GPU_BLENDFACTOR_SRC_ALPHA;
    case kBlendAlphaDest:
        return oneMinus ? SDL_GPU_BLENDFACTOR_ONE_MINUS_DST_ALPHA
                        : SDL_GPU_BLENDFACTOR_DST_ALPHA;
    case kBlendAlphaFixed:
    default:
        return oneMinus ? SDL_GPU_BLENDFACTOR_ONE_MINUS_CONSTANT_COLOR
                        : SDL_GPU_BLENDFACTOR_CONSTANT_COLOR;
    }
}

} // namespace

GsBlendTranslation gsTranslateBlend(const GsAlphaState &alpha, bool blendEnabled) {
    GsBlendTranslation result{};
    if (!blendEnabled) {
        result.enabled = false;
        return result;
    }
    result.enabled = true;

    Coefficient source = coefficientFor(alpha, kBlendSource);
    Coefficient dest = coefficientFor(alpha, kBlendDest);

    if (!source.isExpressible() || !dest.isExpressible()) {
        // Cs*(1+C) and friends. Drop the constant term, which keeps the
        // factor-weighted part right and is the closer of the two truncations.
        result.exact = false;
        if (!source.isExpressible())
            source.constant = 0;
        if (!dest.isExpressible())
            dest.constant = 0;
    }

    const bool sourceNegative = source.isNegative();
    const bool destNegative = dest.isNegative();
    if (sourceNegative && destNegative) {
        // -(C*Cs) - (C*Cd) clamps to black for any non-negative input, so the
        // result is exactly what a ZERO/ZERO blend produces.
        result.sourceFactor = SDL_GPU_BLENDFACTOR_ZERO;
        result.destinationFactor = SDL_GPU_BLENDFACTOR_ZERO;
        result.operation = SDL_GPU_BLENDOP_ADD;
        return result;
    }

    result.sourceFactor = factorFor(source, alpha.c);
    result.destinationFactor = factorFor(dest, alpha.c);
    if (destNegative)
        result.operation = SDL_GPU_BLENDOP_SUBTRACT;
    else if (sourceNegative)
        result.operation = SDL_GPU_BLENDOP_REVERSE_SUBTRACT;
    else
        result.operation = SDL_GPU_BLENDOP_ADD;

    if (alpha.c == kBlendAlphaFixed &&
        (result.sourceFactor == SDL_GPU_BLENDFACTOR_CONSTANT_COLOR ||
         result.sourceFactor == SDL_GPU_BLENDFACTOR_ONE_MINUS_CONSTANT_COLOR ||
         result.destinationFactor == SDL_GPU_BLENDFACTOR_CONSTANT_COLOR ||
         result.destinationFactor == SDL_GPU_BLENDFACTOR_ONE_MINUS_CONSTANT_COLOR)) {
        result.usesConstant = true;
        // FIX is a /128 fraction, so it reaches almost 2. A UNORM target
        // clamps the constant at 1, which is the one place this mapping loses
        // range rather than precision.
        result.constant = static_cast<float>(alpha.fix) / 128.0f;
        if (result.constant > 1.0f)
            result.exact = false;
    }
    return result;
}

SDL_GPUCompareOp gsTranslateDepthCompare(GsDepthTest test, bool enabled) {
    if (!enabled)
        return SDL_GPU_COMPAREOP_ALWAYS;
    switch (test) {
    case kDepthNever:
        return SDL_GPU_COMPAREOP_NEVER;
    case kDepthGEqual:
        return SDL_GPU_COMPAREOP_GREATER_OR_EQUAL;
    case kDepthGreater:
        return SDL_GPU_COMPAREOP_GREATER;
    case kDepthAlways:
    default:
        return SDL_GPU_COMPAREOP_ALWAYS;
    }
}

size_t GsPipelineKeyHash::operator()(const GsPipelineKey &key) const {
    uint64_t hash = 1469598103934665603ull;
    auto mix = [&hash](uint64_t value) {
        hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
    };
    mix(key.colorFormat);
    mix(key.depthFormat);
    mix(key.shaderVariant);
    mix(static_cast<uint64_t>(key.hasDepth) | (static_cast<uint64_t>(key.depthCompare) << 8u) |
        (static_cast<uint64_t>(key.depthWrite) << 16u) |
        (static_cast<uint64_t>(key.colorWriteMask) << 24u) |
        (static_cast<uint64_t>(key.blendEnabled) << 32u) |
        (static_cast<uint64_t>(key.sourceFactor) << 40u) |
        (static_cast<uint64_t>(key.destinationFactor) << 48u) |
        (static_cast<uint64_t>(key.blendOperation) << 56u));
    mix(key.manyTargets | (key.secondTarget << 8u) | (key.firstTarget << 16u));
    return static_cast<size_t>(hash);
}

uint32_t gsShaderVariant(const GsFragmentUniforms &uniforms, bool hardwareSampling) {
    uint32_t flags = uniforms.control[0] & 127u;
    uint32_t alphaTest = uniforms.control[1] & 7u;
    // A test that always passes is no test.
    if ((flags & kFragFlagAte) == 0u || alphaTest == kAlphaAlways) {
        flags &= ~kFragFlagAte;
        alphaTest = 0u;
    }
    uint32_t variant = GsShaderVariant::kSpecialised | (alphaTest << GsShaderVariant::kAlphaTestShift);
    if ((flags & kFragFlagTme) == 0u)
        return variant | (flags & (kFragFlagAte | kFragFlagFge));
    variant |= (uniforms.control[2] & 3u) << GsShaderVariant::kTextureFunctionShift;
    if (hardwareSampling) {
        // Of a live target: is it smaller than the GS's, and has it an alpha?
        if (uniforms.misc[1] >= 14.0f)
            variant |= static_cast<uint32_t>(uniforms.misc[1]) << GsShaderVariant::kSourceScaleShift;
        return variant | (flags & ~kFragFlagNativeGrid) | GsShaderVariant::kHardwareSampling |
               (static_cast<uint32_t>(uniforms.misc[2]) << GsShaderVariant::kSourceFormatShift);
    }
    variant |= flags | ((uniforms.control[3] & 15u) << GsShaderVariant::kWrapShift) |
               (std::clamp(static_cast<uint32_t>(uniforms.misc[1]), 1u, 15u) << GsShaderVariant::kSourceScaleShift) |
               ((static_cast<uint32_t>(uniforms.misc[2]) & 3u) << GsShaderVariant::kSourceFormatShift);
    if ((flags & kFragFlagNativeGrid) != 0u)
        variant |= ((uniforms.control[0] >> kFragTargetScaleShift) & 15u) << GsShaderVariant::kTargetScaleShift;
    return variant;
}

namespace {

// The specialised shader with its one specialization constant fixed. SDL's GPU
// API has no way to pass such constants to a pipeline, so the module's
// OpSpecConstant becomes an ordinary OpConstant holding the variant and its
// SpecId decoration goes; the driver folds everything that depends on it. The
// second output, if there is one, goes to attachment `secondTarget`.
std::vector<uint32_t> freezeVariant(const uint32_t *words, size_t count, uint32_t variant,
                                    uint32_t secondTarget) {
    constexpr uint32_t kOpConstant = 43u, kOpSpecConstant = 50u, kOpDecorate = 71u;
    constexpr uint32_t kDecorationSpecId = 1u, kDecorationLocation = 30u;
    constexpr uint32_t kSecondOutput = 7u; // its location in gs_draw.frag
    std::vector<uint32_t> out(words, words + std::min<size_t>(count, 5u));
    for (size_t i = 5u; i < count;) {
        const uint32_t length = words[i] >> 16u, opcode = words[i] & 0xffffu;
        if (length == 0u || i + length > count)
            return {};
        if (opcode == kOpSpecConstant && length == 4u) {
            out.insert(out.end(), {(length << 16u) | kOpConstant, words[i + 1u], words[i + 2u], variant});
        } else if (!(opcode == kOpDecorate && length >= 3u && words[i + 2u] == kDecorationSpecId)) {
            out.insert(out.end(), words + i, words + i + length);
            if (opcode == kOpDecorate && length == 4u && words[i + 2u] == kDecorationLocation &&
                words[i + 3u] == kSecondOutput)
                out.back() = secondTarget;
        }
        i += length;
    }
    return out;
}

bool environmentSet(const char *name) {
    const char *value = std::getenv(name);
    return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}

} // namespace

GpuCommands *SdlGpuDevice::earlyUploads() {
    if (m_work.early.empty())
        gpu::BeginCopyPass(&m_work.early);
    return &m_work.early;
}

void SdlGpuDevice::limitNextPass(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
#ifdef SDL_DQ8_GPU_EXTENSIONS // tools/portmaster/sdl3-offscreen-vulkan-display.patch
    static const bool whole = environmentSet("DQ8_GFX_WHOLE_PASSES");
    if (whole)
        return;
    // Whole tiles: a partly covered one is loaded anyway.
    constexpr uint32_t kTile = 32u;
    const uint32_t left = x0 / kTile * kTile, top = y0 / kTile * kTile;
    const SDL_Rect area{int(left), int(top), int((x1 + kTile - 1u) / kTile * kTile - left),
                        int((y1 + kTile - 1u) / kTile * kTile - top)};
    gpu::LimitArea(commands(), area);
#else
    (void)x0, (void)y0, (void)x1, (void)y1;
#endif
}

bool SdlGpuDevice::finishCommands(uint32_t work) {
    static const bool each = environmentSet("DQ8_GFX_SUBMIT_EACH");
    // Bounds what a long stretch without a presentation keeps queued: a
    // loading screen, or a game ahead of the GPU. Above a frame of the game.
    m_operations += work;
    if (each || m_operations >= 2048u || m_stagedBytes >= 12u * 1024u * 1024u)
        return submitCommands();
    return true;
}

void SdlGpuDevice::lend(SDL_GPUTexture *texture) {
    for (LentTexture &lent : m_lent) {
        if (lent.texture == texture) {
            ++lent.readers;
            return;
        }
    }
    m_lent.push_back({texture, 1u, false});
}

bool SdlGpuDevice::lent(SDL_GPUTexture *texture) const {
    return std::any_of(m_lent.begin(), m_lent.end(), [&](const LentTexture &lent) { return lent.texture == texture; });
}

void SdlGpuDevice::giveBack(SDL_GPUTexture *texture, uint32_t width, uint32_t height) {
    const auto lent = std::find_if(m_lent.begin(), m_lent.end(),
                                   [&](const LentTexture &candidate) { return candidate.texture == texture; });
    if (lent == m_lent.end() || --lent->readers != 0u)
        return;
    const bool nobodys = lent->letGo;
    m_lent.erase(lent);
    if (!nobodys)
        return;
    // Those of a size no longer shown, and any more than the pictures on
    // their way need, are only memory.
    constexpr size_t kMost = 2u;
    while (!m_idle.empty() && (m_idle.size() >= kMost || m_idle.back().width != width || m_idle.back().height != height)) {
        release(m_idle.back().texture);
        m_idle.pop_back();
    }
    m_idle.push_back({texture, width, height});
}

void SdlGpuDevice::letGo(SDL_GPUTexture *texture) {
    for (LentTexture &lent : m_lent) {
        if (lent.texture == texture) {
            lent.letGo = true;
            return;
        }
    }
    release(texture);
}

SDL_GPUTexture *SdlGpuDevice::colorTexture(uint32_t width, uint32_t height) {
    for (auto idle = m_idle.begin(); idle != m_idle.end(); ++idle) {
        if (idle->width == width && idle->height == height) {
            SDL_GPUTexture *const texture = idle->texture;
            m_idle.erase(idle);
            return texture;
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
    return SDL_CreateGPUTexture(m_device, &info);
}

bool SdlGpuDevice::submitCommands(GpuSubmissionFence *fence) {
    if (!m_work.early.empty())
        gpu::EndCopyPass(&m_work.early);
    m_operations = 0u;
    m_stagedBytes = 0u;
    if (!m_work.empty() || fence) {
        ++m_submissions;
        gpuSubmissionTimes().submissions.fetch_add(1u, std::memory_order_relaxed);
    }
    m_work.serial = m_serial++;
    return m_submitter.submit(m_work, fence);
}

// Makes one with room for `bytes`, and nothing in it the GPU still reads, the
// current one. SDL could hand out new storage for a buffer in use instead, but
// it keeps all it ever made: on a TrimUI Smart Pro that grew by 60 MB a minute.
// DQ8_GFX_UPLOAD_LIMIT: percent of the usual limit.
bool SdlGpuDevice::nextBuffer(UploadBuffers &from, uint32_t bytes) {
    static const uint64_t limit = [] {
        const char *value = std::getenv("DQ8_GFX_UPLOAD_LIMIT");
        const int percent = value ? std::atoi(value) : 0;
        return uint64_t(percent > 0 ? percent : 100);
    }();
    const uint64_t most = from.most * limit / 100u;
    auto &buffers = from.buffers;
    uint64_t total = 0u;
    for (const auto &buffer : buffers)
        total += buffer.size;
    const auto fits = [&](const UploadBuffers::Buffer &buffer) { return buffer.size >= bytes; };
    const auto pickOldest = [&] {
        auto oldest = buffers.end();
        for (auto buffer = buffers.begin(); buffer != buffers.end(); ++buffer) {
            if (fits(*buffer) && (oldest == buffers.end() || buffer->serial < oldest->serial))
                oldest = buffer;
        }
        return oldest;
    };
    const auto oldest = pickOldest();
    // The open work's own buffers come free only after it.
    if (oldest != buffers.end() && oldest->serial < m_serial &&
        (oldest->serial <= m_submitter.finished() || total + from.size > most)) {
        m_submitter.waitFinished(oldest->serial);
        from.current = size_t(oldest - buffers.begin());
        // What one heavy submission needed on top, and what a burst left behind.
        constexpr uint64_t kIdleSubmissions = 150u;
        for (size_t i = buffers.size(); i-- > 0u;) {
            if (i == from.current || buffers[i].serial > m_submitter.finished() ||
                (total <= most && buffers[i].serial + kIdleSubmissions > m_serial))
                continue;
            total -= buffers[i].size;
            gpuSubmissionTimes().uploadBytes -= buffers[i].size;
            release(buffers[i].buffer);
            buffers.erase(buffers.begin() + ptrdiff_t(i));
            if (i < from.current)
                --from.current;
        }
        return true;
    }
    SDL_GPUTransferBufferCreateInfo info{};
    info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    info.size = std::max(bytes, from.size);
    SDL_GPUTransferBuffer *buffer = SDL_CreateGPUTransferBuffer(m_device, &info);
    if (!buffer)
        return false;
    gpuSubmissionTimes().uploadBytes += info.size;
    from.current = buffers.size();
    buffers.push_back({buffer, info.size, 0u});
    return true;
}

bool SdlGpuDevice::reserve(UploadBuffers &from, uint32_t bytes, uint32_t alignment, Staging &staging) {
    staging = {};
    auto &buffers = from.buffers;
    uint32_t offset = (from.used + alignment - 1u) / alignment * alignment;
    if (from.current >= buffers.size() || offset + bytes > buffers[from.current].size) {
        if (!nextBuffer(from, bytes))
            return false;
        offset = 0u;
    }
    auto &buffer = buffers[from.current];
    auto *mapped = static_cast<uint8_t *>(SDL_MapGPUTransferBuffer(m_device, buffer.buffer, false));
    if (!mapped)
        return false;
    buffer.serial = m_serial;
    from.used = offset + bytes;
    m_stagedBytes += bytes;
    auto &sent = &from == &m_staging ? gpuSubmissionTimes().textureBytes : gpuSubmissionTimes().vertexBytes;
    sent.fetch_add(bytes, std::memory_order_relaxed);
    staging = {buffer.buffer, offset, mapped + offset};
    return true;
}

void SdlGpuDevice::endStaging(const Staging &staging) {
    SDL_UnmapGPUTransferBuffer(m_device, staging.buffer);
}

void SdlGpuDevice::releaseStaging(const Staging &staging) {
    noteUse(m_staging);
    // One of an unusual size would sit there for good.
    auto &buffers = m_staging.buffers;
    const auto used = std::find_if(buffers.begin(), buffers.end(),
                                   [&](const UploadBuffers::Buffer &buffer) { return buffer.buffer == staging.buffer; });
    if (used == buffers.end() || used->size <= m_staging.size)
        return;
    gpuSubmissionTimes().uploadBytes -= used->size;
    release(used->buffer);
    buffers.erase(used);
    m_staging.current = buffers.size();
}

void SdlGpuDevice::noteUse(UploadBuffers &from) {
    if (from.current < from.buffers.size())
        from.buffers[from.current].serial = m_serial;
}

void SdlGpuDevice::releaseBuffers(UploadBuffers &from) {
    for (const auto &buffer : from.buffers) {
        gpuSubmissionTimes().uploadBytes -= buffer.size;
        release(buffer.buffer);
    }
    from.buffers.clear();
    from.current = from.used = 0u;
}

SDL_GPUShader *SdlGpuDevice::variantShader(uint32_t variant, uint32_t secondTarget, std::string &error) {
    const uint64_t name = variant | (uint64_t(secondTarget) << 32u);
    if (auto found = m_variantShaders.find(name); found != m_variantShaders.end())
        return found->second;
    const bool blur = (variant & GsShaderVariant::kBlurTaps) != 0u;
    const bool pageCopy = (variant & GsShaderVariant::kPageCopy) != 0u && (variant & GsShaderVariant::kSpecialised) == 0u;
    const std::vector<uint32_t> code =
        pageCopy ? (secondTarget != 0u
                        ? freezeVariant(kGsPageCopySecondSpirv, std::size(kGsPageCopySecondSpirv), variant, secondTarget)
                        : freezeVariant(kGsPageCopySpirv, std::size(kGsPageCopySpirv), variant, 0u))
        : blur ? freezeVariant(kGsBlurTapsSpirv, std::size(kGsBlurTapsSpirv), variant, 0u)
        : secondTarget != 0u
            ? freezeVariant(kGsDrawSecondSpirv, std::size(kGsDrawSecondSpirv), variant, secondTarget)
            : freezeVariant(kGsDrawSpecialSpirv, std::size(kGsDrawSpecialSpirv), variant, 0u);
    SDL_GPUShaderCreateInfo info{};
    info.code = reinterpret_cast<const uint8_t *>(code.data());
    info.code_size = code.size() * sizeof(uint32_t);
    info.entrypoint = "main";
    info.format = SDL_GPU_SHADERFORMAT_SPIRV;
    info.stage = SDL_GPU_SHADERSTAGE_FRAGMENT;
    info.num_samplers = 1u;
    info.num_uniform_buffers = 1u;
    SDL_GPUShader *shader = SDL_CreateGPUShader(m_device, &info);
    if (!shader) {
        error = std::string("SDL_CreateGPUShader(specialised): ") + SDL_GetError();
        return nullptr;
    }
    m_variantShaders.emplace(name, shader);
    return shader;
}

SdlGpuDevice::~SdlGpuDevice() {
    destroy();
}

bool SdlGpuDevice::create(std::string &error) {
    SDL_GPUShaderFormat formats = SDL_GPU_SHADERFORMAT_SPIRV;
#ifdef DQ8_GFX_HAS_MSL
    formats |= SDL_GPU_SHADERFORMAT_MSL;
#endif
    if (const char *directory = std::getenv("DQ8_GFX_PIPELINE_DIR"); directory && *directory) {
        m_pipelineList = std::string(directory) + "/pipelines.txt";
        SDL_SetHint("SDL_VULKAN_PIPELINE_CACHE", (std::string(directory) + "/pipelines.bin").c_str());
    }
    m_device = SDL_CreateGPUDevice(formats, false, nullptr);
    if (!m_device) {
        // Small mobile GPUs (the PowerVR in the TrimUI Smart Pro) may lack
        // the optional features SDL asks for by default; the GS draws need
        // none of them, so try once more without.
        const std::string firstError = SDL_GetError();
        SDL_PropertiesID props = SDL_CreateProperties();
        SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SHADERS_SPIRV_BOOLEAN, true);
#ifdef DQ8_GFX_HAS_MSL
        SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_SHADERS_MSL_BOOLEAN, true);
#endif
        SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_FEATURE_DEPTH_CLAMPING_BOOLEAN, false);
        SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_FEATURE_CLIP_DISTANCE_BOOLEAN, false);
        SDL_SetBooleanProperty(props, SDL_PROP_GPU_DEVICE_CREATE_FEATURE_INDIRECT_DRAW_FIRST_INSTANCE_BOOLEAN, false);
        m_device = SDL_CreateGPUDeviceWithProperties(props);
        SDL_DestroyProperties(props);
        if (!m_device) {
            error = std::string("SDL_CreateGPUDevice: ") + firstError +
                    "; without optional features: " + SDL_GetError();
            return false;
        }
        std::fprintf(stderr, "[gfx] GPU device created without the optional features (%s)\n",
                     firstError.c_str());
    }
    m_submitter.start(m_device);

    for (SDL_GPUTextureFormat candidate : {SDL_GPU_TEXTUREFORMAT_D32_FLOAT,
                                           SDL_GPU_TEXTUREFORMAT_D24_UNORM,
                                           SDL_GPU_TEXTUREFORMAT_D16_UNORM}) {
        if (SDL_GPUTextureSupportsFormat(m_device, candidate, SDL_GPU_TEXTURETYPE_2D,
                                         SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET)) {
            m_depthFormat = candidate;
            break;
        }
    }

    SDL_GPUShaderCreateInfo vertexInfo{};
    vertexInfo.code = reinterpret_cast<const uint8_t *>(kGsDrawVertSpirv);
    vertexInfo.code_size = sizeof(kGsDrawVertSpirv);
    vertexInfo.entrypoint = "main";
    vertexInfo.format = SDL_GPU_SHADERFORMAT_SPIRV;
    vertexInfo.stage = SDL_GPU_SHADERSTAGE_VERTEX;
    vertexInfo.num_uniform_buffers = 1u;
#ifdef DQ8_GFX_HAS_MSL
    const bool metal = (SDL_GetGPUShaderFormats(m_device) & SDL_GPU_SHADERFORMAT_MSL) != 0;
    if (metal) {
        vertexInfo.code = reinterpret_cast<const uint8_t *>(kGsDrawVertSpirvMsl);
        vertexInfo.code_size = sizeof(kGsDrawVertSpirvMsl);
        vertexInfo.entrypoint = "main0";
        vertexInfo.format = SDL_GPU_SHADERFORMAT_MSL;
    }
#endif
    m_vertexShader = SDL_CreateGPUShader(m_device, &vertexInfo);
    if (!m_vertexShader) {
        error = std::string("SDL_CreateGPUShader(vertex): ") + SDL_GetError();
        destroy();
        return false;
    }

    SDL_GPUShaderCreateInfo fragmentInfo{};
    fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsDrawFragSpirv);
    fragmentInfo.code_size = sizeof(kGsDrawFragSpirv);
    fragmentInfo.entrypoint = "main";
    fragmentInfo.format = SDL_GPU_SHADERFORMAT_SPIRV;
    fragmentInfo.stage = SDL_GPU_SHADERSTAGE_FRAGMENT;
    fragmentInfo.num_samplers = 1u;
    fragmentInfo.num_uniform_buffers = 1u;
#ifdef DQ8_GFX_HAS_MSL
    if (metal) {
        fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsDrawFragSpirvMsl);
        fragmentInfo.code_size = sizeof(kGsDrawFragSpirvMsl);
        fragmentInfo.entrypoint = "main0";
        fragmentInfo.format = SDL_GPU_SHADERFORMAT_MSL;
#if defined(__aarch64__)
        if (!std::getenv("DQ8_GFX_DISABLE_FRAMEBUFFER_FETCH")) {
            fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsDrawFetchSpirvMsl);
            fragmentInfo.code_size = sizeof(kGsDrawFetchSpirvMsl);
            m_framebufferFetch = true;
        }
#endif
    }
#endif
    m_fragmentShader = SDL_CreateGPUShader(m_device, &fragmentInfo);
    if (!m_fragmentShader) {
        error = std::string("SDL_CreateGPUShader(fragment): ") + SDL_GetError();
        destroy();
        return false;
    }

    SDL_GPUSamplerCreateInfo samplerInfo{};
    samplerInfo.min_filter = SDL_GPU_FILTER_NEAREST;
    samplerInfo.mag_filter = SDL_GPU_FILTER_NEAREST;
    samplerInfo.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    samplerInfo.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    samplerInfo.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    samplerInfo.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    m_sampler = SDL_CreateGPUSampler(m_device, &samplerInfo);
    if (!m_sampler) {
        error = std::string("SDL_CreateGPUSampler: ") + SDL_GetError();
        destroy();
        return false;
    }
    for (uint32_t i = 0u; i < m_filteringSamplers.size(); ++i) {
        samplerInfo.min_filter = samplerInfo.mag_filter = i < 4u ? SDL_GPU_FILTER_LINEAR : SDL_GPU_FILTER_NEAREST;
        samplerInfo.address_mode_u = (i & 1u) != 0u ? SDL_GPU_SAMPLERADDRESSMODE_REPEAT
                                                    : SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
        samplerInfo.address_mode_v = (i & 2u) != 0u ? SDL_GPU_SAMPLERADDRESSMODE_REPEAT
                                                    : SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
        m_filteringSamplers[i] = SDL_CreateGPUSampler(m_device, &samplerInfo);
        if (!m_filteringSamplers[i]) {
            error = std::string("SDL_CreateGPUSampler(bilinear): ") + SDL_GetError();
            destroy();
            return false;
        }
    }
    const char *choice = std::getenv("DQ8_GFX_SHADER");
    m_specialisedShaders = fragmentInfo.format == SDL_GPU_SHADERFORMAT_SPIRV &&
                           !(choice && std::strcmp(choice, "general") == 0);
    if (m_specialisedShaders) {
        vertexInfo.code = reinterpret_cast<const uint8_t *>(kGsDrawSpecialVertSpirv);
        vertexInfo.code_size = sizeof(kGsDrawSpecialVertSpirv);
        m_specialVertexShader = SDL_CreateGPUShader(m_device, &vertexInfo);
        if (!m_specialVertexShader) {
            error = std::string("SDL_CreateGPUShader(specialised vertex): ") + SDL_GetError();
            destroy();
            return false;
        }
    }
    return true;
}

namespace {
double millisecondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// The meaning of a variant's bits follows the shader, so a list written for
// another one starts over.
std::string pipelineListHeader() {
    uint64_t hash = 0xcbf29ce484222325ull;
    const auto mix = [&hash](const auto &words) {
        for (const uint32_t word : words)
            hash = (hash ^ word) * 0x100000001b3ull;
    };
    mix(kGsDrawSpecialVertSpirv);
    mix(kGsDrawSpecialSpirv);
    mix(kGsDrawSecondSpirv);
    mix(kGsBlurTapsSpirv);
    std::ostringstream header;
    header << "dq8-pipelines " << std::hex << hash;
    return header.str();
}
}

void SdlGpuDevice::prepareKnownPipelines(GsScale scale) {
    if (m_pipelineList.empty())
        return;
    const size_t before = m_pipelines.size();
    const auto start = std::chrono::steady_clock::now();
    // First the list that came with the game, then what this copy has needed
    // besides.
    std::string line;
    const auto usable = [&line](std::istream &list) { return std::getline(list, line) && line == pipelineListHeader(); };
    bool shipped = false;
    if (const char *known = std::getenv("DQ8_GFX_KNOWN_PIPELINES")) {
        std::ifstream list(known);
        shipped = usable(list);
        if (shipped)
            preparePipelines(list, scale);
    }
    std::ifstream list(m_pipelineList);
    if (usable(list))
        preparePipelines(list, scale);
    else
        std::ofstream(m_pipelineList, std::ios::trunc) << pipelineListHeader() << '\n';
    if (m_pipelines.size() == before)
        return;
    savePipelineCache();
    std::fprintf(stderr, "[gfx] %zu pipelines ready in %.0f ms%s\n", m_pipelines.size(), millisecondsSince(start),
                 shipped ? "" : " (none came with the game)");
}

void SdlGpuDevice::preparePipelines(std::istream &list, GsScale scale) {
    std::string line;
    m_preparingPipelines = true;
    while (std::getline(list, line)) {
        std::istringstream fields(line);
        uint32_t value[13] = {};
        for (uint32_t &field : value)
            fields >> field;
        // A line cut short, or of the shader not in use.
        if (!fields || (value[0] != 0u) != m_specialisedShaders)
            continue;
        // Shaders that read a target know its resolution; those of another
        // one would only make the start longer.
        const auto otherScale = [&](uint32_t shift) {
            const uint32_t code = (value[0] >> shift) & 15u;
            // A reduced picture has its 2D drawn at the GS's own size.
            return code != 0u && code != scale.shaderCode() && !(scale.reduced() && code == 1u);
        };
        if (otherScale(GsShaderVariant::kSourceScaleShift) || otherScale(GsShaderVariant::kTargetScaleShift))
            continue;
        GsPipelineKey key{};
        key.shaderVariant = value[0];
        key.colorFormat = value[1];
        key.depthFormat = m_depthFormat;
        uint8_t *const bytes[] = {&key.hasDepth, &key.depthCompare, &key.depthWrite, &key.colorWriteMask,
                                  &key.blendEnabled, &key.sourceFactor, &key.destinationFactor, &key.blendOperation,
                                  &key.manyTargets, &key.secondTarget, &key.firstTarget};
        for (size_t i = 0u; i < std::size(bytes); ++i)
            *bytes[i] = static_cast<uint8_t>(value[2u + i]);
        std::string error;
        if (!pipeline(key, error))
            std::fprintf(stderr, "[gfx] pipeline from %s: %s\n", m_pipelineList.c_str(), error.c_str());
    }
    m_preparingPipelines = false;
}

void SdlGpuDevice::notePipeline(const GsPipelineKey &key) {
    if (m_pipelineList.empty() || m_preparingPipelines)
        return;
    std::ofstream list(m_pipelineList, std::ios::app);
    list << key.shaderVariant << ' ' << key.colorFormat;
    for (const uint8_t field : {key.hasDepth, key.depthCompare, key.depthWrite, key.colorWriteMask,
                                key.blendEnabled, key.sourceFactor, key.destinationFactor, key.blendOperation, key.manyTargets,
                                key.secondTarget, key.firstTarget})
        list << ' ' << uint32_t(field);
    list << '\n';
    m_framesToPipelineSave = 150u;
}

void SdlGpuDevice::keepPipelines() {
    if (m_framesToPipelineSave != 0u && --m_framesToPipelineSave == 0u)
        savePipelineCache();
}

void SdlGpuDevice::savePipelineCache() {
#ifdef SDL_DQ8_GPU_EXTENSIONS
    if (m_writingPipelines.exchange(true)) {
        m_framesToPipelineSave = 150u; // after the one before
        return;
    }
    m_pipelineWriter = std::jthread([this] {
        const auto start = std::chrono::steady_clock::now();
        SDL_DQ8_SavePipelineCache(m_device);
        if (!m_pipelineList.empty())
            std::fprintf(stderr, "[gfx] pipelines written in %.1f ms\n", millisecondsSince(start));
        m_writingPipelines = false;
    });
#endif
    m_framesToPipelineSave = 0u;
}

void SdlGpuDevice::destroy() {
    m_framebufferFetch = false;
    if (!m_device)
        return;
    releaseIndex8();
    releaseLocalCopy();
    releaseBuffers(m_staging);
    for (const IdleTexture &idle : m_idle)
        release(idle.texture);
    m_idle.clear();
    m_lent.clear();
    submitCommands();
    m_submitter.stop();
    m_work.releaseAll(m_device);
    if (m_pipelineWriter.joinable())
        m_pipelineWriter.join();
    if (m_framesToPipelineSave != 0u) {
        savePipelineCache();
        if (m_pipelineWriter.joinable())
            m_pipelineWriter.join();
    }
    for (auto &[variant, shader] : m_variantShaders) {
        (void)variant;
        SDL_ReleaseGPUShader(m_device, shader);
    }
    m_variantShaders.clear();
    for (SDL_GPUSampler *&sampler : m_filteringSamplers) {
        if (sampler)
            SDL_ReleaseGPUSampler(m_device, sampler);
        sampler = nullptr;
    }
    for (auto &[key, pipeline] : m_pipelines) {
        (void)key;
        if (pipeline)
            SDL_ReleaseGPUGraphicsPipeline(m_device, pipeline);
    }
    m_pipelines.clear();
    if (m_reinterpretPipeline)
        SDL_ReleaseGPUGraphicsPipeline(m_device, m_reinterpretPipeline);
    m_reinterpretPipeline = nullptr;
    if (m_localCopyPipeline)
        SDL_ReleaseGPUGraphicsPipeline(m_device, m_localCopyPipeline);
    m_localCopyPipeline = nullptr;
    if (m_displayPipeline)
        SDL_ReleaseGPUGraphicsPipeline(m_device, m_displayPipeline);
    m_displayPipeline = nullptr;
    if (m_copyPipeline)
        SDL_ReleaseGPUGraphicsPipeline(m_device, m_copyPipeline);
    m_copyPipeline = nullptr;
    if (m_sharpPipeline)
        SDL_ReleaseGPUGraphicsPipeline(m_device, m_sharpPipeline);
    m_sharpPipeline = nullptr;
    if (m_linearSampler)
        SDL_ReleaseGPUSampler(m_device, m_linearSampler);
    m_linearSampler = nullptr;
    m_sharpFailed = false;
    m_displayCompositionChecked = false;
    if (m_sampler)
        SDL_ReleaseGPUSampler(m_device, m_sampler);
    if (m_fragmentShader)
        SDL_ReleaseGPUShader(m_device, m_fragmentShader);
    if (m_vertexShader)
        SDL_ReleaseGPUShader(m_device, m_vertexShader);
    if (m_specialVertexShader)
        SDL_ReleaseGPUShader(m_device, m_specialVertexShader);
    m_specialVertexShader = nullptr;
    m_sampler = nullptr;
    m_fragmentShader = nullptr;
    m_vertexShader = nullptr;
    SDL_DestroyGPUDevice(m_device);
    m_device = nullptr;
}

std::string SdlGpuDevice::driverName() const {
    if (!m_device)
        return {};
    const char *name = SDL_GetGPUDeviceDriver(m_device);
    return name ? name : std::string{};
}

bool SdlGpuDevice::reinterpretColor(SDL_GPUTexture *source, SDL_GPUTexture *destination,
                                    uint32_t width, uint32_t height, bool destination16, GsScale scale,
                                    std::string &error) {
    if (!m_reinterpretPipeline) {
        SDL_GPUShaderCreateInfo vertexInfo{};
        vertexInfo.code = reinterpret_cast<const uint8_t *>(kGsReinterpretVertSpirv);
        vertexInfo.code_size = sizeof(kGsReinterpretVertSpirv);
        vertexInfo.entrypoint = "main";
        vertexInfo.format = SDL_GPU_SHADERFORMAT_SPIRV;
        vertexInfo.stage = SDL_GPU_SHADERSTAGE_VERTEX;
        SDL_GPUShaderCreateInfo fragmentInfo{};
        fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsReinterpretFragSpirv);
        fragmentInfo.code_size = sizeof(kGsReinterpretFragSpirv);
        fragmentInfo.entrypoint = "main";
        fragmentInfo.format = SDL_GPU_SHADERFORMAT_SPIRV;
        fragmentInfo.stage = SDL_GPU_SHADERSTAGE_FRAGMENT;
        fragmentInfo.num_samplers = 1u;
        fragmentInfo.num_uniform_buffers = 1u;
#ifdef DQ8_GFX_HAS_MSL
        if ((SDL_GetGPUShaderFormats(m_device) & SDL_GPU_SHADERFORMAT_MSL) != 0) {
            vertexInfo.code = reinterpret_cast<const uint8_t *>(kGsReinterpretVertSpirvMsl);
            vertexInfo.code_size = sizeof(kGsReinterpretVertSpirvMsl);
            vertexInfo.entrypoint = "main0";
            vertexInfo.format = SDL_GPU_SHADERFORMAT_MSL;
            fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsReinterpretFragSpirvMsl);
            fragmentInfo.code_size = sizeof(kGsReinterpretFragSpirvMsl);
            fragmentInfo.entrypoint = "main0";
            fragmentInfo.format = SDL_GPU_SHADERFORMAT_MSL;
        }
#endif
        SDL_GPUShader *vertex = SDL_CreateGPUShader(m_device, &vertexInfo);
        if (!vertex) {
            error = std::string("SDL_CreateGPUShader(reinterpret vertex): ") + SDL_GetError();
            return false;
        }
        SDL_GPUShader *fragment = SDL_CreateGPUShader(m_device, &fragmentInfo);
        if (!fragment) {
            error = std::string("SDL_CreateGPUShader(reinterpret fragment): ") + SDL_GetError();
            SDL_ReleaseGPUShader(m_device, vertex);
            return false;
        }
        SDL_GPUColorTargetDescription colorTarget{};
        colorTarget.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        SDL_GPUGraphicsPipelineCreateInfo info{};
        info.vertex_shader = vertex;
        info.fragment_shader = fragment;
        info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
        info.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
        info.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
        info.target_info.color_target_descriptions = &colorTarget;
        info.target_info.num_color_targets = 1u;
        m_reinterpretPipeline = SDL_CreateGPUGraphicsPipeline(m_device, &info);
        SDL_ReleaseGPUShader(m_device, fragment);
        SDL_ReleaseGPUShader(m_device, vertex);
        if (!m_reinterpretPipeline) {
            error = std::string("SDL_CreateGPUGraphicsPipeline(reinterpret): ") + SDL_GetError();
            return false;
        }
    }

    GpuCommands *commands = this->commands();
    SDL_GPUColorTargetInfo target{};
    target.texture = destination;
    target.load_op = SDL_GPU_LOADOP_DONT_CARE;
    target.store_op = SDL_GPU_STOREOP_STORE;
    GpuCommands *pass = gpu::BeginRenderPass(commands, &target, 1u, nullptr);
    gpu::BindGraphicsPipeline(pass, m_reinterpretPipeline);
    SDL_GPUViewport viewport{0.0f, 0.0f, float(scale.size(width)), float(scale.size(height)), 0.0f, 1.0f};
    gpu::SetViewport(pass, &viewport);
    SDL_GPUTextureSamplerBinding binding{source, m_sampler};
    gpu::BindFragmentSamplers(pass, 0u, &binding, 1u);
    const uint32_t control[4] = {uint32_t(destination16), scale.shaderCode(), 0u, 0u};
    gpu::PushFragmentUniformData(commands, 0u, control, sizeof(control));
    gpu::DrawPrimitives(pass, 3u, 1u, 0u, 0u);
    gpu::EndRenderPass(pass);
    if (!finishCommands()) {
        error = std::string("SDL_SubmitGPUCommandBuffer(reinterpret): ") + SDL_GetError();
        return false;
    }
    return true;
}

bool SdlGpuDevice::localCopy(SDL_GPUTexture *source, SDL_GPUTexture *destination, uint32_t width,
                             uint32_t height, GsScale scale, const SDL_Rect &box,
                             const std::vector<uint32_t> &mapping, std::string &error) {
    if (box.w <= 0 || box.h <= 0 || mapping.size() != size_t(box.w) * size_t(box.h) * 4u) {
        error = "localCopy: mapping does not match its box";
        return false;
    }
    if (!m_localCopyPipeline) {
        SDL_GPUShaderCreateInfo vertexInfo{};
        vertexInfo.code = reinterpret_cast<const uint8_t *>(kGsReinterpretVertSpirv);
        vertexInfo.code_size = sizeof(kGsReinterpretVertSpirv);
        vertexInfo.entrypoint = "main";
        vertexInfo.format = SDL_GPU_SHADERFORMAT_SPIRV;
        vertexInfo.stage = SDL_GPU_SHADERSTAGE_VERTEX;
        SDL_GPUShaderCreateInfo fragmentInfo{};
        fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsLocalCopyFragSpirv);
        fragmentInfo.code_size = sizeof(kGsLocalCopyFragSpirv);
        fragmentInfo.entrypoint = "main";
        fragmentInfo.format = SDL_GPU_SHADERFORMAT_SPIRV;
        fragmentInfo.stage = SDL_GPU_SHADERSTAGE_FRAGMENT;
        fragmentInfo.num_samplers = 3u;
        fragmentInfo.num_uniform_buffers = 1u;
#ifdef DQ8_GFX_HAS_MSL
        if ((SDL_GetGPUShaderFormats(m_device) & SDL_GPU_SHADERFORMAT_MSL) != 0) {
            vertexInfo.code = reinterpret_cast<const uint8_t *>(kGsReinterpretVertSpirvMsl);
            vertexInfo.code_size = sizeof(kGsReinterpretVertSpirvMsl);
            vertexInfo.entrypoint = "main0";
            vertexInfo.format = SDL_GPU_SHADERFORMAT_MSL;
            fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsLocalCopyFragSpirvMsl);
            fragmentInfo.code_size = sizeof(kGsLocalCopyFragSpirvMsl);
            fragmentInfo.entrypoint = "main0";
            fragmentInfo.format = SDL_GPU_SHADERFORMAT_MSL;
        }
#endif
        SDL_GPUShader *vertex = SDL_CreateGPUShader(m_device, &vertexInfo);
        if (!vertex) {
            error = std::string("SDL_CreateGPUShader(local copy vertex): ") + SDL_GetError();
            return false;
        }
        SDL_GPUShader *fragment = SDL_CreateGPUShader(m_device, &fragmentInfo);
        if (!fragment) {
            error = std::string("SDL_CreateGPUShader(local copy fragment): ") + SDL_GetError();
            SDL_ReleaseGPUShader(m_device, vertex);
            return false;
        }
        SDL_GPUColorTargetDescription colorTarget{};
        colorTarget.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        SDL_GPUGraphicsPipelineCreateInfo info{};
        info.vertex_shader = vertex;
        info.fragment_shader = fragment;
        info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
        info.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
        info.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
        info.target_info.color_target_descriptions = &colorTarget;
        info.target_info.num_color_targets = 1u;
        m_localCopyPipeline = SDL_CreateGPUGraphicsPipeline(m_device, &info);
        SDL_ReleaseGPUShader(m_device, fragment);
        SDL_ReleaseGPUShader(m_device, vertex);
        if (!m_localCopyPipeline) {
            error = std::string("SDL_CreateGPUGraphicsPipeline(local copy): ") + SDL_GetError();
            return false;
        }
    }

    // The texture pixels of the box; a tiny one can fall between them.
    const SDL_Rect scissor{int(scale.edge(uint32_t(box.x))), int(scale.edge(uint32_t(box.y))),
                           int(scale.edge(uint32_t(box.x + box.w)) - scale.edge(uint32_t(box.x))),
                           int(scale.edge(uint32_t(box.y + box.h)) - scale.edge(uint32_t(box.y)))};
    if (scissor.w == 0 || scissor.h == 0)
        return true;
    const uint32_t textureWidth = scale.size(width), textureHeight = scale.size(height);
    if (!reserveLocalCopy(textureWidth, textureHeight, static_cast<uint32_t>(box.w),
                          static_cast<uint32_t>(box.h), error))
        return false;
    const auto fail = [&](const char *what) {
        error = std::string(what) + ": " + SDL_GetError();
        return false;
    };
    Staging staging;
    if (!beginStaging(static_cast<uint32_t>(mapping.size() * sizeof(uint32_t)), staging))
        return fail("upload staging(local copy)");
    std::memcpy(staging.data, mapping.data(), mapping.size() * sizeof(uint32_t));
    endStaging(staging);

    GpuCommands *commands = this->commands();
    GpuCommands *copy = gpu::BeginCopyPass(commands);
    SDL_GPUTextureLocation from{};
    from.texture = destination;
    SDL_GPUTextureLocation to{};
    to.texture = m_localCopySnapshot;
    gpu::CopyTextureToTexture(copy, &from, &to, textureWidth, textureHeight, 1u, true);
    const SDL_GPUTextureTransferInfo mappingFrom{staging.buffer, staging.offset, static_cast<uint32_t>(box.w),
                                                 static_cast<uint32_t>(box.h)};
    SDL_GPUTextureRegion mappingTo{};
    mappingTo.texture = m_localCopyMapping;
    mappingTo.w = static_cast<uint32_t>(box.w);
    mappingTo.h = static_cast<uint32_t>(box.h);
    mappingTo.d = 1u;
    gpu::UploadToTexture(copy, &mappingFrom, &mappingTo, true);
    gpu::EndCopyPass(copy);
    releaseStaging(staging);

    SDL_GPUColorTargetInfo target{};
    target.texture = destination;
    target.load_op = SDL_GPU_LOADOP_LOAD;
    target.store_op = SDL_GPU_STOREOP_STORE;
    GpuCommands *pass = gpu::BeginRenderPass(commands, &target, 1u, nullptr);
    gpu::BindGraphicsPipeline(pass, m_localCopyPipeline);
    const SDL_GPUViewport viewport{float(scissor.x), float(scissor.y), float(scissor.w), float(scissor.h), 0.0f, 1.0f};
    gpu::SetViewport(pass, &viewport);
    gpu::SetScissor(pass, &scissor);
    const SDL_GPUTextureSamplerBinding bindings[3] = {
        {source == destination ? m_localCopySnapshot : source, m_sampler},
        {m_localCopySnapshot, m_sampler},
        {m_localCopyMapping, m_sampler},
    };
    gpu::BindFragmentSamplers(pass, 0u, bindings, 3u);
    const uint32_t control[4] = {scale.shaderCode(), static_cast<uint32_t>(box.x), static_cast<uint32_t>(box.y), 0u};
    gpu::PushFragmentUniformData(commands, 0u, control, sizeof(control));
    gpu::DrawPrimitives(pass, 3u, 1u, 0u, 0u);
    gpu::EndRenderPass(pass);
    if (!finishCommands())
        return fail("SDL_SubmitGPUCommandBuffer(local copy)");
    return true;
}

bool SdlGpuDevice::reserveLocalCopy(uint32_t snapshotWidth, uint32_t snapshotHeight, uint32_t mappingWidth,
                                    uint32_t mappingHeight, std::string &error) {
    // Larger than a copy needs is fine: the shader fetches the snapshot at the
    // destination's own coordinates and the mapping at box-relative ones.
    if (m_localCopySnapshot &&
        (snapshotWidth > m_localCopySnapshotWidth || snapshotHeight > m_localCopySnapshotHeight)) {
        release(m_localCopySnapshot);
        m_localCopySnapshot = nullptr;
    }
    if (!m_localCopySnapshot) {
        m_localCopySnapshotWidth = std::max(snapshotWidth, m_localCopySnapshotWidth);
        m_localCopySnapshotHeight = std::max(snapshotHeight, m_localCopySnapshotHeight);
        SDL_GPUTextureCreateInfo info{};
        info.type = SDL_GPU_TEXTURETYPE_2D;
        info.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        info.width = m_localCopySnapshotWidth;
        info.height = m_localCopySnapshotHeight;
        info.layer_count_or_depth = 1u;
        info.num_levels = 1u;
        info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
        m_localCopySnapshot = SDL_CreateGPUTexture(m_device, &info);
        if (!m_localCopySnapshot) {
            error = std::string("SDL_CreateGPUTexture(local copy snapshot): ") + SDL_GetError();
            return false;
        }
    }
    if (m_localCopyMapping &&
        (mappingWidth > m_localCopyMappingWidth || mappingHeight > m_localCopyMappingHeight)) {
        release(m_localCopyMapping);
        m_localCopyMapping = nullptr;
    }
    if (!m_localCopyMapping) {
        m_localCopyMappingWidth = std::max(mappingWidth, m_localCopyMappingWidth);
        m_localCopyMappingHeight = std::max(mappingHeight, m_localCopyMappingHeight);
        SDL_GPUTextureCreateInfo info{};
        info.type = SDL_GPU_TEXTURETYPE_2D;
        info.format = SDL_GPU_TEXTUREFORMAT_R32G32B32A32_UINT;
        info.width = m_localCopyMappingWidth;
        info.height = m_localCopyMappingHeight;
        info.layer_count_or_depth = 1u;
        info.num_levels = 1u;
        info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
        m_localCopyMapping = SDL_CreateGPUTexture(m_device, &info);
        if (!m_localCopyMapping) {
            error = std::string("SDL_CreateGPUTexture(local copy mapping): ") + SDL_GetError();
            releaseLocalCopy();
            return false;
        }
    }
    return true;
}

void SdlGpuDevice::releaseLocalCopy() {
    if (m_localCopySnapshot)
        release(m_localCopySnapshot);
    if (m_localCopyMapping)
        release(m_localCopyMapping);
    m_localCopySnapshot = m_localCopyMapping = nullptr;
    m_localCopySnapshotWidth = m_localCopySnapshotHeight = 0u;
    m_localCopyMappingWidth = m_localCopyMappingHeight = 0u;
}

bool SdlGpuDevice::createIndex8(std::string &error) {
    SDL_GPUShaderCreateInfo vertexInfo{};
    vertexInfo.code = reinterpret_cast<const uint8_t *>(kGsReinterpretVertSpirv);
    vertexInfo.code_size = sizeof(kGsReinterpretVertSpirv);
    vertexInfo.entrypoint = "main";
    vertexInfo.format = SDL_GPU_SHADERFORMAT_SPIRV;
    vertexInfo.stage = SDL_GPU_SHADERSTAGE_VERTEX;
    SDL_GPUShaderCreateInfo fragmentInfo{};
    fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsIndex8FragSpirv);
    fragmentInfo.code_size = sizeof(kGsIndex8FragSpirv);
    fragmentInfo.entrypoint = "main";
    fragmentInfo.format = SDL_GPU_SHADERFORMAT_SPIRV;
    fragmentInfo.stage = SDL_GPU_SHADERSTAGE_FRAGMENT;
    fragmentInfo.num_samplers = 3u;
    fragmentInfo.num_uniform_buffers = 1u;
#ifdef DQ8_GFX_HAS_MSL
    if ((SDL_GetGPUShaderFormats(m_device) & SDL_GPU_SHADERFORMAT_MSL) != 0) {
        vertexInfo.code = reinterpret_cast<const uint8_t *>(kGsReinterpretVertSpirvMsl);
        vertexInfo.code_size = sizeof(kGsReinterpretVertSpirvMsl);
        vertexInfo.entrypoint = "main0";
        vertexInfo.format = SDL_GPU_SHADERFORMAT_MSL;
        fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsIndex8FragSpirvMsl);
        fragmentInfo.code_size = sizeof(kGsIndex8FragSpirvMsl);
        fragmentInfo.entrypoint = "main0";
        fragmentInfo.format = SDL_GPU_SHADERFORMAT_MSL;
    }
#endif
    SDL_GPUShader *vertex = SDL_CreateGPUShader(m_device, &vertexInfo);
    if (!vertex) {
        error = std::string("SDL_CreateGPUShader(index8 vertex): ") + SDL_GetError();
        return false;
    }
    SDL_GPUShader *fragment = SDL_CreateGPUShader(m_device, &fragmentInfo);
    if (!fragment) {
        error = std::string("SDL_CreateGPUShader(index8 fragment): ") + SDL_GetError();
        SDL_ReleaseGPUShader(m_device, vertex);
        return false;
    }
    SDL_GPUColorTargetDescription colorTarget{};
    colorTarget.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    SDL_GPUGraphicsPipelineCreateInfo info{};
    info.vertex_shader = vertex;
    info.fragment_shader = fragment;
    info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
    info.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    info.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
    info.target_info.color_target_descriptions = &colorTarget;
    info.target_info.num_color_targets = 1u;
    m_index8Pipeline = SDL_CreateGPUGraphicsPipeline(m_device, &info);
    SDL_ReleaseGPUShader(m_device, fragment);
    SDL_ReleaseGPUShader(m_device, vertex);
    // Failing part-way leaves nothing behind, so the next texture tries again.
    const auto fail = [&](const char *what) {
        error = std::string(what) + ": " + SDL_GetError();
        releaseIndex8();
        return false;
    };
    if (!m_index8Pipeline)
        return fail("SDL_CreateGPUGraphicsPipeline(index8)");

    SDL_GPUTextureCreateInfo texture{};
    texture.type = SDL_GPU_TEXTURETYPE_2D;
    texture.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    texture.layer_count_or_depth = 1u;
    texture.num_levels = 1u;
    texture.sample_count = SDL_GPU_SAMPLECOUNT_1;
    texture.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    texture.width = 256u;
    texture.height = 1u;
    m_index8Palette = SDL_CreateGPUTexture(m_device, &texture);
    texture.width = 128u;
    texture.height = 64u;
    m_index8Placement = SDL_CreateGPUTexture(m_device, &texture);
    if (!m_index8Palette || !m_index8Placement)
        return fail("SDL_CreateGPU*(index8 resources)");

    // Where each byte of a PSMT8 page lives in the same page read as CT32.
    std::array<uint16_t, 2048> wordPixel{};
    for (uint32_t y = 0u; y < 32u; ++y)
        for (uint32_t x = 0u; x < 64u; ++x)
            wordPixel[GSPSMCT32::addrPSMCT32(0u, 1u, x, y) >> 2u] = static_cast<uint16_t>(x | (y << 8u));
    Staging staging;
    if (!beginStaging(128u * 64u * 4u, staging))
        return fail("upload staging(index8 placement)");
    for (uint32_t y = 0u; y < 64u; ++y) {
        for (uint32_t x = 0u; x < 128u; ++x) {
            const uint32_t address = GSPSMT8::addrPSMT8(0u, 2u, x, y);
            const uint16_t pixel = wordPixel[address >> 2u];
            uint8_t *out = staging.data + (y * 128u + x) * 4u;
            out[0] = static_cast<uint8_t>(pixel & 0xffu);
            out[1] = static_cast<uint8_t>(pixel >> 8u);
            out[2] = static_cast<uint8_t>(address & 3u);
            out[3] = 0u;
        }
    }
    endStaging(staging);
    GpuCommands *commands = this->commands();
    GpuCommands *copy = gpu::BeginCopyPass(commands);
    const SDL_GPUTextureTransferInfo from{staging.buffer, staging.offset, 128u, 64u};
    SDL_GPUTextureRegion to{};
    to.texture = m_index8Placement;
    to.w = 128u;
    to.h = 64u;
    to.d = 1u;
    gpu::UploadToTexture(copy, &from, &to, false);
    gpu::EndCopyPass(copy);
    if (!finishCommands())
        return fail("SDL_SubmitGPUCommandBuffer(index8 placement)");
    return true;
}

void SdlGpuDevice::releaseIndex8() {
    if (m_index8Pipeline)
        SDL_ReleaseGPUGraphicsPipeline(m_device, m_index8Pipeline);
    if (m_index8Palette)
        release(m_index8Palette);
    if (m_index8Placement)
        release(m_index8Placement);
    m_index8Pipeline = nullptr;
    m_index8Palette = m_index8Placement = nullptr;
}

bool SdlGpuDevice::expandIndexed8(SDL_GPUTexture *target, const uint32_t *palette,
                                  SDL_GPUTexture *destination, uint32_t width, uint32_t height,
                                  const SDL_Rect &region, const std::array<uint32_t, 4> &pages,
                                  std::string &error) {
    if (!m_index8Pipeline && !createIndex8(error))
        return false;

    Staging staging;
    if (!beginStaging(256u * 4u, staging)) {
        error = std::string("upload staging(index8 palette): ") + SDL_GetError();
        return false;
    }
    std::memcpy(staging.data, palette, 256u * 4u);
    endStaging(staging);

    GpuCommands *commands = this->commands();
    GpuCommands *copy = gpu::BeginCopyPass(commands);
    const SDL_GPUTextureTransferInfo from{staging.buffer, staging.offset, 256u, 1u};
    SDL_GPUTextureRegion to{};
    to.texture = m_index8Palette;
    to.w = 256u;
    to.h = 1u;
    to.d = 1u;
    gpu::UploadToTexture(copy, &from, &to, true);
    gpu::EndCopyPass(copy);

    const bool whole = region.x == 0 && region.y == 0 && uint32_t(region.w) >= width && uint32_t(region.h) >= height;
    SDL_GPUColorTargetInfo colorTarget{};
    colorTarget.texture = destination;
    colorTarget.load_op = whole ? SDL_GPU_LOADOP_DONT_CARE : SDL_GPU_LOADOP_LOAD;
    colorTarget.store_op = SDL_GPU_STOREOP_STORE;
    GpuCommands *pass = gpu::BeginRenderPass(commands, &colorTarget, 1u, nullptr);
    gpu::BindGraphicsPipeline(pass, m_index8Pipeline);
    const SDL_GPUViewport viewport{0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f};
    gpu::SetViewport(pass, &viewport);
    gpu::SetScissor(pass, &region);
    const SDL_GPUTextureSamplerBinding bindings[3] = {
        {target, m_sampler}, {m_index8Palette, m_sampler}, {m_index8Placement, m_sampler}};
    gpu::BindFragmentSamplers(pass, 0u, bindings, 3u);
    gpu::PushFragmentUniformData(commands, 0u, pages.data(), sizeof(uint32_t) * pages.size());
    gpu::DrawPrimitives(pass, 3u, 1u, 0u, 0u);
    gpu::EndRenderPass(pass);
    if (!finishCommands()) {
        error = std::string("SDL_SubmitGPUCommandBuffer(index8): ") + SDL_GetError();
        return false;
    }
    return true;
}

SDL_GPUGraphicsPipeline *SdlGpuDevice::pipeline(const GsPipelineKey &key, std::string &error) {
    if (!m_device)
        return nullptr;
    if (auto found = m_pipelines.find(key); found != m_pipelines.end())
        return found->second;

    static constexpr std::array<SDL_GPUVertexAttribute, 5> kAttributes{{
        {0u, 0u, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, offsetof(GsGpuVertex, x)},
        {1u, 0u, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, offsetof(GsGpuVertex, z)},
        {2u, 0u, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, offsetof(GsGpuVertex, s)},
        {3u, 0u, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, offsetof(GsGpuVertex, r)},
        {4u, 0u, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, offsetof(GsGpuVertex, fog)},
    }};
    const SDL_GPUVertexBufferDescription bufferDescription{
        0u, sizeof(GsGpuVertex), SDL_GPU_VERTEXINPUTRATE_VERTEX, 0u};

    SDL_GPUColorTargetBlendState blend{};
    blend.enable_blend = key.blendEnabled != 0u;
    blend.src_color_blendfactor = static_cast<SDL_GPUBlendFactor>(key.sourceFactor);
    blend.dst_color_blendfactor = static_cast<SDL_GPUBlendFactor>(key.destinationFactor);
    blend.color_blend_op = static_cast<SDL_GPUBlendOp>(key.blendOperation);
    // GS ALPHA blends RGB only; the source alpha is stored unchanged, or
    // brought back from the factor it was made for the colours.
    blend.src_alpha_blendfactor = key.blendEnabled == GsPipelineKey::kBlendStoringAlpha
                                      ? SDL_GPU_BLENDFACTOR_CONSTANT_COLOR : SDL_GPU_BLENDFACTOR_ONE;
    blend.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
    blend.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
    blend.color_write_mask = key.colorWriteMask;
    blend.enable_color_write_mask = true;

    SDL_GPUColorTargetDescription colorTargets[GsPipelineKey::kPassAttachments]{};
    for (uint32_t i = 0u; i < GsPipelineKey::kPassAttachments; ++i) {
        colorTargets[i].format = static_cast<SDL_GPUTextureFormat>(key.colorFormat);
        colorTargets[i].blend_state = blend;
        if (i != 0u ? i != key.secondTarget : key.firstTarget == 0u) {
            colorTargets[i].blend_state.enable_blend = false;
            colorTargets[i].blend_state.color_write_mask = 0u;
        }
    }

    SDL_GPUGraphicsPipelineCreateInfo info{};
    info.vertex_shader = key.shaderVariant != 0u ? m_specialVertexShader : m_vertexShader;
    info.fragment_shader = key.shaderVariant != 0u ? variantShader(key.shaderVariant, key.secondTarget, error) : m_fragmentShader;
    if (!info.fragment_shader)
        return nullptr;
    info.vertex_input_state.vertex_buffer_descriptions = &bufferDescription;
    info.vertex_input_state.num_vertex_buffers = 1u;
    info.vertex_input_state.vertex_attributes = kAttributes.data();
    info.vertex_input_state.num_vertex_attributes =
        static_cast<uint32_t>(kAttributes.size());
    info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    // The GS has no backface culling; every primitive it is given is drawn.
    info.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
    info.rasterizer_state.front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE;
    info.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
    info.depth_stencil_state.compare_op = static_cast<SDL_GPUCompareOp>(key.depthCompare);
    info.depth_stencil_state.enable_depth_test = key.hasDepth != 0u;
    info.depth_stencil_state.enable_depth_write = key.hasDepth != 0u && key.depthWrite != 0u;
    info.target_info.color_target_descriptions = colorTargets;
    info.target_info.num_color_targets = key.manyTargets != 0u ? GsPipelineKey::kPassAttachments : 1u;
    info.target_info.has_depth_stencil_target = key.hasDepth != 0u;
    info.target_info.depth_stencil_format = static_cast<SDL_GPUTextureFormat>(key.depthFormat);

    const auto start = std::chrono::steady_clock::now();
    SDL_GPUGraphicsPipeline *pipeline = SDL_CreateGPUGraphicsPipeline(m_device, &info);
    if (!m_pipelineList.empty() && !m_preparingPipelines)
        std::fprintf(stderr, "[gfx] pipeline %zu made during the game in %.1f ms\n", m_pipelines.size() + 1u,
                     millisecondsSince(start));
    if (!pipeline) {
        error = std::string("SDL_CreateGPUGraphicsPipeline: ") + SDL_GetError();
        return nullptr;
    }
    m_pipelines.emplace(key, pipeline);
    notePipeline(key);
    return pipeline;
}

bool SdlGpuDevice::downloadTexture(SDL_GPUTexture *texture, uint32_t width, uint32_t height,
                                    std::vector<uint8_t> &out, std::string &error) {
    SDL_GPUDevice *device = m_device;
    if (!device || !texture) {
        error = "render target has no texture to download";
        return false;
    }
    const size_t bytes = static_cast<size_t>(width) * height * 4u;
    out.resize(bytes);

    SDL_GPUTransferBufferCreateInfo transferInfo{};
    transferInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    transferInfo.size = static_cast<uint32_t>(bytes);
    SDL_GPUTransferBuffer *download = SDL_CreateGPUTransferBuffer(device, &transferInfo);
    if (!download) {
        error = std::string("SDL_CreateGPUTransferBuffer(download): ") + SDL_GetError();
        return false;
    }

    // After whatever drew the texture.
    m_submitter.flush();
    SDL_GPUCommandBuffer *commands = SDL_AcquireGPUCommandBuffer(device);
    if (!commands) {
        error = std::string("SDL_AcquireGPUCommandBuffer(download): ") + SDL_GetError();
        SDL_ReleaseGPUTransferBuffer(device, download);
        return false;
    }
    SDL_GPUCopyPass *copy = SDL_BeginGPUCopyPass(commands);
    if (!copy) {
        error = std::string("SDL_BeginGPUCopyPass(download): ") + SDL_GetError();
        SDL_CancelGPUCommandBuffer(commands);
        SDL_ReleaseGPUTransferBuffer(device, download);
        return false;
    }
    SDL_GPUTextureRegion region{};
    region.texture = texture;
    region.w = width;
    region.h = height;
    region.d = 1u;
    SDL_GPUTextureTransferInfo destination{};
    destination.transfer_buffer = download;
    destination.pixels_per_row = width;
    destination.rows_per_layer = height;
    SDL_DownloadFromGPUTexture(copy, &region, &destination);
    SDL_EndGPUCopyPass(copy);

    SDL_GPUFence *fence = SDL_SubmitGPUCommandBufferAndAcquireFence(commands);
    if (!fence) {
        error = std::string("SDL_SubmitGPUCommandBufferAndAcquireFence(download): ") + SDL_GetError();
        SDL_ReleaseGPUTransferBuffer(device, download);
        return false;
    }
    SDL_GPUFence *fences[] = {fence};
    const bool waited = SDL_WaitForGPUFences(device, true, fences, 1u);
    SDL_ReleaseGPUFence(device, fence);
    if (!waited) {
        error = std::string("SDL_WaitForGPUFences(download): ") + SDL_GetError();
        SDL_ReleaseGPUTransferBuffer(device, download);
        return false;
    }
    void *mapped = SDL_MapGPUTransferBuffer(device, download, false);
    if (!mapped) {
        error = std::string("SDL_MapGPUTransferBuffer(download): ") + SDL_GetError();
        SDL_ReleaseGPUTransferBuffer(device, download);
        return false;
    }
    std::memcpy(out.data(), mapped, bytes);
    SDL_UnmapGPUTransferBuffer(device, download);
    SDL_ReleaseGPUTransferBuffer(device, download);
    return true;
}

} // namespace dq8::gfx
