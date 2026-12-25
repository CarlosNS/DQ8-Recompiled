#include "gfx/backends/sdlgpu/sdlgpu_device.h"
#include "gfx/backends/sdlgpu/sdlgpu_window.h"
#include "gfx/backends/sdlgpu/sdlgpu_window.h"

#include "gs_display.frag.spv.h"
#include "gs_display_safe.frag.spv.h"
#include "gs_display_solid.frag.spv.h"
#include "gs_present.vert.spv.h"
#include "gs_present_plain.frag.spv.h"
#include "gs_present_sharp.frag.spv.h"
#include "gs_reinterpret.vert.spv.h"
#ifdef DQ8_GFX_HAS_MSL
#include "gs_display.frag.msl.h"
#include "gs_reinterpret.vert.msl.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace dq8::gfx {

double sdlGpuDisplayAspect(const SdlGpuDisplayOptions &options, uint32_t sourceWidth,
                           uint32_t sourceHeight, uint32_t windowWidth, uint32_t windowHeight,
                           int gameWidescreen) {
    switch (options.aspect) {
    case SdlGpuAspect::Auto:
        return gameWidescreen == 1 ? 16.0 / 9.0 : 4.0 / 3.0;
    case SdlGpuAspect::Standard:
        return 4.0 / 3.0;
    case SdlGpuAspect::Wide:
        return 16.0 / 9.0;
    case SdlGpuAspect::Native:
        return double(std::max(sourceWidth, 1u)) / double(std::max(sourceHeight, 1u));
    case SdlGpuAspect::Stretch:
        break;
    }
    return double(std::max(windowWidth, 1u)) / double(std::max(windowHeight, 1u));
}

SdlGpuRect sdlGpuDisplayRect(const SdlGpuDisplayOptions &options, uint32_t sourceWidth,
                             uint32_t sourceHeight, uint32_t windowWidth, uint32_t windowHeight,
                             int gameWidescreen) {
    if (sourceWidth == 0u || sourceHeight == 0u || windowWidth == 0u || windowHeight == 0u)
        return {};
    const double aspect = sdlGpuDisplayAspect(options, sourceWidth, sourceHeight, windowWidth,
                                              windowHeight, gameWidescreen);
    double width = windowWidth;
    double height = width / aspect;
    if (height > windowHeight) {
        height = windowHeight;
        width = height * aspect;
    }
    if (options.integerScale && options.aspect != SdlGpuAspect::Stretch) {
        // The largest whole multiple of the source height whose width at this
        // aspect still fits; square pixels then come out exact on both axes.
        for (uint32_t factor = static_cast<uint32_t>(windowHeight / sourceHeight); factor >= 1u; --factor) {
            const double scaledHeight = double(sourceHeight) * factor;
            const double scaledWidth = options.aspect == SdlGpuAspect::Native
                                           ? double(sourceWidth) * factor
                                           : scaledHeight * aspect;
            if (scaledWidth <= windowWidth + 0.5) {
                width = scaledWidth;
                height = scaledHeight;
                break;
            }
        }
    }
    SdlGpuRect rect;
    rect.width = std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(width)), 1u, windowWidth);
    rect.height = std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(height)), 1u, windowHeight);
    rect.x = (windowWidth - rect.width) / 2u;
    rect.y = (windowHeight - rect.height) / 2u;
    return rect;
}

namespace {

enum class DisplayShader { Safe, Original, Solid };

const char *displayShaderName(DisplayShader shader) {
    switch (shader) {
    case DisplayShader::Safe: return "safe";
    case DisplayShader::Original: return "original";
    case DisplayShader::Solid: return "solid";
    }
    return "?";
}

// DQ8_GFX_DISPLAY_SHADER picks the composition shader for diagnosis:
// "safe" (default), "original" or "solid" (one colour, never correct).
DisplayShader requestedDisplayShader() {
    const char *value = std::getenv("DQ8_GFX_DISPLAY_SHADER");
    if (value && std::strcmp(value, "original") == 0)
        return DisplayShader::Original;
    if (value && std::strcmp(value, "solid") == 0)
        return DisplayShader::Solid;
    return DisplayShader::Safe;
}

// The CPU presentation's composition of one test pixel (CT32 circuits, no
// fixed alpha, background blend off): circuit 2 under circuit 1 at 2 * alpha.
uint32_t expectedComposition(uint32_t circuit1, uint32_t circuit2) {
    const int alpha = std::min(255, static_cast<int>(circuit1 >> 24u) * 2);
    uint32_t result = 0xff000000u;
    for (uint32_t shift = 0u; shift < 24u; shift += 8u) {
        const int c = static_cast<int>((circuit2 >> shift) & 255u);
        const int s = static_cast<int>((circuit1 >> shift) & 255u);
        const int value = std::clamp(c + ((s - c) * alpha) / 255, 0, 255);
        result |= static_cast<uint32_t>(value) << shift;
    }
    return result;
}

constexpr uint32_t kTestWidth = 8u;
constexpr uint32_t kTestHeight = 4u;

} // namespace

bool SdlGpuDevice::createDisplayPipeline(int shader, std::string &error) {
    SDL_GPUShaderCreateInfo vertexInfo{};
    vertexInfo.code = reinterpret_cast<const uint8_t *>(kGsReinterpretVertSpirv);
    vertexInfo.code_size = sizeof(kGsReinterpretVertSpirv);
    vertexInfo.entrypoint = "main";
    vertexInfo.format = SDL_GPU_SHADERFORMAT_SPIRV;
    vertexInfo.stage = SDL_GPU_SHADERSTAGE_VERTEX;
    SDL_GPUShaderCreateInfo fragmentInfo{};
    switch (static_cast<DisplayShader>(shader)) {
    case DisplayShader::Safe:
        fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsDisplaySafeFragSpirv);
        fragmentInfo.code_size = sizeof(kGsDisplaySafeFragSpirv);
        break;
    case DisplayShader::Original:
        fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsDisplayFragSpirv);
        fragmentInfo.code_size = sizeof(kGsDisplayFragSpirv);
        break;
    case DisplayShader::Solid:
        fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsDisplaySolidFragSpirv);
        fragmentInfo.code_size = sizeof(kGsDisplaySolidFragSpirv);
        break;
    }
    fragmentInfo.entrypoint = "main";
    fragmentInfo.format = SDL_GPU_SHADERFORMAT_SPIRV;
    fragmentInfo.stage = SDL_GPU_SHADERSTAGE_FRAGMENT;
    fragmentInfo.num_samplers = 2u;
    fragmentInfo.num_uniform_buffers = 1u;
#ifdef DQ8_GFX_HAS_MSL
    if ((SDL_GetGPUShaderFormats(m_device) & SDL_GPU_SHADERFORMAT_MSL) != 0) {
        vertexInfo.code = reinterpret_cast<const uint8_t *>(kGsReinterpretVertSpirvMsl);
        vertexInfo.code_size = sizeof(kGsReinterpretVertSpirvMsl);
        vertexInfo.entrypoint = "main0";
        vertexInfo.format = SDL_GPU_SHADERFORMAT_MSL;
        fragmentInfo.code = reinterpret_cast<const uint8_t *>(kGsDisplayFragSpirvMsl);
        fragmentInfo.code_size = sizeof(kGsDisplayFragSpirvMsl);
        fragmentInfo.entrypoint = "main0";
        fragmentInfo.format = SDL_GPU_SHADERFORMAT_MSL;
    }
#endif
    SDL_GPUShader *vertex = SDL_CreateGPUShader(m_device, &vertexInfo);
    if (!vertex) {
        error = std::string("SDL_CreateGPUShader(display vertex): ") + SDL_GetError();
        return false;
    }
    SDL_GPUShader *fragment = SDL_CreateGPUShader(m_device, &fragmentInfo);
    if (!fragment) {
        error = std::string("SDL_CreateGPUShader(display fragment): ") + SDL_GetError();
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
    m_displayPipeline = SDL_CreateGPUGraphicsPipeline(m_device, &info);
    SDL_ReleaseGPUShader(m_device, fragment);
    SDL_ReleaseGPUShader(m_device, vertex);
    if (!m_displayPipeline) {
        error = std::string("SDL_CreateGPUGraphicsPipeline(display): ") + SDL_GetError();
        return false;
    }
    return true;
}

bool SdlGpuDevice::drawDisplay(SDL_GPUTexture *circuit1, SDL_GPUTexture *circuit2,
                               SDL_GPUTexture *destination, uint32_t width, uint32_t height,
                               const GsDisplayUniforms &uniforms, GpuSubmissionFence &completed,
                               std::string &error) {
    // DQ8_GFX_DISPLAY_COPY=0: the blend all the same, to compare.
    static const bool mayCopy = [] {
        const char *value = std::getenv("DQ8_GFX_DISPLAY_COPY");
        return !value || std::strcmp(value, "0") != 0;
    }();
    SDL_Rect part{};
    bool copies = mayCopy && circuit1 == circuit2 && (SDL_GetGPUShaderFormats(m_device) & SDL_GPU_SHADERFORMAT_SPIRV) != 0 &&
                  copiesDisplay(uniforms, width, height, part);
    if (copies && !m_copyPipeline)
        m_copyPipeline = createPicturePipeline(kGsPresentPlainSpirv, sizeof(kGsPresentPlainSpirv),
                                               SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM);
    copies = copies && m_copyPipeline;
    GpuCommands *commands = this->commands();
    SDL_GPUColorTargetInfo target{};
    target.texture = destination;
    target.load_op = SDL_GPU_LOADOP_DONT_CARE;
    target.store_op = SDL_GPU_STOREOP_STORE;
    GpuCommands *pass = gpu::BeginRenderPass(commands, &target, 1u, nullptr);
    gpu::BindGraphicsPipeline(pass, copies ? m_copyPipeline : m_displayPipeline);
    const SDL_GPUViewport viewport{0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f};
    gpu::SetViewport(pass, &viewport);
    const SDL_GPUTextureSamplerBinding bindings[] = {{circuit1, m_sampler}, {circuit2, m_sampler}};
    if (copies) {
        gpu::BindFragmentSamplers(pass, 0u, bindings, 1u);
        const float across = float(uniforms.sizes[0]), down = float(uniforms.sizes[1]);
        const float shown[4] = {float(part.x) / across, float(part.y) / down, float(part.w) / across, float(part.h) / down};
        gpu::PushFragmentUniformData(commands, 0u, shown, sizeof(shown));
    } else {
        gpu::BindFragmentSamplers(pass, 0u, bindings, 2u);
        gpu::PushFragmentUniformData(commands, 0u, &uniforms, sizeof(uniforms));
    }
    gpu::DrawPrimitives(pass, 3u, 1u, 0u, 0u);
    gpu::EndRenderPass(pass);
    if (!submitCommands(&completed)) {
        error = std::string("SDL_SubmitGPUCommandBufferAndAcquireFence(display): ") + SDL_GetError();
        return false;
    }
    return true;
}

// One picture over a whole viewport of a target of `format`.
SDL_GPUGraphicsPipeline *SdlGpuDevice::createPicturePipeline(const uint32_t *code, size_t bytes,
                                                             SDL_GPUTextureFormat format) {
    SDL_GPUShaderCreateInfo vertexInfo{};
    vertexInfo.code = reinterpret_cast<const uint8_t *>(kGsPresentVertSpirv);
    vertexInfo.code_size = sizeof(kGsPresentVertSpirv);
    vertexInfo.entrypoint = "main";
    vertexInfo.format = SDL_GPU_SHADERFORMAT_SPIRV;
    vertexInfo.stage = SDL_GPU_SHADERSTAGE_VERTEX;
    SDL_GPUShaderCreateInfo fragmentInfo = vertexInfo;
    fragmentInfo.code = reinterpret_cast<const uint8_t *>(code);
    fragmentInfo.code_size = bytes;
    fragmentInfo.stage = SDL_GPU_SHADERSTAGE_FRAGMENT;
    fragmentInfo.num_samplers = 1u;
    fragmentInfo.num_uniform_buffers = 1u;
    SDL_GPUShader *vertex = SDL_CreateGPUShader(m_device, &vertexInfo);
    SDL_GPUShader *fragment = SDL_CreateGPUShader(m_device, &fragmentInfo);
    SDL_GPUGraphicsPipeline *pipeline = nullptr;
    if (vertex && fragment) {
        SDL_GPUColorTargetDescription colorTarget{};
        colorTarget.format = format;
        SDL_GPUGraphicsPipelineCreateInfo info{};
        info.vertex_shader = vertex;
        info.fragment_shader = fragment;
        info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
        info.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
        info.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
        info.target_info.color_target_descriptions = &colorTarget;
        info.target_info.num_color_targets = 1u;
        pipeline = SDL_CreateGPUGraphicsPipeline(m_device, &info);
    }
    if (vertex)
        SDL_ReleaseGPUShader(m_device, vertex);
    if (fragment)
        SDL_ReleaseGPUShader(m_device, fragment);
    return pipeline;
}

namespace {

// The row of its target a circuit reads for a row of the picture, as
// sourceTexel() in gs_display_safe.frag has it.
uint32_t displayRow(const GsDisplayUniforms &uniforms, uint32_t originY, uint32_t y) {
    const uint32_t code = uniforms.control[0];
    const uint32_t times = code == 14u ? 3u : code == 15u ? 1u : code, over = code == 14u ? 4u : code == 15u ? 2u : 1u;
    const uint32_t nativeY = ((2u * y + 1u) * over) / (2u * times);
    const uint32_t sourceY = originY + (uniforms.control[1] != 0u ? nativeY / 2u : nativeY);
    return code >= 14u ? ((2u * sourceY + 1u) * times) / (2u * over) : sourceY * times + y % times;
}

uint32_t displayColumn(const GsDisplayUniforms &uniforms, uint32_t originX) {
    const uint32_t code = uniforms.control[0];
    const uint32_t times = code == 14u ? 3u : code == 15u ? 1u : code, over = code == 14u ? 4u : code == 15u ? 2u : 1u;
    return (2u * originX * times + over - 1u) / (2u * over);
}

} // namespace

// Two circuits that read the same pixels give them back, whatever the blend.
// DQ8 sets them so, and working the blend out all the same takes a TrimUI
// Smart Pro 13 ms a picture.
bool SdlGpuDevice::copiesDisplay(const GsDisplayUniforms &uniforms, uint32_t width, uint32_t height, SDL_Rect &part) const {
    const uint32_t *one = uniforms.circuit1, *two = uniforms.circuit2;
    if (uniforms.control[3] != 0u || one[0] != two[0] || one[1] != two[1] || two[2] < width || two[3] < height ||
        uniforms.sizes[0] != uniforms.sizes[2] || uniforms.sizes[1] != uniforms.sizes[3])
        return false;
    const uint32_t x = displayColumn(uniforms, two[0]), y = displayRow(uniforms, two[1], 0u);
    if (x + width > uniforms.sizes[2] || y + height > uniforms.sizes[3])
        return false;
    for (uint32_t row = 0u; row < height; ++row)
        if (displayRow(uniforms, two[1], row) != y + row)
            return false;
    part = {static_cast<int>(x), static_cast<int>(y), static_cast<int>(width), static_cast<int>(height)};
    return true;
}

// The window thread's: a pipeline of its own per colour format of the window.
bool SdlGpuDevice::createSharpPipeline(SDL_GPUTextureFormat format) {
    if (m_sharpPipeline && m_sharpFormat == format)
        return true;
    if (m_sharpFailed || (SDL_GetGPUShaderFormats(m_device) & SDL_GPU_SHADERFORMAT_SPIRV) == 0)
        return false;
    if (m_sharpPipeline)
        SDL_ReleaseGPUGraphicsPipeline(m_device, m_sharpPipeline);
    m_sharpPipeline = nullptr;
    if (!m_linearSampler) {
        SDL_GPUSamplerCreateInfo sampler{};
        sampler.min_filter = sampler.mag_filter = SDL_GPU_FILTER_LINEAR;
        sampler.address_mode_u = sampler.address_mode_v = sampler.address_mode_w =
            SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
        m_linearSampler = SDL_CreateGPUSampler(m_device, &sampler);
    }
    if (m_linearSampler)
        m_sharpPipeline = createPicturePipeline(kGsPresentSharpSpirv, sizeof(kGsPresentSharpSpirv), format);
    m_sharpFormat = format;
    m_sharpFailed = m_sharpPipeline == nullptr;
    if (m_sharpFailed)
        std::fprintf(stderr, "[gfx] sharp picture in two passes: %s\n", SDL_GetError());
    return !m_sharpFailed;
}

bool SdlGpuDevice::drawSharp(SDL_GPUCommandBuffer *commands, SDL_GPUTexture *source, uint32_t textureWidth,
                             uint32_t textureHeight, uint32_t width, uint32_t height, uint32_t factorX, uint32_t factorY,
                             SDL_GPUTexture *destination, SDL_GPUTextureFormat format, SdlGpuRect rect) {
    if (!createSharpPipeline(format))
        return false;
    SDL_GPUColorTargetInfo target{};
    target.texture = destination;
    target.load_op = SDL_GPU_LOADOP_CLEAR;
    target.store_op = SDL_GPU_STOREOP_STORE;
    target.clear_color = SDL_FColor{0.0f, 0.0f, 0.0f, 1.0f};
    SDL_GPURenderPass *pass = SDL_BeginGPURenderPass(commands, &target, 1u, nullptr);
    if (!pass)
        return false;
    SDL_BindGPUGraphicsPipeline(pass, m_sharpPipeline);
    const SDL_GPUViewport viewport{float(rect.x), float(rect.y), float(rect.width), float(rect.height), 0.0f, 1.0f};
    SDL_SetGPUViewport(pass, &viewport);
    // The triangle reaches beyond the viewport.
    const SDL_Rect scissor{int(rect.x), int(rect.y), int(rect.width), int(rect.height)};
    SDL_SetGPUScissor(pass, &scissor);
    const SDL_GPUTextureSamplerBinding binding{source, m_linearSampler};
    SDL_BindGPUFragmentSamplers(pass, 0u, &binding, 1u);
    const float parameters[6] = {float(width),   float(height),       float(factorX),
                                 float(factorY), float(textureWidth), float(textureHeight)};
    SDL_PushGPUFragmentUniformData(commands, 0u, parameters, sizeof(parameters));
    SDL_DrawGPUPrimitives(pass, 3u, 1u, 0u, 0u);
    SDL_EndGPURenderPass(pass);
    return true;
}

// Composes two small known circuits and compares every pixel with the CPU
// presentation's result. `detail` says what came out when it differs.
bool SdlGpuDevice::testDisplayComposition(std::string &detail) {
    uint32_t pixels1[kTestWidth * kTestHeight];
    uint32_t pixels2[kTestWidth * kTestHeight];
    for (uint32_t i = 0u; i < kTestWidth * kTestHeight; ++i) {
        // Varied colours, alphas 0..128 and above, and both blend directions.
        pixels1[i] = (i * 37u + 11u) | ((255u - i * 29u) & 255u) << 8u | ((i * 53u + 90u) & 255u) << 16u |
                     ((i * 9u) & 255u) << 24u;
        pixels2[i] = ((200u - i * 5u) & 255u) | ((i * 71u) & 255u) << 8u | ((40u + i * 3u) & 255u) << 16u |
                     0x80000000u;
    }
    SDL_GPUTextureCreateInfo info{};
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    info.width = kTestWidth;
    info.height = kTestHeight;
    info.layer_count_or_depth = 1u;
    info.num_levels = 1u;
    info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COLOR_TARGET;
    SDL_GPUTexture *circuit1 = SDL_CreateGPUTexture(m_device, &info);
    SDL_GPUTexture *circuit2 = SDL_CreateGPUTexture(m_device, &info);
    SDL_GPUTexture *destination = SDL_CreateGPUTexture(m_device, &info);
    SDL_GPUTransferBufferCreateInfo uploadInfo{};
    uploadInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    uploadInfo.size = sizeof(pixels1) + sizeof(pixels2);
    SDL_GPUTransferBuffer *upload = SDL_CreateGPUTransferBuffer(m_device, &uploadInfo);
    const auto releaseAll = [&] {
        if (upload) release(upload);
        if (circuit1) release(circuit1);
        if (circuit2) release(circuit2);
        if (destination) release(destination);
    };
    if (!circuit1 || !circuit2 || !destination || !upload) {
        detail = std::string("test resources: ") + SDL_GetError();
        releaseAll();
        return false;
    }
    if (void *mapped = SDL_MapGPUTransferBuffer(m_device, upload, false)) {
        std::memcpy(mapped, pixels1, sizeof(pixels1));
        std::memcpy(static_cast<uint8_t *>(mapped) + sizeof(pixels1), pixels2, sizeof(pixels2));
        SDL_UnmapGPUTransferBuffer(m_device, upload);
    } else {
        detail = std::string("SDL_MapGPUTransferBuffer: ") + SDL_GetError();
        releaseAll();
        return false;
    }
    GpuCommands *commands = this->commands();
    GpuCommands *copy = gpu::BeginCopyPass(commands);
    for (uint32_t which = 0u; which < 2u; ++which) {
        SDL_GPUTextureTransferInfo source{};
        source.transfer_buffer = upload;
        source.offset = which * sizeof(pixels1);
        source.pixels_per_row = kTestWidth;
        source.rows_per_layer = kTestHeight;
        SDL_GPUTextureRegion region{};
        region.texture = which ? circuit2 : circuit1;
        region.w = kTestWidth;
        region.h = kTestHeight;
        region.d = 1u;
        gpu::UploadToTexture(copy, &source, &region, false);
    }
    gpu::EndCopyPass(copy);
    finishCommands();

    GsDisplayUniforms uniforms{};
    uniforms.control[0] = 1u;
    uniforms.circuit1[2] = uniforms.circuit2[2] = kTestWidth;
    uniforms.circuit1[3] = uniforms.circuit2[3] = kTestHeight;
    uniforms.sizes[0] = uniforms.sizes[2] = kTestWidth;
    uniforms.sizes[1] = uniforms.sizes[3] = kTestHeight;
    GpuSubmissionFence fence;
    std::string error;
    if (!drawDisplay(circuit1, circuit2, destination, kTestWidth, kTestHeight, uniforms, fence, error)) {
        detail = error;
        releaseAll();
        return false;
    }
    m_submitter.settle(fence);
    std::vector<uint8_t> result;
    if (!downloadTexture(destination, kTestWidth, kTestHeight, result, error)) {
        detail = error;
        releaseAll();
        return false;
    }
    releaseAll();
    for (uint32_t i = 0u; i < kTestWidth * kTestHeight; ++i) {
        uint32_t got = 0u;
        std::memcpy(&got, result.data() + i * 4u, 4u);
        const uint32_t want = expectedComposition(pixels1[i], pixels2[i]);
        if (got != want) {
            char text[96];
            std::snprintf(text, sizeof(text), "pixel %u is %08x, expected %08x", i, got, want);
            detail = text;
            return false;
        }
    }
    return true;
}

bool SdlGpuDevice::ensureDisplayComposition() {
    if (m_displayPipeline)
        return true;
    if (m_displayCompositionChecked)
        return false;
    m_displayCompositionChecked = true;
    // The requested shader first, then the other real one; a driver that gets
    // neither right composes on the CPU, which the backend does whenever this
    // returns false.
    const DisplayShader requested = requestedDisplayShader();
    DisplayShader order[2] = {requested, requested == DisplayShader::Original ? DisplayShader::Safe
                                                                               : DisplayShader::Original};
    const size_t tries = requested == DisplayShader::Solid ? 1u : 2u;
    for (size_t i = 0u; i < tries; ++i) {
        std::string error;
        if (!createDisplayPipeline(static_cast<int>(order[i]), error)) {
            std::fprintf(stderr, "[gfx] display composition (%s shader): %s\n",
                         displayShaderName(order[i]), error.c_str());
            continue;
        }
        std::string detail;
        if (testDisplayComposition(detail)) {
            std::fprintf(stderr, "[gfx] display composition on the GPU (%s shader) passed its check\n",
                         displayShaderName(order[i]));
            return true;
        }
        std::fprintf(stderr, "[gfx] display composition on the GPU (%s shader) is wrong on this driver: %s\n",
                     displayShaderName(order[i]), detail.c_str());
        SDL_ReleaseGPUGraphicsPipeline(m_device, m_displayPipeline);
        m_displayPipeline = nullptr;
    }
    std::fprintf(stderr, "[gfx] the final picture is put together on the CPU instead\n");
    return false;
}

bool SdlGpuDevice::composeDisplay(SDL_GPUTexture *circuit1, SDL_GPUTexture *circuit2,
                                  SDL_GPUTexture *destination, uint32_t width, uint32_t height,
                                  const GsDisplayUniforms &uniforms, GpuSubmissionFence &completed, std::string &error) {
    if (!ensureDisplayComposition()) {
        error = "display composition on the GPU is unavailable on this driver";
        return false;
    }
    return drawDisplay(circuit1, circuit2, destination, width, height, uniforms, completed, error);
}

} // namespace dq8::gfx
