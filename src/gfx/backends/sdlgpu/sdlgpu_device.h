// SDL3 GPU device, shader modules and the graphics-pipeline cache.
//
// Separated from the backend so pipeline state translation -- the part that
// encodes GS semantics -- can be read and tested without a device.
#pragma once

#include "gfx/backends/sdlgpu/sdlgpu_scale.h"
#include "gfx/backends/sdlgpu/sdlgpu_submitter.h"
#include "gfx/gs/gs_state.h"

#include <SDL3/SDL_gpu.h>

#include <array>
#include <cstdint>
#include <thread>
#include <atomic>
#include <iosfwd>
#include <string>
#include <unordered_map>
#include <vector>

namespace dq8::gfx {

// How a GS ALPHA equation was mapped onto the host blend unit.
//
// out = (A - B) * C / 128 + D, with A/B/D in {Cs, Cd, 0} and C in {As, Ad,
// FIX}. Every term is linear in Cs and Cd with at most one shared factor, so
// nearly all of the 3*3*3*3 combinations land on a fixed-function blend. The
// exceptions are the ones needing a coefficient of (1 + C) on an operand,
// which no blend factor can express; those are reported inexact and
// approximated rather than silently mapped.
struct GsBlendTranslation {
    bool enabled = false;
    SDL_GPUBlendFactor sourceFactor = SDL_GPU_BLENDFACTOR_ONE;
    SDL_GPUBlendFactor destinationFactor = SDL_GPU_BLENDFACTOR_ZERO;
    SDL_GPUBlendOp operation = SDL_GPU_BLENDOP_ADD;
    // Set when C is FIX; the caller programs it with SDL_SetGPUBlendConstants.
    bool usesConstant = false;
    float constant = 0.0f;
    // False when the equation had to be approximated.
    bool exact = true;
};

GsBlendTranslation gsTranslateBlend(const GsAlphaState &alpha, bool blendEnabled);

// GS depth compares are reversed relative to the usual convention: a larger Z
// is nearer.
SDL_GPUCompareOp gsTranslateDepthCompare(GsDepthTest test, bool enabled);

// Uniform blocks, laid out to match the two shaders.
struct GsVertexUniforms {
    float targetSize[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float adjust[4] = {0.0f, 0.0f, 1.0f, 0.0f};
};

struct GsFragmentUniforms {
    uint32_t control[4] = {0u, 0u, 0u, 0u};
    float fog[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float textureSize[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float region[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float misc[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    uint32_t blend[4] = {};
};

// Layers of a blur drawn together; must match gs_blur_taps.frag.
struct GsBlurUniforms {
    static constexpr uint32_t kMaxLayers = 4u;
    struct Layer {
        // Texel sampled at a position: position * xy + zw.
        float map[4] = {1.0f, 1.0f, 0.0f, 0.0f};
        // The pixels it draws, x1 and y1 past the last.
        float area[4] = {};
        float color[4] = {};
    } layers[kMaxLayers];
};

struct GsDisplayUniforms {
    uint32_t control[4]{}; // scale code, half-height source, fixed alpha, background blend
    uint32_t circuit1[4]{}; // native origin x/y, scaled output width/height
    uint32_t circuit2[4]{};
    uint32_t format[4]{}; // PSM1, PSM2, ALP, BGCOLOR
    uint32_t sizes[4]{}; // circuit 1 texture width/height, circuit 2 texture width/height
};

// Feature bits in GsFragmentUniforms::control[0]; must match gs_draw.frag.
inline constexpr uint32_t kFragFlagTme = 1u << 0u;
inline constexpr uint32_t kFragFlagFst = 1u << 1u;
inline constexpr uint32_t kFragFlagTcc = 1u << 2u;
inline constexpr uint32_t kFragFlagFge = 1u << 3u;
inline constexpr uint32_t kFragFlagAte = 1u << 4u;
inline constexpr uint32_t kFragFlagLinear = 1u << 5u;
// Point-sampled UV (2D) draw into an upscaled target: take each texel where
// the GS would, at the native pixel's sample point. The target's scale sits
// at kFragTargetScaleShift.
inline constexpr uint32_t kFragFlagNativeGrid = 1u << 6u;
inline constexpr uint32_t kFragTargetScaleShift = 24u;

// What the specialised fragment shader is compiled for: the answers to every
// question the general one asks at run time. One word, laid out as gs_draw.frag
// takes it apart; 0 is the general shader.
struct GsShaderVariant {
    static constexpr uint32_t kAlphaTestShift = 7u;
    static constexpr uint32_t kTextureFunctionShift = 10u;
    static constexpr uint32_t kWrapShift = 12u;
    static constexpr uint32_t kSourceScaleShift = 16u;
    static constexpr uint32_t kSourceFormatShift = 20u;
    static constexpr uint32_t kTargetScaleShift = 22u;
    static constexpr uint32_t kHardwareSampling = 1u << 26u;
    static constexpr uint32_t kSpecialised = 1u << 31u;
    // Another shader altogether, gs_blur_taps.frag: the number of layers in
    // the lowest bits and the target's scale at kSourceScaleShift.
    static constexpr uint32_t kBlurTaps = 1u << 30u;
    // And another, gs_page_copy.frag.
    static constexpr uint32_t kPageCopy = 1u << 29u;
};

// The variant a draw with these uniforms needs. Draws that differ only in
// something their shader never looks at get the same one.
uint32_t gsShaderVariant(const GsFragmentUniforms &uniforms, bool hardwareSampling);

struct GsPipelineKey {
    uint32_t colorFormat = 0u;
    uint32_t depthFormat = 0u;
    uint32_t shaderVariant = 0u;
    uint8_t hasDepth = 0u;
    uint8_t depthCompare = 0u;
    uint8_t depthWrite = 0u;
    uint8_t colorWriteMask = 0xfu;
    uint8_t blendEnabled = 0u; // or kBlendStoringAlpha
    uint8_t sourceFactor = 0u;
    uint8_t destinationFactor = 0u;
    uint8_t blendOperation = 0u;
    // In a pass with kPassAttachments colour targets instead of one, all of
    // the same format: which it writes besides the first (0: none), and
    // whether it writes the first.
    uint8_t manyTargets = 0u;
    uint8_t secondTarget = 0u;
    uint8_t firstTarget = 1u;
    static constexpr uint32_t kPassAttachments = 4u;
    // Blends with an alpha the shader scaled by 255/128, and stores it scaled
    // back by the blend constant.
    static constexpr uint8_t kBlendStoringAlpha = 2u;

    bool operator==(const GsPipelineKey &other) const = default;
};

struct GsPipelineKeyHash {
    size_t operator()(const GsPipelineKey &key) const;
};

struct SdlGpuRect;

class SdlGpuDevice {
public:
    SdlGpuDevice() = default;
    ~SdlGpuDevice();

    SdlGpuDevice(const SdlGpuDevice &) = delete;
    SdlGpuDevice &operator=(const SdlGpuDevice &) = delete;

    bool create(std::string &error);
    void destroy();

    SDL_GPUDevice *handle() const { return m_device; }
    bool valid() const { return m_device != nullptr; }
    std::string driverName() const;

    // Depth format chosen at creation from what the device actually supports.
    SDL_GPUTextureFormat depthFormat() const { return m_depthFormat; }

    // The renderer's work for a frame is noted down in one list, submitted
    // when the frame is presented or its results are read back: a submission
    // costs a small device milliseconds. Every call below belongs to the
    // thread holding the backend's lock; the window thread records and
    // submits SDL command buffers of its own.
    GpuCommands *commands() { return &m_work.main; }
    // Into an upload buffer from reserve(), by the time this work is submitted.
    void copyVertices(GsGpuVertices &vertices, GsGpuIndices &indices, uint8_t *to) {
        m_work.copyVertices(vertices, indices, to);
    }
    // A copy pass whose uploads all happen before anything in commands(), for
    // data the work recorded so far does not use. It needs no gap between
    // render passes.
    GpuCommands *earlyUploads();
    // Instead of SDL_ReleaseGPU...: the work noted down may still use them.
    void release(SDL_GPUTexture *texture) { m_work.releasedTextures.push_back(texture); }
    // The window reads the texture of a render target itself instead of a copy.
    // Until every reader has given it back nobody writes to it: whoever wants
    // to draws into another one and lets go of it.
    void lend(SDL_GPUTexture *texture);
    bool lent(SDL_GPUTexture *texture) const;
    // Once the GPU has finished with that reader. `width`, `height`: its size.
    void giveBack(SDL_GPUTexture *texture, uint32_t width, uint32_t height);
    // Instead of release(), for a texture that may be lent.
    void letGo(SDL_GPUTexture *texture);
    // One for a colour target, new or given back; what it holds is of no use.
    SDL_GPUTexture *colorTexture(uint32_t width, uint32_t height);
    void release(SDL_GPUBuffer *buffer) { m_work.releasedBuffers.push_back(buffer); }
    void release(SDL_GPUTransferBuffer *buffer) { m_work.releasedTransferBuffers.push_back(buffer); }
    // The next render pass begun on commands() draws only inside this
    // rectangle of its targets (physical pixels), so a tile-based GPU need not
    // load and store the rest. Without the project's SDL it covers them all.
    void limitNextPass(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1);
    // Targets whose contents nobody needs after the work noted so far. Holds
    // until the next call, or until that is submitted.
    std::vector<SDL_GPUTexture *> &passingTargets() { return m_work.passing; }
    // Ends one operation in commands(). Submits when much is already queued,
    // or always with DQ8_GFX_SUBMIT_EACH=1.
    // `work`: how much was recorded, in draws or anything of that size.
    bool finishCommands(uint32_t work = 1u);
    // Submits everything recorded. `fence`, when given, completes with it;
    // submitter() waits for it.
    bool submitCommands(GpuSubmissionFence *fence = nullptr);
    GpuSubmitter &submitter() { return m_submitter; }
    // Changes at each submission: a texture last used under another serial is
    // not read by any work still open.
    uint64_t serial() const { return m_serial; }

    // Upload buffers used one after another, each from its start to its end. One
    // is used again once SDL has been told of everything that reads it: it then
    // cycles the buffer if the GPU has not finished either.
    struct UploadBuffers {
        struct Buffer {
            SDL_GPUTransferBuffer *buffer = nullptr;
            uint32_t size = 0u;
            uint64_t serial = 0u; // of the last work that reads it
        };
        uint32_t size = 0u; // of each; more only where one piece needs it
        // Of all: past it, one waits for the GPU to finish with a buffer rather
        // than make another. Only what a single submission needs goes over it.
        uint32_t most = 0u;
        std::vector<Buffer> buffers;
        size_t current = 0u;
        uint32_t used = 0u;
    };
    // Room for an upload, from buffers shared by all of them. Write the data,
    // call endStaging, record the copies, then releaseStaging.
    struct Staging {
        SDL_GPUTransferBuffer *buffer = nullptr;
        uint32_t offset = 0u;
        uint8_t *data = nullptr;
    };
    bool beginStaging(uint32_t bytes, Staging &staging) { return reserve(m_staging, bytes, 256u, staging); }
    // The same from other buffers, at a multiple of `alignment`.
    bool reserve(UploadBuffers &from, uint32_t bytes, uint32_t alignment, Staging &staging);
    bool nextBuffer(UploadBuffers &from, uint32_t bytes);
    // The work open now reads from the buffer last reserved.
    void noteUse(UploadBuffers &from);
    void releaseBuffers(UploadBuffers &from);
    void endStaging(const Staging &staging);
    void releaseStaging(const Staging &staging);

    // Pipelines are created on demand and live for the device's lifetime;
    // the set of distinct GS states a game uses is small and bounded.
    SDL_GPUGraphicsPipeline *pipeline(const GsPipelineKey &key, std::string &error);
    // Compiling one can take a small GPU's driver most of a second, in the
    // middle of a scene. With DQ8_GFX_PIPELINE_DIR set, that directory keeps
    // pipelines.txt, the pipelines any run has needed, which create() makes
    // before the game starts, and (with the project's SDL) pipelines.bin, the
    // driver's compiled code. Call once per frame: saves the latter a few
    // seconds after the last new pipeline.
    void keepPipelines();

    // Reinterprets identical GS pages between CT32 and CT16 views, of
    // width x height GS pixels held at `scale`.
    // The caller validates extents/ownership and commits their state afterward.
    bool reinterpretColor(SDL_GPUTexture *source, SDL_GPUTexture *destination,
                          uint32_t width, uint32_t height, bool destination16, GsScale scale,
                          std::string &error);

    // Builds an 8-bit indexed texture from the CT32 target holding its bytes,
    // through `palette` (256 RGBA8). `pages`: the texture's base page and pages
    // per row, then the target's; the target must cover every page read.
    bool expandIndexed8(SDL_GPUTexture *target, const uint32_t *palette, SDL_GPUTexture *destination,
                        uint32_t width, uint32_t height, const SDL_Rect &region,
                        const std::array<uint32_t, 4> &pages, std::string &error);

    // A GS local-to-local transfer between CT32 targets at the same scale.
    // `mapping` holds four codes per pixel of `box` in the destination (see
    // gs_local_copy.frag). `source` may be `destination`; both are read from
    // before the pass writes.
    bool localCopy(SDL_GPUTexture *source, SDL_GPUTexture *destination, uint32_t width, uint32_t height,
                   GsScale scale, const SDL_Rect &box, const std::vector<uint32_t> &mapping,
                   std::string &error);

    bool composeDisplay(SDL_GPUTexture *circuit1, SDL_GPUTexture *circuit2,
                        SDL_GPUTexture *destination, uint32_t width, uint32_t height,
                        const GsDisplayUniforms &uniforms, GpuSubmissionFence &completed, std::string &error);

    // Whether composing two circuits that read one target gives back `part` of
    // it as it is, alpha apart.
    bool copiesDisplay(const GsDisplayUniforms &uniforms, uint32_t width, uint32_t height, SDL_Rect &part) const;

    // Creates the composition pipeline and checks it once against the CPU
    // result on a small test picture (some drivers compose nothing). False:
    // the caller composes on the CPU.
    bool ensureDisplayComposition();

    bool downloadTexture(SDL_GPUTexture *texture, uint32_t width, uint32_t height,
                         std::vector<uint8_t> &pixels, std::string &error);

    // One point-sampled clamp sampler. Filtering and GS wrap modes are done in
    // the fragment shader, which needs raw texel fetches, so the sampler's own
    // parameters never vary.
    SDL_GPUSampler *sampler() const { return m_sampler; }
    // The Sharp filter in one pass, black around `rect`; false when it cannot be.
    // Only from the window thread.
    // The picture is the first width x height pixels of a texture that may be
    // larger. With factors of 1 it is plain bilinear.
    bool drawSharp(SDL_GPUCommandBuffer *commands, SDL_GPUTexture *source, uint32_t textureWidth,
                   uint32_t textureHeight, uint32_t width, uint32_t height,
                   uint32_t factorX, uint32_t factorY, SDL_GPUTexture *destination, SDL_GPUTextureFormat format,
                   SdlGpuRect rect);
    // Bilinear, wrapping each axis by repetition or at the edge.
    SDL_GPUSampler *filteringSampler(bool repeatU, bool repeatV, bool filters = true) const {
        return m_filteringSamplers[(repeatU ? 1u : 0u) | (repeatV ? 2u : 0u) | (filters ? 0u : 4u)];
    }
    // False: the general shader draws everything (Metal, DQ8_GFX_SHADER=general,
    // or a driver that rejected a specialised one).
    bool specialisedShaders() const { return m_specialisedShaders; }
    uint64_t submissions() const { return m_submissions; }

    // Makes the pipelines earlier runs needed at this resolution
    // (DQ8_GFX_PIPELINE_DIR), so that none has to be made during the game.
    void prepareKnownPipelines(GsScale scale);
    void preparePipelines(std::istream &list, GsScale scale);

    size_t pipelineCount() const { return m_pipelines.size() + (m_reinterpretPipeline ? 1u : 0u) + (m_displayPipeline ? 1u : 0u); }
    bool framebufferFetch() const { return m_framebufferFetch; }

private:
    SDL_GPUDevice *m_device = nullptr;
    GpuSubmitter m_submitter;
    SDL_GPUShader *m_vertexShader = nullptr;
    // Goes with the specialised fragment shaders.
    SDL_GPUShader *m_specialVertexShader = nullptr;
    SDL_GPUShader *m_fragmentShader = nullptr;
    SDL_GPUSampler *m_sampler = nullptr;
    std::array<SDL_GPUSampler *, 8> m_filteringSamplers{}; // the last four do not
    bool m_specialisedShaders = false;
    // By variant, with the second target above it.
    std::unordered_map<uint64_t, SDL_GPUShader *> m_variantShaders;
    SDL_GPUShader *variantShader(uint32_t variant, uint32_t secondTarget, std::string &error);

    GpuWork m_work;
    uint32_t m_operations = 0u;
    uint64_t m_stagedBytes = 0u;
    uint64_t m_serial = 1u;
    uint64_t m_submissions = 0u;
    UploadBuffers m_staging{1u * 1024u * 1024u, 32u * 1024u * 1024u, {}, 0u, 0u};
    SDL_GPUTextureFormat m_depthFormat = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    bool m_framebufferFetch = false;
    bool createIndex8(std::string &error);
    void releaseIndex8();

    SDL_GPUGraphicsPipeline *m_reinterpretPipeline = nullptr;
    SDL_GPUGraphicsPipeline *m_localCopyPipeline = nullptr;
    SDL_GPUGraphicsPipeline *m_displayPipeline = nullptr;
    SDL_GPUGraphicsPipeline *m_copyPipeline = nullptr;
    // The window thread's.
    SDL_GPUGraphicsPipeline *m_sharpPipeline = nullptr;
    SDL_GPUTextureFormat m_sharpFormat = SDL_GPU_TEXTUREFORMAT_INVALID;
    SDL_GPUSampler *m_linearSampler = nullptr;
    struct LentTexture {
        SDL_GPUTexture *texture;
        uint32_t readers;
        bool letGo; // by its target: goes with the last reader
    };
    std::vector<LentTexture> m_lent;
    struct IdleTexture {
        SDL_GPUTexture *texture;
        uint32_t width, height;
    };
    std::vector<IdleTexture> m_idle; // given back, for colorTexture()
    bool m_sharpFailed = false;
    bool m_displayCompositionChecked = false;
    bool createDisplayPipeline(int shader, std::string &error);
    bool createSharpPipeline(SDL_GPUTextureFormat format);
    SDL_GPUGraphicsPipeline *createPicturePipeline(const uint32_t *code, size_t bytes, SDL_GPUTextureFormat format);
    bool drawDisplay(SDL_GPUTexture *circuit1, SDL_GPUTexture *circuit2, SDL_GPUTexture *destination,
                     uint32_t width, uint32_t height, const GsDisplayUniforms &uniforms,
                     GpuSubmissionFence &completed, std::string &error);
    bool testDisplayComposition(std::string &detail);
    SDL_GPUGraphicsPipeline *m_index8Pipeline = nullptr;
    SDL_GPUTexture *m_index8Palette = nullptr;
    SDL_GPUTexture *m_index8Placement = nullptr;
    // Kept from one local copy to the next, grown as needed and cycled by SDL
    // while the GPU still reads them: a frame can do hundreds of copies.
    bool reserveLocalCopy(uint32_t snapshotWidth, uint32_t snapshotHeight, uint32_t mappingWidth,
                          uint32_t mappingHeight, std::string &error);
    void releaseLocalCopy();
    SDL_GPUTexture *m_localCopySnapshot = nullptr;
    SDL_GPUTexture *m_localCopyMapping = nullptr;
    uint32_t m_localCopySnapshotWidth = 0u;
    uint32_t m_localCopySnapshotHeight = 0u;
    uint32_t m_localCopyMappingWidth = 0u;
    uint32_t m_localCopyMappingHeight = 0u;
    std::unordered_map<GsPipelineKey, SDL_GPUGraphicsPipeline *, GsPipelineKeyHash> m_pipelines;
    void notePipeline(const GsPipelineKey &key);
    void savePipelineCache();
    // Writes it: most of a second on a memory card, with the game going on.
    std::jthread m_pipelineWriter;
    std::atomic<bool> m_writingPipelines{false};
    std::string m_pipelineList;
    bool m_preparingPipelines = false;
    uint32_t m_framesToPipelineSave = 0u;
};

} // namespace dq8::gfx
