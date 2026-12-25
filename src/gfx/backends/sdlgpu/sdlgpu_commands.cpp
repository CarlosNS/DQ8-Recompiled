#include "gfx/backends/sdlgpu/sdlgpu_commands.h"

#include <cstdlib>
#include <cstring>

namespace dq8::gfx {

namespace {

// DQ8_GFX_DROPPED=marked: what a pass does not store is wiped in a colour, and
// a depth, that show if somebody reads it after all. Most desktop drivers keep
// it, and a mistake would only be seen on a tile-based GPU.
bool marksDropped() {
    static const bool marks = [] {
        const char *value = std::getenv("DQ8_GFX_DROPPED");
        return value && std::strcmp(value, "marked") == 0;
    }();
    return marks;
}

void markDropped(SDL_GPUCommandBuffer *commands, const SDL_GPUColorTargetInfo *colors, uint32_t count,
                 const SDL_GPUDepthStencilTargetInfo *depth) {
    for (uint32_t index = 0u; index < count; ++index) {
        SDL_GPUColorTargetInfo info = colors[index];
        if (info.store_op != SDL_GPU_STOREOP_DONT_CARE)
            continue;
        info.load_op = SDL_GPU_LOADOP_CLEAR;
        info.store_op = SDL_GPU_STOREOP_STORE;
        info.clear_color = {1.0f, 0.0f, 1.0f, 1.0f};
        SDL_EndGPURenderPass(SDL_BeginGPURenderPass(commands, &info, 1u, nullptr));
    }
    if (depth && depth->store_op == SDL_GPU_STOREOP_DONT_CARE) {
        SDL_GPUDepthStencilTargetInfo info = *depth;
        info.load_op = SDL_GPU_LOADOP_CLEAR;
        info.store_op = SDL_GPU_STOREOP_STORE;
        info.clear_depth = 1.0f; // in front of everything
        SDL_EndGPURenderPass(SDL_BeginGPURenderPass(commands, nullptr, 0u, &info));
    }
}

} // namespace

bool GpuCommands::replay(SDL_GPUCommandBuffer *commands) const {
    using namespace gpu;
    SDL_GPURenderPass *render = nullptr;
    SDL_GPUCopyPass *copy = nullptr;
    const RenderPassHead *begun = nullptr; // the pass being told
    const SDL_GPUColorTargetInfo *colors = nullptr;
    bool complete = true;
    const uint8_t *at = m_bytes.data();
    const uint8_t *const end = at + m_bytes.size();
    // Every entry starts at a multiple of eight, which is all these need.
    const auto head = [&]<typename Head>(const Head *) -> const Head & {
        return *reinterpret_cast<const Head *>(at + sizeof(Header));
    };
    const auto list = [&]<typename Head, typename Element>(const Head *, const Element *) {
        return reinterpret_cast<const Element *>(at + sizeof(Header) + padded(sizeof(Head)));
    };
#define DQ8_HEAD(Type) head(static_cast<const Type *>(nullptr))
#define DQ8_LIST(Type, Element) list(static_cast<const Type *>(nullptr), static_cast<const Element *>(nullptr))
    for (; at < end; at += reinterpret_cast<const Header *>(at)->size) {
        const Op op = reinterpret_cast<const Header *>(at)->op;
        switch (op) {
        case Op::BeginRenderPass: {
            const auto &pass = DQ8_HEAD(RenderPassHead);
            begun = &pass;
            colors = DQ8_LIST(RenderPassHead, SDL_GPUColorTargetInfo);
            render = SDL_BeginGPURenderPass(commands, colors, pass.colors,
                                            pass.hasDepth ? &pass.depth : nullptr);
            complete = complete && render;
            continue;
        }
        case Op::BeginCopyPass:
            copy = SDL_BeginGPUCopyPass(commands);
            complete = complete && copy;
            continue;
        case Op::PushVertexUniforms: {
            const auto &push = DQ8_HEAD(ListHead);
            SDL_PushGPUVertexUniformData(commands, push.slot, DQ8_LIST(ListHead, uint8_t), push.count);
            continue;
        }
        case Op::PushFragmentUniforms: {
            const auto &push = DQ8_HEAD(ListHead);
            SDL_PushGPUFragmentUniformData(commands, push.slot, DQ8_LIST(ListHead, uint8_t), push.count);
            continue;
        }
        case Op::Blit:
            SDL_BlitGPUTexture(commands, &DQ8_HEAD(SDL_GPUBlitInfo));
            continue;
        case Op::LimitArea:
#ifdef SDL_DQ8_GPU_EXTENSIONS
            SDL_DQ8_SetNextRenderArea(commands, &DQ8_HEAD(SDL_Rect));
#endif
            continue;
        default:
            break;
        }
        // The rest belongs to a pass, and goes with it if there is none.
        if (render) {
            switch (op) {
            case Op::EndRenderPass:
                SDL_EndGPURenderPass(render);
                render = nullptr;
                if (marksDropped())
                    markDropped(commands, colors, begun->colors, begun->hasDepth ? &begun->depth : nullptr);
                break;
            case Op::BindPipeline: SDL_BindGPUGraphicsPipeline(render, DQ8_HEAD(PipelineHead).pipeline); break;
            case Op::SetViewport: SDL_SetGPUViewport(render, &DQ8_HEAD(SDL_GPUViewport)); break;
            case Op::SetScissor: SDL_SetGPUScissor(render, &DQ8_HEAD(SDL_Rect)); break;
            case Op::SetBlendConstants: SDL_SetGPUBlendConstants(render, DQ8_HEAD(SDL_FColor)); break;
            case Op::BindVertexBuffers: {
                const auto &bind = DQ8_HEAD(ListHead);
                SDL_BindGPUVertexBuffers(render, bind.slot, DQ8_LIST(ListHead, SDL_GPUBufferBinding), bind.count);
                break;
            }
            case Op::BindFragmentSamplers: {
                const auto &bind = DQ8_HEAD(ListHead);
                SDL_BindGPUFragmentSamplers(render, bind.slot, DQ8_LIST(ListHead, SDL_GPUTextureSamplerBinding),
                                            bind.count);
                break;
            }
            case Op::BindIndexBuffer: {
                const auto &bind = DQ8_HEAD(IndexBufferHead);
                SDL_BindGPUIndexBuffer(render, &bind.binding, bind.size);
                break;
            }
            case Op::DrawIndexed: {
                const auto &draw = DQ8_HEAD(DrawIndexedHead);
                SDL_DrawGPUIndexedPrimitives(render, draw.indices, draw.instances, draw.firstIndex, draw.vertexOffset,
                                             draw.firstInstance);
                break;
            }
            case Op::Draw: {
                const auto &draw = DQ8_HEAD(DrawHead);
                SDL_DrawGPUPrimitives(render, draw.vertices, draw.instances, draw.firstVertex, draw.firstInstance);
                break;
            }
            default: break;
            }
        } else if (copy) {
            switch (op) {
            case Op::EndCopyPass:
                SDL_EndGPUCopyPass(copy);
                copy = nullptr;
                break;
            case Op::UploadToTexture: {
                const auto &upload = DQ8_HEAD(UploadTextureHead);
                SDL_UploadToGPUTexture(copy, &upload.source, &upload.destination, upload.cycle);
                break;
            }
            case Op::UploadToBuffer: {
                const auto &upload = DQ8_HEAD(UploadBufferHead);
                SDL_UploadToGPUBuffer(copy, &upload.source, &upload.destination, upload.cycle);
                break;
            }
            case Op::CopyTexture: {
                const auto &from = DQ8_HEAD(CopyTextureHead);
                SDL_CopyGPUTextureToTexture(copy, &from.source, &from.destination, from.width, from.height, from.depth,
                                            from.cycle);
                break;
            }
            case Op::DownloadFromTexture: {
                const auto &download = DQ8_HEAD(DownloadTextureHead);
                SDL_DownloadFromGPUTexture(copy, &download.source, &download.destination);
                break;
            }
            default: break;
            }
        }
    }
#undef DQ8_HEAD
#undef DQ8_LIST
    return complete;
}

} // namespace dq8::gfx
