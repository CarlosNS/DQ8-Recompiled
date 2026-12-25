// The renderer's GPU work, noted down now and told to SDL later by whoever
// submits it (GpuSubmitter's thread). Telling SDL and the driver takes a small
// device a sixth of the GS thread's time; writing down what to tell takes next
// to none of it.
//
// The functions are SDL's own under another name, with the same arguments, and
// keep SDL's rules: one pass at a time, uniforms pushed before the draws they
// are for. What they point at is copied. Two things differ:
//
// - A texture or buffer in here must live until this has been replayed. Let go
//   of them through SdlGpuDevice::release(), not SDL_ReleaseGPU...
// - `cycle` takes effect at the replay. Mapping a transfer buffer happens now,
//   so its cycling does not see the uses noted here: SdlGpuDevice::beginStaging
//   takes care of that.
#pragma once

#include <SDL3/SDL_gpu.h>

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace dq8::gfx {

class GpuCommands {
public:
    bool empty() const { return m_bytes.empty(); }
    void clear() { m_bytes.clear(); }
    // Records all of it into an SDL command buffer. False: SDL could not begin
    // one of the passes (SDL_GetError); the rest is there.
    bool replay(SDL_GPUCommandBuffer *commands) const;
    // The same work with fewer render passes (sdlgpu_arrange.cpp). False: `to`
    // is not to be used.
    bool arrangeInto(GpuCommands &to) const;
    // Has no pass write back to memory what nobody reads: a tile-based GPU
    // sends every target it stores over the memory bus. That is what a later
    // pass starts without, and the last contents of the `passing` textures.
    void dropStores(const std::vector<SDL_GPUTexture *> &passing);
    // Whole operations of another list.
    void append(const uint8_t *operations, size_t bytes) {
        m_bytes.insert(m_bytes.end(), operations, operations + bytes);
    }

    enum class Op : uint32_t {
        BeginRenderPass, EndRenderPass, BeginCopyPass, EndCopyPass, BindPipeline, SetViewport, SetScissor,
        SetBlendConstants, BindVertexBuffers, BindFragmentSamplers, PushVertexUniforms, PushFragmentUniforms,
        BindIndexBuffer, Draw, DrawIndexed, UploadToTexture, UploadToBuffer, CopyTexture, DownloadFromTexture, Blit, LimitArea
    };

    // One operation: `head`, then `count` elements of `list`.
    template <typename Head, typename Element = uint8_t>
    void note(Op op, const Head &head, const Element *list = nullptr, uint32_t count = 0u) {
        static_assert(std::is_trivially_copyable_v<Head> && std::is_trivially_copyable_v<Element>);
        const size_t headBytes = padded(sizeof(Head)), listBytes = size_t(count) * sizeof(Element);
        const size_t at = m_bytes.size(), size = sizeof(Header) + headBytes + padded(listBytes);
        m_bytes.resize(at + size);
        uint8_t *const out = m_bytes.data() + at;
        const Header header{op, static_cast<uint32_t>(size)};
        std::memcpy(out, &header, sizeof(header));
        std::memcpy(out + sizeof(header), &head, sizeof(head));
        if (listBytes != 0u)
            std::memcpy(out + sizeof(header) + headBytes, list, listBytes);
    }

    struct Header {
        Op op;
        uint32_t size; // to the next one
    };
    static constexpr size_t padded(size_t bytes) { return (bytes + 7u) & ~size_t(7u); }

private:
    std::vector<uint8_t> m_bytes;
};

namespace gpu {

struct Nothing {};
struct PipelineHead {
    SDL_GPUGraphicsPipeline *pipeline;
};
struct RenderPassHead {
    uint32_t colors;
    bool hasDepth;
    SDL_GPUDepthStencilTargetInfo depth;
};
struct ListHead {
    uint32_t slot, count;
};
struct IndexBufferHead {
    SDL_GPUBufferBinding binding;
    SDL_GPUIndexElementSize size;
};
struct DrawIndexedHead {
    uint32_t indices, instances, firstIndex;
    int32_t vertexOffset;
    uint32_t firstInstance;
};
struct DrawHead {
    uint32_t vertices, instances, firstVertex, firstInstance;
};
struct UploadTextureHead {
    SDL_GPUTextureTransferInfo source;
    SDL_GPUTextureRegion destination;
    bool cycle;
};
struct UploadBufferHead {
    SDL_GPUTransferBufferLocation source;
    SDL_GPUBufferRegion destination;
    bool cycle;
};
struct CopyTextureHead {
    SDL_GPUTextureLocation source, destination;
    uint32_t width, height, depth;
    bool cycle;
};
struct DownloadTextureHead {
    SDL_GPUTextureRegion source;
    SDL_GPUTextureTransferInfo destination;
};

// A pass is the list it is written in.
inline GpuCommands *BeginRenderPass(GpuCommands *commands, const SDL_GPUColorTargetInfo *colors, uint32_t count,
                                    const SDL_GPUDepthStencilTargetInfo *depth) {
    commands->note(GpuCommands::Op::BeginRenderPass,
                   RenderPassHead{count, depth != nullptr, depth ? *depth : SDL_GPUDepthStencilTargetInfo{}}, colors,
                   count);
    return commands;
}
inline void EndRenderPass(GpuCommands *pass) { pass->note(GpuCommands::Op::EndRenderPass, Nothing{}); }
inline GpuCommands *BeginCopyPass(GpuCommands *commands) {
    commands->note(GpuCommands::Op::BeginCopyPass, Nothing{});
    return commands;
}
inline void EndCopyPass(GpuCommands *pass) { pass->note(GpuCommands::Op::EndCopyPass, Nothing{}); }
inline void BindGraphicsPipeline(GpuCommands *pass, SDL_GPUGraphicsPipeline *pipeline) {
    pass->note(GpuCommands::Op::BindPipeline, PipelineHead{pipeline});
}
inline void SetViewport(GpuCommands *pass, const SDL_GPUViewport *viewport) {
    pass->note(GpuCommands::Op::SetViewport, *viewport);
}
inline void SetScissor(GpuCommands *pass, const SDL_Rect *scissor) {
    pass->note(GpuCommands::Op::SetScissor, *scissor);
}
inline void SetBlendConstants(GpuCommands *pass, SDL_FColor constants) {
    pass->note(GpuCommands::Op::SetBlendConstants, constants);
}
inline void BindVertexBuffers(GpuCommands *pass, uint32_t slot, const SDL_GPUBufferBinding *bindings,
                              uint32_t count) {
    pass->note(GpuCommands::Op::BindVertexBuffers, ListHead{slot, count}, bindings, count);
}
inline void BindFragmentSamplers(GpuCommands *pass, uint32_t slot, const SDL_GPUTextureSamplerBinding *bindings,
                                 uint32_t count) {
    pass->note(GpuCommands::Op::BindFragmentSamplers, ListHead{slot, count}, bindings, count);
}
inline void PushVertexUniformData(GpuCommands *commands, uint32_t slot, const void *data, uint32_t bytes) {
    commands->note(GpuCommands::Op::PushVertexUniforms, ListHead{slot, bytes}, static_cast<const uint8_t *>(data), bytes);
}
inline void PushFragmentUniformData(GpuCommands *commands, uint32_t slot, const void *data, uint32_t bytes) {
    commands->note(GpuCommands::Op::PushFragmentUniforms, ListHead{slot, bytes}, static_cast<const uint8_t *>(data),
                   bytes);
}
inline void DrawPrimitives(GpuCommands *pass, uint32_t vertices, uint32_t instances, uint32_t firstVertex,
                           uint32_t firstInstance) {
    pass->note(GpuCommands::Op::Draw, DrawHead{vertices, instances, firstVertex, firstInstance});
}
inline void BindIndexBuffer(GpuCommands *pass, const SDL_GPUBufferBinding &binding, SDL_GPUIndexElementSize size) {
    pass->note(GpuCommands::Op::BindIndexBuffer, IndexBufferHead{binding, size});
}
inline void DrawIndexedPrimitives(GpuCommands *pass, uint32_t indices, uint32_t instances, uint32_t firstIndex,
                                  int32_t vertexOffset, uint32_t firstInstance) {
    pass->note(GpuCommands::Op::DrawIndexed,
               DrawIndexedHead{indices, instances, firstIndex, vertexOffset, firstInstance});
}
inline void UploadToTexture(GpuCommands *pass, const SDL_GPUTextureTransferInfo *source,
                            const SDL_GPUTextureRegion *destination, bool cycle) {
    pass->note(GpuCommands::Op::UploadToTexture, UploadTextureHead{*source, *destination, cycle});
}
inline void UploadToBuffer(GpuCommands *pass, const SDL_GPUTransferBufferLocation *source,
                           const SDL_GPUBufferRegion *destination, bool cycle) {
    pass->note(GpuCommands::Op::UploadToBuffer, UploadBufferHead{*source, *destination, cycle});
}
inline void CopyTextureToTexture(GpuCommands *pass, const SDL_GPUTextureLocation *source,
                                 const SDL_GPUTextureLocation *destination, uint32_t width, uint32_t height,
                                 uint32_t depth, bool cycle) {
    pass->note(GpuCommands::Op::CopyTexture, CopyTextureHead{*source, *destination, width, height, depth, cycle});
}
inline void DownloadFromTexture(GpuCommands *pass, const SDL_GPUTextureRegion *source,
                                const SDL_GPUTextureTransferInfo *destination) {
    pass->note(GpuCommands::Op::DownloadFromTexture, DownloadTextureHead{*source, *destination});
}
inline void BlitTexture(GpuCommands *commands, const SDL_GPUBlitInfo *info) {
    commands->note(GpuCommands::Op::Blit, *info);
}
inline void LimitArea(GpuCommands *commands, const SDL_Rect &area) {
    commands->note(GpuCommands::Op::LimitArea, area);
}

} // namespace gpu
} // namespace dq8::gfx
