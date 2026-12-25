// The order the noted work is told to the driver in. A PowerVR spends about a
// millisecond of the submitting thread's time on every render pass, however
// little it draws, and the game goes back and forth between a few targets. Two
// passes on the same targets become one when nothing between them has to come
// after the first and before the second; what is in the way of neither goes
// before or after.
#include "gfx/backends/sdlgpu/sdlgpu_commands.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstddef>
#include <utility>

namespace dq8::gfx {

namespace {

using namespace gpu;

// Longer lists are arranged in stretches of this many operations, which is
// more than the game's frames have.
constexpr size_t kMostNodes = 192u;
constexpr uint32_t kUniformSlots = 4u;
using NodeSet = std::bitset<kMostNodes>;

struct Uniforms {
    // Where in the list the last push for each slot is, plus one. Vertex slots
    // first, then fragment slots.
    std::array<size_t, kUniformSlots * 2u> pushes{};
    bool operator==(const Uniforms &) const = default;
};

struct Node {
    enum class Kind { Render, Copy, Blit } kind = Kind::Render;
    size_t begin = 0u, end = 0u; // the operations, the pass's own begin and end not among them
    size_t pass = 0u;            // a render pass's begin
    bool limited = false;
    SDL_Rect area{};
    Uniforms uniforms; // those in effect at `begin`
    std::vector<const void *> reads, writes;
    // As things merge, on the first of them.
    int into = -1, next = -1, last = -1;
    NodeSet before, after; // all that must come earlier, or later
};

bool meet(const std::vector<const void *> &one, const std::vector<const void *> &other) {
    for (const void *resource : one)
        if (std::find(other.begin(), other.end(), resource) != other.end())
            return true;
    return false;
}

void add(std::vector<const void *> &resources, const void *resource) {
    if (resource && std::find(resources.begin(), resources.end(), resource) == resources.end())
        resources.push_back(resource);
}

SDL_Rect both(const SDL_Rect &a, const SDL_Rect &b) {
    const int x = std::min(a.x, b.x), y = std::min(a.y, b.y);
    return {x, y, std::max(a.x + a.w, b.x + b.w) - x, std::max(a.y + a.h, b.y + b.h) - y};
}

class Arranger {
public:
    Arranger(const std::vector<uint8_t> &from, GpuCommands &to) : m_from(from), m_to(to) {}

    // False: something in the list is not understood, and `to` is worthless.
    bool run() {
        size_t at = 0u;
        while (at < m_from.size()) {
            m_nodes.clear();
            while (at < m_from.size() && m_nodes.size() < kMostNodes)
                if (!read(at))
                    return false;
            relate();
            merge();
            write();
        }
        return true;
    }

private:
    using Op = GpuCommands::Op;
    using Header = GpuCommands::Header;

    const Header &header(size_t at) const { return *reinterpret_cast<const Header *>(m_from.data() + at); }
    template <typename Head>
    const Head &head(size_t at) const {
        return *reinterpret_cast<const Head *>(m_from.data() + at + sizeof(Header));
    }
    template <typename Head, typename Element>
    const Element *list(size_t at) const {
        return reinterpret_cast<const Element *>(m_from.data() + at + sizeof(Header) +
                                                 GpuCommands::padded(sizeof(Head)));
    }

    bool push(size_t at) {
        const uint32_t slot = head<ListHead>(at).slot;
        if (slot >= kUniformSlots)
            return false;
        m_uniforms.pushes[slot + (header(at).op == Op::PushFragmentUniforms ? kUniformSlots : 0u)] = at + 1u;
        return true;
    }

    // The next operation outside a pass, a whole render pass, or one operation
    // of a copy pass.
    bool read(size_t &at) {
        const size_t here = at;
        at += header(here).size;
        Node node;
        node.begin = here;
        node.end = at;
        switch (header(here).op) {
        case Op::LimitArea:
            m_limited = true;
            m_area = head<SDL_Rect>(here);
            return true;
        case Op::PushVertexUniforms:
        case Op::PushFragmentUniforms:
            return push(here);
        case Op::BeginCopyPass:
            m_copying = true;
            return true;
        case Op::EndCopyPass:
            m_copying = false;
            return true;
        case Op::BeginRenderPass: {
            node.pass = here;
            node.begin = at;
            node.uniforms = m_uniforms;
            node.limited = std::exchange(m_limited, false);
            node.area = m_area;
            const auto &pass = head<RenderPassHead>(here);
            const auto *colors = list<RenderPassHead, SDL_GPUColorTargetInfo>(here);
            for (uint32_t index = 0u; index < pass.colors; ++index) {
                add(node.writes, colors[index].texture);
                add(node.writes, colors[index].resolve_texture);
            }
            if (pass.hasDepth)
                add(node.writes, pass.depth.texture);
            for (;; at += header(at).size) {
                if (at >= m_from.size())
                    return false;
                const Op op = header(at).op;
                if (op == Op::EndRenderPass)
                    break;
                if (op == Op::PushVertexUniforms || op == Op::PushFragmentUniforms) {
                    if (!push(at))
                        return false;
                } else if (op == Op::BindVertexBuffers) {
                    const auto *bindings = list<ListHead, SDL_GPUBufferBinding>(at);
                    for (uint32_t index = 0u; index < head<ListHead>(at).count; ++index)
                        add(node.reads, bindings[index].buffer);
                } else if (op == Op::BindIndexBuffer) {
                    add(node.reads, head<IndexBufferHead>(at).binding.buffer);
                } else if (op == Op::BindFragmentSamplers) {
                    const auto *bindings = list<ListHead, SDL_GPUTextureSamplerBinding>(at);
                    for (uint32_t index = 0u; index < head<ListHead>(at).count; ++index)
                        add(node.reads, bindings[index].texture);
                }
            }
            node.end = at;
            at += header(at).size;
            break;
        }
        case Op::UploadToTexture:
            node.kind = Node::Kind::Copy;
            add(node.reads, head<UploadTextureHead>(here).source.transfer_buffer);
            add(node.writes, head<UploadTextureHead>(here).destination.texture);
            break;
        case Op::UploadToBuffer:
            node.kind = Node::Kind::Copy;
            add(node.reads, head<UploadBufferHead>(here).source.transfer_buffer);
            add(node.writes, head<UploadBufferHead>(here).destination.buffer);
            break;
        case Op::CopyTexture:
            node.kind = Node::Kind::Copy;
            add(node.reads, head<CopyTextureHead>(here).source.texture);
            add(node.writes, head<CopyTextureHead>(here).destination.texture);
            break;
        case Op::DownloadFromTexture:
            node.kind = Node::Kind::Copy;
            add(node.reads, head<DownloadTextureHead>(here).source.texture);
            add(node.writes, head<DownloadTextureHead>(here).destination.transfer_buffer);
            break;
        case Op::Blit:
            node.kind = Node::Kind::Blit;
            add(node.reads, head<SDL_GPUBlitInfo>(here).source.texture);
            add(node.writes, head<SDL_GPUBlitInfo>(here).destination.texture);
            break;
        default:
            return false;
        }
        if (node.kind == Node::Kind::Copy && !m_copying)
            return false;
        m_nodes.push_back(std::move(node));
        return true;
    }

    void relate() {
        for (size_t later = 0u; later < m_nodes.size(); ++later) {
            Node &node = m_nodes[later];
            node.last = static_cast<int>(later);
            // Backwards: what a nearer one already waits for needs no look.
            for (size_t earlier = later; earlier-- > 0u;) {
                Node &other = m_nodes[earlier];
                if (!node.before[earlier] && (meet(node.reads, other.writes) || meet(node.writes, other.writes) ||
                                              meet(node.writes, other.reads))) {
                    node.before |= other.before;
                    node.before.set(earlier);
                }
            }
            for (size_t earlier = 0u; earlier < later; ++earlier)
                if (node.before[earlier])
                    m_nodes[earlier].after.set(later);
        }
    }

    // Whether `later` can go on where `earlier` ended.
    bool continues(const Node &earlier, const Node &later) const {
        if (earlier.kind != later.kind || earlier.kind == Node::Kind::Blit)
            return false;
        if (earlier.kind == Node::Kind::Copy)
            return true;
        const auto &one = head<RenderPassHead>(earlier.pass), &two = head<RenderPassHead>(later.pass);
        if (one.colors != two.colors || one.hasDepth != two.hasDepth || earlier.limited != later.limited)
            return false;
        const auto *colors = list<RenderPassHead, SDL_GPUColorTargetInfo>(earlier.pass);
        const auto *others = list<RenderPassHead, SDL_GPUColorTargetInfo>(later.pass);
        for (uint32_t index = 0u; index < one.colors; ++index) {
            const auto &a = colors[index], &b = others[index];
            if (a.texture != b.texture || a.mip_level != b.mip_level ||
                a.layer_or_depth_plane != b.layer_or_depth_plane || a.store_op != SDL_GPU_STOREOP_STORE ||
                b.store_op != SDL_GPU_STOREOP_STORE || b.load_op != SDL_GPU_LOADOP_LOAD || b.cycle)
                return false;
        }
        if (one.hasDepth) {
            const auto &a = one.depth, &b = two.depth;
            if (a.texture != b.texture || a.store_op != SDL_GPU_STOREOP_STORE || b.store_op != SDL_GPU_STOREOP_STORE ||
                a.stencil_store_op != b.stencil_store_op || b.load_op != SDL_GPU_LOADOP_LOAD ||
                (b.stencil_load_op == SDL_GPU_LOADOP_CLEAR) || b.cycle)
                return false;
        }
        // What the pass writes, it cannot sample.
        return !meet(earlier.reads, later.writes) && !meet(later.reads, earlier.writes);
    }

    void merge() {
        const int count = static_cast<int>(m_nodes.size());
        for (int later = 1; later < count; ++later) {
            Node &node = m_nodes[later];
            for (int earlier = later - 1; earlier >= 0; --earlier) {
                Node &other = m_nodes[earlier];
                // `node` alone: none has been added to it yet, as they are
                // added to earlier ones only.
                if (other.into >= 0 || (other.after & node.before).any() || (other.before & node.after).any() ||
                    !continues(other, node))
                    continue;
                join(earlier, later);
                break;
            }
        }
    }

    void join(int earlier, int later) {
        Node &one = m_nodes[earlier], &two = m_nodes[later];
        two.into = earlier;
        m_nodes[one.last].next = later;
        one.last = later;
        for (const void *resource : two.reads)
            add(one.reads, resource);
        for (const void *resource : two.writes)
            add(one.writes, resource);
        if (one.kind == Node::Kind::Render)
            one.area = both(one.area, two.area);
        one.before |= two.before;
        one.after |= two.after;
        // From here on `earlier` stands for both.
        for (NodeSet *set : {&one.before, &one.after}) {
            set->reset(earlier);
            set->reset(later);
        }
        for (size_t index = 0u; index < m_nodes.size(); ++index) {
            Node &node = m_nodes[index];
            if (one.before[index]) {
                node.after |= one.after;
                node.after.set(earlier);
            }
            if (one.after[index]) {
                node.before |= one.before;
                node.before.set(earlier);
            }
        }
    }

    void copy(size_t begin, size_t end) {
        m_to.append(m_from.data() + begin, end - begin);
    }

    void writeRender(const Node &first) {
        if (first.limited)
            gpu::LimitArea(&m_to, first.area);
        const auto &pass = head<RenderPassHead>(first.pass);
        gpu::BeginRenderPass(&m_to, list<RenderPassHead, SDL_GPUColorTargetInfo>(first.pass), pass.colors,
                             pass.hasDepth ? &pass.depth : nullptr);
        for (const Node *node = &first; node; node = node->next >= 0 ? &m_nodes[node->next] : nullptr) {
            for (size_t slot = 0u; slot < node->uniforms.pushes.size(); ++slot) {
                const size_t push = node->uniforms.pushes[slot];
                if (push != 0u && push != m_written.pushes[slot])
                    copy(push - 1u, push - 1u + header(push - 1u).size);
            }
            m_written = node->uniforms;
            for (size_t at = node->begin; at < node->end; at += header(at).size) {
                const Op op = header(at).op;
                if (op == Op::PushVertexUniforms || op == Op::PushFragmentUniforms)
                    m_written.pushes[head<ListHead>(at).slot +
                                     (op == Op::PushFragmentUniforms ? kUniformSlots : 0u)] = at + 1u;
            }
            copy(node->begin, node->end);
        }
        gpu::EndRenderPass(&m_to);
    }

    void write() {
        const int count = static_cast<int>(m_nodes.size());
        NodeSet written;
        bool copying = false;
        for (;;) {
            int chosen = -1;
            for (int index = 0; index < count; ++index) {
                const Node &node = m_nodes[index];
                if (node.into >= 0 || written[index])
                    continue;
                bool ready = true;
                for (int other = 0; other < count && ready; ++other)
                    ready = !node.before[other] || m_nodes[other].into >= 0 || written[other];
                if (!ready)
                    continue;
                if (chosen < 0)
                    chosen = index;
                // Copies one after the other share a pass.
                if (!copying || node.kind == Node::Kind::Copy) {
                    chosen = index;
                    break;
                }
            }
            if (chosen < 0)
                break;
            written.set(chosen);
            const Node &first = m_nodes[chosen];
            if ((first.kind == Node::Kind::Copy) != copying) {
                copying = !copying;
                if (copying)
                    gpu::BeginCopyPass(&m_to);
                else
                    gpu::EndCopyPass(&m_to);
            }
            if (first.kind == Node::Kind::Render) {
                writeRender(first);
                continue;
            }
            for (const Node *node = &first; node; node = node->next >= 0 ? &m_nodes[node->next] : nullptr)
                copy(node->begin, node->end);
            if (first.kind == Node::Kind::Blit)
                m_written = {}; // SDL pushes its own
        }
        if (copying)
            gpu::EndCopyPass(&m_to);
    }

    const std::vector<uint8_t> &m_from;
    GpuCommands &m_to;
    std::vector<Node> m_nodes;
    Uniforms m_uniforms, m_written; // noted, and told, so far
    bool m_limited = false, m_copying = false;
    SDL_Rect m_area{};
};

} // namespace

void GpuCommands::dropStores(const std::vector<SDL_GPUTexture *> &passing) {
    const auto header = [&](size_t at) { return *reinterpret_cast<const Header *>(m_bytes.data() + at); };
    const auto body = [&](size_t at) { return m_bytes.data() + at + sizeof(Header); };
    std::vector<size_t> operations;
    for (size_t at = 0u; at < m_bytes.size(); at += header(at).size)
        operations.push_back(at);

    // From the last one back: whose contents somebody still wants.
    std::vector<std::pair<const SDL_GPUTexture *, bool>> known;
    for (const SDL_GPUTexture *texture : passing)
        known.emplace_back(texture, false);
    const auto wanted = [&](const SDL_GPUTexture *texture) -> bool & {
        for (auto &[one, wants] : known)
            if (one == texture)
                return wants;
        return known.emplace_back(texture, true).second;
    };
    // What a pass samples is seen before its beginning.
    std::vector<const SDL_GPUTexture *> sampled;
    for (size_t index = operations.size(); index-- > 0u;) {
        const size_t at = operations[index];
        switch (header(at).op) {
        case Op::BindFragmentSamplers: {
            const auto *bindings = reinterpret_cast<const SDL_GPUTextureSamplerBinding *>(body(at) + padded(sizeof(ListHead)));
            for (uint32_t i = 0u; i < reinterpret_cast<const ListHead *>(body(at))->count; ++i)
                sampled.push_back(bindings[i].texture);
            break;
        }
        case Op::BeginRenderPass: {
            auto &pass = *reinterpret_cast<RenderPassHead *>(body(at));
            auto *colors = reinterpret_cast<SDL_GPUColorTargetInfo *>(body(at) + padded(sizeof(RenderPassHead)));
            const bool limited = index > 0u && header(operations[index - 1u]).op == Op::LimitArea;
            const auto drop = [&](SDL_GPUTexture *texture, SDL_GPULoadOp load, SDL_GPUStoreOp &store) {
                bool &wants = wanted(texture);
                if (!wants && store == SDL_GPU_STOREOP_STORE)
                    store = SDL_GPU_STOREOP_DONT_CARE;
                // Who does not care about the pixels does not about those
                // outside the area either; a clear leaves them.
                wants = load == SDL_GPU_LOADOP_LOAD || (load == SDL_GPU_LOADOP_CLEAR && limited && wants);
            };
            for (uint32_t i = 0u; i < pass.colors; ++i)
                drop(colors[i].texture, colors[i].load_op, colors[i].store_op);
            if (pass.hasDepth)
                drop(pass.depth.texture, pass.depth.load_op, pass.depth.store_op);
            for (const SDL_GPUTexture *texture : sampled)
                wanted(texture) = true;
            sampled.clear();
            break;
        }
        case Op::CopyTexture:
            wanted(reinterpret_cast<const CopyTextureHead *>(body(at))->source.texture) = true;
            break;
        case Op::DownloadFromTexture:
            wanted(reinterpret_cast<const DownloadTextureHead *>(body(at))->source.texture) = true;
            break;
        case Op::Blit:
            wanted(reinterpret_cast<const SDL_GPUBlitInfo *>(body(at))->source.texture) = true;
            break;
        default:
            break;
        }
    }
}

bool GpuCommands::arrangeInto(GpuCommands &to) const {
    to.clear();
    return Arranger(m_bytes, to).run();
}

} // namespace dq8::gfx
