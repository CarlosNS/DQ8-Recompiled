// Host writes that have not been put into local memory yet.
//
// DQ8 sends its textures again every frame, a few at a time over the same
// addresses, and the texture cache knows them by the data that arrived. Their
// bytes in local memory are then replaced without anybody having read them,
// yet writing them is expensive: a T8H texture spreads every byte over a word
// of its own. So whole textures wait here, and only land when something looks
// at the blocks they cover.
//
// Blocks are the GS's 256 byte ones. Every block knows the newest write that
// waits for it; a write all of whose blocks belong to newer ones is dropped.
#pragma once

#include "gfx/gs/gs_vram.h"

#include "runtime/gs/gs_types.h"

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace dq8::gfx {

struct GsHeldWriteStats {
    uint64_t held = 0u, heldBytes = 0u;
    uint64_t landed = 0u, landedBytes = 0u;
    uint64_t dropped = 0u, droppedBytes = 0u;
    uint64_t readDirectly = 0u;
    uint64_t copies = 0u;
};

class GsHeldWrites {
public:
    // Whether a transfer is worth holding, and covers whole blocks only.
    static bool canHold(const GSTransferCommand &command);

    bool empty() const { return m_writes.empty() && !m_collecting; }

    // Starts holding a transfer, and takes its data as it comes, in quadwords.
    // It joins the others once complete. Something that looks at its blocks
    // before ends the collecting: what came is in memory then, and the rest
    // has to follow it.
    void begin(uint8_t *memory, uint32_t size, const GSTransferCommand &command);
    bool collecting() const { return m_collecting; }
    // `owner` is the vector that holds data, when the caller is done with it.
    void collect(const uint8_t *data, uint32_t bytes, std::vector<uint8_t> *owner = nullptr);
    // Another transfer begins; an incomplete one lands.
    void endCollecting(uint8_t *memory, uint32_t size);

    // Puts into `memory` what waits for any block of the rectangle, or of the
    // pages, and everything older under it.
    void land(uint8_t *memory, uint32_t size, uint32_t psm, uint32_t base, uint32_t bw,
              uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1);
    void land(uint8_t *memory, uint32_t size, const GsPageSet &pages);
    void landAll(uint8_t *memory, uint32_t size);
    void clear();

    // The rows of a texture that waits here, whole and as it was sent, or null.
    const uint8_t *texture(uint32_t psm, uint32_t base, uint32_t bw, uint32_t width, uint32_t height);

    // Does a local copy inside the texels of two textures that wait here, as
    // DQ8 puts the eyes and mouth of the moment on a face. False if it is not
    // one. The texture it changed is then in copiedTo() until asked again.
    bool copy(const GSTransferCommand &command);
    std::optional<GSTransferCommand> copiedTo() { return std::exchange(m_copiedTo, std::nullopt); }

    const GsHeldWriteStats &stats() const { return m_stats; }

private:
    struct Write {
        uint32_t id = 0u; // 1 and up; newer ones are higher
        GSTransferCommand command{};
        std::vector<uint8_t> payload;
        GsPageSet pages;
        uint32_t blocks = 0u, owned = 0u; // of its own blocks, those with nothing newer over all of them
        bool highByteCovered = false;     // a newer T8H write lies over part of it
    };

    void add(const GSTransferCommand &command, std::vector<uint8_t> &&payload);
    void landWrite(uint8_t *memory, uint32_t size, const GSTransferCommand &command,
                   const std::vector<uint8_t> &payload);
    void landMarked(uint8_t *memory, uint32_t size);
    Write *find(uint32_t id);
    // The write that holds all of a rectangle, with nothing newer over it.
    Write *holding(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x1, uint32_t y1);
    void removeMarked();
    void recycle(std::vector<uint8_t> &&buffer);
    void updatePages();

    std::vector<Write> m_writes; // oldest first
    std::vector<uint8_t> m_marked; // one per write
    GsPageSet m_pages;
    bool m_collecting = false;
    GSTransferCommand m_arriving{};
    GsPageSet m_arrivingPages;
    uint32_t m_arrivingBytes = 0u; // when complete
    std::vector<uint8_t> m_arrived;
    size_t m_bytes = 0u;
    uint32_t m_nextId = 1u;
    std::array<uint32_t, kGsPageCount * 32u> m_newest{}; // a write's id, by block
    std::vector<std::vector<uint8_t>> m_buffers;
    std::optional<GSTransferCommand> m_copiedTo;
    GsHeldWriteStats m_stats;
};

} // namespace dq8::gfx
