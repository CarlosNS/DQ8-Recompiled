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

#include "runtime/gs/gs_kept_upload.h"
#include "runtime/gs/gs_types.h"

#include <array>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dq8::gfx {

struct GsHeldWriteStats {
    uint64_t held = 0u, heldBytes = 0u;
    uint64_t landed = 0u, landedBytes = 0u;
    uint64_t parts = 0u, partBytes = 0u; // of writes that go on waiting
    uint64_t dropped = 0u, droppedBytes = 0u;
    uint64_t readDirectly = 0u;
    uint64_t copies = 0u;
};

// Who holds the bytes of an upload, when they need no copy: at most one.
struct GsPayloadOwner {
    std::vector<uint8_t> *vector = nullptr; // it may be taken, its bytes stay where they are
    const GSKeptBytes *kept = nullptr;
};

class GsHeldWrites {
public:
    // Whether a transfer is worth holding, and covers whole blocks only.
    static bool canHold(const GSTransferCommand &command);

    bool empty() const { return waiting() == 0u && !m_collecting; }

    // Starts holding a transfer, and takes its data as it comes, in quadwords.
    // It joins the others once complete. Something that looks at its blocks
    // before ends the collecting: what came is in memory then, and the rest
    // has to follow it.
    void begin(uint8_t *memory, uint32_t size, const GSTransferCommand &command);
    bool collecting() const { return m_collecting; }
    void collect(const uint8_t *data, uint32_t bytes, const GsPayloadOwner &owner = {});
    // Another transfer begins; an incomplete one lands.
    void endCollecting(uint8_t *memory, uint32_t size);

    // Puts into `memory` what waits for any block of the rectangle, or of the
    // pages, and everything older under it.
    void land(uint8_t *memory, uint32_t size, uint32_t psm, uint32_t base, uint32_t bw,
              uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1);
    void land(uint8_t *memory, uint32_t size, const GsPageSet &pages);
    void landAll(uint8_t *memory, uint32_t size);
    // For somebody who only reads the rectangle: of a write it needs little of,
    // just those blocks are put there. The write goes on waiting, most likely
    // to be dropped, and so do those under it.
    void landToRead(uint8_t *memory, uint32_t size, uint32_t psm, uint32_t base, uint32_t bw,
                    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1);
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
    // Bytes of its own, or somebody else's that stay as they are.
    class Payload {
    public:
        const uint8_t *data() const { return m_kept.lease ? m_kept.data : m_own.data(); }
        size_t size() const { return m_kept.lease ? m_kept.size : m_own.size(); }
        bool empty() const { return size() == 0u; }
        // Whether it can hold these without a copy, after what it has; keep() does.
        bool keeps(const uint8_t *next, const GSKeptBytes &from);
        void keep(uint32_t more) { m_kept.size += more; }
        bool kept() const { return m_kept.lease != nullptr; }
        std::vector<uint8_t> &own(); // copies somebody else's

    private:
        std::vector<uint8_t> m_own;
        GSKeptBytes m_kept;
    };

    struct Write {
        uint32_t id = 0u; // 1 and up; newer ones are higher
        GSTransferCommand command{};
        Payload payload;
        GsPageSet pages;
        uint32_t blocks = 0u, owned = 0u; // of its own blocks, those with nothing newer over all of them
        uint32_t readBlocks = 0u;         // put into memory for readers, again and again
        bool inMemory = false;            // all of it is there, though it waits: older ones may yet land on top
        bool highByteCovered = false;     // a newer T8H write lies over part of it

        // Dropped or landed. Its place in the list goes later, with others: a
        // frame drops hundreds, and moving the rest up for each took longer
        // than the writes themselves.
        bool gone() const { return blocks == 0u; }
    };

    // The blocks a transfer covers, in the order of its pixels. Games send the
    // same ones to the same places again and again.
    struct Footprint {
        std::vector<uint16_t> blocks;
        GsPageSet pages;
    };
    const Footprint &footprint(const GSTransferCommand &command);

    void add(const GSTransferCommand &command, Payload &&payload);
    void landWrite(uint8_t *memory, uint32_t size, const GSTransferCommand &command,
                   const Payload &payload);
    void landMarked(uint8_t *memory, uint32_t size);
    void changed(const GsPageSet &pages); // in memory, by one of the writes
    void landPart(uint8_t *memory, uint32_t size, const Write &write, std::vector<uint32_t> &places);
    Write *find(uint32_t id);
    // The write that holds all of a rectangle, with nothing newer over it.
    Write *holding(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x1, uint32_t y1);
    void remove(Write &write);
    void compact(); // when enough are gone
    void recycle(Payload &&payload);
    size_t waiting() const { return m_writes.size() - m_gone; }

    std::vector<Write> m_writes; // oldest first
    size_t m_gone = 0u;
    std::vector<uint8_t> m_marked; // one per write
    // What landToRead() needs of each write: places in its footprint.
    struct Part {
        uint32_t id;
        std::vector<uint32_t> places;
    };
    std::vector<Part> m_parts;
    std::vector<uint8_t> m_partBytes;
    GsPageSet m_pages;             // of all of them
    std::array<uint16_t, kGsPageCount> m_pageWrites{}; // how many lie on each
    bool m_collecting = false;
    GSTransferCommand m_arriving{};
    GsPageSet m_arrivingPages;
    uint32_t m_arrivingBytes = 0u; // when complete
    Payload m_arrived;
    size_t m_bytes = 0u;
    uint32_t m_nextId = 1u;
    std::array<uint32_t, kGsPageCount * 32u> m_newest{}; // a write's id, by block
    std::unordered_map<uint64_t, Footprint> m_footprints;
    std::vector<std::vector<uint8_t>> m_buffers;
    std::optional<GSTransferCommand> m_copiedTo;
    GsHeldWriteStats m_stats;
};

} // namespace dq8::gfx
