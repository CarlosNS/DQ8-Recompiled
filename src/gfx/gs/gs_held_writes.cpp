#include "gfx/gs/gs_held_writes.h"

#include "runtime/gs/gs_upload.h"

#include <algorithm>
#include <cstring>

namespace dq8::gfx {

namespace {

constexpr uint32_t kMinHeldBytes = 2048u; // palettes are read at once
constexpr uint32_t kMaxHeldBytes = 512u * 1024u;
constexpr size_t kMaxWaitingBytes = 8u * 1024u * 1024u;
constexpr size_t kMaxWaiting = 256u;
constexpr size_t kMaxBuffers = 16u;
constexpr size_t kMaxFootprints = 1024u;

uint32_t heldBytes(const GSTransferCommand &command) {
    return uint32_t(command.trxreg.rrw) * command.trxreg.rrh * gsBitsPerPixel(command.bitbltbuf.dpsm) / 8u;
}

template <typename Visit>
void eachBlock(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
               Visit &&visit) {
    const GsPageExtent block = gsBlockExtent(psm);
    for (uint32_t y = y0 / block.height * block.height; y < y1; y += block.height)
        for (uint32_t x = x0 / block.width * block.width; x < x1; x += block.width)
            visit(gsBlockAt(psm, base, bw, x, y));
}

} // namespace

bool GsHeldWrites::canHold(const GSTransferCommand &command) {
    const uint32_t psm = command.bitbltbuf.dpsm;
    if (command.direction != 0u || (psm != GS_PSM_CT32 && psm != GS_PSM_T8 && psm != GS_PSM_T8H && psm != GS_PSM_T4))
        return false;
    const uint32_t width = command.trxreg.rrw, height = command.trxreg.rrh;
    const uint32_t bw = std::max<uint32_t>(command.bitbltbuf.dbw, 1u);
    const uint32_t bytes = heldBytes(command);
    const GsPageExtent block = gsBlockExtent(psm);
    const GsPageExtent page = gsPageExtent(psm);
    const uint32_t rowPages = bw * 64u / page.width;
    // Every pixel must have a place of its own.
    return command.trxpos.dsax == 0u && command.trxpos.dsay == 0u && bytes >= kMinHeldBytes &&
           bytes <= kMaxHeldBytes && width % block.width == 0u && height % block.height == 0u &&
           width <= rowPages * page.width &&
           (height + page.height - 1u) / page.height * rowPages < kGsPageCount;
}

void GsHeldWrites::begin(uint8_t *memory, uint32_t size, const GSTransferCommand &command) {
    endCollecting(memory, size);
    if (m_writes.size() >= kMaxWaiting || m_bytes >= kMaxWaitingBytes)
        landAll(memory, size);
    m_collecting = true;
    m_arriving = command;
    m_arrivingBytes = heldBytes(command);
    m_arrivingPages.reset();
    gsMarkPages(m_arrivingPages, command.bitbltbuf.dbp, std::max<uint32_t>(command.bitbltbuf.dbw, 1u),
                command.bitbltbuf.dpsm, command.trxreg.rrw, command.trxreg.rrh);
    if (!m_buffers.empty()) {
        m_arrived.own() = std::move(m_buffers.back());
        m_buffers.pop_back();
        m_arrived.own().clear();
    }
}

bool GsHeldWrites::Payload::keeps(const uint8_t *next, const GSKeptBytes &from) {
    if (empty()) {
        m_kept = {next, 0u, from.version, from.lease};
        return m_kept.lease != nullptr;
    }
    return m_kept.lease && m_kept.lease == from.lease && m_kept.data + m_kept.size == next;
}

std::vector<uint8_t> &GsHeldWrites::Payload::own() {
    if (m_kept.lease) {
        m_own.assign(m_kept.data, m_kept.data + m_kept.size);
        m_kept = {};
    }
    return m_own;
}

void GsHeldWrites::collect(const uint8_t *data, uint32_t bytes, const GsPayloadOwner &owner) {
    // The last quadword can reach past the last pixel.
    const uint32_t wanted = std::min(bytes, m_arrivingBytes - static_cast<uint32_t>(m_arrived.size()));
    if (owner.kept && m_arrived.keeps(data, *owner.kept)) {
        m_arrived.keep(wanted);
    } else if (owner.vector && m_arrived.empty() && data == owner.vector->data() && wanted == m_arrivingBytes) {
        // A transfer in one piece keeps the buffer it came in.
        recycle(std::exchange(m_arrived, {}));
        m_arrived.own() = std::move(*owner.vector);
        m_arrived.own().resize(wanted);
    } else {
        std::vector<uint8_t> &arrived = m_arrived.own();
        arrived.insert(arrived.end(), data, data + wanted);
    }
    if (m_arrived.size() < m_arrivingBytes)
        return;
    m_collecting = false;
    add(m_arriving, std::exchange(m_arrived, {}));
}

void GsHeldWrites::endCollecting(uint8_t *memory, uint32_t size) {
    if (!m_collecting)
        return;
    m_collecting = false;
    if (!m_arrived.empty()) {
        land(memory, size, m_arrivingPages);
        landWrite(memory, size, m_arriving, m_arrived);
    }
    recycle(std::exchange(m_arrived, {}));
}

void GsHeldWrites::recycle(Payload &&payload) {
    if (payload.kept())
        payload = {}; // nobody has to wait for this lease
    else if (m_buffers.size() < kMaxBuffers && payload.own().capacity() != 0u)
        m_buffers.push_back(std::move(payload.own()));
}

GsHeldWrites::Write *GsHeldWrites::find(uint32_t id) {
    const auto found = std::lower_bound(m_writes.begin(), m_writes.end(), id,
                                        [](const Write &write, uint32_t wanted) { return write.id < wanted; });
    return found != m_writes.end() && found->id == id ? &*found : nullptr;
}

const GsHeldWrites::Footprint &GsHeldWrites::footprint(const GSTransferCommand &command) {
    const GSBitBltBuf &blt = command.bitbltbuf;
    const uint32_t bw = std::max<uint32_t>(blt.dbw, 1u), width = command.trxreg.rrw, height = command.trxreg.rrh;
    const uint64_t key = uint64_t(blt.dbp) | uint64_t(bw) << 14u | uint64_t(blt.dpsm) << 20u |
                         uint64_t(width) << 26u | uint64_t(height) << 38u;
    if (m_footprints.size() >= kMaxFootprints)
        m_footprints.clear();
    Footprint &found = m_footprints[key];
    if (found.blocks.empty())
        eachBlock(blt.dpsm, blt.dbp, bw, 0u, 0u, width, height, [&](uint32_t block) {
            found.blocks.push_back(static_cast<uint16_t>(block));
            found.pages.set(block >> 5u);
        });
    return found;
}

void GsHeldWrites::add(const GSTransferCommand &command, Payload &&payload) {
    Write write;
    write.id = m_nextId++;
    write.command = command;
    write.payload = std::move(payload);
    const bool allLanes = command.bitbltbuf.dpsm != GS_PSM_T8H;
    m_marked.assign(m_writes.size(), 0u);
    bool dropped = false;
    const Footprint &covered = footprint(command);
    write.blocks = static_cast<uint32_t>(covered.blocks.size());
    write.pages = covered.pages;
    // Neighbours mostly belonged to the same write.
    uint32_t lastId = 0u;
    Write *older = nullptr;
    for (const uint16_t block : covered.blocks) {
        const uint32_t before = std::exchange(m_newest[block], write.id);
        if (before != lastId) {
            lastId = before;
            older = find(before);
        }
        if (!older)
            continue;
        // One that only fills the high bytes leaves the rest of the older one.
        if (!allLanes && older->command.bitbltbuf.dpsm != GS_PSM_T8H) {
            older->highByteCovered = true;
            continue;
        }
        if (--older->owned != 0u)
            continue;
        m_marked[static_cast<size_t>(older - m_writes.data())] = 1u;
        dropped = true;
    }
    write.owned = write.blocks;
    if (dropped) {
        for (size_t i = 0u; i < m_writes.size(); ++i) {
            if (m_marked[i] == 0u)
                continue;
            ++m_stats.dropped;
            m_stats.droppedBytes += m_writes[i].payload.size();
        }
        removeMarked();
    }
    ++m_stats.held;
    m_stats.heldBytes += write.payload.size();
    m_bytes += write.payload.size();
    m_pages |= write.pages;
    m_writes.push_back(std::move(write));
}

void GsHeldWrites::land(uint8_t *memory, uint32_t size, uint32_t psm, uint32_t base, uint32_t bw,
                        uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    if (empty() || x0 >= x1 || y0 >= y1)
        return;
    GsPageSet pages;
    gsMarkPages(pages, base, std::max<uint32_t>(bw, 1u), psm, x1 - x0, y1 - y0, x0, y0);
    if (m_collecting && (pages & m_arrivingPages).any())
        endCollecting(memory, size);
    if ((pages & m_pages).none())
        return;
    if (!gsBlockExtent(psm).valid()) {
        land(memory, size, pages);
        return;
    }
    m_marked.assign(m_writes.size(), 0u);
    bool any = false;
    uint32_t lastId = 0u;
    eachBlock(psm, base, std::max<uint32_t>(bw, 1u), x0, y0, x1, y1, [&](uint32_t block) {
        if (m_newest[block] == lastId)
            return;
        lastId = m_newest[block];
        if (const Write *write = find(lastId)) {
            m_marked[static_cast<size_t>(write - m_writes.data())] = 1u;
            any = true;
        }
    });
    if (any)
        landMarked(memory, size);
}

void GsHeldWrites::land(uint8_t *memory, uint32_t size, const GsPageSet &pages) {
    if (m_collecting && (pages & m_arrivingPages).any())
        endCollecting(memory, size);
    if ((pages & m_pages).none())
        return;
    m_marked.assign(m_writes.size(), 0u);
    bool any = false;
    for (size_t i = 0u; i < m_writes.size(); ++i) {
        m_marked[i] = (m_writes[i].pages & pages).any();
        any = any || m_marked[i] != 0u;
    }
    if (any)
        landMarked(memory, size);
}

void GsHeldWrites::landAll(uint8_t *memory, uint32_t size) {
    endCollecting(memory, size);
    m_marked.assign(m_writes.size(), 1u);
    if (!m_writes.empty())
        landMarked(memory, size);
}

void GsHeldWrites::landMarked(uint8_t *memory, uint32_t size) {
    // What lies under one of them has to be there first, or it would later
    // land on top.
    GsPageSet below;
    for (size_t i = m_writes.size(); i-- > 0u;) {
        if (m_marked[i] == 0u)
            m_marked[i] = (m_writes[i].pages & below).any();
        if (m_marked[i] != 0u)
            below |= m_writes[i].pages;
    }
    for (size_t i = 0u; i < m_writes.size(); ++i) {
        if (m_marked[i] == 0u)
            continue;
        landWrite(memory, size, m_writes[i].command, m_writes[i].payload);
    }
    removeMarked();
}

void GsHeldWrites::landWrite(uint8_t *memory, uint32_t size, const GSTransferCommand &command,
                             const Payload &payload) {
    GSTransferSnapshot state{};
    state.direction = 0u;
    state.totalPixels = uint32_t(command.trxreg.rrw) * command.trxreg.rrh;
    gsUploadToMemory(memory, size, command, state, payload.data(), static_cast<uint32_t>(payload.size()));
    ++m_stats.landed;
    m_stats.landedBytes += payload.size();
}

// Blocks keep the ids of removed writes; find() no longer knows them.
void GsHeldWrites::removeMarked() {
    size_t kept = 0u;
    for (size_t i = 0u; i < m_writes.size(); ++i) {
        if (m_marked[i] != 0u) {
            m_bytes -= m_writes[i].payload.size();
            recycle(std::move(m_writes[i].payload));
            continue;
        }
        if (kept != i)
            m_writes[kept] = std::move(m_writes[i]);
        ++kept;
    }
    m_writes.resize(kept);
    updatePages();
}

void GsHeldWrites::updatePages() {
    m_pages.reset();
    for (const Write &write : m_writes)
        m_pages |= write.pages;
}

void GsHeldWrites::clear() {
    m_collecting = false;
    m_marked.assign(m_writes.size(), 1u);
    removeMarked();
}

const uint8_t *GsHeldWrites::texture(uint32_t psm, uint32_t base, uint32_t bw, uint32_t width, uint32_t height) {
    if (m_writes.empty() || !gsBlockExtent(psm).valid())
        return nullptr;
    const Write *write = holding(psm, base, bw, width, height);
    if (!write || write->command.trxreg.rrw != width || write->command.trxreg.rrh != height)
        return nullptr;
    ++m_stats.readDirectly;
    return write->payload.data();
}

GsHeldWrites::Write *GsHeldWrites::holding(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x1, uint32_t y1) {
    // The newest over its first block, or somebody else owns a part.
    Write *write = find(m_newest[gsBlockAt(psm, base, bw, 0u, 0u)]);
    if (!write)
        return nullptr;
    const GSTransferCommand &command = write->command;
    if (command.bitbltbuf.dbp != base || std::max<uint32_t>(command.bitbltbuf.dbw, 1u) != bw ||
        command.bitbltbuf.dpsm != psm || x1 > command.trxreg.rrw || y1 > command.trxreg.rrh ||
        write->owned != write->blocks || write->highByteCovered ||
        (m_collecting && (m_arrivingPages & write->pages).any()))
        return nullptr;
    return write;
}

bool GsHeldWrites::copy(const GSTransferCommand &command) {
    const GSBitBltBuf &blt = command.bitbltbuf;
    const uint32_t width = command.trxreg.rrw, height = command.trxreg.rrh;
    if (m_writes.empty() || blt.spsm != blt.dpsm || (blt.dpsm != GS_PSM_T8H && blt.dpsm != GS_PSM_CT32))
        return false;
    const uint32_t sx = command.trxpos.ssax, sy = command.trxpos.ssay;
    const uint32_t dx = command.trxpos.dsax, dy = command.trxpos.dsay;
    const Write *from = holding(blt.spsm, blt.sbp, std::max<uint32_t>(blt.sbw, 1u), sx + width, sy + height);
    Write *to = holding(blt.dpsm, blt.dbp, std::max<uint32_t>(blt.dbw, 1u), dx + width, dy + height);
    // Within one texture the order of the pixels could matter.
    if (!from || !to || from == to)
        return false;
    const size_t bytes = blt.dpsm == GS_PSM_CT32 ? 4u : 1u;
    const size_t fromPitch = from->command.trxreg.rrw * bytes, toPitch = to->command.trxreg.rrw * bytes;
    uint8_t *const texels = to->payload.own().data();
    for (uint32_t y = 0u; y < height; ++y)
        std::memcpy(texels + (dy + y) * toPitch + dx * bytes,
                    from->payload.data() + (sy + y) * fromPitch + sx * bytes, width * bytes);
    m_copiedTo = to->command;
    ++m_stats.copies;
    return true;
}

} // namespace dq8::gfx
