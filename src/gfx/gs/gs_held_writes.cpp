#include "gfx/gs/gs_held_writes.h"

#include "runtime/gs/gs_upload.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace dq8::gfx {

namespace {

constexpr uint32_t kMinHeldBytes = 2048u; // palettes are read at once
constexpr uint32_t kMaxHeldBytes = 512u * 1024u;
constexpr size_t kMaxWaitingBytes = 8u * 1024u * 1024u;
constexpr size_t kMaxWaiting = 256u;
constexpr size_t kMaxGone = 64u;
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
    if (waiting() >= kMaxWaiting || m_bytes >= kMaxWaitingBytes)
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
    return found != m_writes.end() && found->id == id && !found->gone() ? &*found : nullptr;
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
    const Footprint &covered = footprint(command);
    write.blocks = static_cast<uint32_t>(covered.blocks.size());
    write.pages = covered.pages;
    // Takes this many blocks from an older write.
    const auto take = [&](uint32_t id, uint32_t blocks) {
        Write *const older = blocks != 0u ? find(id) : nullptr;
        if (!older)
            return;
        // One that only fills the high bytes leaves the rest of the older one.
        if (!allLanes && older->command.bitbltbuf.dpsm != GS_PSM_T8H) {
            older->highByteCovered = true;
            return;
        }
        older->owned -= blocks;
        if (older->owned != 0u)
            return;
        ++m_stats.dropped;
        m_stats.droppedBytes += older->payload.size();
        remove(*older);
    };
    // Neighbours mostly belonged to the same write.
    uint32_t lastId = 0u, blocks = 0u;
    for (const uint16_t block : covered.blocks) {
        const uint32_t before = std::exchange(m_newest[block], write.id);
        if (before != lastId) {
            take(lastId, blocks);
            lastId = before;
            blocks = 0u;
        }
        ++blocks;
    }
    take(lastId, blocks);
    write.owned = write.blocks;
    compact();
    ++m_stats.held;
    m_stats.heldBytes += write.payload.size();
    m_bytes += write.payload.size();
    m_pages |= write.pages;
    gsEachPage(write.pages, [&](uint32_t page) { ++m_pageWrites[page]; });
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

void GsHeldWrites::landToRead(uint8_t *memory, uint32_t size, uint32_t psm, uint32_t base, uint32_t bw,
                              uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    static const bool whole = std::getenv("DQ8_GFX_LAND_WHOLE") != nullptr; // the old way, to compare
    if (whole || !gsBlockExtent(psm).valid()) {
        land(memory, size, psm, base, bw, x0, y0, x1, y1);
        return;
    }
    if (empty() || x0 >= x1 || y0 >= y1)
        return;
    GsPageSet pages;
    gsMarkPages(pages, base, std::max<uint32_t>(bw, 1u), psm, x1 - x0, y1 - y0, x0, y0);
    if (m_collecting && (pages & m_arrivingPages).any())
        endCollecting(memory, size);
    if ((pages & m_pages).none())
        return;
    // One newer write lies over each block, all of it unless it is a T8H one.
    size_t parts = 0u;
    uint32_t lastId = 0u;
    Part *part = nullptr;
    const std::vector<uint16_t> *blocks = nullptr;
    eachBlock(psm, base, std::max<uint32_t>(bw, 1u), x0, y0, x1, y1, [&](uint32_t block) {
        if (m_newest[block] != lastId) {
            lastId = m_newest[block];
            part = nullptr;
            const Write *write = find(lastId);
            if (!write)
                return;
            blocks = &footprint(write->command).blocks;
            const auto known = std::find_if(m_parts.begin(), m_parts.begin() + parts,
                                            [&](const Part &other) { return other.id == lastId; });
            if (known != m_parts.begin() + parts) {
                part = &*known;
            } else {
                if (parts == m_parts.size())
                    m_parts.emplace_back();
                part = &m_parts[parts++];
                part->id = lastId;
                part->places.clear();
            }
        }
        if (!part)
            return;
        // Mostly the one after the last.
        size_t place = part->places.empty() ? 0u : part->places.back() + 1u;
        if (place >= blocks->size() || (*blocks)[place] != block)
            place = size_t(std::find(blocks->begin(), blocks->end(), uint16_t(block)) - blocks->begin());
        part->places.push_back(static_cast<uint32_t>(place));
    });
    if (parts == 0u)
        return;
    m_marked.assign(m_writes.size(), 0u);
    bool any = false;
    for (size_t i = 0u; i < parts; ++i) {
        const Write &write = *find(m_parts[i].id);
        // It needs what is under it.
        if (write.command.bitbltbuf.dpsm == GS_PSM_T8H) {
            m_marked[static_cast<size_t>(&write - m_writes.data())] = 1u;
            any = true;
        }
    }
    if (any)
        landMarked(memory, size); // some of the others as well, if they are older
    // In the order they were sent: a whole one goes over blocks of newer ones.
    std::sort(m_parts.begin(), m_parts.begin() + parts, [](const Part &a, const Part &b) { return a.id < b.id; });
    for (size_t i = 0u; i < parts; ++i) {
        Write *const write = find(m_parts[i].id);
        if (!write || write->inMemory)
            continue;
        write->readBlocks += static_cast<uint32_t>(m_parts[i].places.size());
        if (write->readBlocks * 2u <= write->blocks) {
            landPart(memory, size, *write, m_parts[i].places);
            continue;
        }
        landWrite(memory, size, write->command, write->payload);
        changed(write->pages);
        write->inMemory = true;
        write->readBlocks = 0u;
    }
}

void GsHeldWrites::changed(const GsPageSet &pages) {
    for (Write &write : m_writes)
        if (write.inMemory && (write.pages & pages).any())
            write.inMemory = false;
}

// Older writes that wait for these blocks may land on top one day: the newest
// over them is still `write`, so whoever reads them then has it land again.
void GsHeldWrites::landPart(uint8_t *memory, uint32_t size, const Write &write, std::vector<uint32_t> &places) {
    const GSTransferCommand &command = write.command;
    const uint32_t psm = command.bitbltbuf.dpsm, width = command.trxreg.rrw;
    const GsPageExtent block = gsBlockExtent(psm);
    const uint32_t across = (width + block.width - 1u) / block.width;
    const size_t pitch = size_t(width) * gsBitsPerPixel(psm) / 8u;
    std::sort(places.begin(), places.end());
    // Blocks side by side go together.
    for (size_t first = 0u, next = 0u; first < places.size(); first = next) {
        next = first + 1u;
        while (next < places.size() && places[next] <= places[next - 1u] + 1u && places[next] / across == places[first] / across)
            ++next;
        GSTransferCommand piece = command;
        const uint32_t x = places[first] % across * block.width, y = places[first] / across * block.height;
        piece.trxpos.dsax = static_cast<decltype(piece.trxpos.dsax)>(x);
        piece.trxpos.dsay = static_cast<decltype(piece.trxpos.dsay)>(y);
        const uint32_t wide = (places[next - 1u] - places[first] + 1u) * block.width;
        piece.trxreg.rrw = static_cast<decltype(piece.trxreg.rrw)>(wide);
        piece.trxreg.rrh = static_cast<decltype(piece.trxreg.rrh)>(block.height);
        const size_t bytes = size_t(wide) * gsBitsPerPixel(psm) / 8u;
        const uint8_t *from = write.payload.data() + y * pitch + size_t(x) * gsBitsPerPixel(psm) / 8u;
        if (bytes != pitch) {
            m_partBytes.resize(bytes * block.height);
            for (uint32_t row = 0u; row < block.height; ++row)
                std::memcpy(m_partBytes.data() + row * bytes, from + row * pitch, bytes);
            from = m_partBytes.data();
        }
        GSTransferSnapshot state{};
        state.direction = 0u;
        state.x = x;
        state.y = y;
        state.totalPixels = wide * block.height;
        gsUploadToMemory(memory, size, piece, state, from, static_cast<uint32_t>(bytes * block.height));
        ++m_stats.parts;
        m_stats.partBytes += bytes * block.height;
    }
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
        Write &write = m_writes[i];
        if (m_marked[i] == 0u || write.gone())
            continue;
        if (!write.inMemory) {
            landWrite(memory, size, write.command, write.payload);
            changed(write.pages);
        }
        remove(write);
    }
    compact();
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
void GsHeldWrites::remove(Write &write) {
    m_bytes -= write.payload.size();
    recycle(std::exchange(write.payload, {}));
    gsEachPage(write.pages, [&](uint32_t page) {
        if (--m_pageWrites[page] == 0u)
            m_pages.reset(page);
    });
    write.pages.reset();
    write.blocks = write.owned = 0u;
    ++m_gone;
}

void GsHeldWrites::compact() {
    if (m_gone < kMaxGone && m_gone != m_writes.size())
        return;
    std::erase_if(m_writes, [](const Write &write) { return write.gone(); });
    m_gone = 0u;
}

void GsHeldWrites::clear() {
    m_collecting = false;
    for (Write &write : m_writes) {
        if (!write.gone())
            remove(write);
    }
    compact();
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
    to->inMemory = false;
    for (uint32_t y = 0u; y < height; ++y)
        std::memcpy(texels + (dy + y) * toPitch + dx * bytes,
                    from->payload.data() + (sy + y) * fromPitch + sx * bytes, width * bytes);
    m_copiedTo = to->command;
    ++m_stats.copies;
    return true;
}

} // namespace dq8::gfx
