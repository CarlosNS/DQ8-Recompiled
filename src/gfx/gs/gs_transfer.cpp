#include "gfx/gs/gs_transfer.h"

#include "gfx/gs/gs_held_writes.h"

#include "runtime/gs/gs_upload.h"
#include "runtime/gs/ps2_gs_psmct32.h"
#include "runtime/gs/ps2_gs_psmt8.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace dq8::gfx {

namespace {

// TRXDIR values.
constexpr uint32_t kHostToLocal = 0u;
constexpr uint32_t kLocalToHost = 1u;
constexpr uint32_t kLocalToLocal = 2u;
constexpr uint32_t kTransferIdle = 3u;

} // namespace

GsTransferEngine::GsTransferEngine(GsVram &vram)
    : m_vram(vram) {
    m_state.direction = kTransferIdle;
}

void GsTransferEngine::reset() {
    m_command = {};
    m_state = {};
    m_state.direction = kTransferIdle;
    m_partialPixelBytes = 0u;
    m_localToHost.clear();
    m_localToHostReadPos = 0u;
}

// Movie tiles must invalidate their own pages, not the rectangle back to (0,0).
GsPageSet GsTransferEngine::destinationPages() const {
    GsPageSet pages;
    gsMarkPages(pages, m_command.bitbltbuf.dbp,
                std::max<uint32_t>(m_command.bitbltbuf.dbw, 1u),
                m_command.bitbltbuf.dpsm,
                m_command.trxreg.rrw, m_command.trxreg.rrh,
                m_command.trxpos.dsax, m_command.trxpos.dsay);
    return pages;
}

GsPageSet GsTransferEngine::sourcePages() const {
    GsPageSet pages;
    gsMarkPages(pages, m_command.bitbltbuf.sbp,
                std::max<uint32_t>(m_command.bitbltbuf.sbw, 1u),
                m_command.bitbltbuf.spsm,
                m_command.trxreg.rrw, m_command.trxreg.rrh,
                m_command.trxpos.ssax, m_command.trxpos.ssay);
    return pages;
}

void GsTransferEngine::settleSource() {
    const uint32_t x = m_command.trxpos.ssax, y = m_command.trxpos.ssay;
    m_vram.settleToRead(m_command.bitbltbuf.spsm, m_command.bitbltbuf.sbp, m_command.bitbltbuf.sbw, x, y,
                        x + m_command.trxreg.rrw, y + m_command.trxreg.rrh);
}

void GsTransferEngine::settleDestination() {
    const uint32_t x = m_command.trxpos.dsax, y = m_command.trxpos.dsay;
    m_vram.settle(m_command.bitbltbuf.dpsm, m_command.bitbltbuf.dbp, m_command.bitbltbuf.dbw, x, y,
                  x + m_command.trxreg.rrw, y + m_command.trxreg.rrh);
}

void GsTransferEngine::begin(const GSTransferCommand &command) {
    m_command = command;
    m_partialPixelBytes = 0u;
    m_state.x = command.trxpos.dsax;
    m_state.y = command.trxpos.dsay;
    m_state.totalPixels =
        static_cast<uint32_t>(command.trxreg.rrw) * command.trxreg.rrh;
    m_state.copiedPixels = 0u;
    m_state.direction = command.direction;
    m_state.localToHostPendingBytes = 0u;

    if (m_vram.attached() && !m_vram.held().empty())
        m_vram.held().endCollecting(m_vram.data(), m_vram.size());
    if (command.direction == kLocalToLocal)
        performLocalToLocal();
    else if (command.direction == kLocalToHost)
        performLocalToHost();
}

// The copies DQ8 makes a few of in each picture, for the faces of its
// characters: 8-bit indices into the high bytes of others, which the loop for
// any format took a hundred instructions a pixel for.
bool GsTransferEngine::indicesToHighBytes() {
    const GSBitBltBuf &blt = m_command.bitbltbuf;
    if (blt.spsm != GS_PSM_T8 || blt.dpsm != GS_PSM_T8H || m_command.trxpos.dir != 0u || m_vram.size() != kGsVramBytes ||
        (blt.sbw & 1u) != 0u || blt.sbw == 0u || blt.dbw == 0u)
        return false;
    uint8_t *const memory = m_vram.data();
    const uint32_t width = m_command.trxreg.rrw, height = m_command.trxreg.rrh;
    const uint32_t fromX = m_command.trxpos.ssax, toX = m_command.trxpos.dsax;
    for (uint32_t row = 0u; row < height; ++row) {
        const uint32_t fromY = m_command.trxpos.ssay + row, toY = m_command.trxpos.dsay + row;
        for (uint32_t x = 0u; x < width; ++x) {
            const uint32_t from = GSPSMT8::addrPSMT8(blt.sbp, blt.sbw, fromX + x, fromY);
            const uint32_t to = GSPSMCT32::addrPSMCT32(blt.dbp, blt.dbw, toX + x, toY) + 3u;
            memory[to % kGsVramBytes] = memory[from % kGsVramBytes];
        }
    }
    return true;
}

void GsTransferEngine::performLocalToLocal() {
    const uint32_t rrw = m_command.trxreg.rrw;
    const uint32_t rrh = m_command.trxreg.rrh;
    const uint32_t total = rrw * rrh;
    if (total == 0u || !m_vram.attached()) {
        m_state.direction = kTransferIdle;
        return;
    }

    if (m_resolve) {
        GsPageSet touched = sourcePages();
        touched |= destinationPages();
        m_resolve(touched);
    }
    if (m_vram.held().copy(m_command)) {
        m_state.copiedPixels = total;
        m_state.direction = kTransferIdle;
        if (m_invalidate)
            m_invalidate(destinationPages());
        return;
    }
    // The source last: what lands for good may bring older writes along, over
    // blocks that were only put there to be read.
    settleDestination();
    settleSource();

    const uint32_t sbw = std::max<uint32_t>(m_command.bitbltbuf.sbw, 1u);
    const uint32_t dbw = std::max<uint32_t>(m_command.bitbltbuf.dbw, 1u);
    if (indicesToHighBytes()) {
        m_state.copiedPixels = total;
        m_state.direction = kTransferIdle;
        if (m_invalidate)
            m_invalidate(destinationPages());
        return;
    }
    for (uint32_t pixel = 0u; pixel < total; ++pixel) {
        uint32_t x = pixel % rrw;
        uint32_t y = pixel / rrw;
        // TRXPOS.DIR selects the scan order, which matters when source and
        // destination rectangles overlap.
        if ((m_command.trxpos.dir & 0x2u) != 0u)
            x = rrw - x - 1u;
        if ((m_command.trxpos.dir & 0x1u) != 0u)
            y = rrh - y - 1u;

        const uint32_t value =
            m_vram.read(m_command.bitbltbuf.spsm, m_command.bitbltbuf.sbp, sbw,
                        x + m_command.trxpos.ssax, y + m_command.trxpos.ssay);
        m_vram.write(m_command.bitbltbuf.dpsm, m_command.bitbltbuf.dbp, dbw,
                     x + m_command.trxpos.dsax, y + m_command.trxpos.dsay, value);
    }

    m_state.copiedPixels = total;
    m_state.direction = kTransferIdle;
    if (m_invalidate)
        m_invalidate(destinationPages());
}

void GsTransferEngine::performLocalToHost() {
    m_localToHost.clear();
    m_localToHostReadPos = 0u;
    if (!m_vram.attached())
        return;

    if (m_resolve)
        m_resolve(sourcePages());
    settleSource();

    const uint32_t rrw = m_command.trxreg.rrw;
    const uint32_t rrh = m_command.trxreg.rrh;
    const uint32_t sbw = std::max<uint32_t>(m_command.bitbltbuf.sbw, 1u);
    const uint8_t spsm = m_command.bitbltbuf.spsm;
    const uint32_t bpp = gsBitsPerPixel(spsm);
    const uint32_t total = rrw * rrh;
    m_localToHost.reserve((static_cast<size_t>(total) * bpp + 7u) / 8u);

    for (uint32_t pixel = 0u; pixel < total; ++pixel) {
        const uint32_t x = pixel % rrw;
        const uint32_t y = pixel / rrw;
        const uint32_t value = m_vram.read(spsm, m_command.bitbltbuf.sbp, sbw,
                                           x + m_command.trxpos.ssax,
                                           y + m_command.trxpos.ssay);
        switch (bpp) {
        case 32:
            m_localToHost.push_back(static_cast<uint8_t>(value));
            m_localToHost.push_back(static_cast<uint8_t>(value >> 8u));
            m_localToHost.push_back(static_cast<uint8_t>(value >> 16u));
            m_localToHost.push_back(static_cast<uint8_t>(value >> 24u));
            break;
        case 24:
            m_localToHost.push_back(static_cast<uint8_t>(value));
            m_localToHost.push_back(static_cast<uint8_t>(value >> 8u));
            m_localToHost.push_back(static_cast<uint8_t>(value >> 16u));
            break;
        case 16:
            m_localToHost.push_back(static_cast<uint8_t>(value));
            m_localToHost.push_back(static_cast<uint8_t>(value >> 8u));
            break;
        case 8:
            m_localToHost.push_back(static_cast<uint8_t>(value));
            break;
        case 4: {
            // Two indices per byte, low nibble first.
            if ((pixel & 1u) != 0u)
                break;
            uint32_t next = 0u;
            if (pixel + 1u < total) {
                const uint32_t nextPixel = pixel + 1u;
                next = m_vram.read(spsm, m_command.bitbltbuf.sbp, sbw,
                                   (nextPixel % rrw) + m_command.trxpos.ssax,
                                   (nextPixel / rrw) + m_command.trxpos.ssay);
            }
            m_localToHost.push_back(
                static_cast<uint8_t>((value & 0x0fu) | ((next & 0x0fu) << 4u)));
            break;
        }
        default:
            break;
        }
    }

    m_state.copiedPixels = total;
    m_state.localToHostPendingBytes = m_localToHost.size();
}

// Takes the data for later, and advances the transfer as if it were written.
bool GsTransferEngine::hold(const uint8_t *data, uint32_t sizeBytes, const GsPayloadOwner &owner) {
    GsHeldWrites &held = m_vram.held();
    if (m_state.copiedPixels == 0u && m_partialPixelBytes == 0u && m_mayHold && GsHeldWrites::canHold(m_command))
        held.begin(m_vram.data(), m_vram.size(), m_command);
    else if (!held.collecting())
        return false;
    const uint32_t pixelBits = gsBitsPerPixel(m_command.bitbltbuf.dpsm);
    const uint32_t left = m_state.totalPixels - m_state.copiedPixels;
    if (sizeBytes * 8u % pixelBits != 0u && sizeBytes * 8u / pixelBits < left) {
        held.endCollecting(m_vram.data(), m_vram.size());
        return false;
    }
    held.collect(data, sizeBytes, owner);
    const uint32_t count = std::min(sizeBytes * 8u / pixelBits, left);
    m_state.copiedPixels += count;
    if (count == left) {
        // As gsUploadToMemory leaves a complete transfer.
        m_state.direction = kTransferIdle;
        m_state.totalPixels = 0u;
    } else {
        m_state.x = m_command.trxpos.dsax + m_state.copiedPixels % m_command.trxreg.rrw;
        m_state.y = m_command.trxpos.dsay + m_state.copiedPixels / m_command.trxreg.rrw;
    }
    return true;
}

void GsTransferEngine::upload(const uint8_t *data, uint32_t sizeBytes, const GsPayloadOwner &owner) {
    if (!data || sizeBytes == 0u || !m_vram.attached() ||
        m_state.direction != kHostToLocal)
        return;
    if (m_command.trxreg.rrw == 0u || m_command.trxreg.rrh == 0u ||
        m_state.totalPixels == 0u)
        return;

    if (hold(data, sizeBytes, owner)) {
        if (m_invalidate)
            m_invalidate(destinationPages());
        return;
    }
    settleDestination();

    const uint32_t pixelBytes = gsBitsPerPixel(m_command.bitbltbuf.dpsm) / 8u;
    const uint32_t before = m_state.copiedPixels;
    uint32_t offset = 0u;

    // The pixel the last payload ended in the middle of.
    if (m_partialPixelBytes != 0u) {
        while (m_partialPixelBytes < pixelBytes && offset < sizeBytes)
            m_partialPixel[m_partialPixelBytes++] = data[offset++];
        if (m_partialPixelBytes < pixelBytes)
            return;
        gsUploadToMemory(m_vram.data(), m_vram.size(), m_command, m_state, m_partialPixel.data(), pixelBytes);
        m_partialPixelBytes = 0u;
    }
    if (m_state.direction == kHostToLocal && offset < sizeBytes)
        offset += gsUploadToMemory(m_vram.data(), m_vram.size(), m_command, m_state, data + offset,
                                   sizeBytes - offset);
    if (m_state.direction == kHostToLocal && sizeBytes - offset < pixelBytes) {
        m_partialPixelBytes = sizeBytes - offset;
        std::copy_n(data + offset, m_partialPixelBytes, m_partialPixel.begin());
    }

    if (m_state.copiedPixels != before && m_invalidate)
        m_invalidate(destinationPages());

    // DQ8_GS_UPLOAD_TRACE=N reports how upload() is actually being fed: the
    // per-call payload decides whether the cost is the pixel writes or the
    // per-call bookkeeping around them.
    static const uint64_t traceEvery = [] {
        const char *value = std::getenv("DQ8_GS_UPLOAD_TRACE");
        const long long parsed = value ? std::atoll(value) : 0;
        return parsed > 0 ? static_cast<uint64_t>(parsed) : 0ull;
    }();
    if (traceEvery != 0u) {
        static uint64_t calls = 0u;
        static uint64_t bytes = 0u;
        ++calls;
        bytes += sizeBytes;
        if ((calls % traceEvery) == 0u)
            std::fprintf(stderr, "[gs] upload calls=%llu avg-bytes=%llu\n",
                         static_cast<unsigned long long>(calls),
                         static_cast<unsigned long long>(bytes / calls));
    }
}

uint32_t GsTransferEngine::consumeLocalToHost(uint8_t *dst, uint32_t maxBytes) {
    if (!dst || maxBytes == 0u || m_localToHostReadPos >= m_localToHost.size())
        return 0u;
    const size_t count =
        std::min<size_t>(maxBytes, m_localToHost.size() - m_localToHostReadPos);
    std::memcpy(dst, m_localToHost.data() + m_localToHostReadPos, count);
    m_localToHostReadPos += count;
    m_state.localToHostPendingBytes = m_localToHost.size() - m_localToHostReadPos;
    return static_cast<uint32_t>(count);
}

} // namespace dq8::gfx
