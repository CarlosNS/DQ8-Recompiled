// GsTransferEngine against GSCpuBackend, on identical seeded local memory.
//
// The transfer paths are pure swizzle arithmetic with no device involved, so
// they are checked here rather than in the GPU tests: a failure in this file is
// a GS semantics bug, never a driver one.

#include "gfx/gs/gs_held_writes.h"
#include "gfx/gs/gs_transfer.h"
#include "gfx/gs/gs_vram.h"

#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/ps2_gs_memory.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kVramBytes = dq8::gfx::kGsVramBytes;

std::vector<uint8_t> seedVram(uint32_t salt) {
    std::vector<uint8_t> vram(kVramBytes);
    for (uint32_t i = 0u; i < kVramBytes; ++i)
        vram[i] = static_cast<uint8_t>((i * 37u) ^ (i >> 7u) ^ (i >> 17u) ^ salt);
    return vram;
}

GSTransferCommand makeTransfer(uint32_t direction,
                               uint32_t dbp, uint32_t dbw, uint8_t dpsm,
                               uint32_t dsax, uint32_t dsay,
                               uint32_t rrw, uint32_t rrh) {
    GSTransferCommand command{};
    command.direction = direction;
    command.bitbltbuf.dbp = dbp;
    command.bitbltbuf.dbw = static_cast<uint8_t>(dbw);
    command.bitbltbuf.dpsm = dpsm;
    command.trxpos.dsax = static_cast<uint16_t>(dsax);
    command.trxpos.dsay = static_cast<uint16_t>(dsay);
    command.trxreg.rrw = static_cast<uint16_t>(rrw);
    command.trxreg.rrh = static_cast<uint16_t>(rrh);
    return command;
}

// Every case runs the same script against both implementations and then
// compares all 4 MiB, so a transfer that writes outside its rectangle fails
// just as loudly as one that writes the wrong values inside it. Uploads share
// their row code (gsUploadToMemory), so those are also checked against a third
// memory written one pixel at a time.
struct Harness {
    explicit Harness(uint32_t salt)
        : cpuVram(seedVram(salt)), gpuVram(seedVram(salt)), engine(vram), pixelVram(seedVram(salt)) {
        cpu.Initialize(cpuVram.data(), kVramBytes);
        vram.attach(gpuVram.data(), kVramBytes);
    }

    void begin(const GSTransferCommand &command) {
        cpu.BeginTransfer(command);
        engine.begin(command);
        transfer = command;
    }

    void upload(const std::vector<uint8_t> &payload, size_t chunkSize) {
        for (size_t offset = 0u; offset < payload.size(); offset += chunkSize) {
            const uint32_t count = static_cast<uint32_t>(
                std::min(chunkSize, payload.size() - offset));
            cpu.UploadImage(payload.data() + offset, count);
            engine.upload(payload.data() + offset, count);
        }
        writePixels(payload);
        uploaded = true;
    }

    void writePixels(const std::vector<uint8_t> &payload) {
        dq8::gfx::GsVram memory;
        memory.attach(pixelVram.data(), kVramBytes);
        const uint32_t psm = transfer.bitbltbuf.dpsm;
        const uint32_t bits = dq8::gfx::gsBitsPerPixel(psm);
        const uint32_t width = transfer.trxreg.rrw;
        const size_t pixels = std::min<size_t>(size_t(width) * transfer.trxreg.rrh, payload.size() * 8u / bits);
        for (size_t i = 0u; i < pixels; ++i) {
            uint32_t value = 0u;
            if (bits == 4u)
                value = (payload[i / 2u] >> ((i & 1u) * 4u)) & 0x0fu;
            else
                std::memcpy(&value, payload.data() + i * bits / 8u, bits / 8u);
            memory.write(psm, transfer.bitbltbuf.dbp, transfer.bitbltbuf.dbw,
                         transfer.trxpos.dsax + static_cast<uint32_t>(i % width),
                         transfer.trxpos.dsay + static_cast<uint32_t>(i / width), value);
        }
    }

    bool compare(const char *caseName) {
        if (uploaded && gpuVram != pixelVram) {
            std::fprintf(stderr, "FAIL: %s: not what writing it pixel by pixel gives\n", caseName);
            return false;
        }
        size_t differing = 0u;
        size_t first = kVramBytes;
        for (size_t i = 0u; i < kVramBytes; ++i) {
            if (cpuVram[i] != gpuVram[i]) {
                if (first == kVramBytes)
                    first = i;
                ++differing;
            }
        }
        if (differing != 0u) {
            std::fprintf(stderr,
                         "FAIL: %s: %zu VRAM bytes differ, first at 0x%zx "
                         "(engine=%02x cpu=%02x)\n",
                         caseName, differing, first, gpuVram[first], cpuVram[first]);
            return false;
        }
        return true;
    }

    std::vector<uint8_t> cpuVram;
    std::vector<uint8_t> gpuVram;
    GSCpuBackend cpu;
    dq8::gfx::GsVram vram;
    dq8::gfx::GsTransferEngine engine;
    std::vector<uint8_t> pixelVram;
    GSTransferCommand transfer{};
    bool uploaded = false;
};

std::vector<uint8_t> makePayload(size_t bytes, uint32_t salt) {
    std::vector<uint8_t> payload(bytes);
    for (size_t i = 0u; i < bytes; ++i)
        payload[i] = static_cast<uint8_t>((i * 101u) ^ (i >> 5u) ^ salt);
    return payload;
}

struct FormatCase {
    const char *name;
    uint8_t psm;
    uint32_t bitsPerPixel;
};

// Every PSM a host->local transfer can name. T4 variants pack two pixels per
// byte, so their payload is half the pixel count.
constexpr FormatCase kFormats[] = {
    {"CT32", GS_PSM_CT32, 32u}, {"CT24", GS_PSM_CT24, 24u},
    {"CT16", GS_PSM_CT16, 16u}, {"CT16S", GS_PSM_CT16S, 16u},
    {"Z32", GS_PSM_Z32, 32u},   {"Z24", GS_PSM_Z24, 24u},
    {"Z16", GS_PSM_Z16, 16u},   {"Z16S", GS_PSM_Z16S, 16u},
    {"T8", GS_PSM_T8, 8u},      {"T8H", GS_PSM_T8H, 8u},
    {"T4", GS_PSM_T4, 4u},      {"T4HL", GS_PSM_T4HL, 4u},
    {"T4HH", GS_PSM_T4HH, 4u},
};

// Whole-payload uploads: the carry never engages, so the CPU oracle applies.
bool hostToLocalCase() {
    uint32_t salt = 0x11u;
    for (const FormatCase &format : kFormats) {
        Harness harness(salt++);
        constexpr uint32_t kWidth = 32u;
        constexpr uint32_t kHeight = 12u;
        const size_t payloadBytes =
            (static_cast<size_t>(kWidth) * kHeight * format.bitsPerPixel) / 8u;
        harness.begin(makeTransfer(0u, 96u << 5u, 2u, format.psm, 8u, 5u,
                                   kWidth, kHeight));
        harness.upload(makePayload(payloadBytes, format.psm), payloadBytes);

        const std::string name = std::string("host->local ") + format.name;
        if (!harness.compare(name.c_str()))
            return false;
    }
    return true;
}

// The same transfers arriving in several payloads, split only where a packed
// pixel ends. GSCpuBackend is a valid oracle exactly here: it `return`s the
// moment a payload cannot complete the next pixel, so any other split makes it
// drop bytes rather than carry them.
bool hostToLocalChunkedCase() {
    uint32_t salt = 0x51u;
    for (const FormatCase &format : kFormats) {
        // Below a byte per pixel every chunk boundary is pixel-aligned.
        const size_t pixelBytes = std::max<size_t>(format.bitsPerPixel / 8u, 1u);
        for (size_t pixelsPerChunk : {size_t{1u}, size_t{5u}, size_t{16u}}) {
            Harness harness(salt++);
            constexpr uint32_t kWidth = 16u;
            constexpr uint32_t kHeight = 9u;
            const size_t payloadBytes =
                (static_cast<size_t>(kWidth) * kHeight * format.bitsPerPixel) / 8u;
            harness.begin(makeTransfer(0u, 104u << 5u, 2u, format.psm, 3u, 2u,
                                       kWidth, kHeight));
            harness.upload(makePayload(payloadBytes, format.psm),
                           pixelBytes * pixelsPerChunk);

            const std::string name = std::string("host->local chunked ") +
                                     format.name + " pixels/chunk=" +
                                     std::to_string(pixelsPerChunk);
            if (!harness.compare(name.c_str()))
                return false;
        }
    }
    return true;
}

// Odd row widths and origins: a 4-bit byte then
// straddles two rows (its high nibble starts the next one), which the CPU
// backend's row-at-a-time unpacking has to carry over. Chunks stay whole bytes.
bool hostToLocalOddWidthCase() {
    uint32_t salt = 0x71u;
    for (const FormatCase &format : kFormats) {
        for (uint32_t width : {15u, 7u, 1u, 130u}) {
            for (size_t chunk : {size_t{1u}, size_t{3u}, size_t{64u}, size_t{4096u}}) {
                // The CPU backend drops a pixel split over two payloads.
                if (format.bitsPerPixel > 8u && chunk % (format.bitsPerPixel / 8u) != 0u)
                    continue;
                Harness harness(salt++);
                const uint32_t height = 6u;
                const size_t payloadBytes =
                    (static_cast<size_t>(width) * height * format.bitsPerPixel) / 8u;
                harness.begin(makeTransfer(0u, (88u << 5u) + 3u, 3u, format.psm, 61u, 29u,
                                           width, height));
                harness.upload(makePayload(payloadBytes, format.psm), chunk);
                const std::string name = std::string("host->local odd ") + format.name +
                                         " w=" + std::to_string(width) +
                                         " chunk=" + std::to_string(chunk);
                if (!harness.compare(name.c_str()))
                    return false;
            }
        }
    }
    return true;
}

// GIF IMAGE data is one continuous byte stream, so a payload boundary can fall
// anywhere -- including inside a packed pixel. Splitting a transfer must not
// change what lands in local memory.
//
// No oracle here, because GSCpuBackend is the thing being improved on: it
// returns early on a partial pixel and drops those bytes for good. The
// invariant is checked against the engine's own whole-payload result, which
// hostToLocalCase has already matched against the oracle.
bool payloadCarryCase() {
    for (const FormatCase &format : kFormats) {
        constexpr uint32_t kBase = 120u << 5u;
        constexpr uint32_t kWidth = 14u;
        constexpr uint32_t kHeight = 6u;
        const size_t payloadBytes =
            (static_cast<size_t>(kWidth) * kHeight * format.bitsPerPixel) / 8u;
        const std::vector<uint8_t> payload = makePayload(payloadBytes, format.psm);
        const GSTransferCommand command =
            makeTransfer(0u, kBase, 2u, format.psm, 5u, 3u, kWidth, kHeight);

        std::vector<uint8_t> whole = seedVram(0x66u);
        {
            dq8::gfx::GsVram vram;
            vram.attach(whole.data(), kVramBytes);
            dq8::gfx::GsTransferEngine engine(vram);
            engine.begin(command);
            engine.upload(payload.data(), static_cast<uint32_t>(payload.size()));
        }

        for (size_t chunkSize : {size_t{1u}, size_t{3u}, size_t{7u}, size_t{13u}}) {
            std::vector<uint8_t> split = seedVram(0x66u);
            dq8::gfx::GsVram vram;
            vram.attach(split.data(), kVramBytes);
            dq8::gfx::GsTransferEngine engine(vram);
            engine.begin(command);
            for (size_t offset = 0u; offset < payload.size(); offset += chunkSize) {
                const uint32_t count = static_cast<uint32_t>(
                    std::min(chunkSize, payload.size() - offset));
                engine.upload(payload.data() + offset, count);
            }

            if (split != whole) {
                size_t first = 0u;
                while (first < split.size() && split[first] == whole[first])
                    ++first;
                std::fprintf(stderr,
                             "FAIL: payload carry %s chunk=%zu: differs from the "
                             "single-payload result at 0x%zx (%02x vs %02x)\n",
                             format.name, chunkSize, first, split[first], whole[first]);
                return false;
            }
        }
    }
    return true;
}

// The carry spelled out on known bytes, so a failure names the wrong pixel
// rather than just an offset. CT24 is the case that motivated it: three bytes
// per pixel means most split points land mid-pixel.
bool ct24CarryCase() {
    std::vector<uint8_t> vramBytes = seedVram(0x77u);
    dq8::gfx::GsVram vram;
    vram.attach(vramBytes.data(), kVramBytes);
    dq8::gfx::GsTransferEngine engine(vram);

    constexpr uint32_t kBase = 112u << 5u;
    constexpr uint32_t kWidth = 4u;
    constexpr uint32_t kHeight = 1u;
    engine.begin(makeTransfer(0u, kBase, 2u, GS_PSM_CT24, 0u, 0u, kWidth, kHeight));

    const std::vector<uint8_t> payload = {0x11u, 0x22u, 0x33u,  // pixel 0
                                          0x44u, 0x55u, 0x66u,  // pixel 1
                                          0x77u, 0x88u, 0x99u,  // pixel 2
                                          0xaau, 0xbbu, 0xccu}; // pixel 3
    // Split so pixel 1 straddles the boundary and pixel 3 straddles the next.
    engine.upload(payload.data(), 4u);
    engine.upload(payload.data() + 4u, 6u);
    engine.upload(payload.data() + 10u, 2u);

    const uint32_t expected[kWidth] = {0x332211u, 0x665544u, 0x998877u, 0xccbbaau};
    for (uint32_t x = 0u; x < kWidth; ++x) {
        const uint32_t actual = vram.read(GS_PSM_CT24, kBase, 2u, x, 0u) & 0x00ffffffu;
        if (actual != expected[x]) {
            std::fprintf(stderr,
                         "FAIL: CT24 payload carry: pixel %u is %06x, expected %06x\n",
                         x, actual, expected[x]);
            return false;
        }
    }
    return true;
}

bool localToLocalCase() {
    uint32_t salt = 0x22u;
    // All four TRXPOS.DIR scan orders, over rectangles that overlap.
    for (uint32_t dir = 0u; dir < 4u; ++dir) {
        Harness harness(salt++);
        GSTransferCommand command = makeTransfer(2u, 128u << 5u, 2u, GS_PSM_CT32,
                                                 4u, 6u, 24u, 18u);
        command.bitbltbuf.sbp = 128u << 5u;
        command.bitbltbuf.sbw = 2u;
        command.bitbltbuf.spsm = GS_PSM_CT32;
        command.trxpos.ssax = 10u;
        command.trxpos.ssay = 12u;
        command.trxpos.dir = static_cast<uint8_t>(dir);
        harness.begin(command);

        const std::string name = "local->local dir=" + std::to_string(dir);
        if (!harness.compare(name.c_str()))
            return false;
    }

    // A format-converting blit, which is how games move a rendered buffer into
    // a texture of a different depth.
    Harness harness(salt++);
    GSTransferCommand command = makeTransfer(2u, 160u << 5u, 2u, GS_PSM_CT16,
                                             0u, 0u, 32u, 16u);
    command.bitbltbuf.sbp = 144u << 5u;
    command.bitbltbuf.sbw = 2u;
    command.bitbltbuf.spsm = GS_PSM_CT32;
    harness.begin(command);
    return harness.compare("local->local CT32->CT16");
}

bool localToHostCase() {
    uint32_t salt = 0x33u;
    for (const FormatCase &format : kFormats) {
        Harness harness(salt++);
        constexpr uint32_t kWidth = 20u;
        constexpr uint32_t kHeight = 7u;
        GSTransferCommand command = makeTransfer(1u, 0u, 1u, GS_PSM_CT32,
                                                 0u, 0u, kWidth, kHeight);
        command.bitbltbuf.sbp = 176u << 5u;
        command.bitbltbuf.sbw = 2u;
        command.bitbltbuf.spsm = format.psm;
        command.trxpos.ssax = 6u;
        command.trxpos.ssay = 3u;
        harness.begin(command);

        // Drained in small chunks: partial consumption is the normal case,
        // since the guest reads the FIFO a qword at a time.
        std::vector<uint8_t> cpuBytes;
        std::vector<uint8_t> engineBytes;
        for (;;) {
            uint8_t buffer[7]{};
            const uint32_t taken = harness.cpu.ConsumeLocalToHostBytes(buffer, sizeof(buffer));
            if (taken == 0u)
                break;
            cpuBytes.insert(cpuBytes.end(), buffer, buffer + taken);
        }
        for (;;) {
            uint8_t buffer[5]{};
            const uint32_t taken = harness.engine.consumeLocalToHost(buffer, sizeof(buffer));
            if (taken == 0u)
                break;
            engineBytes.insert(engineBytes.end(), buffer, buffer + taken);
        }

        if (cpuBytes != engineBytes) {
            std::fprintf(stderr,
                         "FAIL: local->host %s: %zu bytes vs oracle %zu\n",
                         format.name, engineBytes.size(), cpuBytes.size());
            return false;
        }
        if (engineBytes.empty()) {
            std::fprintf(stderr, "FAIL: local->host %s produced no bytes\n", format.name);
            return false;
        }
    }
    return true;
}

// Uploads that wait in GsVram::held(): whoever settles a rectangle has to read
// there what an engine that writes at once left, and at the end all of local
// memory is the same.
bool heldWritesCase() {
    using namespace dq8::gfx;
    std::mt19937 random(7u);
    const auto pick = [&random](uint32_t count) { return static_cast<uint32_t>(random() % count); };
    std::vector<uint8_t> direct = seedVram(9u), waiting = direct;
    GsVram directVram, waitingVram;
    directVram.attach(direct.data(), kVramBytes);
    waitingVram.attach(waiting.data(), kVramBytes);
    GsTransferEngine directEngine(directVram), waitingEngine(waitingVram);
    waitingEngine.allowHolding(true);
    constexpr uint32_t kPsms[] = {GS_PSM_T8H, GS_PSM_T8H, GS_PSM_T8H, GS_PSM_CT32, GS_PSM_CT32, GS_PSM_T8,
                                  GS_PSM_T4, GS_PSM_CT16, GS_PSM_CT24, GS_PSM_T4HL, GS_PSM_Z32};

    bool heldT4 = false;
    for (uint32_t step = 0u; step < 6000u; ++step) {
        // Few places and sizes, so that they keep meeting each other.
        const uint32_t psm = kPsms[pick(std::size(kPsms))];
        const uint32_t base = pick(24u) * (pick(4u) == 0u ? 5u : 32u), bw = 2u << pick(2u);
        const uint32_t width = 16u << pick(4u), height = 16u << pick(4u);
        if (pick(4u) != 0u) {
            GSTransferCommand command = makeTransfer(pick(12u) == 0u ? 2u : 0u, base, bw, static_cast<uint8_t>(psm),
                                                     pick(5u) == 0u ? 8u : 0u, 0u, width, height);
            command.bitbltbuf.sbp = static_cast<uint16_t>(pick(24u) * 32u);
            command.bitbltbuf.sbw = 4u;
            command.bitbltbuf.spsm = command.bitbltbuf.dpsm;
            if (command.direction == 2u) {
                command.bitbltbuf.sbw = static_cast<uint8_t>(bw);
                command.trxreg.rrw = static_cast<uint16_t>(1u + pick(width));
                command.trxreg.rrh = static_cast<uint16_t>(1u + pick(height));
                command.trxpos.ssax = static_cast<uint16_t>(pick(16u));
                command.trxpos.ssay = static_cast<uint16_t>(pick(16u));
                command.trxpos.dsay = static_cast<uint16_t>(pick(16u));
            }
            directEngine.begin(command);
            waitingEngine.begin(command);
            if (command.direction != 0u)
                continue;
            std::vector<uint8_t> payload((size_t(width) * height * gsBitsPerPixel(psm) / 8u + 15u) / 16u * 16u);
            const uint32_t value = random();
            for (size_t i = 0u; i < payload.size(); ++i)
                payload[i] = static_cast<uint8_t>(i * 31u + value + (i >> 8u));
            // Half of them stay as they are and need no copy.
            const auto lease = pick(2u) == 0u ? std::make_shared<std::vector<uint8_t>>(payload) : nullptr;
            const uint8_t *const sent = lease ? lease->data() : payload.data();
            const size_t chunk = pick(3u) == 0u ? 16u * (1u + pick(100u)) : payload.size();
            for (size_t offset = 0u; offset < payload.size() && (offset == 0u || pick(200u) != 0u); offset += chunk) {
                const uint32_t count = static_cast<uint32_t>(std::min(chunk, payload.size() - offset));
                directEngine.upload(payload.data() + offset, count);
                const GSKeptBytes kept{sent + offset, count, 1u, lease};
                waitingEngine.upload(sent + offset, count, {.kept = lease && pick(50u) != 0u ? &kept : nullptr});
                const GSTransferSnapshot a = directEngine.snapshot(), b = waitingEngine.snapshot();
                // The position of a finished transfer means nothing.
                if ((a.direction == 0u && (a.x != b.x || a.y != b.y)) || a.copiedPixels != b.copiedPixels || a.totalPixels != b.totalPixels ||
                    a.direction != b.direction) {
                    std::fprintf(stderr, "FAIL: a held upload advances another way\n");
                    return false;
                }
                if (pick(40u) == 0u)
                    waitingVram.settle(psm, base, bw, 0u, 0u, 8u, 8u);
            }
            if (psm == GS_PSM_T4) {
                const uint8_t *texels = waitingVram.held().texture(psm, base, bw, width, height);
                for (uint32_t i = 0u; i < width * height && texels; ++i) {
                    if ((texels[i / 2u] >> (i % 2u * 4u) & 0x0fu) != directVram.read(psm, base, bw, i % width, i / width)) {
                        std::fprintf(stderr, "FAIL: a held T4 texture is not what local memory should have\n");
                        return false;
                    }
                    heldT4 = true;
                }
            }
            continue;
        }
        if (pick(3u) == 0u) {
            // A face, a sheet of eyes, and one of them put on the face.
            const uint32_t face = pick(8u) * 32u, sheet = (8u + pick(8u)) * 32u;
            std::vector<uint8_t> payload(128u * 128u);
            std::vector<std::shared_ptr<std::vector<uint8_t>>> kept;
            for (const uint32_t place : {face, sheet}) {
                for (uint8_t &texel : payload)
                    texel = static_cast<uint8_t>(random());
                const GSTransferCommand sent = makeTransfer(0u, place, 2u, GS_PSM_T8H, 0u, 0u, 128u, 128u);
                directEngine.begin(sent);
                directEngine.upload(payload.data(), static_cast<uint32_t>(payload.size()));
                kept.push_back(std::make_shared<std::vector<uint8_t>>(payload));
                const GSKeptBytes bytes{kept.back()->data(), static_cast<uint32_t>(payload.size()), 1u, kept.back()};
                waitingEngine.begin(sent);
                waitingEngine.upload(bytes.data, bytes.size, {.kept = &bytes});
            }
            const std::vector<uint8_t> faceSent = *kept.front();
            GSTransferCommand patch = makeTransfer(2u, face, 2u, GS_PSM_T8H, static_cast<uint32_t>(pick(64u)),
                                                   static_cast<uint32_t>(pick(64u)), 1u + pick(64u), 1u + pick(64u));
            patch.bitbltbuf.sbp = static_cast<uint16_t>(sheet);
            patch.bitbltbuf.sbw = 2u;
            patch.bitbltbuf.spsm = GS_PSM_T8H;
            patch.trxpos.ssax = static_cast<uint16_t>(pick(64u));
            patch.trxpos.ssay = static_cast<uint16_t>(pick(64u));
            directEngine.begin(patch);
            waitingEngine.begin(patch);
            if (*kept.front() != faceSent) {
                std::fprintf(stderr, "FAIL: a copy was made in bytes that belong to somebody else\n");
                return false;
            }
            const uint8_t *texels = waitingVram.held().texture(GS_PSM_T8H, face, 2u, 128u, 128u);
            for (uint32_t i = 0u; i < 128u * 128u && texels; ++i) {
                if (texels[i] != directVram.read(GS_PSM_T8H, face, 2u, i % 128u, i / 128u)) {
                    std::fprintf(stderr, "FAIL: a held texture is not what local memory should have\n");
                    return false;
                }
            }
        }
        const uint32_t x = pick(width), y = pick(height);
        // Who only reads leaves the most waiting: often a corner is all it wants.
        uint32_t right = width, bottom = height;
        if (pick(4u) != 0u) {
            if (pick(2u) == 0u)
                right = x + 1u + pick(width - x), bottom = y + 1u + pick(height - y);
            waitingVram.settleToRead(psm, base, bw, x, y, right, bottom);
        } else {
            waitingVram.settle(psm, base, bw, x, y, width, height);
        }
        for (uint32_t row = y; row < bottom; ++row) {
            for (uint32_t column = x; column < right; ++column) {
                if (directVram.read(psm, base, bw, column, row) == waitingVram.read(psm, base, bw, column, row))
                    continue;
                std::fprintf(stderr, "FAIL: settled rectangle, step %u, psm %02x\n", step, psm);
                return false;
            }
        }
    }
    const GsHeldWriteStats &stats = waitingVram.held().stats();
    if (stats.dropped == 0u || stats.landed == 0u || stats.parts == 0u || stats.copies == 0u ||
        stats.readDirectly == 0u || !heldT4) {
        std::fprintf(stderr, "FAIL: the held writes were not exercised: dropped %llu, landed %llu, copies %llu, read %llu\n",
                     static_cast<unsigned long long>(stats.dropped), static_cast<unsigned long long>(stats.landed),
                     static_cast<unsigned long long>(stats.copies), static_cast<unsigned long long>(stats.readDirectly));
        return false;
    }
    waitingVram.settleAll();
    if (direct != waiting) {
        std::fprintf(stderr, "FAIL: local memory differs once everything has landed\n");
        return false;
    }
    return true;
}

// The same in a few places, read far more often than they are written: what a
// reader finds in local memory may be there already, or an older write may have
// gone over it since.
bool heldReadsCase() {
    using namespace dq8::gfx;
    std::mt19937 random(11u);
    const auto pick = [&random](uint32_t count) { return static_cast<uint32_t>(random() % count); };
    std::vector<uint8_t> direct = seedVram(4u), waiting = direct;
    GsVram directVram, waitingVram;
    directVram.attach(direct.data(), kVramBytes);
    waitingVram.attach(waiting.data(), kVramBytes);
    GsTransferEngine directEngine(directVram), waitingEngine(waitingVram);
    waitingEngine.allowHolding(true);
    constexpr uint32_t kPsms[] = {GS_PSM_CT32, GS_PSM_CT32, GS_PSM_T8, GS_PSM_T4, GS_PSM_T8H};
    const auto send = [&](const GSTransferCommand &command) {
        const uint32_t bits = gsBitsPerPixel(command.bitbltbuf.dpsm);
        std::vector<uint8_t> payload(size_t(command.trxreg.rrw) * command.trxreg.rrh * bits / 8u);
        for (uint8_t &byte : payload)
            byte = static_cast<uint8_t>(random());
        for (GsTransferEngine *engine : {&directEngine, &waitingEngine}) {
            engine->begin(command);
            engine->upload(payload.data(), static_cast<uint32_t>(payload.size()));
        }
    };
    uint32_t step = 0u;
    const auto sameToReader = [&](uint32_t psm, uint32_t base, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
        waitingVram.settleToRead(psm, base, 2u, x0, y0, x1, y1);
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                if (directVram.read(psm, base, 2u, x, y) == waitingVram.read(psm, base, 2u, x, y))
                    continue;
                std::fprintf(stderr, "FAIL: a reader finds something else, step %u, psm %02x\n", step, psm);
                return false;
            }
        }
        return true;
    };
    for (; step < 8000u; ++step) {
        const uint32_t psm = kPsms[pick(std::size(kPsms))], base = pick(4u) * 32u, bw = 2u;
        const uint32_t width = 64u << pick(2u), height = 32u << pick(3u);
        const uint32_t action = pick(10u);
        if (action < 3u) {
            send(makeTransfer(0u, base, bw, static_cast<uint8_t>(psm), 0u, 0u, width, height));
            continue;
        }
        if (action == 3u) {
            GSTransferCommand copy = makeTransfer(2u, base, bw, pick(2u) == 0u ? GS_PSM_CT32 : GS_PSM_T8H, pick(16u),
                                                  pick(16u), 1u + pick(40u), 1u + pick(16u));
            copy.bitbltbuf.sbp = static_cast<uint16_t>(pick(4u) * 32u);
            copy.bitbltbuf.sbw = static_cast<uint8_t>(bw);
            copy.bitbltbuf.spsm = copy.bitbltbuf.dpsm;
            // Often between two textures that wait whole, and the one it changes
            // has just been read and is again.
            const uint32_t copied = copy.bitbltbuf.dpsm;
            const bool read = pick(2u) == 0u;
            if (read && copy.bitbltbuf.sbp != base) {
                for (const uint32_t place : {uint32_t(copy.bitbltbuf.sbp), base})
                    send(makeTransfer(0u, place, 2u, static_cast<uint8_t>(copied), 0u, 0u, 64u, 32u));
                copy.trxpos.ssax = copy.trxpos.ssay = 0u;
            }
            if (read && !sameToReader(copied, base, 0u, 0u, 64u, 32u))
                return false;
            directEngine.begin(copy);
            waitingEngine.begin(copy);
            if (read && !sameToReader(copied, base, 0u, 0u, 64u, 32u))
                return false;
            continue;
        }
        const uint32_t x = pick(2u) * pick(width), y = pick(2u) * pick(height);
        const uint32_t right = pick(2u) == 0u ? width : x + 1u + pick(width - x);
        const uint32_t bottom = pick(2u) == 0u ? height : y + 1u + pick(height - y);
        if (!sameToReader(psm, base, x, y, right, bottom))
            return false;
    }
    waitingVram.settleAll();
    if (direct != waiting) {
        std::fprintf(stderr, "FAIL: local memory differs after the readers, once everything has landed\n");
        return false;
    }
    return true;
}

// A row read at once is the row read pixel by pixel.
bool rowReadsCase() {
    std::mt19937 random(3u);
    std::vector<uint8_t> memory = seedVram(5u), got(1024u * 4u);
    dq8::gfx::GsVram vram;
    vram.attach(memory.data(), kVramBytes);
    for (uint32_t step = 0u; step < 20000u; ++step) {
        const uint32_t base = random() % 0x4000u, bw = 1u + random() % 10u, x = random() % 128u, y = random() % 256u;
        const uint32_t count = 1u + random() % 512u;
        const bool depth = random() % 4u == 0u;
        (depth ? GSMem::ReadRowZ32 : GSMem::ReadRowCT32)(memory.data(), base, bw, x, y, count, got.data());
        for (uint32_t i = 0u; i < count; ++i) {
            uint32_t pixel;
            std::memcpy(&pixel, got.data() + i * 4u, 4u);
            if (pixel == vram.read(depth ? GS_PSM_Z32 : GS_PSM_CT32, base, bw, x + i, y))
                continue;
            std::fprintf(stderr, "FAIL: a row read at once, base %x, width %u, %u,%u\n", base, bw, x + i, y);
            return false;
        }
    }
    return true;
}

// Page marking drives cache invalidation, so an under-marked range is a
// silently stale texture. Checked against pixel addresses rather than itself.
bool pageMarkingCase() {
    using namespace dq8::gfx;
    std::vector<uint8_t> vramBytes(kVramBytes, 0u);
    GsVram vram;
    vram.attach(vramBytes.data(), kVramBytes);

    struct Region {
        const char *name;
        uint32_t psm;
        uint32_t base;
        uint32_t bw;
        uint32_t width;
        uint32_t height;
    };
    constexpr Region kRegions[] = {
        {"CT32 640x448", GS_PSM_CT32, 0u, 10u, 640u, 448u},
        {"CT16 512x256", GS_PSM_CT16, 64u << 5u, 8u, 512u, 256u},
        {"T8 256x256", GS_PSM_T8, 200u << 5u, 4u, 256u, 256u},
        {"T4 128x128", GS_PSM_T4, 300u << 5u, 2u, 128u, 128u},
    };

    for (const Region &region : kRegions) {
        GsPageSet marked;
        gsMarkPages(marked, region.base, region.bw, region.psm,
                    region.width, region.height);

        // Write a sentinel to every pixel, then confirm each touched byte is in
        // a page the marker claimed.
        std::fill(vramBytes.begin(), vramBytes.end(), 0u);
        for (uint32_t y = 0u; y < region.height; ++y)
            for (uint32_t x = 0u; x < region.width; ++x)
                vram.write(region.psm, region.base, region.bw, x, y, 0xffffffffu);

        for (uint32_t byte = 0u; byte < kVramBytes; ++byte) {
            if (vramBytes[byte] == 0u)
                continue;
            const uint32_t page = byte / kGsPageBytes;
            if (!marked.test(page)) {
                std::fprintf(stderr,
                             "FAIL: page marking %s: byte 0x%x (page %u) written "
                             "but not marked\n",
                             region.name, byte, page);
                return false;
            }
        }
    }
    return true;
}

bool offsetPageMarkingCase() {
    using namespace dq8::gfx;
    std::vector<uint8_t> bytes(kVramBytes);
    GsVram vram;
    vram.attach(bytes.data(), bytes.size());
    for (const auto &format : kFormats) {
        for (uint32_t base : {0u, 31u, 16383u}) {
            for (const auto origin : {std::pair{60u, 30u}, std::pair{496u, 432u}}) {
                std::fill(bytes.begin(), bytes.end(), 0);
                GsPageSet pages;
                gsMarkPages(pages, base, 8, format.psm, 16, 16, origin.first, origin.second);
                for (uint32_t y = origin.second; y < origin.second + 16; ++y)
                    for (uint32_t x = origin.first; x < origin.first + 16; ++x)
                        vram.write(format.psm, base, 8, x, y, 0xffffffffu);
                for (uint32_t i = 0; i < bytes.size(); ++i)
                    if (bytes[i] && !pages.test(i / kGsPageBytes)) {
                        std::fprintf(stderr, "FAIL: offset page marking %s base=%u byte=%u\n",
                                     format.name, base, i);
                        return false;
                    }
            }
        }
    }
    GsPageSet pages;
    gsMarkPages(pages, 0, 8, GS_PSM_CT32, 16, 16, 496, 432);
    if (pages.count() != 1 || !pages.test(111)) {
        std::fprintf(stderr, "FAIL: movie tile invalidated unrelated pages\n");
        return false;
    }
    return true;
}

void setThreads(const char *count) {
#ifdef _WIN32
    _putenv_s("DQ8_GS_THREADS", count);
#else
    setenv("DQ8_GS_THREADS", count, 1);
#endif
}

// The CPU backend's raster threads against drawing on one: uploads that overlap
// in different formats while the threads are busy (DQ8 puts its characters'
// palettes over the end of a 4-bit texture), buffers drawn again with another
// layout, and depth clears over textures in the top byte of a Z24 buffer.
bool rasterThreadsCase() {
    const auto render = [](const char *threads, uint32_t salt) {
        setThreads(threads);
        std::vector<uint8_t> vram = seedVram(salt);
        GSCpuBackend cpu;
        cpu.Initialize(vram.data(), kVramBytes);
        const auto sprite = [&](uint32_t fbp, uint32_t fbw, uint8_t psm, float x0, float y0, float x1, float y1,
                                uint8_t shade, uint32_t zbp, bool depth) {
            GSPrimitiveBatch batch{};
            batch.vertexCount = 2u;
            GSVertex &a = batch.vertices[0], &b = batch.vertices[1];
            a.x = x0; a.y = y0; b.x = x1; b.y = y1;
            a.q = b.q = 1.0f;
            a.z = b.z = shade * 0x10203u;
            a.r = b.r = shade;
            a.g = b.g = static_cast<uint8_t>(shade * 3u);
            a.a = b.a = 0x80u;
            batch.state.context.frame = {fbp, fbw, psm, 0u};
            batch.state.context.zbuf = {zbp, GS_PSM_Z24, !depth};
            batch.state.context.scissor = {0u, static_cast<uint16_t>(fbw * 64u - 1u), 0u, 447u};
            batch.state.context.test = (1ull << 16u) | (1ull << 17u);
            batch.state.prim.type = GS_PRIM_SPRITE;
            batch.state.colclamp = 1u;
            cpu.Submit(batch);
        };
        const auto upload = [&](const GSTransferCommand &command, size_t bytes, uint8_t seed) {
            std::vector<uint8_t> payload(bytes);
            for (size_t i = 0u; i < bytes; ++i)
                payload[i] = static_cast<uint8_t>(i * 31u + (i >> 8u) + seed);
            cpu.BeginTransfer(command);
            cpu.UploadImage(payload.data(), static_cast<uint32_t>(bytes));
        };
        for (uint32_t round = 0u; round < 12u; ++round) {
            const uint8_t shade = static_cast<uint8_t>(round * 17u + 5u);
            // Keeps the threads busy, and the pages below in use.
            for (uint32_t i = 0u; i < 6u; ++i)
                sprite(0u, 8u, GS_PSM_CT32, 0.0f, 0.0f, 512.0f, 448.0f, static_cast<uint8_t>(shade + i), 240u, false);
            sprite(352u, 8u, GS_PSM_CT32, 0.0f, 0.0f, 512.0f, 128.0f, shade, 240u, false);
            upload(makeTransfer(0u, 0x2c00u, 8u, GS_PSM_T4, 0u, 0u, 512u, 320u), 512u * 320u / 2u, shade);
            upload(makeTransfer(0u, 0x2d40u, 1u, GS_PSM_CT32, 0u, 0u, 64u, 64u), 64u * 64u * 4u, shade);
            // The same pages as another buffer.
            sprite(384u, 8u, GS_PSM_CT32, 0.0f, 0.0f, 512.0f, 256.0f, shade, 240u, false);
            sprite(385u, 3u, GS_PSM_CT16, 0.0f, 0.0f, 192.0f, 256.0f, static_cast<uint8_t>(shade + 9u), 240u, false);
            upload(makeTransfer(0u, 240u * 32u, 8u, GS_PSM_T8H, 0u, 0u, 256u, 256u), 256u * 256u, shade);
            for (uint32_t x = 0u; x < 512u; x += 32u)
                sprite(0u, 8u, GS_PSM_CT32, float(x), 0.0f, float(x + 32u), 448.0f, shade, 240u, true);
        }
        std::vector<uint8_t> result;
        cpu.SnapshotVram(result);
        return result;
    };
    bool ok = true;
    for (uint32_t salt = 0u; ok && salt < 4u; ++salt) {
        const std::vector<uint8_t> want = render("1", salt);
        // The top bytes of the depth buffer still hold the texture.
        dq8::gfx::GsVram vram;
        std::vector<uint8_t> copy = want;
        vram.attach(copy.data(), kVramBytes);
        const uint8_t shade = static_cast<uint8_t>(11u * 17u + 5u);
        for (uint32_t i = 0u; ok && i < 256u * 256u; ++i) {
            const uint32_t texel = vram.read(GS_PSM_T8H, 240u * 32u, 8u, i % 256u, i / 256u);
            if (texel != static_cast<uint8_t>(i * 31u + (i >> 8u) + shade)) {
                std::fprintf(stderr, "FAIL: a depth clear changed the texture above it at %u,%u\n", i % 256u, i / 256u);
                ok = false;
            }
        }
        for (const char *threads : {"2", "3"}) {
            const std::vector<uint8_t> got = render(threads, salt);
            const auto at = std::mismatch(want.begin(), want.end(), got.begin());
            if (ok && at.first != want.end()) {
                std::fprintf(stderr, "FAIL: %s raster threads: byte 0x%zx got %02x want %02x\n", threads,
                             static_cast<size_t>(at.first - want.begin()), *at.second, *at.first);
                ok = false;
            }
        }
    }
    setThreads("1");
    return ok;
}

} // namespace

int main() {
    if (!hostToLocalCase() || !hostToLocalChunkedCase() || !hostToLocalOddWidthCase() || !payloadCarryCase() ||
        !ct24CarryCase() || !localToLocalCase() || !localToHostCase() ||
        !heldWritesCase() || !heldReadsCase() || !rowReadsCase() || !pageMarkingCase() || !offsetPageMarkingCase() || !rasterThreadsCase())
        return 1;
    std::printf("PASS: GS transfer engine matches the CPU oracle\n");
    return 0;
}
