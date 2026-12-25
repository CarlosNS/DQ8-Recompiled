#include "gfx/backends/sdlgpu/sdlgpu_textures.h"

#include "gfx/backends/sdlgpu/sdlgpu_device.h"
#include "gfx/backends/sdlgpu/sdlgpu_targets.h"
#include "gfx/gs/gs_held_writes.h"
#include "runtime/gs/ps2_gs_memory.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace dq8::gfx {

namespace {

// Beyond this the cache is cleared wholesale rather than evicting cleverly.
// A GS scene addresses far fewer distinct textures than this; the cap exists
// so a pathological stream cannot exhaust GPU memory.
constexpr size_t kMaxEntries = 2048u;
// From this on, those not used for kIdleFrames go.
constexpr size_t kManyEntries = 512u;

// Shared contents no address shows are kept this many frames, and this many
// bytes of them, for the address that shows them next.
constexpr uint64_t kIdleFrames = 300u;
constexpr uint64_t kMaxIdleBytes = 64u << 20u;
constexpr size_t kMaxSeenContents = 8192u;
// Far more than the textures local memory holds at once.
constexpr size_t kMaxKeptHashes = 4096u;
constexpr size_t kMaxUploadNames = 128u;

uint32_t rgba5551To8888(uint32_t value) {
    const uint32_t r = (value & 0x1fu) << 3u;
    const uint32_t g = ((value >> 5u) & 0x1fu) << 3u;
    const uint32_t b = ((value >> 10u) & 0x1fu) << 3u;
    const uint32_t a = ((value >> 15u) & 0x01u) << 7u;
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

struct TexaState {
    uint8_t ta0 = 0u;
    bool aem = false;
    uint8_t ta1 = 0u;
};

TexaState unpackTexa(uint32_t packed) {
    return {static_cast<uint8_t>(packed & 0xffu),
            ((packed >> 8u) & 0x1u) != 0u,
            static_cast<uint8_t>((packed >> 16u) & 0xffu)};
}

// TEXA supplies the alpha a format has no room for: CT24 has none at all, and
// CT16's single bit selects between TA0 and TA1. AEM additionally forces alpha
// to zero when RGB is black, which is how a colour-keyed texture is done.
uint32_t applyTexa(const TexaState &texa, uint32_t psm, uint32_t texel) {
    if ((psm & 0x3fu) == GS_PSM_CT32)
        return texel;

    const bool rgbZero = (texel & 0x00ffffffu) == 0u;
    uint8_t alpha = static_cast<uint8_t>((texel >> 24u) & 0xffu);
    switch (psm & 0x3fu) {
    case GS_PSM_CT24:
        alpha = (texa.aem && rgbZero) ? 0u : texa.ta0;
        break;
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
        if ((alpha & 0x80u) != 0u)
            alpha = texa.ta1;
        else
            alpha = (texa.aem && rgbZero) ? 0u : texa.ta0;
        break;
    default:
        break;
    }
    return (texel & 0x00ffffffu) | (static_cast<uint32_t>(alpha) << 24u);
}

// CSM1 swaps address bits 3 and 4 of the palette index; a 16-bit CLUT exposes
// a ninth bit through CSA[4].
uint32_t swizzleClutIndexCsm1(uint32_t index) {
    return (index & ~0x18u) | ((index & 0x08u) << 1u) | ((index & 0x10u) >> 1u);
}

uint32_t resolveClutIndex(uint32_t index, uint32_t cpsm, uint32_t csm, uint32_t csa,
                          uint32_t sourcePsm) {
    const bool fourBitSource = (sourcePsm & 0x3fu) == GS_PSM_T4 ||
                               (sourcePsm & 0x3fu) == GS_PSM_T4HH ||
                               (sourcePsm & 0x3fu) == GS_PSM_T4HL;
    // CSM2 addresses the palette directly through TEXCLUT, and CSA must be
    // zero there, so it does not offset anything.
    if (csm != 0u)
        return fourBitSource ? (index & 0x0fu) : index;

    const bool sixteenBitClut = cpsm == GS_PSM_CT16 || cpsm == GS_PSM_CT16S;
    const uint32_t csaMask = sixteenBitClut ? 0x1fu : 0x0fu;
    const uint32_t indexMask = sixteenBitClut ? 0x1ffu : 0x0ffu;
    const uint32_t base = (csa & csaMask) << 4u;

    uint32_t resolved = index;
    switch (sourcePsm & 0x3fu) {
    case GS_PSM_T4:
    case GS_PSM_T4HH:
    case GS_PSM_T4HL:
        resolved = base + (index & 0x0fu);
        break;
    case GS_PSM_T8:
    case GS_PSM_T8H:
        resolved = base + index;
        break;
    default:
        return index;
    }
    return swizzleClutIndexCsm1(resolved & indexMask);
}

// Writes an expanded texture as a PPM next to a one-line description, when
// DQ8_GFX_DUMP_TEXTURES names a directory. Expansion is where PSM, CLUT and
// TEXA all meet, so "is the texture wrong or is the shader wrong" is the first
// question every texturing bug asks.
void dumpTexture(const GsTextureKey &key,
                 const GsTextureIdentity &identity,
                 const std::vector<uint8_t> &rgba,
                 uint64_t index) {
    const char *directory = std::getenv("DQ8_GFX_DUMP_TEXTURES");
    if (!directory || *directory == '\0')
        return;

    // Named by identity, not by address: that is the name a replacement pack
    // would use, so a dump doubles as the pack's index.
    char path[512];
    std::snprintf(path, sizeof(path), "%s/%016llx_%016llx_%ux%u_psm%02x.ppm", directory,
                  static_cast<unsigned long long>(identity.texels),
                  static_cast<unsigned long long>(identity.clut), key.width, key.height,
                  key.psm);
    std::FILE *file = std::fopen(path, "wb");
    if (!file)
        return;
    std::fprintf(file, "P6\n%u %u\n255\n", key.width, key.height);
    for (size_t i = 0u; i + 3u < rgba.size(); i += 4u)
        std::fwrite(rgba.data() + i, 1u, 3u, file);
    std::fclose(file);

    uint64_t opaque = 0u;
    uint64_t nonBlack = 0u;
    for (size_t i = 0u; i + 3u < rgba.size(); i += 4u) {
        if (rgba[i] != 0u || rgba[i + 1u] != 0u || rgba[i + 2u] != 0u)
            ++nonBlack;
        if (rgba[i + 3u] != 0u)
            ++opaque;
    }
    std::fprintf(stderr,
                 "[texture %llu] id=%016llx/%016llx tbp0=%04x psm=%02x %ux%u cbp=%04x "
                 "cpsm=%02x csa=%u non-black=%llu alpha>0=%llu\n",
                 static_cast<unsigned long long>(index),
                 static_cast<unsigned long long>(identity.texels),
                 static_cast<unsigned long long>(identity.clut), key.tbp0, key.psm,
                 key.width, key.height, key.cbp, key.cpsm, key.csa,
                 static_cast<unsigned long long>(nonBlack),
                 static_cast<unsigned long long>(opaque));
}

// FNV-1a. Not cryptographic, and does not need to be: a texture pack holds
// thousands of entries, not billions.
constexpr uint64_t kHashSeed = 1469598103934665603ull;

uint64_t hashStep(uint64_t hash, uint64_t value) {
    for (int byte = 0; byte < 8; ++byte) {
        hash ^= (value >> (byte * 8)) & 0xffull;
        hash *= 1099511628211ull;
    }
    return hash;
}

// 64x64 to 128 bit multiply folded in half: every input bit reaches every
// output bit, which a shared texture's name needs.
uint64_t foldMultiply(uint64_t a, uint64_t b) {
    const unsigned __int128 product = static_cast<unsigned __int128>(a) * b;
    return static_cast<uint64_t>(product) ^ static_cast<uint64_t>(product >> 64u);
}

constexpr uint64_t kHashA = 0xa0761d6478bd642full, kHashB = 0xe7037ed1a0b428dbull;

// The whole blocks of 16 bytes in data; hashEnd takes what is left.
uint64_t hashBlocks(uint64_t hash, const uint8_t *data, size_t size) {
    for (size_t i = 0; i + 16u <= size; i += 16u) {
        uint64_t words[2];
        std::memcpy(words, data + i, sizeof(words));
        hash = foldMultiply(words[0] ^ kHashA, words[1] ^ hash);
    }
    return hash;
}

// `size`: of everything hashed, whose last size % 16 bytes are at `tail`.
uint64_t hashEnd(uint64_t hash, const uint8_t *tail, size_t size) {
    uint64_t words[2] = {};
    std::memcpy(words, tail, size % 16u);
    return foldMultiply(foldMultiply(words[0] ^ kHashA, words[1] ^ hash) ^ kHashB, size ^ kHashB);
}

uint64_t hashBytes(uint64_t hash, const uint8_t *data, size_t size) {
    return hashEnd(hashBlocks(hash, data, size), data + size / 16u * 16u, size);
}

// Dimensions and format are part of a texture's name: the same bytes read as
// 64x64 and as 128x128 are different pictures.
uint64_t hashShape(uint32_t width, uint32_t height, uint32_t psm) {
    return hashStep(hashStep(hashStep(kHashSeed, width), height), psm);
}

// A texture of which only the first rows are loaded is not the smaller one that
// ends there.
uint64_t partOf(const GsTextureKey &key, uint64_t texels) {
    return key.rows == key.height ? texels : hashStep(texels, key.height);
}

// Formats whose texels a host write carries in the order of readTexels, and how
// many bits each takes there; 0 for the others.
uint32_t uploadedTexelBits(uint32_t psm) {
    switch (psm) {
    case GS_PSM_CT32:
    case GS_PSM_Z32:
        return 32u;
    case GS_PSM_T8:
    case GS_PSM_T8H:
        return 8u;
    case GS_PSM_T4:
        return 4u;
    default:
        return 0u;
    }
}

} // namespace

size_t GsTextureKeyHash::operator()(const GsTextureKey &key) const {
    uint64_t hash = 1469598103934665603ull;
    auto mix = [&hash](uint64_t value) {
        hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
    };
    mix(key.tbp0);
    mix(static_cast<uint64_t>(key.tbw) | (static_cast<uint64_t>(key.psm) << 16u) |
        (static_cast<uint64_t>(key.width) << 24u) |
        (static_cast<uint64_t>(key.height) << 40u));
    mix(key.rows);
    mix(key.cbp);
    mix(static_cast<uint64_t>(key.cpsm) | (static_cast<uint64_t>(key.csm) << 8u) |
        (static_cast<uint64_t>(key.csa) << 16u));
    mix(key.texa);
    mix(key.texclut);
    return static_cast<size_t>(hash);
}

size_t GsTextureContentKeyHash::operator()(const GsTextureContentKey &key) const {
    return static_cast<size_t>(foldMultiply(key.identity.texels ^ key.texa, key.identity.clut ^ kHashSeed));
}

GsTextureCache::GsTextureCache(SdlGpuDevice &device, GsVram &vram, GsTargetCache &targets)
    : m_device(device), m_vram(vram), m_targets(targets) {}

GsTextureCache::~GsTextureCache() {
    reset();
}

void GsTextureCache::reset() {
    if (m_device.valid()) {
        for (auto &[key, entry] : m_entries) {
            (void)key;
            if (entry.own)
                m_device.release(entry.own);
        }
        for (auto &[key, content] : m_contents) {
            (void)key;
            m_device.release(content.texture);
        }
        for (const Retired &old : m_retired)
            m_device.release(old.texture);
    }
    m_retired.clear();
    m_entries.clear();
    m_contents.clear();
    m_names.clear();
    ++m_namesSerial;
    m_arrivingNamed = false;
}

void GsTextureCache::endFrame() {
    ++m_frame;
    if (m_frame % 32u != 0u)
        return;
    const auto stale = [&](uint64_t frame) { return frame + kIdleFrames < m_frame; };
    for (auto &[key, entry] : m_entries) {
        (void)key;
        if (entry.own && entry.content && stale(entry.ownFrame)) {
            m_device.release(entry.own);
            entry.own = nullptr;
            entry.renderable = false;
        }
    }
    std::erase_if(m_retired, [&](const Retired &old) {
        if (!stale(old.frame))
            return false;
        m_device.release(old.texture);
        return true;
    });
    // DQ8 leaves its addresses behind from one scene to the next. After a while
    // the cache was full of them, and cleared itself in the middle of a frame.
    if (m_entries.size() > kManyEntries) {
        std::erase_if(m_entries, [&](auto &item) {
            Entry &entry = item.second;
            if (!stale(entry.usedFrame))
                return false;
            if (entry.own)
                m_device.release(entry.own);
            if (entry.content)
                --entry.content->users;
            return true;
        });
    }
    uint64_t idleBytes = 0u;
    std::vector<std::pair<uint64_t, GsTextureContentKey>> idle;
    for (const auto &[key, content] : m_contents) {
        if (content.users != 0u)
            continue;
        idleBytes += content.bytes;
        idle.emplace_back(content.usedFrame, key);
    }
    std::sort(idle.begin(), idle.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    for (const auto &[frame, key] : idle) {
        if (!stale(frame) && idleBytes <= kMaxIdleBytes)
            break;
        const auto found = m_contents.find(key);
        idleBytes -= found->second.bytes;
        m_device.release(found->second.texture);
        m_contents.erase(found);
    }
}

void GsTextureCache::invalidate(const GsPageSet &pages, InvalidationSource source, uint32_t lanes) {
    (void)source;
    // Mapping pages to texels belongs at consumption, not at each of the
    // movie's 896 tiny writes.
    ++m_writes;
    gsEachPage(pages, [&](uint32_t page) {
        if ((lanes & kGsColorBytes) != 0u)
            m_colorWritten[page] = m_writes;
        if ((lanes & kGsHighByte) != 0u)
            m_highWritten[page] = m_writes;
    });
    const auto overwritten = [&](const UploadName &name) {
        return (gsByteLanes(name.psm) & lanes) != 0u && (name.pages & pages).any();
    };
    bool changed = false;
    std::erase_if(m_names, [&](UploadName &name) {
        if (!overwritten(name))
            return false;
        changed = true;
        return !keepRowsAbove(name, pages);
    });
    if (changed)
        ++m_namesSerial;
    if (m_arrivingNamed && overwritten(m_arriving))
        ++m_arrivingInvalidations;
}

// Something was written to these pages. DQ8 lays textures over the end of
// others: the town's signs come as 320 rows, and the next one lands on the last
// 64. The rows of whole pages above are still there and still all it sent.
bool GsTextureCache::keepRowsAbove(UploadName &name, const GsPageSet &written) {
    const GsPageExtent page = gsPageExtent(name.psm);
    if ((name.base & 31u) != 0u || !page.valid())
        return false;
    const uint32_t rowPages = name.bufferWidth * 64u / page.width;
    if (rowPages == 0u || name.width > rowPages * page.width)
        return false;
    const auto touched = [&](uint32_t row) {
        for (uint32_t column = 0u; column < rowPages; ++column)
            if (written.test((name.base / 32u + row * rowPages + column) % kGsPageCount))
                return true;
        return false;
    };
    uint32_t rows = 0u;
    while (rows * page.height < name.height && !touched(rows))
        ++rows;
    if (rows == 0u)
        return false;
    name.height = std::min(name.height, rows * page.height);
    name.pages.reset();
    gsMarkPages(name.pages, name.base, name.bufferWidth, name.psm, name.width, name.height);
    name.whole = false;
    return true;
}

void GsTextureCache::nameUpload(const GSTransferCommand &command, const GSTransferSnapshot &before,
                                const GSTransferSnapshot &after, const uint8_t *data, uint32_t sizeBytes,
                                const GSKeptBytes *kept) {
    static const bool disabled = std::getenv("DQ8_GFX_READ_UPLOADS") != nullptr;
    const uint32_t texelBits = uploadedTexelBits(command.bitbltbuf.dpsm);
    if (before.direction != 0u || before.totalPixels == 0u || texelBits == 0u || disabled) {
        m_arrivingNamed = false;
        return;
    }
    if (before.copiedPixels == 0u) {
        const uint32_t width = command.trxreg.rrw, height = command.trxreg.rrh;
        m_arriving = {command.bitbltbuf.dbp, std::max<uint32_t>(command.bitbltbuf.dbw, 1u),
                      command.bitbltbuf.dpsm, width, height, {}, hashShape(width, height, command.bitbltbuf.dpsm)};
        gsMarkPages(m_arriving.pages, m_arriving.base, m_arriving.bufferWidth, m_arriving.psm, width, height);
        // Every texel must have a place of its own.
        const GsPageExtent page = gsPageExtent(m_arriving.psm);
        const uint32_t rowPages = m_arriving.bufferWidth * 64u / page.width;
        m_arrivingNamed = command.trxpos.dsax == 0u && command.trxpos.dsay == 0u &&
                          width <= rowPages * page.width &&
                          (height + page.height - 1u) / page.height * rowPages < kGsPageCount;
    } else if (m_arrivingInvalidations != 1u) {
        m_arrivingNamed = false; // Something else wrote there since.
    }
    m_arrivingInvalidations = 0u;
    if (!m_arrivingNamed)
        return;
    const bool last = after.copiedPixels >= before.totalPixels;
    const uint32_t bytes = (before.totalPixels - before.copiedPixels) * texelBits / 8u;
    // Payloads come in quadwords, which is what the hash steps by.
    if (last ? sizeBytes < bytes : sizeBytes % 16u != 0u || sizeBytes != (after.copiedPixels - before.copiedPixels) * texelBits / 8u) {
        m_arrivingNamed = false;
        return;
    }
    KeptHash *known = nullptr;
    if (kept && last && before.copiedPixels == 0u) {
        if (m_keptHashes.size() >= kMaxKeptHashes)
            m_keptHashes.clear();
        known = &m_keptHashes[data];
    }
    if (known && known->version == kept->version && known->shape == m_arriving.texels && known->bytes == bytes) {
        m_arriving.texels = known->texels;
    } else {
        const uint64_t shape = m_arriving.texels;
        m_arriving.texels = hashBlocks(m_arriving.texels, data, last ? bytes : sizeBytes);
        if (!last)
            return;
        m_arriving.texels = hashEnd(m_arriving.texels, data + bytes / 16u * 16u, size_t(before.totalPixels) * texelBits / 8u);
        if (known)
            *known = {kept->version, shape, m_arriving.texels, bytes};
    }
    m_arrivingNamed = false;
    if (m_names.size() < kMaxUploadNames) {
        m_names.push_back(m_arriving);
        ++m_namesSerial;
    }
}

void GsTextureCache::nameHeld(const GSTransferCommand &command) {
    const uint32_t width = command.trxreg.rrw, height = command.trxreg.rrh, psm = command.bitbltbuf.dpsm;
    const uint32_t bufferWidth = std::max<uint32_t>(command.bitbltbuf.dbw, 1u);
    const uint8_t *texels = m_vram.held().texture(psm, command.bitbltbuf.dbp, bufferWidth, width, height);
    static const bool disabled = std::getenv("DQ8_GFX_READ_UPLOADS") != nullptr;
    if (!texels || disabled || m_names.size() >= kMaxUploadNames)
        return;
    UploadName name{command.bitbltbuf.dbp, bufferWidth, psm, width, height, {}, 0u};
    gsMarkPages(name.pages, name.base, bufferWidth, psm, width, height);
    name.texels = hashBytes(hashShape(width, height, psm), texels, size_t(width) * height * uploadedTexelBits(psm) / 8u);
    m_names.push_back(name);
    ++m_namesSerial;
}

// Rows of a texture that this write is the beginning of, in the texture's own
// texels; 0 if it is another one's.
uint32_t GsTextureCache::rowsOf(const UploadName &name, const GsTextureKey &key) {
    if (name.base != key.tbp0)
        return 0u;
    if (name.bufferWidth == key.tbw && name.psm == key.psm && name.width == key.width)
        return name.height;
    // A 64x32 page of CT32 is one of 128x64 T8 or 128x128 T4 texels, and T8
    // even has its blocks in the same places.
    if (name.psm != GS_PSM_CT32 || name.bufferWidth * 2u != key.tbw || name.width * 2u != key.width)
        return 0u;
    if (key.psm == GS_PSM_T8 && name.width % 8u == 0u && name.height % 8u == 0u)
        return name.height * 2u;
    if (key.psm == GS_PSM_T4 && name.width % 64u == 0u && name.height % 32u == 0u)
        return name.height * 4u;
    return 0u;
}

std::optional<uint64_t> GsTextureCache::findName(const GsTextureKey &key) const {
    for (const UploadName &name : m_names) {
        if (!name.whole || rowsOf(name, key) != key.rows)
            continue;
        // Sent under another format it gets a name of its own: the same
        // texels sent as T8 would be called something else.
        return partOf(key, name.psm == key.psm ? name.texels : hashStep(name.texels, key.psm));
    }
    return std::nullopt;
}

uint32_t GsTextureCache::rowsSent(const GSDrawState &state) {
    m_loadRows = 0u;
    const GsTextureKey key = keyFor(state);
    if (m_rowsSentSerial == m_namesSerial && key == m_rowsSentKey)
        return m_rowsSent;
    m_rowsSentSerial = m_namesSerial;
    m_rowsSentKey = key;
    m_rowsSent = 0u;
    for (const UploadName &name : m_names) {
        const uint32_t rows = rowsOf(name, key);
        m_rowsSent = std::max(m_rowsSent, rows);
    }
    if (m_rowsSent >= key.height)
        m_rowsSent = 0u;
    return m_rowsSent;
}

void GsTextureCache::markTexelPages(const GsTextureKey &key, GsPageSet &pages) const {
    gsMarkPages(pages, key.tbp0, key.tbw, key.psm, key.width, key.rows);
}

void GsTextureCache::markClutPages(const GsTextureKey &key, GsPageSet &pages) const {
    if (!gsIsIndexedPsm(key.psm))
        return;

    // The palette is a separate region and just as invalidatable: a game that
    // animates a CLUT rewrites it every frame while the indices stay put.
    const bool sixteenBitClut = key.cpsm == GS_PSM_CT16 || key.cpsm == GS_PSM_CT16S;
    const uint32_t entries = (key.csm == 0u && sixteenBitClut) ? 512u : 256u;
    const uint32_t clutWidth = (key.texclut & 0xffu) + 16u;
    const uint32_t clutHeight = ((key.texclut >> 16u) & 0xffffu) + (entries + 15u) / 16u;
    gsMarkPages(pages, key.cbp, std::max<uint32_t>(key.texclut & 0xffu, 1u), key.cpsm,
                clutWidth, clutHeight);
}

void GsTextureCache::markSourcePages(const GsTextureKey &key, GsPageSet &pages) const {
    markTexelPages(key, pages);
    markClutPages(key, pages);
}

bool GsTextureCache::evictionImminent(const GSDrawState &state) const {
    return m_entries.size() >= kMaxEntries && !m_entries.contains(keyFor(state));
}

GsPageSet GsTextureCache::sourcePagesFor(const GSDrawState &state) const {
    // The pages depend on the key alone, so the memo never goes stale.
    const GsTextureKey key = keyFor(state);
    if (!m_lastSourceValid || !(key == m_lastSourceKey)) {
        m_lastSourcePages.reset();
        markSourcePages(key, m_lastSourcePages);
        m_lastSourceKey = key;
        m_lastSourceValid = true;
    }
    return m_lastSourcePages;
}

GsTextureKey GsTextureCache::keyFor(const GSDrawState &state) const {
    const GSTex0Reg &tex0 = state.context.tex0;

    GsTextureKey key{};
    key.tbp0 = tex0.tbp0;
    key.tbw = std::max<uint32_t>(tex0.tbw, 1u);
    key.psm = tex0.psm;
    key.width = std::max<uint32_t>(state.textureWidth, 1u);
    key.height = std::max<uint32_t>(state.textureHeight, 1u);
    key.rows = m_loadRows != 0u ? m_loadRows : key.height;
    key.cbp = tex0.cbp;
    key.cpsm = tex0.cpsm;
    key.csm = tex0.csm;
    key.csa = tex0.csa;
    key.texa = static_cast<uint32_t>(state.texa.ta0) |
               (state.texa.aem ? 0x100u : 0u) |
               (static_cast<uint32_t>(state.texa.ta1) << 16u);
    key.texclut = static_cast<uint32_t>(state.texclut.cbw) |
                  (static_cast<uint32_t>(state.texclut.cou) << 8u) |
                  (static_cast<uint32_t>(state.texclut.cov) << 16u);
    return key;
}

bool GsTextureCache::changeAffectsQueue(const GSDrawState &state, uint64_t queue, std::string &error) {
    const GsTextureKey key = keyFor(state);
    const auto found = m_entries.find(key);
    if (found == m_entries.end() || found->second.ownQueue != queue)
        return false;
    Entry &entry = found->second;
    if (!findDirty(key, entry, error))
        return true;
    // Another shared texture in its place leaves the one the queue holds alone.
    bool settled = false;
    if (!share(key, entry, settled, error))
        return true;
    static const bool wait = std::getenv("DQ8_GFX_FLUSH_FOR_TEXTURES") != nullptr;
    if (settled || wait)
        return !settled;
    // So does a new one of its own.
    if (!renewOwn(key, entry))
        return true;
    entry.shareTried = true;
    return false;
}

// Leaves the entry's texture to the draws that have it and gives the entry
// another, to be filled whole: changing the old one would have to wait for
// them, and would keep what is drawn before and after in separate passes.
// Not if a render target holds the texels: it is dearer to read all of them.
bool GsTextureCache::renewOwn(const GsTextureKey &key, Entry &entry) {
    if (!entry.own || entry.renderable)
        return false;
    GsPageSet pages;
    markTexelPages(key, pages);
    if (m_targets.ownsAny(pages, gsByteLanes(key.psm)))
        return false;
    m_retired.push_back({entry.own, key.width, key.height, entry.ownSerial, entry.ownQueue, m_frame});
    entry.own = nullptr;
    for (size_t i = 0u; i < m_retired.size(); ++i) {
        const Retired &old = m_retired[i];
        if (old.width != key.width || old.height != key.height || old.serial == m_device.serial() ||
            old.queue == entry.ownQueue || old.frame == m_frame)
            continue;
        entry.own = old.texture;
        m_retired[i] = m_retired.back();
        m_retired.pop_back();
        break;
    }
    entry.ownSerial = 0u;
    entry.dirty = {0u, 0u, key.width, key.rows};
    return true;
}

// Turns the pages written since the last use into the texels to refresh.
bool GsTextureCache::findDirty(const GsTextureKey &key, Entry &entry, std::string &error) {
    if (entry.seenWrites != m_writes) {
        const uint32_t lanes = gsByteLanes(key.psm);
        const auto writtenSince = [&](uint32_t page, uint32_t bytes) {
            return ((bytes & kGsColorBytes) != 0u && m_colorWritten[page] > entry.seenWrites) ||
                   ((bytes & kGsHighByte) != 0u && m_highWritten[page] > entry.seenWrites);
        };
        GsPageSet written;
        bool any = false;
        for (const uint16_t page : entry.texelPages) {
            if (writtenSince(page, lanes)) {
                written.set(page);
                any = true;
            }
        }
        if (any)
            entry.dirty.merge(regionForPages(key, written));
        for (const uint16_t page : entry.clutPages)
            entry.clutDirty = entry.clutDirty || writtenSince(page, kGsAllBytes);
        entry.seenWrites = m_writes;
    }
    if (entry.clutDirty) {
        if (!resolveSource(key, {}, error))
            return false;
        refreshClut(key, entry);
    }
    return true;
}

SDL_GPUTexture *GsTextureCache::acquire(const GSDrawState &state, uint64_t queue, std::string &error) {
    const GsTextureKey key = keyFor(state);

    ++m_stats.lookups;
    auto found = m_entries.find(key);
    if (found != m_entries.end()) {
        ++m_stats.hits;
        if (!findDirty(key, found->second, error) || !update(key, found->second, error))
            return nullptr;
    } else {
        if (m_entries.size() >= kMaxEntries) {
            reset();
            ++m_stats.evictions;
        }
        Entry entry{};
        if (!build(key, entry, error))
            return nullptr;
        GsPageSet pages;
        markTexelPages(key, pages);
        gsEachPage(pages, [&](uint32_t page) { entry.texelPages.push_back(static_cast<uint16_t>(page)); });
        pages.reset();
        markClutPages(key, pages);
        gsEachPage(pages, [&](uint32_t page) { entry.clutPages.push_back(static_cast<uint16_t>(page)); });
        entry.seenWrites = m_writes;
        found = m_entries.emplace(key, std::move(entry)).first;
    }

    Entry &entry = found->second;
    entry.usedFrame = m_frame;
    if (entry.content) {
        entry.content->usedFrame = m_frame;
        m_acquiredAlpha = entry.content->alpha;
        return entry.content->texture;
    }
    entry.ownFrame = m_frame;
    entry.ownSerial = m_device.serial();
    entry.ownQueue = queue;
    m_acquiredAlpha = entry.ownAlpha;
    return entry.own;
}

// Everything resolveClutIndex can reach.
void GsTextureCache::settleClut(const GsTextureKey &key) const {
    if (m_vram.held().empty())
        return;
    const uint32_t x = (key.texclut >> 8u) & 0xffu, y = (key.texclut >> 16u) & 0xffffu;
    const uint32_t rows = key.cpsm == GS_PSM_CT16 || key.cpsm == GS_PSM_CT16S ? 32u : 16u;
    m_vram.settleToRead(key.cpsm, key.cbp, std::max<uint32_t>(key.texclut & 0xffu, 1u), x, y, x + 16u, y + rows);
}

// The palette as final RGBA, looked up once per texel.
void GsTextureCache::buildPalette(const GsTextureKey &key) {
    const TexaState texa = unpackTexa(key.texa);
    const uint32_t clutWidth = std::max<uint32_t>(key.texclut & 0xffu, 1u);
    const uint32_t clutOriginU = (key.texclut >> 8u) & 0xffu;
    const uint32_t clutOriginV = (key.texclut >> 16u) & 0xffffu;
    const uint32_t psm = key.psm & 0x3fu;
    const bool fourBit = psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH;
    m_clutRgba.resize(fourBit ? 16u : 256u);
    settleClut(key);
    for (uint32_t raw = 0u; raw < m_clutRgba.size(); ++raw) {
        const uint32_t clutIndex = resolveClutIndex(raw, key.cpsm, key.csm, key.csa, key.psm);
        const uint32_t clutX = clutOriginU + (clutIndex & 0x0fu);
        const uint32_t clutY = clutOriginV + (clutIndex >> 4u);
        const uint32_t entryValue = m_vram.read(key.cpsm, key.cbp, clutWidth, clutX, clutY);
        uint32_t color = 0u;
        switch (key.cpsm & 0x3fu) {
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
            color = applyTexa(texa, key.cpsm, rgba5551To8888(entryValue));
            break;
        default:
            color = applyTexa(texa, key.cpsm, entryValue);
            break;
        }
        m_clutRgba[raw] = color;
    }
}

// Reads the raw texels of one rectangle into m_raw, tightly packed: a byte per
// texel for indices, else a word. Returns their hash, which is the texture's
// identity when the rectangle is all of it.
//
// CT32/Z32, T8 and the indices inside a 32-bit layout (T8H, T4HL, T4HH) are
// read a row at a time; they carry nearly everything DQ8 draws.
uint64_t GsTextureCache::readTexels(const GsTextureKey &key, const GsRegion &region) {
    const uint32_t width = region.width();
    const uint32_t psm = key.psm & 0x3fu;
    const bool indexed = gsIsIndexedPsm(key.psm);
    m_raw.resize(static_cast<size_t>(width) * region.height() * (indexed ? 1u : 4u));
    uint8_t *row = m_raw.data();
    if (!m_vram.held().empty()) {
        const uint32_t texelBits = uploadedTexelBits(psm);
        const uint8_t *sent = texelBits == 0u ? nullptr :
            m_vram.held().texture(psm, key.tbp0, key.tbw, key.width, key.rows);
        if (sent) {
            const size_t texelBytes = texelBits / 8u;
            for (uint32_t y = region.y0; y < region.y1; ++y) {
                const size_t first = size_t(y) * key.width + region.x0;
                if (texelBits == 4u) {
                    for (uint32_t x = 0u; x < width; ++x)
                        row[x] = (sent[(first + x) / 2u] >> ((first + x) % 2u * 4u)) & 0x0fu;
                    row += width;
                    continue;
                }
                std::memcpy(row, sent + first * texelBytes, width * texelBytes);
                row += width * texelBytes;
            }
            return partOf(key, hashBytes(hashShape(key.width, key.rows, key.psm), m_raw.data(), m_raw.size()));
        }
        m_vram.settleToRead(psm, key.tbp0, key.tbw, region.x0, region.y0, region.x1, region.y1);
    }
    for (uint32_t y = region.y0; y < region.y1; ++y) {
        switch (psm) {
        case GS_PSM_CT32:
            GSMem::ReadRowCT32(m_vram.data(), key.tbp0, key.tbw, region.x0, y, width, row);
            break;
        case GS_PSM_Z32:
            GSMem::ReadRowZ32(m_vram.data(), key.tbp0, key.tbw, region.x0, y, width, row);
            break;
        case GS_PSM_T8:
            GSMem::ReadRowP8(m_vram.data(), key.tbp0, key.tbw, region.x0, y, width, row);
            break;
        case GS_PSM_T8H:
        case GS_PSM_T4HL:
        case GS_PSM_T4HH: {
            m_words.resize(width);
            GSMem::ReadRowCT32(m_vram.data(), key.tbp0, key.tbw, region.x0, y, width,
                               reinterpret_cast<uint8_t *>(m_words.data()));
            const uint32_t shift = psm == GS_PSM_T4HH ? 28u : 24u;
            const uint32_t mask = psm == GS_PSM_T8H ? 0xffu : 0x0fu;
            for (uint32_t x = 0u; x < width; ++x)
                row[x] = static_cast<uint8_t>((m_words[x] >> shift) & mask);
            break;
        }
        default:
            for (uint32_t x = 0u; x < width; ++x) {
                const uint32_t raw = m_vram.read(key.psm, key.tbp0, key.tbw, region.x0 + x, y);
                if (indexed)
                    row[x] = static_cast<uint8_t>(raw);
                else
                    std::memcpy(row + static_cast<size_t>(x) * 4u, &raw, 4u);
            }
            break;
        }
        row += static_cast<size_t>(width) * (indexed ? 1u : 4u);
    }
    return partOf(key, hashBytes(hashShape(key.width, key.rows, key.psm), m_raw.data(), m_raw.size()));
}

std::optional<uint64_t> GsTextureCache::nameBlocks(const GsTextureKey &key) {
    static const bool disabled = std::getenv("DQ8_GFX_READ_UPLOADS") != nullptr;
    const uint32_t psm = key.psm & 0x3fu;
    uint32_t blockWidth = 16u, blockHeight = 8u;
    switch (psm) {
    case GS_PSM_T4: blockWidth = 32u; blockHeight = 16u; break;
    case GS_PSM_T8: blockHeight = 16u; break;
    case GS_PSM_CT16:
    case GS_PSM_CT16S: break;
    default: return std::nullopt;
    }
    // Part of a block would name the texture after its neighbours too.
    if (disabled || key.width % blockWidth != 0u || key.rows % blockHeight != 0u || !m_vram.attached())
        return std::nullopt;
    if (!m_vram.held().empty()) {
        // One that waits whole, in its texels' order, is read as it is.
        if (uploadedTexelBits(psm) != 0u && m_vram.held().texture(psm, key.tbp0, key.tbw, key.width, key.rows))
            return std::nullopt;
        m_vram.settleToRead(psm, key.tbp0, key.tbw, 0u, 0u, key.width, key.rows);
    }
    constexpr uint32_t kBlockBytes = 256u;
    uint64_t hash = hashShape(key.width, key.rows, key.psm) ^ kHashB;
    for (uint32_t y = 0u; y < key.rows; y += blockHeight)
        for (uint32_t x = 0u; x < key.width; x += blockWidth)
            hash = hashBlocks(hash, m_vram.data() + size_t(gsBlockAt(psm, key.tbp0, key.tbw, x, y)) * kBlockBytes,
                              kBlockBytes);
    return partOf(key, hashEnd(hash, m_vram.data(), size_t(key.width) * key.rows / 16u * 16u));
}

GsAlphaRange GsTextureCache::expandedAlpha(const GsTextureKey &key) const {
    const auto rangeOf = [](const uint32_t *colors, size_t count) {
        uint32_t least = 0xffffffffu, most = 0u;
        for (size_t i = 0u; i < count; ++i) {
            least = std::min(least, colors[i]);
            most = std::max(most, colors[i]);
        }
        return GsAlphaRange{static_cast<uint8_t>(least >> 24u), static_cast<uint8_t>(most >> 24u)};
    };
    const uint32_t psm = key.psm & 0x3fu;
    if (m_raw.empty())
        return {};
    if (gsIsIndexedPsm(key.psm)) {
        const GsAlphaRange all = rangeOf(m_clutRgba.data(), m_clutRgba.size());
        if (all.least == all.most)
            return all;
        // Palettes often hold colours that no texel has.
        std::array<uint8_t, 256> used{};
        for (const uint8_t index : m_raw)
            used[index] = 1u;
        GsAlphaRange range{255u, 0u};
        for (size_t i = 0u; i < m_clutRgba.size(); ++i) {
            const uint8_t alpha = static_cast<uint8_t>(m_clutRgba[i] >> 24u);
            if (used[i] != 0u)
                range.merge({alpha, alpha});
        }
        return range;
    }
    if (psm == GS_PSM_CT32 || psm == GS_PSM_Z32)
        return rangeOf(reinterpret_cast<const uint32_t *>(m_raw.data()), m_raw.size() / 4u);
    return {};
}

// Expands the texels readTexels left in m_raw to RGBA8 at `out`.
void GsTextureCache::expand(const GsTextureKey &key, uint8_t *out) {
    if (gsIsIndexedPsm(key.psm)) {
        buildPalette(key);
        for (size_t i = 0u; i < m_raw.size(); ++i)
            std::memcpy(out + i * 4u, &m_clutRgba[m_raw[i]], 4u);
        return;
    }
    const uint32_t psm = key.psm & 0x3fu;
    // The raw word is the RGBA byte sequence; TEXA does not apply.
    if (psm == GS_PSM_CT32 || psm == GS_PSM_Z32) {
        std::memcpy(out, m_raw.data(), m_raw.size());
        return;
    }
    const TexaState texa = unpackTexa(key.texa);
    const bool sixteenBit = psm == GS_PSM_CT16 || psm == GS_PSM_CT16S || psm == GS_PSM_Z16 || psm == GS_PSM_Z16S;
    for (size_t i = 0u; i < m_raw.size(); i += 4u) {
        uint32_t raw;
        std::memcpy(&raw, m_raw.data() + i, 4u);
        const uint32_t color = sixteenBit ? applyTexa(texa, GS_PSM_CT16, rgba5551To8888(raw))
                                          : applyTexa(texa, key.psm, raw);
        std::memcpy(out + i, &color, 4u);
    }
}

// Which texels of a texture a set of local-memory pages covers. Same geometry
// as GsTargetCache::regionForPages, applied to a texture's own base and width.
GsRegion GsTextureCache::regionForPages(const GsTextureKey &key,
                                        const GsPageSet &pages) const {
    GsRegion region{};
    const GsPageExtent extent = gsPageExtent(key.psm);
    if (!extent.valid())
        return {0u, 0u, key.width, key.rows};

    const uint32_t pixelsPerRow = std::max<uint32_t>(key.tbw, 1u) * 64u;
    const uint32_t pagesPerRow = std::max<uint32_t>(pixelsPerRow / extent.width, 1u);
    const uint32_t basePage = key.tbp0 >> 5u;
    const uint32_t pageRows = (key.rows + extent.height - 1u) / extent.height;
    const uint32_t pageColumns = (key.width + extent.width - 1u) / extent.width;

    for (uint32_t row = 0u; row < pageRows; ++row) {
        for (uint32_t column = 0u; column < pageColumns; ++column) {
            const uint32_t page = (basePage + row * pagesPerRow + column) % kGsPageCount;
            const bool tailHit = (key.tbp0 & 31u) != 0u &&
                                 pages.test((page + 1u) % kGsPageCount);
            if (!pages.test(page) && !tailHit)
                continue;
            GsRegion cell{column * extent.width, row * extent.height,
                          std::min((column + 1u) * extent.width, key.width),
                          std::min((row + 1u) * extent.height, key.rows)};
            region.merge(cell);
        }
    }
    return region;
}

// Expands m_raw into one rectangle of a texture. `early`: nothing recorded
// since the last submission reads the texture, so the copy can go before all of
// it instead of splitting it.
bool GsTextureCache::uploadRegion(const GsTextureKey &key, SDL_GPUTexture *texture, const GsRegion &region,
                                  bool early, std::string &error) {
    const uint32_t width = region.width();
    const uint32_t height = region.height();
    const uint32_t bytes = width * height * 4u;

    SdlGpuDevice::Staging staging;
    if (!m_device.beginStaging(bytes, staging)) {
        error = std::string("upload staging(texture cache): ") + SDL_GetError();
        return false;
    }
    expand(key, staging.data);
    m_device.endStaging(staging);
    m_expandedAlpha = expandedAlpha(key);

    GpuCommands *copy = early ? m_device.earlyUploads() : gpu::BeginCopyPass(m_device.commands());
    SDL_GPUTextureTransferInfo source{};
    source.transfer_buffer = staging.buffer;
    source.offset = staging.offset;
    source.pixels_per_row = width;
    source.rows_per_layer = height;
    SDL_GPUTextureRegion destination{};
    destination.texture = texture;
    destination.x = region.x0;
    destination.y = region.y0;
    destination.w = width;
    destination.h = height;
    destination.d = 1u;
    // cycle stays false: a cycled destination would come back with its
    // untouched texels undefined, which a partial update must not do.
    gpu::UploadToTexture(copy, &source, &destination, false);
    m_stats.texelsUploaded += static_cast<uint64_t>(width) * height;
    if (!early)
        gpu::EndCopyPass(copy);
    m_device.releaseStaging(staging);
    if (!m_device.finishCommands()) {
        error = std::string("SDL_SubmitGPUCommandBuffer(texture cache): ") + SDL_GetError();
        return false;
    }
    return true;
}

// Hash of the palette window this texture's indices resolve into: only the
// entries the CLUT resolution can actually reach, CSA window included.
uint64_t GsTextureCache::hashClutWindow(const GsTextureKey &key) const {
    const uint32_t clutWidth = std::max<uint32_t>(key.texclut & 0xffu, 1u);
    const uint32_t clutOriginU = (key.texclut >> 8u) & 0xffu;
    const uint32_t clutOriginV = (key.texclut >> 16u) & 0xffffu;
    const bool sixteenBitClut = key.cpsm == GS_PSM_CT16 || key.cpsm == GS_PSM_CT16S;
    const uint32_t entries = ((key.psm & 0x3fu) == GS_PSM_T4 ||
                              (key.psm & 0x3fu) == GS_PSM_T4HL ||
                              (key.psm & 0x3fu) == GS_PSM_T4HH)
                                 ? 16u
                                 : (sixteenBitClut ? 512u : 256u);
    settleClut(key);
    uint64_t clutHash = hashStep(hashStep(kHashSeed, key.cpsm), key.csm);
    const uint32_t psm = key.psm & 0x3fu;
    if (entries == 256u && key.cpsm == GS_PSM_CT32 && key.csm == 0u && (key.csa & 0x0fu) == 0u &&
        (psm == GS_PSM_T8 || psm == GS_PSM_T8H) && ((clutOriginU | clutOriginV) & 7u) == 0u && m_vram.attached()) {
        // All of four blocks, whatever the order.
        for (uint32_t block = 0u; block < 4u; ++block) {
            const uint32_t at = gsBlockAt(GS_PSM_CT32, key.cbp, clutWidth, clutOriginU + (block & 1u) * 8u,
                                          clutOriginV + (block >> 1u) * 8u);
            clutHash = hashBlocks(clutHash, m_vram.data() + size_t(at) * 256u, 256u);
        }
        return clutHash;
    }
    for (uint32_t index = 0u; index < entries; ++index) {
        const uint32_t resolved =
            resolveClutIndex(index, key.cpsm, key.csm, key.csa, key.psm);
        const uint32_t clutX = clutOriginU + (resolved & 0x0fu);
        const uint32_t clutY = clutOriginV + (resolved >> 4u);
        clutHash = hashStep(clutHash, m_vram.read(key.cpsm, key.cbp, clutWidth, clutX, clutY));
    }
    return clutHash;
}

// A palette-page write landed. Re-hash the window: when it is unchanged --
// games re-upload the same CLUT every frame -- this is the whole cost of the
// write. When it moved, every expanded colour is stale, so the whole texture
// re-expands on next use.
void GsTextureCache::refreshClut(const GsTextureKey &key, Entry &entry) {
    entry.clutDirty = false;
    if (!gsIsIndexedPsm(key.psm))
        return;
    const uint64_t clutHash = hashClutWindow(key);
    if (clutHash == entry.identity.clut)
        return;
    entry.identity.clut = clutHash;
    entry.clutUploadPending = true;
    entry.dirty.merge(GsRegion{0u, 0u, key.width, key.rows});
}

// Patches the texels a host write touched, instead of discarding a texture and
// re-expanding all of it. On the DQ8 movie path the written region is a small
// fraction of a 512x512 texture, and rebuilding it was the dominant cost.
bool GsTextureCache::resolveSource(const GsTextureKey &key, const GsRegion &region,
                                  std::string &error) {
    GsPageSet conservative;
    markTexelPages(key, conservative);
    const uint32_t lanes = gsByteLanes(key.psm);
    const bool texelsOwned = m_targets.ownsAny(conservative, lanes);
    conservative.reset();
    markClutPages(key, conservative);
    const bool clutOwned = m_targets.ownsAny(conservative);

    GsPageSet pages;
    if (texelsOwned) {
        if (key.psm == GS_PSM_CT32 || key.psm == GS_PSM_CT24 ||
            key.psm == GS_PSM_T8H || key.psm == GS_PSM_T4HL || key.psm == GS_PSM_T4HH) {
            m_targets.markReadPagesCt32(pages, key.tbp0, key.tbw, region);
        } else if (!region.empty()) {
            m_targets.markReadBlocks(pages, key.psm, key.tbp0, key.tbw, region);
        }
        if (!m_targets.resolve(pages, error, lanes))
            return false;
    }
    if (!clutOwned)
        return true;
    pages.reset();
    markClutReads(key, pages);
    return m_targets.resolve(pages, error);
}

void GsTextureCache::markClutReads(const GsTextureKey &key, GsPageSet &pages) const {
    if (!gsIsIndexedPsm(key.psm))
        return;
    if (key.cpsm != GS_PSM_CT32 && key.cpsm != GS_PSM_CT24) {
        markClutPages(key, pages);
        return;
    }
    // Palette words the CPU wrote itself are already right in local memory.
    const bool fourBit = key.psm == GS_PSM_T4 || key.psm == GS_PSM_T4HL || key.psm == GS_PSM_T4HH;
    const uint32_t count = fourBit ? 16u : 256u;
    const uint32_t bw = std::max<uint32_t>(key.texclut & 0xffu, 1u);
    // CSM1 stores a whole palette as a square, in an order of its own.
    if (!fourBit && key.csm == 0u && key.csa == 0u) {
        const uint32_t x = (key.texclut >> 8u) & 0xffu, y = key.texclut >> 16u;
        m_targets.markReadPagesCt32(pages, key.cbp, bw, {x, y, x + 16u, y + 16u});
        return;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t index = resolveClutIndex(i, key.cpsm, key.csm, key.csa, key.psm);
        const uint32_t x = ((key.texclut >> 8u) & 0xffu) + (index & 15u);
        const uint32_t y = (key.texclut >> 16u) + (index >> 4u);
        m_targets.markReadPagesCt32(pages, key.cbp, bw, {x, y, x + 1u, y + 1u});
    }
}

bool GsTextureCache::expandFromTarget(const GsTextureKey &key, Entry &entry, GsRegion region,
                                      bool &handled, std::string &error) {
    handled = false;
    if ((key.psm & 0x3fu) != GS_PSM_T8 || (key.tbp0 & 31u) != 0u)
        return true;
    GsPageSet texelPages;
    markTexelPages(key, texelPages);
    GsSurface *target = m_targets.nativeOwner(texelPages, true);
    if (!target)
        return true;

    // The palette is still read on the CPU; only the texels come from the target.
    GsPageSet clutPages;
    markClutReads(key, clutPages);
    if (!m_targets.resolve(clutPages, error) || !m_targets.refresh(*target, error, &texelPages))
        return false;
    buildPalette(key);

    if (!entry.renderable) {
        SDL_GPUTexture *texture = createTexture(
            key, SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COLOR_TARGET, error);
        if (!texture)
            return false;
        if (entry.own)
            m_device.release(entry.own);
        entry.own = texture;
        entry.renderable = true;
        region = {0u, 0u, key.width, key.rows};
    } else if (entry.content) {
        region = {0u, 0u, key.width, key.rows};
    }

    const SDL_Rect rect{int(region.x0), int(region.y0), int(region.width()), int(region.height())};
    const std::array<uint32_t, 4> pages{key.tbp0 >> 5u, std::max<uint32_t>(key.tbw >> 1u, 1u),
                                        target->base >> 5u,
                                        target->bufferWidth | (target->scale.shaderCode() << 16u)};
    if (!m_device.expandIndexed8(target->texture, m_clutRgba.data(), entry.own, key.width,
                                 key.height, rect, pages, error))
        return false;
    setContent(entry, nullptr);
    entry.ownAlpha = {};
    ++m_stats.expandedFromTargets;
    handled = true;
    checkAgainstCpu(key, entry, region);
    return true;
}

// DQ8_GFX_CHECK_GPU_TEXTURES=1 rebuilds every texture expandFromTarget made
// the old way, reading the target back, and reports texels that differ. It
// stalls on every readback, so it is for checking changes, not for play.
void GsTextureCache::checkAgainstCpu(const GsTextureKey &key, Entry &entry, const GsRegion &region) {
    static const bool enabled = std::getenv("DQ8_GFX_CHECK_GPU_TEXTURES") != nullptr;
    if (!enabled)
        return;
    std::vector<uint8_t> gpu;
    std::string error;
    if (!m_device.submitCommands() || !m_device.downloadTexture(entry.own, key.width, key.height, gpu, error) ||
        !resolveSource(key, region, error)) {
        std::fprintf(stderr, "[texture-check] %s\n", error.c_str());
        return;
    }
    readTexels(key, region);
    std::vector<uint8_t> cpu(size_t(region.width()) * region.height() * 4u);
    expand(key, cpu.data());
    uint64_t differing = 0u;
    for (uint32_t y = region.y0; y < region.y1; ++y)
        for (uint32_t x = region.x0; x < region.x1; ++x)
            differing += std::memcmp(gpu.data() + (size_t(y) * key.width + x) * 4u,
                                     cpu.data() + (size_t(y - region.y0) * region.width() + (x - region.x0)) * 4u,
                                     4u) != 0;
    std::fprintf(stderr, "[texture-check] tbp=%05x %ux%u from target: %llu of %llu texels differ\n", key.tbp0,
                 key.width, key.height, static_cast<unsigned long long>(differing),
                 static_cast<unsigned long long>(region.width()) * region.height());
}

SDL_GPUTexture *GsTextureCache::createTexture(const GsTextureKey &key, SDL_GPUTextureUsageFlags usage,
                                              std::string &error) {
    SDL_GPUTextureCreateInfo info{};
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    info.width = key.width;
    info.height = key.height;
    info.layer_count_or_depth = 1u;
    info.num_levels = 1u;
    info.sample_count = SDL_GPU_SAMPLECOUNT_1;
    info.usage = usage;
    SDL_GPUTexture *texture = SDL_CreateGPUTexture(m_device.handle(), &info);
    if (!texture)
        error = std::string("SDL_CreateGPUTexture(texture cache): ") + SDL_GetError();
    return texture;
}

void GsTextureCache::setContent(Entry &entry, Content *content) {
    if (entry.content)
        --entry.content->users;
    entry.content = content;
    if (content)
        ++content->users;
}

// Gives the entry the texture that already shows what local memory now holds
// for it, or makes one when this content is back for the second time: DQ8 pages
// the same textures in and out of a few addresses every frame. Contents seen
// once stay with their entry, so a movie does not leave a texture per frame.
// `settled`: the entry is up to date. If not and the whole texture was read,
// m_raw holds it and entry.identity names it.
bool GsTextureCache::share(const GsTextureKey &key, Entry &entry, bool &settled, std::string &error) {
    settled = entry.dirty.empty();
    m_rawWhole = false;
    const GsRegion whole{0u, 0u, key.width, key.rows};
    if (settled || (!entry.content && !(entry.dirty == whole)))
        return true;
    // What a render target holds changes too often, and is dearer to read.
    GsPageSet pages;
    markTexelPages(key, pages);
    if (m_targets.ownsAny(pages, gsByteLanes(key.psm)))
        return true;
    if (!resolveSource(key, whole, error))
        return false;

    std::optional<uint64_t> name = findName(key);
    if (!name)
        name = nameBlocks(key);
    const uint64_t texels = name ? *name : readTexels(key, whole);
    m_rawWhole = !name;
    ++(name ? m_stats.namedByUpload : m_stats.wholeReads);
    static const bool check = std::getenv("DQ8_GFX_CHECK_GPU_TEXTURES") != nullptr;
    if (check && name) {
        // A name has to stand for the same texels each time.
        static std::unordered_map<uint64_t, uint64_t> contents;
        const uint64_t read = readTexels(key, whole);
        if (contents.emplace(texels, read).first->second != read)
            std::fprintf(stderr, "[texture-check] %ux%u psm %02x at %x is not what was uploaded\n", key.width,
                         key.height, key.psm, key.tbp0);
    }
    settled = !entry.content && entry.own && !entry.clutUploadPending && texels == entry.identity.texels;
    entry.identity.texels = texels;
    if (!settled) {
        const GsTextureContentKey shown{entry.identity, key.texa};
        auto found = m_contents.find(shown);
        if (found != m_contents.end()) {
            ++m_stats.contentHits;
        } else {
            if (m_seen.size() >= kMaxSeenContents)
                m_seen.clear();
            if (m_seen.insert(GsTextureContentKeyHash{}(shown)).second)
                return true;
            Content content{};
            content.texture = createTexture(key, SDL_GPU_TEXTUREUSAGE_SAMPLER, error);
            if (!content.texture)
                return false;
            if (!m_rawWhole)
                readTexels(key, whole);
            m_rawWhole = true;
            if (!uploadRegion(key, content.texture, whole, true, error)) {
                m_device.release(content.texture);
                return false;
            }
            content.bytes = static_cast<uint64_t>(key.width) * key.height * 4u;
            content.alpha = m_expandedAlpha;
            found = m_contents.emplace(shown, content).first;
        }
        setContent(entry, &found->second);
        settled = true;
    }
    entry.clutUploadPending = false;
    entry.dirty.clear();
    return true;
}

bool GsTextureCache::update(const GsTextureKey &key, Entry &entry, std::string &error) {
    if (entry.dirty.empty())
        return true;
    ++m_stats.partialUpdates;
    m_stats.texelsUpdated += static_cast<uint64_t>(entry.dirty.width()) * entry.dirty.height();

    bool settled = false;
    m_rawWhole = false;
    if (!std::exchange(entry.shareTried, false) && !share(key, entry, settled, error))
        return false;
    if (settled)
        return true;
    // Small ones only: a movie's is patched.
    static const bool inPlace = std::getenv("DQ8_GFX_FLUSH_FOR_TEXTURES") != nullptr;
    if (!inPlace && !entry.content && entry.ownSerial == m_device.serial() && key.width * key.height <= 256u * 256u)
        renewOwn(key, entry);
    if (!expandFromTarget(key, entry, entry.dirty, settled, error))
        return false;
    if (settled) {
        entry.identity.texels = 0u;
        entry.clutUploadPending = false;
        entry.dirty.clear();
        return true;
    }

    const GsRegion whole{0u, 0u, key.width, key.rows};
    const GsRegion region = entry.own && !entry.content ? entry.dirty : whole;
    if (!m_rawWhole) {
        if (!resolveSource(key, region, error))
            return false;
        const uint64_t texels = readTexels(key, region);
        // A patched texture has no name: finding it would mean reading all of it.
        entry.identity.texels = region == whole ? texels : 0u;
    }
    if (!entry.own) {
        entry.own = createTexture(key, SDL_GPU_TEXTUREUSAGE_SAMPLER, error);
        if (!entry.own)
            return false;
    }
    if (!uploadRegion(key, entry.own, region, entry.ownSerial != m_device.serial(), error))
        return false;
    if (region == whole)
        entry.ownAlpha = m_expandedAlpha;
    else
        entry.ownAlpha.merge(m_expandedAlpha);
    setContent(entry, nullptr);
    entry.clutUploadPending = false;
    entry.dirty.clear();
    return true;
}

bool GsTextureCache::build(const GsTextureKey &key, Entry &entry, std::string &error) {
    if (!m_device.valid()) {
        error = "SDL GPU device is not available";
        return false;
    }

    // A texture may be sourced from a region a render target still owns --
    // render-to-texture, which DQ8 uses. Resolving costs the extra detail a
    // scaled target holds; sampling the target directly is the fix, and is not
    // done yet.
    GsPageSet sourcePages;
    markSourcePages(key, sourcePages);
    if (m_targets.ownsAny(sourcePages))
        ++m_stats.renderTargetSources;

    // Only the palette window this texture can actually reach: CSA lets many
    // 4-bit textures share one CLUT, and folding in the whole thing would make
    // them all move together.
    if (gsIsIndexedPsm(key.psm)) {
        if (!resolveSource(key, {}, error))
            return false;
        entry.identity.clut = hashClutWindow(key);
    }
    entry.dirty = {0u, 0u, key.width, key.rows};
    if (!update(key, entry, error)) {
        if (entry.own)
            m_device.release(entry.own);
        return false;
    }
    if (m_rawWhole && std::getenv("DQ8_GFX_DUMP_TEXTURES")) {
        std::vector<uint8_t> rgba(static_cast<size_t>(key.width) * key.height * 4u);
        expand(key, rgba.data());
        dumpTexture(key, entry.identity, rgba, m_stats.builds);
    }
    --m_stats.partialUpdates;
    m_stats.texelsUpdated -= static_cast<uint64_t>(key.width) * key.height;
    ++m_stats.builds;
    m_stats.texelsExpanded += static_cast<uint64_t>(key.width) * key.height;
    return true;
}

} // namespace dq8::gfx
