#include "help_pictures.h"

#include "runtime/ps2_disc_filter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <span>
#include <vector>

namespace dq8 {
namespace {

// ---------------------------------------------------------------------------
// Where the pictures are
// ---------------------------------------------------------------------------

enum class Place : uint8_t { Up, Right, Down, Left };

// A button mark of the game's: its middle, and the button it stands for.
struct Mark {
    float x, y;
    float radius;
    Place place;
};

enum class Style : uint8_t {
    Pad,     // the pad with all its controls, `shift` pixels down, and four marks
    Marks,   // marks between text: the four buttons, one lit
    Buttons, // marks that already stand where the buttons are: a button each
    Signs    // the signs that go in the game's texts and menus
};

struct Picture {
    uint64_t file;   // where its file starts in the disc image
    uint32_t texels; // where its texels start in the file, its palette after them
    const char *name;
    Style style;
    float shift;
    std::array<Mark, 4> marks;
    uint32_t markCount;
    int width = 512, height = 448;

    constexpr size_t size() const { return static_cast<size_t>(width) * static_cast<size_t>(height); }
};

#if defined(DQ8_GAME_PAL)
constexpr uint64_t kDataDat = 0x7DF5B000u; // DATA.DAT in the image
constexpr uint32_t kFileStride = 231424u;  // from one language's file to the next
constexpr uint32_t kFirstTexels = 0x90u, kFirstOfTwo = 0xD0u, kSecondOfTwo = 0x38510u;

constexpr Picture padPicture(uint64_t file, const char *name, float shift) {
    return {kDataDat + file, kFirstTexels, name, Style::Pad, shift,
            {{{350.6f, 173.0f + shift, 12.2f, Place::Up},
              {354.7f, 211.0f + shift, 12.2f, Place::Right},
              {352.8f, 249.0f + shift, 12.2f, Place::Down},
              {339.8f, 287.0f + shift, 12.2f, Place::Left}}}, 4u};
}
// "The Action Button": a large mark and two in the text.
constexpr Picture actionPicture(uint32_t language, bool second, float titleX, float x1, float y1, float x2, float y2) {
    return {kDataDat + 819099648u + language * 462848u, second ? kSecondOfTwo : kFirstOfTwo, "opm_g03", Style::Marks, 0.0f,
            {{{titleX + 0.5f, 149.0f, 20.5f, Place::Down},
              {x1 + 0.5f, y1 + 0.5f, 10.6f, Place::Down},
              {x2 + 0.5f, y2 + 0.5f, 10.6f, Place::Down}}}, 3u};
}
// Flying as the Godbird.
constexpr Picture flyingPicture(uint64_t file, float x) {
    return {kDataDat + file, kFirstTexels, "torisetsu", Style::Buttons, 0.0f,
            {{{x, 71.8f, 10.6f, Place::Up},
              {x + 28.4f, 100.5f, 10.6f, Place::Right},
              {x, 129.0f, 10.6f, Place::Down},
              {x - 27.6f, 101.0f, 10.6f, Place::Left}}}, 4u};
}
// The signs of the texts, such as the one before "Back" in the menus: one
// picture for all languages, with the pointing hands and the digits.
constexpr Picture signsPicture() {
    return {kDataDat + 1732278272u, kFirstOfTwo, "gaiji2", Style::Signs, 0.0f,
            {{{11.0f, 31.0f, 10.0f, Place::Right},
              {33.0f, 31.0f, 10.0f, Place::Up},
              {55.0f, 31.0f, 10.0f, Place::Left},
              {77.0f, 31.0f, 10.0f, Place::Down}}}, 4u, 256, 256};
}

// English, German, French, Italian, Spanish.
constexpr Picture kPictures[] = {
    padPicture(816785408u, "opm_g01", 27.0f), // the menu's Help
    padPicture(816785408u + kFileStride, "opm_g01", 27.0f),
    padPicture(816785408u + 2u * kFileStride, "opm_g01", 27.0f),
    padPicture(816785408u + 3u * kFileStride, "opm_g01", 27.0f),
    padPicture(816785408u + 4u * kFileStride, "opm_g01", 27.0f),
    padPicture(817942528u, "opm_g02", 0.0f), // when the player first walks
    padPicture(817942528u + kFileStride, "opm_g02", 0.0f),
    padPicture(817942528u + 2u * kFileStride, "opm_g02", 0.0f),
    padPicture(817942528u + 3u * kFileStride, "opm_g02", 0.0f),
    padPicture(817942528u + 4u * kFileStride, "opm_g02", 0.0f),
    actionPicture(0u, false, 126.5f, 100.0f, 239.5f, 175.0f, 305.5f),
    actionPicture(0u, true, 126.5f, 100.0f, 239.5f, 175.0f, 305.5f),
    actionPicture(1u, false, 126.5f, 81.0f, 234.5f, 209.0f, 312.5f),
    actionPicture(1u, true, 126.5f, 81.0f, 223.5f, 209.0f, 299.5f),
    actionPicture(2u, false, 126.5f, 71.0f, 224.5f, 277.0f, 300.5f),
    actionPicture(2u, true, 126.5f, 71.0f, 224.5f, 277.0f, 300.5f),
    actionPicture(3u, false, 103.5f, 145.0f, 222.5f, 259.0f, 298.5f),
    actionPicture(3u, true, 103.5f, 145.0f, 222.5f, 259.0f, 298.5f),
    actionPicture(4u, false, 116.5f, 81.0f, 239.5f, 187.0f, 305.5f),
    actionPicture(4u, true, 116.5f, 75.0f, 228.5f, 181.0f, 294.5f),
    flyingPicture(1691772928u, 351.4f),
    flyingPicture(1710557184u, 346.4f),
    flyingPicture(1710557184u + kFileStride, 341.4f),
    flyingPicture(1710557184u + 2u * kFileStride, 351.4f),
    flyingPicture(1710557184u + 3u * kFileStride, 346.4f),
    signsPicture(),
};
#else
constexpr std::span<const Picture> kPictures{};
#endif

// ---------------------------------------------------------------------------
// The texels: 8-bit indices, stored as the 32-bit upload the GS unpacks them from
// ---------------------------------------------------------------------------

size_t texelOffset(int width, int x, int y) {
    const int block = (y & ~15) * width + (x & ~15) * 2;
    const int swap = (((y + 2) >> 2) & 1) * 4;
    const int row = (((y & ~3) >> 1) + (y & 1)) & 7;
    return static_cast<size_t>(block + row * width * 2 + ((x + swap) & 7) * 4 + ((y >> 1) & 1) + ((x >> 2) & 2));
}

struct Color {
    float r, g, b;
};

class Canvas {
public:
    // `texels` and the palette after them, changed in place by finish().
    Canvas(uint8_t *texels, int width, int height)
        : m_texels(texels), m_width(width), m_height(height), m_pixels(at(0, height)), m_touched(at(0, height), 0u) {
        const uint8_t *const palette = texels + at(0, height);
        for (int i = 0; i < 256; ++i) {
            // CSM1 swaps the middle two of every four rows of eight.
            const uint8_t *const entry = palette + ((i & 0xE7) | ((i & 8) << 1) | ((i & 16) >> 1)) * 4;
            m_palette[i] = {float(entry[0]), float(entry[1]), float(entry[2])};
            m_solid[i] = entry[3] >= 0x78u;
        }
        for (int y = 0; y < m_height; ++y)
            for (int x = 0; x < m_width; ++x)
                m_pixels[at(x, y)] = m_palette[m_texels[texel(x, y)]];
    }

    // Repeats a piece of the background somewhere else.
    void copy(int fromX, int fromY, int width, int height, int toX, int toY) {
        std::vector<uint8_t> piece;
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                piece.push_back(m_texels[texel(fromX + x, fromY + y)]);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                const uint8_t index = piece[static_cast<size_t>(y * width + x)];
                m_texels[texel(toX + x, toY + y)] = index;
                m_pixels[at(toX + x, toY + y)] = m_palette[index];
            }
    }

    // `distance` gives how far a point is outside the shape, negative inside.
    template <typename Distance>
    void fill(float x0, float y0, float x1, float y1, Color color, Distance distance, float alpha = 1.0f, float soft = 1.0f) {
        const int left = std::max(int(x0 - soft) - 1, 0), right = std::min(int(x1 + soft) + 2, m_width);
        const int top = std::max(int(y0 - soft) - 1, 0), bottom = std::min(int(y1 + soft) + 2, m_height);
        for (int y = top; y < bottom; ++y)
            for (int x = left; x < right; ++x) {
                const float cover = std::clamp(0.5f - distance(x + 0.5f, y + 0.5f) / soft, 0.0f, 1.0f) * alpha;
                if (cover <= 0.0f)
                    continue;
                Color &pixel = m_pixels[at(x, y)];
                pixel.r += (color.r - pixel.r) * cover;
                pixel.g += (color.g - pixel.g) * cover;
                pixel.b += (color.b - pixel.b) * cover;
                m_touched[at(x, y)] = 1u;
            }
    }

    void circle(float x, float y, float radius, Color color) {
        fill(x - radius, y - radius, x + radius, y + radius, color,
             [=](float px, float py) { return std::hypot(px - x, py - y) - radius; });
    }

    void box(float x0, float y0, float x1, float y1, float corner, Color color) {
        const float middleX = (x0 + x1) / 2.0f, middleY = (y0 + y1) / 2.0f;
        const float halfX = (x1 - x0) / 2.0f - corner, halfY = (y1 - y0) / 2.0f - corner;
        fill(x0, y0, x1, y1, color, [=](float px, float py) {
            const float dx = std::fabs(px - middleX) - halfX, dy = std::fabs(py - middleY) - halfY;
            return std::hypot(std::max(dx, 0.0f), std::max(dy, 0.0f)) + std::min(std::max(dx, dy), 0.0f) - corner;
        });
    }

    void line(float x0, float y0, float x1, float y1, float width, Color color) {
        fill(std::min(x0, x1) - width, std::min(y0, y1) - width, std::max(x0, x1) + width, std::max(y0, y1) + width, color,
             [=](float px, float py) { return toSegment(px, py, x0, y0, x1, y1) - width / 2.0f; });
    }

    static float toSegment(float px, float py, float x0, float y0, float x1, float y1) {
        const float dx = x1 - x0, dy = y1 - y0;
        const float along = std::clamp(((px - x0) * dx + (py - y0) * dy) / std::max(dx * dx + dy * dy, 1e-6f), 0.0f, 1.0f);
        const float x = px - x0 - along * dx, y = py - y0 - along * dy;
        return std::sqrt(x * x + y * y);
    }

    // Back to texels, with the closest colours the picture's palette has.
    void finish() {
        for (int y = 0; y < m_height; ++y)
            for (int x = 0; x < m_width; ++x)
                if (m_touched[at(x, y)])
                    m_texels[texel(x, y)] = closest(m_pixels[at(x, y)]);
    }

private:
    size_t at(int x, int y) const { return static_cast<size_t>(y) * static_cast<size_t>(m_width) + static_cast<size_t>(x); }
    size_t texel(int x, int y) const { return texelOffset(m_width, x, y); }

    uint8_t closest(const Color &color) {
        // Large parts are one colour.
        if (color.r == m_last.r && color.g == m_last.g && color.b == m_last.b)
            return m_lastIndex;
        int best = 0;
        float bestError = 1e30f;
        for (int i = 0; i < 256; ++i) {
            if (!m_solid[i])
                continue;
            const float r = m_palette[i].r - color.r, g = m_palette[i].g - color.g, b = m_palette[i].b - color.b;
            const float error = 3.0f * r * r + 6.0f * g * g + b * b;
            if (error < bestError) {
                bestError = error;
                best = i;
            }
        }
        m_last = color;
        m_lastIndex = static_cast<uint8_t>(best);
        return m_lastIndex;
    }

    uint8_t *m_texels;
    int m_width, m_height;
    std::array<Color, 256> m_palette{};
    std::array<bool, 256> m_solid{};
    std::vector<Color> m_pixels;
    std::vector<uint8_t> m_touched;
    Color m_last{-1.0f, -1.0f, -1.0f};
    uint8_t m_lastIndex = 0u;
};

// ---------------------------------------------------------------------------
// The drawings
// ---------------------------------------------------------------------------

constexpr Color kPaper{176, 154, 128}; // the discs behind the marks
constexpr Color kLine{184, 160, 133};  // from the pad to them
constexpr Color kBody{43, 40, 40}, kEdge{20, 18, 18}, kRaised{74, 72, 72}, kButton{112, 110, 110};
constexpr Color kIdle{128, 113, 98}, kLit{247, 190, 58};
constexpr float kPlaceX[4] = {0, 1, 0, -1}, kPlaceY[4] = {-1, 0, 1, 0};

// The four buttons as they lie on a pad, one of them lit.
void drawMark(Canvas &canvas, const Mark &mark) {
    const float unit = mark.radius / 12.2f;
    canvas.circle(mark.x, mark.y, mark.radius, kPaper);
    for (int i = 0; i < 4; ++i) {
        const bool lit = i == static_cast<int>(mark.place);
        const float x = mark.x + 7.0f * unit * kPlaceX[i], y = mark.y + 7.0f * unit * kPlaceY[i];
        const float radius = (lit ? 5.2f : 4.0f) * unit;
        canvas.circle(x, y, radius, kEdge);
        canvas.circle(x, y, radius - (lit ? 1.3f : 1.1f) * std::max(unit, 0.8f), lit ? kLit : kIdle);
    }
}

// The same on the dark button the game's sign is; its rim stays.
void drawSign(Canvas &canvas, const Mark &mark) {
    canvas.circle(mark.x, mark.y, mark.radius - 1.0f, kBody);
    for (int i = 0; i < 4; ++i) {
        const bool lit = i == static_cast<int>(mark.place);
        canvas.circle(mark.x + 5.0f * kPlaceX[i], mark.y + 5.0f * kPlaceY[i], lit ? 3.4f : 2.4f, lit ? kLit : kButton);
    }
}

void drawPad(Canvas &canvas, float shift) {
    constexpr float kMiddle = 256.0f;
    // The cable of the game's pad: paper from above it.
    canvas.copy(244, 102 + int(shift), 26, 34, 244, 136 + int(shift));

    // The outline, its right half; corners are cut twice.
    static constexpr float half[][2] = {{256, 163}, {292, 163}, {300, 150}, {322, 151}, {328, 170}, {334, 205},
                                        {338, 245}, {330, 268}, {312, 268}, {298, 250}, {288, 247}, {256, 240}};
    std::vector<std::array<float, 2>> outline;
    for (const auto &point : half)
        outline.push_back({point[0], point[1] + shift});
    for (size_t i = std::size(half); i-- > 0u;)
        outline.push_back({2.0f * kMiddle - half[i][0], half[i][1] + shift});
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<std::array<float, 2>> cut;
        for (size_t i = 0u; i < outline.size(); ++i) {
            const auto &a = outline[i], &b = outline[(i + 1u) % outline.size()];
            cut.push_back({a[0] * 0.75f + b[0] * 0.25f, a[1] * 0.75f + b[1] * 0.25f});
            cut.push_back({a[0] * 0.25f + b[0] * 0.75f, a[1] * 0.25f + b[1] * 0.75f});
        }
        outline = std::move(cut);
    }
    const auto measure = [&outline](float x, float y) {
        float nearest = 1e30f;
        bool inside = false;
        for (size_t i = 0u; i < outline.size(); ++i) {
            const auto &a = outline[i], &b = outline[(i + 1u) % outline.size()];
            nearest = std::min(nearest, Canvas::toSegment(x, y, a[0], a[1], b[0], b[1]));
            if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0])
                inside = !inside;
        }
        return inside ? -nearest : nearest;
    };
    // Three fills need the distances, which are the slow part.
    constexpr int kLeft = 160, kColumns = 192, kTop = 136, kRows = 150;
    std::vector<float> distances(size_t{kColumns} * kRows);
    for (int y = 0; y < kRows; ++y)
        for (int x = 0; x < kColumns; ++x)
            distances[size_t(y) * kColumns + size_t(x)] = measure(kLeft + x + 0.5f, kTop + y + 0.5f + shift);
    const auto body = [&](float x, float y) {
        const int column = int(x) - kLeft, row = int(y - shift) - kTop;
        const bool known = column >= 0 && column < kColumns && row >= 0 && row < kRows;
        return known ? distances[size_t(row) * kColumns + size_t(column)] : 1e30f;
    };
    const auto shoulders = [&](float x0, float y0, float x1, float y1) {
        for (const float side : {-1.0f, 1.0f}) {
            const float left = kMiddle + (side > 0 ? x0 : -x1), right = kMiddle + (side > 0 ? x1 : -x0);
            canvas.box(left, y0 + shift, right, y1 + shift, 5.0f, kEdge);
            canvas.box(left + 1.2f, y0 + 1.2f + shift, right - 1.2f, y1 - 1.2f + shift, 4.0f, kRaised);
        }
    };
    const auto round = [&](float x, float y, float radius, Color color) { canvas.circle(x, y + shift, radius, color); };

    canvas.fill(170, 145 + shift, 342, 275 + shift, {60, 45, 30}, body, 0.43f, 7.0f); // its shadow
    shoulders(31, 144, 55, 162);
    canvas.fill(174, 148 + shift, 338, 271 + shift, kEdge, [&](float x, float y) { return body(x, y) - 1.2f; });
    canvas.fill(174, 148 + shift, 338, 271 + shift, kBody, [&](float x, float y) { return body(x, y) + 1.2f; });
    shoulders(29, 153, 59, 166);
    for (const float x : {211.0f, 301.0f})
        round(x, 206, 20.5f, {52, 49, 49});
    canvas.box(206.6f, 192 + shift, 215.4f, 220 + shift, 2.0f, kEdge);
    canvas.box(197, 201.6f + shift, 225, 210.4f + shift, 2.0f, kEdge);
    canvas.box(207.8f, 193.2f + shift, 214.2f, 218.8f + shift, 1.5f, kButton);
    canvas.box(198.2f, 202.8f + shift, 223.8f, 209.2f + shift, 1.5f, kButton);
    for (int i = 0; i < 4; ++i) {
        round(301 + 12.5f * kPlaceX[i], 206 + 12.5f * kPlaceY[i], 6.2f, kEdge);
        round(301 + 12.5f * kPlaceX[i], 206 + 12.5f * kPlaceY[i], 5.0f, kButton);
    }
    for (const float x : {237.0f, 275.0f}) {
        round(x, 235, 14.6f, kEdge);
        round(x, 235, 12.6f, kRaised);
        round(x, 235, 9.6f, kButton);
    }
    canvas.box(241, 198 + shift, 250, 202 + shift, 2.0f, kButton);
    canvas.box(262, 198 + shift, 271, 202 + shift, 2.0f, kButton);

    static constexpr float lines[][4] = {
        {301, 193.5f, 336, 179}, {313.5f, 206, 340, 208}, {301, 218.5f, 338, 242}, {288.5f, 206, 298, 241},
        {298, 241, 328, 276}, {211, 206, 171, 210}, {237, 235, 206, 310}, {275, 235, 306, 310},
        {211, 148, 207, 112}, {209, 159, 187, 146}, {301, 148, 305, 112}, {303, 159, 325, 146}};
    for (const auto &line : lines)
        canvas.line(line[0], line[1] + shift, line[2], line[3] + shift, 1.5f, kLine);
}

void drawOver(uint8_t *texels, const Picture &picture) {
    Canvas canvas(texels, picture.width, picture.height);
    if (picture.style == Style::Pad)
        drawPad(canvas, picture.shift);
    for (const Mark &mark : std::span(picture.marks).first(picture.markCount)) {
        if (picture.style == Style::Buttons) {
            canvas.circle(mark.x, mark.y, mark.radius, kEdge);
            canvas.circle(mark.x, mark.y, mark.radius - 2.0f, kButton);
        } else if (picture.style == Style::Signs) {
            drawSign(canvas, mark);
        } else {
            drawMark(canvas, mark);
        }
    }
    canvas.finish();
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

std::mutex g_mutex;
// The texels and palette of the picture last read, drawn over; the game reads
// a file in pieces.
const Picture *g_drawn = nullptr;
bool g_known = false; // it was the picture expected there
std::vector<uint8_t> g_texels;

void onRead(uint64_t offset, uint8_t *dst, size_t size, ps2x::disc::ReadImage readImage) {
    for (const Picture &picture : kPictures) {
        const size_t pixels = picture.size(); // the palette stays as it is
        const uint64_t begin = picture.file + picture.texels, end = begin + pixels;
        if (offset >= end || offset + size <= begin)
            continue;
        std::lock_guard<std::mutex> lock(g_mutex);
        if (g_drawn != &picture) {
            char header[32] = {};
            g_texels.resize(pixels + 1024u);
            g_drawn = &picture;
            g_known = readImage(picture.file, reinterpret_cast<uint8_t *>(header), sizeof(header)) &&
                      std::memcmp(header, "IM3", 4u) == 0 &&
                      std::strncmp(header + 16, picture.name, 16u) == 0 &&
                      readImage(begin, g_texels.data(), g_texels.size());
            if (g_known)
                drawOver(g_texels.data(), picture);
        }
        if (!g_known)
            continue;
        const uint64_t from = std::max(offset, begin), to = std::min<uint64_t>(offset + size, end);
        std::memcpy(dst + (from - offset), g_texels.data() + (from - begin), static_cast<size_t>(to - from));
    }
}

} // namespace

void installHelpPictures() {
    // DQ8_PS2_PAD_PICTURES=1 leaves the game's own.
    const char *original = std::getenv("DQ8_PS2_PAD_PICTURES");
    if (!std::span<const Picture>(kPictures).empty() && !(original && std::strcmp(original, "1") == 0))
        ps2x::disc::setReadFilter(&onRead);
}

} // namespace dq8
