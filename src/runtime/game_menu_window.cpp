// The settings menu on the built-in window, which raylib draws.
#include "game_menu.h"
#include "game_menu_screen.h"

#include "ps2_runtime.h"
#include "raylib.h"
#include "rlgl.h"

#include <algorithm>
#include <vector>

#if defined(DQ8_MENU_FONT)
extern const unsigned char kGameMenuFont[];
extern const unsigned int kGameMenuFont_size;
#endif

namespace dq8 {
namespace {

Color colorOf(MenuColor color) { return Color{color.r, color.g, color.b, color.a}; }
Rectangle rectangleOf(MenuBox box) { return Rectangle{box.x, box.y, box.width, box.height}; }
// raylib wants the corners as a part of the shorter side.
float roundness(MenuBox box, float radius) { return 2.0f * radius / std::max(1.0f, std::min(box.width, box.height)); }

class WindowScreen final : public MenuScreen {
public:
    float width() const override { return static_cast<float>(GetScreenWidth()); }
    float height() const override { return static_cast<float>(GetScreenHeight()); }

    void prepareText(int size) override {
        if (size == m_fontSize)
            return;
        if (m_fontLoaded)
            UnloadFont(m_font);
        m_fontLoaded = false;
        m_fontSize = size;
        m_font = GetFontDefault();
#if defined(DQ8_MENU_FONT)
        std::vector<int> codepoints;
        for (int code = 0x20; code < 0x180; ++code)
            if (code < 0x7F || code >= 0xA0)
                codepoints.push_back(code);
        const Font font = LoadFontFromMemory(".ttf", kGameMenuFont, static_cast<int>(kGameMenuFont_size), size,
                                             codepoints.data(), static_cast<int>(codepoints.size()));
        if (font.texture.id != 0u && font.texture.id != m_font.texture.id) {
            m_font = font;
            m_fontLoaded = true;
            SetTextureFilter(m_font.texture, TEXTURE_FILTER_BILINEAR);
        }
#endif
    }

    float textWidth(const char *text, float size) const override { return MeasureTextEx(m_font, text, size, 0.0f).x; }
    void text(const char *text, float x, float y, float size, MenuColor color) override {
        DrawTextEx(m_font, text, Vector2{x, y}, size, 0.0f, colorOf(color));
    }

    void fill(MenuBox box, float radius, MenuColor color) override {
        if (radius > 0.0f)
            DrawRectangleRounded(rectangleOf(box), roundness(box, radius), 8, colorOf(color));
        else
            DrawRectangleRec(rectangleOf(box), colorOf(color));
    }
    void outline(MenuBox box, float radius, float thickness, MenuColor color) override {
        if (radius > 0.0f)
            DrawRectangleRoundedLinesEx(rectangleOf(box), roundness(box, radius), 8, thickness, colorOf(color));
        else
            DrawRectangleLinesEx(rectangleOf(box), thickness, colorOf(color));
    }

    void setPicture(const SlotPicture &picture) override {
        if (m_picture.id != 0u)
            UnloadTexture(m_picture);
        m_picture = {};
        if (picture.rgba.empty())
            return;
        const Image image{const_cast<uint8_t *>(picture.rgba.data()), SlotPicture::kWidth, SlotPicture::kHeight, 1,
                          PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
        m_picture = LoadTextureFromImage(image);
        SetTextureFilter(m_picture, TEXTURE_FILTER_BILINEAR);
    }
    void picture(MenuBox box) override {
        if (m_picture.id == 0u)
            return;
        DrawTexturePro(m_picture,
                       Rectangle{0.0f, 0.0f, static_cast<float>(m_picture.width), static_cast<float>(m_picture.height)},
                       rectangleOf(box), Vector2{0.0f, 0.0f}, 0.0f, WHITE);
    }

    void takePicture(std::function<void(SlotPicture)> done) override {
        rlDrawRenderBatchActive();
        Image image = LoadImageFromScreen();
        ImageFormat(&image, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);
        done(SlotPicture::from(static_cast<const uint8_t *>(image.data), image.width, image.height));
        UnloadImage(image);
    }
    void capture(const std::string &file) override {
        rlDrawRenderBatchActive();
        const Image image = LoadImageFromScreen();
        ExportImage(image, file.c_str());
        UnloadImage(image);
    }

    void close() {
        if (m_fontLoaded)
            UnloadFont(m_font);
        m_fontLoaded = false;
        if (m_picture.id != 0u)
            UnloadTexture(m_picture);
        m_picture = {};
    }

private:
    Font m_font{};
    int m_fontSize = 0;
    bool m_fontLoaded = false;
    Texture2D m_picture{};
};

WindowScreen g_screen;
std::unique_ptr<GameMenu> g_menu;
} // namespace

void installGameMenu(PS2Runtime &runtime, GameConfig &config, SaveSlots &slots, bool sound) {
    g_menu = std::make_unique<GameMenu>(runtime, config, slots, g_screen, sound);
    runtime.setDebugUiCallbacks(
        [](PS2Runtime &, void *) {},
        [](PS2Runtime &, void *) {
            g_menu->update(IsKeyPressed(KEY_F1));
            g_menu->paint();
        },
        [](PS2Runtime &, void *) {
            g_screen.close();
            g_menu->close();
        },
        nullptr);
}

} // namespace dq8
