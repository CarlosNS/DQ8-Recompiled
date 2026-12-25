// The menu on the built-in window, which raylib draws.
#include "game_menu.h"
#include "game_menu_screen.h"

#include "ps2_runtime.h"
#include "raylib.h"
#include "rlgl.h"

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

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

    void prepareText(int size, int titleSize) override {
        m_text.prepare(size);
        m_title.prepare(titleSize);
    }

    float textWidth(const char *text, float size) const override {
        return MeasureTextEx(letters(size), text, size, 0.0f).x;
    }
    void text(const char *text, float x, float y, float size, MenuColor color) override {
        DrawTextEx(letters(size), text, Vector2{x, y}, size, 0.0f, colorOf(color));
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

    void art(MenuArt art, MenuBox piece, MenuBox box, MenuColor tint) override {
        Texture2D &texture = m_art[static_cast<size_t>(art)];
        if (texture.id == 0u) {
            MenuImage image = loadMenuArt(art);
            if (image.rgba.empty())
                return;
            texture = LoadTextureFromImage(
                Image{image.rgba.data(), image.width, image.height, 1, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8});
            SetTextureFilter(texture, TEXTURE_FILTER_BILINEAR);
        }
        DrawTexturePro(texture, rectangleOf(piece), rectangleOf(box), Vector2{0.0f, 0.0f}, 0.0f, colorOf(tint));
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
    void picture(MenuBox piece, MenuBox box) override {
        if (m_picture.id != 0u)
            DrawTexturePro(m_picture, rectangleOf(piece), rectangleOf(box), Vector2{0.0f, 0.0f}, 0.0f, WHITE);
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
        prepareText(0, 0);
        for (Texture2D &texture : m_art) {
            if (texture.id != 0u)
                UnloadTexture(texture);
            texture = {};
        }
        if (m_picture.id != 0u)
            UnloadTexture(m_picture);
        m_picture = {};
    }

private:
    // raylib draws letters from a picture of them at one size.
    struct Letters {
        Font font{};
        int size = 0;
        bool loaded = false;

        void prepare(int wanted) {
            if (wanted == size)
                return;
            if (loaded)
                UnloadFont(font);
            loaded = false;
            size = wanted;
            if (wanted == 0)
                return;
            font = GetFontDefault();
            std::vector<int> codepoints;
            for (int code = 0x20; code < 0x180; ++code)
                if (code < 0x7F || code >= 0xA0)
                    codepoints.push_back(code);
            int bytes = 0;
            const unsigned char *file = menuFont(bytes);
            const Font made = LoadFontFromMemory(".ttf", file, bytes, wanted, codepoints.data(),
                                                 static_cast<int>(codepoints.size()));
            if (made.texture.id != 0u && made.texture.id != font.texture.id) {
                font = made;
                loaded = true;
                SetTextureFilter(font.texture, TEXTURE_FILTER_BILINEAR);
            }
        }
    };
    const Font &letters(float size) const {
        return m_title.size != 0 && size > static_cast<float>(m_text.size) * 1.3f ? m_title.font : m_text.font;
    }

    Letters m_text, m_title;
    std::array<Texture2D, kMenuArts> m_art{};
    Texture2D m_picture{};
};

WindowScreen g_screen;
std::unique_ptr<GameMenu> g_menu;
} // namespace

void installGameMenu(PS2Runtime &runtime, GameConfig &config, SaveSlots &slots, bool sound,
                     bool atStart) {
    g_menu = std::make_unique<GameMenu>(runtime, config, slots, g_screen, sound, atStart);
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
