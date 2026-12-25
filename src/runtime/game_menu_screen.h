// What the menu (game_menu.h) draws on: the built-in window, through raylib, or
// the GPU renderer's.
#pragma once

#include "save_slots.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace dq8 {

struct MenuColor {
    uint8_t r = 0u, g = 0u, b = 0u, a = 255u;
};
struct MenuBox {
    float x = 0.0f, y = 0.0f, width = 0.0f, height = 0.0f;
};

// The menu's own pictures (res/menu, made by tools/menu-art). A screen makes
// the texture of one when it is first drawn.
enum class MenuArt { Sprites, Sheet, Map, Leather };
constexpr int kMenuArts = 4;
struct MenuImage {
    int width = 0, height = 0;
    std::vector<uint8_t> rgba;
};
MenuImage loadMenuArt(MenuArt art);
// The menu's font, a TrueType file. Null in a build without it.
const unsigned char *menuFont(int &size);

class MenuScreen {
public:
    virtual ~MenuScreen() = default;

    virtual float width() const = 0;
    virtual float height() const = 0;
    // The sizes, in pixels, that the text to come has: most of it, and the
    // titles (0: none).
    virtual void prepareText(int size, int titleSize) = 0;
    virtual float textWidth(const char *text, float size) const = 0;
    virtual void text(const char *text, float x, float y, float size, MenuColor color) = 0;
    // `radius` rounds the corners.
    virtual void fill(MenuBox box, float radius, MenuColor color) = 0;
    virtual void outline(MenuBox box, float radius, float thickness, MenuColor color) = 0;
    // `piece` of the picture, in its pixels, over `box`, multiplied by `tint`.
    // With a width below zero it is mirrored.
    virtual void art(MenuArt art, MenuBox piece, MenuBox box, MenuColor tint) = 0;
    // The picture of a saved game, and a piece of it over `box`.
    virtual void setPicture(const SlotPicture &picture) = 0;
    virtual void picture(MenuBox piece, MenuBox box) = 0;

    // The game's picture without the menu over it, now or after a few frames.
    virtual void takePicture(std::function<void(SlotPicture)> done) = 0;
    // The whole screen as an image file, for tests.
    virtual void capture(const std::string &file) = 0;
};

} // namespace dq8
