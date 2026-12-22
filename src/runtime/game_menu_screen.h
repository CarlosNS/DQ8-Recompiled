// What the settings menu (game_menu.h) draws on: the built-in window, through
// raylib, or the GPU renderer's.
#pragma once

#include "save_slots.h"

#include <cstdint>
#include <functional>
#include <string>

namespace dq8 {

struct MenuColor {
    uint8_t r = 0u, g = 0u, b = 0u, a = 255u;
};
struct MenuBox {
    float x = 0.0f, y = 0.0f, width = 0.0f, height = 0.0f;
};

class MenuScreen {
public:
    virtual ~MenuScreen() = default;

    virtual float width() const = 0;
    virtual float height() const = 0;
    // The size, in pixels, most of the text to come has.
    virtual void prepareText(int size) = 0;
    virtual float textWidth(const char *text, float size) const = 0;
    virtual void text(const char *text, float x, float y, float size, MenuColor color) = 0;
    // `radius` rounds the corners.
    virtual void fill(MenuBox box, float radius, MenuColor color) = 0;
    virtual void outline(MenuBox box, float radius, float thickness, MenuColor color) = 0;
    virtual void setPicture(const SlotPicture &picture) = 0;
    virtual void picture(MenuBox box) = 0;

    // The game's picture without the menu over it, now or after a few frames.
    virtual void takePicture(std::function<void(SlotPicture)> done) = 0;
    // The whole screen as an image file, for tests.
    virtual void capture(const std::string &file) = 0;
};

} // namespace dq8
