#pragma once

#include <SDL3/SDL.h>

namespace dq8::gfx {
// Gives a gamepad SDL would guess wrongly its buttons, before it is opened.
void fixGamepadMapping(SDL_JoystickID id);
} // namespace dq8::gfx
