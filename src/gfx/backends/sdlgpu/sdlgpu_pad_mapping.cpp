#include "gfx/backends/sdlgpu/sdlgpu_pad_mapping.h"

#include <cstdio>
#include <cstring>
#include <string>

namespace dq8::gfx {
void fixGamepadMapping(SDL_JoystickID id) {
    // The TrimUI's pad has no vendor or product id, so SDL cannot find the
    // mapping its launchers give and guesses one: Select came in as L3, Start
    // as R3. By place, so that the lower button is the PS2's cross.
    const char *name = SDL_GetGamepadNameForID(id);
    if (!name || std::strcmp(name, "TRIMUI Smart Pro Controller") != 0)
        return;
    char exact[64] = {};
    SDL_GUIDToString(SDL_GetGamepadGUIDForID(id), exact, sizeof(exact));
    const std::string mapping = std::string(exact) + "," + name +
        ",a:b0,b:b1,x:b2,y:b3,leftshoulder:b4,rightshoulder:b5,lefttrigger:b6,righttrigger:b7,"
        "back:b8,start:b9,guide:b10,leftx:a0,lefty:a1,rightx:a2,righty:a3,"
        "dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8,";
    if (!SDL_SetGamepadMapping(id, mapping.c_str()))
        std::fprintf(stderr, "[pad] mapping: %s\n", SDL_GetError());
}
} // namespace dq8::gfx
