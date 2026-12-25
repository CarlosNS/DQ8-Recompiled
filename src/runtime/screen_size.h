#pragma once

#include <cstdint>

class PS2Runtime;
struct R5900Context;

namespace dq8 {

// Follows the game's Screen Size option on the executor thread, for the
// display's Auto aspect. Install after loadELF().
bool installScreenSizeProbe(PS2Runtime &runtime);
// Any thread: 1 for Wide Screen (16:9), 0 for Normal (4:3), -1 before the
// game has set or applied it.
int gameScreenSize();
// For measuring one scene in both formats: DQ8_SCREEN_SIZE=wide or normal
// chooses the game's option through its own functions. Executor thread, once
// a picture, between two functions of the game.
void forceScreenSize(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

} // namespace dq8
