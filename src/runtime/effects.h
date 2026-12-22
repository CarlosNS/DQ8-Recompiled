#pragma once

class PS2Runtime;

namespace dq8 {

// The effects the game lays over the finished picture cost the graphics chip a
// third of its render passes, or more, and little of them shows on a small
// screen. "Simple" leaves out the glow of the bright parts, the blur with the
// picture before and a copy of the screen that nothing in the picture uses.

// Lets setSimpleEffects() change them. Install after loadELF(). False when the
// disc's code for them is not known.
bool installEffectsOption(PS2Runtime &runtime);
bool effectsOptionKnown();
// Any thread; the game follows from its next picture on.
void setSimpleEffects(bool simple);

} // namespace dq8
