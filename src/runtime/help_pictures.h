#pragma once

namespace dq8 {

// The game explains its controls with pictures of a PS2 pad and its button
// marks. This draws a pad without a maker over them, with each button marked
// by its place, which holds on any device. The texts stay the game's, in all
// languages, and no file of the game is changed or shipped: the pictures are
// drawn over as they are read from the disc, and so are the signs of the buttons
// that go in its texts and menus. Install before the game starts.
// Does nothing for a disc whose pictures are not known.
void installHelpPictures();

} // namespace dq8
