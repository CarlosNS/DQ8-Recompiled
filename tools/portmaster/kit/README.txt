DRAGON QUEST VIII FOR HANDHELDS: BUILD IT FROM YOUR OWN DISC
============================================================

Nothing of the game is in this download. This tool reads your own disc image,
builds the game for your handheld on this PC, and leaves it ready to copy.

You need
- A disc image (.iso) of your own European copy (SLES-53974), unaltered.
- A 64-bit PC with Windows 10 or newer, or Linux with Python 3.
- 3 GB free, and 4 GB of memory or more.

Steps
1. Unpack everything into a folder.
2. Windows: drag your disc image onto "Build the game".
   Linux: ./build.sh your-game.iso
3. Wait. It says how long is left. If you stop it, the next time it goes on
   from there.
4. Copy what is in result/ports to the "ports" folder of the handheld, and your
   disc image to ports/dq8/game/.

The result holds code of the game: keep it for yourself and do not share it.
You can delete the "work" and "source/build" folders afterwards.

This is an independent project with no relation to Square Enix, Level-5 or Sony.
The port is free software (GPL version 3); its source is at
https://github.com/CarlosNS/dq8-recompiled. See the licenses folder.
