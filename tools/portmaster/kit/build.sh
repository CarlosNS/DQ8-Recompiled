#!/bin/sh
# Drag your disc image after this name, or run it and it will ask:
#   ./build.sh game.iso
here=$(cd "$(dirname "$0")" && pwd)
exec python3 "$here/build_game.py" "$@"
