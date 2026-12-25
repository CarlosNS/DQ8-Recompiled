#!/bin/bash
# Dragon Quest VIII (PS2, PAL SLES-53974), statically recompiled.
# Needs your own disc image in ports/dq8/game/ and a dq8 binary you built
# from it (tools/portmaster/README.md).

XDG_DATA_HOME=${XDG_DATA_HOME:-$HOME/.local/share}

if [ -d "/opt/system/Tools/PortMaster/" ]; then
  controlfolder="/opt/system/Tools/PortMaster"
elif [ -d "/opt/tools/PortMaster/" ]; then
  controlfolder="/opt/tools/PortMaster"
elif [ -d "$XDG_DATA_HOME/PortMaster/" ]; then
  controlfolder="$XDG_DATA_HOME/PortMaster"
else
  controlfolder="/roms/ports/PortMaster"
fi

source $controlfolder/control.txt
[ -f "${controlfolder}/mod_${CFW_NAME}.txt" ] && source "${controlfolder}/mod_${CFW_NAME}.txt"
get_controls

GAMEDIR="/$directory/ports/dq8"
cd "$GAMEDIR" || exit 1
> "$GAMEDIR/log.txt" && exec > >(tee "$GAMEDIR/log.txt") 2>&1

# Settings (language, volume, picture, speed) live in dq8.conf and are changed
# in the start menu, or in the game: Select + Y opens the menu. Two drawing threads unless it says
# otherwise: faster than 3 on the Smart Pro, where the game thread keeps a core.
# The 3D geometry has a thread of its own there.
[ -f "$GAMEDIR/dq8.conf" ] || echo "language=en" > "$GAMEDIR/dq8.conf"
grep -q '^gs_threads=' "$GAMEDIR/dq8.conf" || printf '\ngs_threads=2\n' >> "$GAMEDIR/dq8.conf"
grep -q '^geometry_thread=' "$GAMEDIR/dq8.conf" || printf '\ngeometry_thread=1\n' >> "$GAMEDIR/dq8.conf"

ISO=$(ls "$GAMEDIR"/game/*.iso "$GAMEDIR"/game/*.ISO 2>/dev/null | head -n 1)
if [ -z "$ISO" ] || [ ! -f "$GAMEDIR/dq8" ]; then
  echo "Missing ports/dq8/dq8 or a disc image in ports/dq8/game/ (see README.md)."
  sleep 5
  exit 1
fi

# Copies over the network or from Windows can drop the executable bit.
chmod +x "$GAMEDIR/dq8"
[ -f "$GAMEDIR/dq8-quit" ] && chmod +x "$GAMEDIR/dq8-quit"
[ -f "$GAMEDIR/dq8-gpu" ] && chmod +x "$GAMEDIR/dq8-gpu" && export DQ8_GPU_BUILD=1

# The runtime reads the disc image directly; only the few files the game
# opens by name are copied out, once.
if [ ! -f "$GAMEDIR/disc/SLES_539.74" ]; then
  "$GAMEDIR/dq8" --iso="$ISO" --extract-boot-files="$GAMEDIR/disc" || { sleep 5; exit 1; }
fi

export SDL_GAMECONTROLLERCONFIG="$sdl_controllerconfig"
export LD_LIBRARY_PATH="$GAMEDIR/libs.${DEVICE_ARCH}:$LD_LIBRARY_PATH"
export PS2X_FULLSCREEN=1
# With less than this left (MB), the game saves by itself, starts again and
# goes on: the system would end it otherwise. The log says every 5 minutes how
# much there is.
export PS2X_RENEW_BELOW_MB="${PS2X_RENEW_BELOW_MB:-90}" PS2X_MEMORY_LOG="${PS2X_MEMORY_LOG:-300}"

ARGS=("$GAMEDIR/disc/SLES_539.74" --iso="$ISO" --cd-root="$GAMEDIR/disc" --config="$GAMEDIR/dq8.conf")
# The start menu, unless dq8.conf has start_menu=0: then straight to the game.
grep -q '^start_menu=0' "$GAMEDIR/dq8.conf" || ARGS+=(--start-menu)

# renderer=gpu in dq8.conf (the menu's "Draw with") starts the build with the
# GPU renderer instead. If it cannot start, back to the processor for good.
if [ -f "$GAMEDIR/swap.sh" ]; then . "$GAMEDIR/swap.sh"; swap_on; fi
# The buttons that end the game: dq8-quit does what gptokeyb does here for a
# fraction of the processor's time.
QUIT_PID=""
if [ -x "$GAMEDIR/dq8-quit" ]; then
  "$GAMEDIR/dq8-quit" dq8 dq8-gpu &
  QUIT_PID=$!
else
  $GPTOKEYB "dq8" &
fi
RENDERER=cpu
[ -n "$DQ8_GPU_BUILD" ] && grep -q '^renderer=gpu' "$GAMEDIR/dq8.conf" && RENDERER=gpu
if [ "$RENDERER" = gpu ]; then
  pm_platform_helper "$GAMEDIR/dq8-gpu"
  START=$SECONDS
  # Short of memory, the system stops the game rather than locking up.
  (echo 900 > /proc/self/oom_score_adj 2>/dev/null; . "$GAMEDIR/gpu-env.sh"; exec ./dq8-gpu "${ARGS[@]}" --gs=sdlgpu)
  STATUS=$?
  # 130, 137 and 143 are the player quitting through PortMaster's hotkey.
  case "$STATUS" in 0|130|137|143) STATUS="" ;; esac
  if [ -n "$STATUS" ] && [ $((SECONDS - START)) -lt 30 ]; then
    echo "The GPU renderer stopped at once (exit code $STATUS); drawing with the processor."
    sed -i 's/^renderer=gpu.*/renderer=cpu/' "$GAMEDIR/dq8.conf"
    RENDERER=cpu
  fi
fi
if [ "$RENDERER" = cpu ]; then
  pm_platform_helper "$GAMEDIR/dq8"
  ./dq8 "${ARGS[@]}"
fi
[ -n "$SWAP_FILE" ] && swap_off
[ -n "$QUIT_PID" ] && kill "$QUIT_PID" 2>/dev/null
pm_finish
