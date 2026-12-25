#!/bin/bash
# Dragon Quest VIII speed test. Plays a fixed stretch of the game by itself,
# measures it and quits on its own after a few minutes:
#   - with an adventure log on the memory card: loads it and measures the
#     prologue in Trodain castle, the real-time 3D engine (scene "prologue");
#     a "2:ingame" entry in bench/env.sh measures the mouse in the forest
#     after it instead (scene "ingame", heavy 3D), "2:boot" the start of the
#     game as you see it (logos, opening movie, title) and "2:menu" the
#     adventure log screen
#   - without one: measures the opening movie on the title screen ("movie")
# Results go to ports/dq8/bench/<date-time>/:
#   perf.log     speed every 10 s; the RESULT line is the score, the STAGE
#                lines the parts of a boot or menu run
#   profile.txt  where the CPU time went (read it with
#                tools/perf/symbolize_profile.py and the unstripped binary)
#   device.txt   CPU, clocks, memory and graphics drivers of this device
#   shots/       a screenshot every 300 guest frames, to check what ran
# and bench/resumen.txt has the scores of the last test, short enough to paste.
# A test can also start from a saved state, right at the scene to measure
# instead of booting the game and pressing its way there: "2:state=forest"
# loads bench/states/forest.sav and takes what to measure from forest.conf next
# to it. tools/perf/make_bench_states.sh makes both files on a PC. They hold
# the game's memory: never share them.
# "2:slot=1" does the same with what was saved in slot 1 of the game's own menu
# (Select + Y), four seconds from there unless ports/dq8/states/slot1.conf says
# otherwise.
# Your saves are not touched: it runs on a copy of a memory card, the one in
# ports/dq8/bench/mc0-prologue if present (so every device loads the same log),
# else yours.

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
# While it runs, everything is written to memory and copied to the card at the
# end. On Knulli (Linux 4.9, exFAT through FUSE) opening a file of the card can
# deadlock the program that serves it, and the console with it: rare, but this
# script used to open thousands. DQ8_BENCH_ON_CARD=1 (bench/env.sh) writes to
# the card as it goes, to keep the last seconds before a crash.
[ -f "$GAMEDIR/bench/env.sh" ] && grep -q '^ *\(export \)\?DQ8_BENCH_ON_CARD=1' "$GAMEDIR/bench/env.sh" && DQ8_BENCH_ON_CARD=1
KEEP="$GAMEDIR/bench/$(date +%Y%m%d-%H%M%S)"
WORK=/tmp/dq8-bench
rm -rf "$WORK"
if [ "${DQ8_BENCH_ON_CARD:-0}" = 1 ] || ! mkdir -p "$WORK"; then
  WORK="$GAMEDIR/bench"
  OUT="$KEEP"
else
  OUT="$WORK/${KEEP##*/}"
fi
mkdir -p "$OUT/shots"
exec > >(tee "$OUT/log.txt") 2>&1

# Which package this is, so a result can't come from an old copy.
VERSION=$(head -n 1 "$GAMEDIR/VERSION" 2>/dev/null)
VERSION=${VERSION:-unknown version}
echo "Package: $VERSION"
export DQ8_VERSION_LABEL="$VERSION"

ISO=$(ls "$GAMEDIR"/game/*.iso "$GAMEDIR"/game/*.ISO 2>/dev/null | head -n 1)
if [ -z "$ISO" ] || [ ! -f "$GAMEDIR/dq8" ]; then
  echo "Missing ports/dq8/dq8 or a disc image in ports/dq8/game/ (see README.md)."
  sleep 5
  exit 1
fi
chmod +x "$GAMEDIR/dq8"
[ -f "$GAMEDIR/dq8-gpu" ] && chmod +x "$GAMEDIR/dq8-gpu"
if [ ! -f "$GAMEDIR/disc/SLES_539.74" ]; then
  "$GAMEDIR/dq8" --iso="$ISO" --extract-boot-files="$GAMEDIR/disc" || { sleep 5; exit 1; }
fi

# What this device is, for comparing runs across devices and firmware.
{
  echo "== date";    date
  echo "== kernel";  uname -a
  echo "== system";  cat /etc/os-release /usr/share/batocera/batocera.version 2>/dev/null
  echo "== portmaster"; echo "CFW_NAME=$CFW_NAME DEVICE_NAME=$DEVICE_NAME DEVICE_ARCH=$DEVICE_ARCH" \
                          "DISPLAY=${DISPLAY_WIDTH}x${DISPLAY_HEIGHT} ESUDO=$ESUDO"
  echo "== cpu";     cat /proc/cpuinfo
  echo "== cpufreq"
  for p in /sys/devices/system/cpu/cpufreq/policy*; do
    echo "$p: governor=$(cat $p/scaling_governor 2>/dev/null) cur=$(cat $p/scaling_cur_freq 2>/dev/null)" \
         "min=$(cat $p/scaling_min_freq 2>/dev/null) max=$(cat $p/scaling_max_freq 2>/dev/null)" \
         "available=$(cat $p/scaling_available_governors 2>/dev/null)"
  done
  echo "== memory";  free -m; head -n 5 /proc/meminfo
  echo "== thermal"
  for z in /sys/class/thermal/thermal_zone*; do echo "$z $(cat $z/type 2>/dev/null) $(cat $z/temp 2>/dev/null)"; done
  for t in /sys/class/thermal/thermal_zone*/trip_point_*_temp; do echo "$t $(cat "$t" "${t%temp}type" 2>/dev/null | tr '\n' ' ')"; done
  for d in /sys/class/thermal/cooling_device*; do echo "$d $(cat "$d/type" "$d/max_state" 2>/dev/null | tr '\n' ' ')"; done
  echo "== display and gpu devices"; ls -la /dev/dri /dev/fb* /dev/pvr* /dev/mali* /dev/galcore 2>&1
  echo "== vulkan"
  ls -la /usr/lib/libvulkan* /usr/lib64/libvulkan* /usr/lib/aarch64-linux-gnu/libvulkan* 2>&1
  ls -la /usr/share/vulkan/icd.d /etc/vulkan/icd.d /usr/lib/vulkan 2>&1
  cat /usr/share/vulkan/icd.d/*.json /etc/vulkan/icd.d/*.json 2>/dev/null
  echo "-- GPU driver libraries"
  ls /usr/lib /usr/lib64 2>/dev/null | grep -iE "vk|vulkan|pvr|img|usc|mali|gles|egl" | sort -u
  echo "== gl and sdl"
  ls -la /usr/lib/libGLES* /usr/lib/libEGL* /usr/lib/libSDL2* /usr/lib/libSDL3* /usr/lib/libgbm* \
         /usr/lib/libpvr* /usr/lib/libsrv* /usr/lib/libmali* 2>&1
  echo "== kernel config hints"
  (zcat /proc/config.gz 2>/dev/null | grep -E "^CONFIG_HZ=|CROSS_MEMORY_ATTACH|^CONFIG_PREEMPT") || echo "no /proc/config.gz"
  echo "== busiest processes"; top -b -n 1 2>/dev/null | head -n 20
} > "$OUT/device.txt" 2>&1

# A fresh copy of the memory card every run. Scripted presses are timed in
# guest frames, so they land at the same point of the game on any device.
rm -rf "$WORK/mc0"
mkdir -p "$WORK/mc0"
CARD=""
if [ -n "$(ls -A "$GAMEDIR/bench/mc0-prologue" 2>/dev/null)" ]; then
  CARD="$GAMEDIR/bench/mc0-prologue"
elif [ -n "$(ls -A "$GAMEDIR/disc/mc0" 2>/dev/null)" ]; then
  CARD="$GAMEDIR/disc/mc0"
fi
if [ -n "$CARD" ] && ls "$CARD"/*dq8* >/dev/null 2>&1; then
  cp -r "$CARD/." "$WORK/mc0/"
  SCENE=prologue
  # Skip the logos and the movie, Start at the title, Continue, card slot 1,
  # first adventure log. Nothing is drawn until just before the measured
  # stretch, so the menus go by at the speed of the game logic alone.
  PROLOGUE_PRESSES="320 CROSS 6; 400 CROSS 6; 480 CROSS 6; 560 CROSS 6; 640 CROSS 6; 720 CROSS 6; 800 CROSS 6; 1000 START 6; 1100 CROSS 6; 1200 CROSS 6; 1300 CROSS 6; 1400 CROSS 6; 1500 CROSS 6; 1580 CROSS 6"
  export DQ8_PAD_SCRIPT="$PROLOGUE_PRESSES"
  export DQ8_GS_DRAW_FROM_VSYNC=2150 DQ8_MEASURE_FROM_VSYNC=2200 DQ8_EXIT_AT_VSYNC=3400
else
  SCENE=movie
  # No card yet: answer the first-boot questions (screen size, then sound).
  [ -z "$CARD" ] && export DQ8_PAD_SCRIPT="400 CROSS 6; 460 CROSS 6; 520 CROSS 6"
  [ -n "$CARD" ] && cp -r "$CARD/." "$WORK/mc0/"
  # The middle of the opening movie, whichever way the boot went.
  export DQ8_MEASURE_FROM_VSYNC=1400 DQ8_EXIT_AT_VSYNC=2300
fi
echo "scene=$SCENE" >> "$OUT/device.txt"
echo "package=$VERSION" >> "$OUT/device.txt"

export SDL_GAMECONTROLLERCONFIG="$sdl_controllerconfig"
export LD_LIBRARY_PATH="$GAMEDIR/libs.${DEVICE_ARCH}:$LD_LIBRARY_PATH"
export PS2X_FULLSCREEN=1
export DQ8_SKIP_MOVIES=1
# Draw on 2 threads next to the game's own (measured faster than 3 on the
# Smart Pro). bench/env.sh, when present, can change these settings;
# DQ8_BENCH_THREADS="3 2" runs the scene once per raster thread count, each
# into its own subfolder.
export DQ8_GS_THREADS=2
# Frame rate and speed in the top-left corner while it runs.
export DQ8_SHOW_FPS=1
DQ8_BENCH_THREADS=""
[ -f "$GAMEDIR/bench/env.sh" ] && . "$GAMEDIR/bench/env.sh"
echo "== settings" >> "$OUT/device.txt"
env | grep -E "^DQ8_GS|^DQ8_BENCH|^PS2X" | sort >> "$OUT/device.txt"

# What the device's Vulkan offers, with its stock loader setup and with our
# manifest for the PowerVR driver (vkprobe.txt).
if [ -x ./vkprobe ]; then
  {
    echo "== stock"; ./vkprobe 2>&1
    echo "== with $GAMEDIR/vk/img_icd.json"; VK_ICD_FILENAMES="$GAMEDIR/vk/img_icd.json" ./vkprobe 2>&1
  } > "$OUT/vkprobe.txt"
fi

# The buttons that end the game, as in its launcher.
QUIT_PID=""
if [ -x "$GAMEDIR/dq8-quit" ]; then
  "$GAMEDIR/dq8-quit" dq8 dq8-gpu &
  QUIT_PID=$!
else
  $GPTOKEYB "dq8" &
fi
pm_platform_helper "$GAMEDIR/dq8"
SUMMARY=""
# Each DQ8_BENCH_THREADS entry is a raster thread count, optionally followed
# by settings after colons: "gpu" to draw with the GPU renderer (dq8-gpu,
# Vulkan), "ingame" for the in-game scene (the mouse in the
# forest, after the prologue; needs the prologue card), "boot" for the logos,
# the opening movie and the title, "menu" for the adventure log screen (it
# needs the card too), "state=NAME" for a scene of bench/states ("save" with it also saves
# bench/states/console.sav at the start of the stretch, to time that), "slot=N" for slot N of the game's menu,
# a frame skip ("2:auto", "2:1", "2:skip=auto"),
# "pin=N" to give the game thread CPU N to itself (PS2X_GAME_CPU) and
# "nice=N" for its priority (PS2X_GAME_NICE) and "audio" to record what the
# game played (audio.raw, 48 kHz stereo s16), "nocache" to answer the music
# stream's status polls from the IOP every time instead of from the cache
# (PS2X_IOP_QUERY_RPC empty), "nodraw" to draw nothing at all, which
# measures how fast the game logic alone can go, "geo" to run VIF1, VU1 and
# the GIF on a thread of their own (PS2X_GEOMETRY_THREAD), "scale=N" for the GPU renderer's
# resolution (0.75, 0.5), "shadows=simple" or "shadows=off", "env=NAME=VALUE"
# for any other setting of that run only (more than one is fine; the value
# cannot hold a colon or a space). The same entry can be listed
# more than once to repeat a run; each gets its own folder.
RUNINDEX=0
EXTRANAMES=""
if [ -f "$GAMEDIR/swap.sh" ]; then . "$GAMEDIR/swap.sh"; swap_on; fi
for VARIANT in ${DQ8_BENCH_THREADS:-$DQ8_GS_THREADS}; do
  RUNINDEX=$((RUNINDEX + 1))
  THREADS="${VARIANT%%:*}"
  SKIP=""; PIN=""; NICE=""; AUDIO=""; NOCACHE=""; PLACE=""; GPU=""; NODRAW=""; GEO=""; SCALE=""; STATE=""; SLOT=""; SAVE=""; SHADOWS=""
  for NAME in $EXTRANAMES; do unset "$NAME"; done
  EXTRANAMES=""; EXTRAS=""
  REST=""
  [ "$VARIANT" != "$THREADS" ] && REST="${VARIANT#*:}"
  while [ -n "$REST" ]; do
    OPT="${REST%%:*}"
    if [ "$OPT" = "$REST" ]; then REST=""; else REST="${REST#*:}"; fi
    case "$OPT" in
      pin=*) PIN="${OPT#pin=}" ;;
      nice=*) NICE="${OPT#nice=}" ;;
      skip=*) SKIP="${OPT#skip=}" ;;
      audio) AUDIO=1 ;;
      nocache) NOCACHE=1 ;;
      ingame|boot|menu) PLACE="$OPT" ;;
      state=*) STATE="${OPT#state=}"; SLOT=""; PLACE="" ;;
      slot=*) SLOT="${OPT#slot=}"; STATE="slot$SLOT"; PLACE="" ;;
      save) SAVE=1 ;;
      gpu) GPU=1 ;;
      nodraw) NODRAW=1 ;;
      geo) GEO=1 ;;
      scale=*) SCALE="${OPT#scale=}" ;;
      shadows=*) SHADOWS="${OPT#shadows=}" ;;
      env=*=*)
        OPT="${OPT#env=}"
        export "$OPT"
        EXTRANAMES="$EXTRANAMES ${OPT%%=*}"; EXTRAS="$EXTRAS $OPT" ;;
      *) SKIP="$OPT" ;;
    esac
  done
  # "save" times a scene's state; a slot stays as the player left it.
  [ -n "$SLOT" ] && SAVE=""
  RUNSCENE="$SCENE"
  # Without an adventure log only the boot is left to choose.
  if [ "$PLACE" = boot ] || [ "$SCENE" = prologue ]; then RUNSCENE="${PLACE:-$SCENE}"; fi
  [ -n "$STATE" ] && RUNSCENE="state $STATE${SAVE:+ and save}"
  LABEL="$RUNSCENE, ${GPU:+GPU renderer${SCALE:+ at $SCALE}, }$THREADS raster threads${SKIP:+, frame skip $SKIP}${PIN:+, game thread on CPU $PIN}${NICE:+, nice $NICE}${AUDIO:+, audio recorded}${NOCACHE:+, no IOP query cache}${GEO:+, geometry thread}${SHADOWS:+, shadows $SHADOWS}${NODRAW:+, nothing drawn}${EXTRAS:+,$EXTRAS}"
  RUN="$OUT"
  [ -n "$DQ8_BENCH_THREADS" ] && RUN="$OUT/$RUNINDEX-threads-$THREADS${SKIP:+-skip-$SKIP}${PIN:+-pin-$PIN}${NICE:+-nice$NICE}${AUDIO:+-audio}${NOCACHE:+-nocache}${PLACE:+-$PLACE}${STATE:+-state-$STATE${SAVE:+-save}}${GPU:+-gpu}${SCALE:+-scale$SCALE}${GEO:+-geo}${SHADOWS:+-shadows-$SHADOWS}${NODRAW:+-nodraw}"
  mkdir -p "$RUN/shots"
  export DQ8_GS_THREADS="$THREADS"
  if [ -n "$SKIP" ]; then export PS2X_FRAMESKIP="$SKIP"; else unset PS2X_FRAMESKIP; fi
  if [ -n "$PIN" ]; then export PS2X_GAME_CPU="$PIN"; else unset PS2X_GAME_CPU; fi
  if [ -n "$NICE" ]; then export PS2X_GAME_NICE="$NICE"; else unset PS2X_GAME_NICE; fi
  # "audio": keep what the game played as raw 48 kHz stereo s16 (audio.raw).
  if [ -n "$AUDIO" ]; then export PS2X_AUDIO_DUMP="$RUN/audio.raw"; else unset PS2X_AUDIO_DUMP; fi
  if [ -n "$NOCACHE" ]; then export PS2X_IOP_QUERY_RPC=""; else unset PS2X_IOP_QUERY_RPC; fi
  if [ -n "$GEO" ]; then export PS2X_GEOMETRY_THREAD=1; else unset PS2X_GEOMETRY_THREAD; fi
  if [ -n "$SHADOWS" ]; then export DQ8_SHADOWS="$SHADOWS"; else unset DQ8_SHADOWS; fi
  export DQ8_SKIP_MOVIES=1
  unset DQ8_PERF_STAGES
  STATEARG=""
  SAVEARG=""
  if [ -n "$STATE" ]; then
    # The game's clock goes on from the state's, so the .conf counts the same
    # vsyncs as a run that started with the console.
    STATES="bench/states"
    NEEDS=" and $STATE.conf with FROM and TO"
    FROM=""; TO=""; PRESSES=""; STAGES=""
    if [ -n "$SLOT" ]; then
      # "+N": vsyncs since the state, after a second to settle.
      STATES="states"
      NEEDS=""
      FROM="+50"; TO="+250"
    fi
    STATEFILE="$GAMEDIR/$STATES/$STATE"
    if [ -f "$STATEFILE.sav" ] && [ -f "$STATEFILE.conf" ]; then . "$STATEFILE.conf"; fi
    if [ ! -f "$STATEFILE.sav" ] || [ -z "$FROM" ] || [ -z "$TO" ]; then
      echo "Skipped $VARIANT: it needs $STATES/$STATE.sav$NEEDS."
      SUMMARY="$SUMMARY
== $LABEL
skipped: no $STATES/$STATE.sav$NEEDS"
      continue
    fi
    STATEARG="$STATEFILE.sav"
    if [ -n "$SAVE" ]; then
      rm -f "$GAMEDIR/bench/states/console.sav"
      SAVEARG="$FROM:$GAMEDIR/bench/states/console.sav"
    fi
    export DQ8_PAD_SCRIPT="$PRESSES"
    export DQ8_GS_DRAW_FROM_VSYNC=0 DQ8_MEASURE_FROM_VSYNC="$FROM" DQ8_EXIT_AT_VSYNC="${DQ8_BENCH_TO:-$TO}"
    [ -n "$STAGES" ] && export DQ8_PERF_STAGES="$STAGES"
  elif [ "$RUNSCENE" = boot ]; then
    # Nobody touches the console: logos, the whole opening movie and the
    # title screen, all drawn.
    export DQ8_PAD_SCRIPT="" DQ8_SKIP_MOVIES=0
    export DQ8_GS_DRAW_FROM_VSYNC=0 DQ8_MEASURE_FROM_VSYNC=400 DQ8_EXIT_AT_VSYNC=2860
    export DQ8_PERF_STAGES="logos=400-1100,movie=1200-2300,title=2350-2850"
  elif [ "$RUNSCENE" = menu ]; then
    # Start at the title, Continue, card slot 1, and stay in the list of
    # adventure logs.
    export DQ8_PAD_SCRIPT="320 CROSS 6; 400 CROSS 6; 480 CROSS 6; 560 CROSS 6; 640 CROSS 6; 720 CROSS 6; 800 CROSS 6; 1000 START 6; 1300 CROSS 6; 1500 CROSS 6; 1700 CROSS 6"
    export DQ8_GS_DRAW_FROM_VSYNC=0 DQ8_MEASURE_FROM_VSYNC=1800 DQ8_EXIT_AT_VSYNC=2560
    export DQ8_PERF_STAGES="menu=1800-2550"
  elif [ "$RUNSCENE" = ingame ]; then
    # "ingame": the same log, then CROSS every 100 frames through the rest of
    # the prologue until the mouse in the forest, the first heavy 3D scene.
    # Nothing is drawn until just before it, so the way there only costs
    # the game logic; 200 frames are measured (slow devices take minutes).
    PRESSES=""
    F=3500
    while [ "$F" -le 6000 ]; do PRESSES="$PRESSES; $F CROSS 6"; F=$((F + 100)); done
    export DQ8_PAD_SCRIPT="$PROLOGUE_PRESSES$PRESSES"
    export DQ8_GS_DRAW_FROM_VSYNC=5700 DQ8_MEASURE_FROM_VSYNC=5800 DQ8_EXIT_AT_VSYNC=6000
  elif [ "$RUNSCENE" = prologue ]; then
    export DQ8_PAD_SCRIPT="$PROLOGUE_PRESSES"
    export DQ8_GS_DRAW_FROM_VSYNC=2150 DQ8_MEASURE_FROM_VSYNC=2200 DQ8_EXIT_AT_VSYNC=3400
  fi
  export DQ8_PERF_LOG="$RUN/perf.log" DQ8_PERF_INTERVAL=10
  export DQ8_PROFILE="$RUN/profile.txt"
  # The wall-clock cap only matters on a device too slow to finish in 15 minutes.
  export DQ8_EXIT_AFTER=900
  export DQ8_GFX_SCREENSHOT_DIR="$RUN/shots" DQ8_GFX_SCREENSHOT_EVERY=300
  # A state's stretch is short: take pictures inside it too. Each one holds up
  # the window for a moment: DQ8_BENCH_SHOT_EVERY to take fewer.
  [ -n "$STATE" ] && DQ8_GFX_SCREENSHOT_EVERY="${DQ8_BENCH_SHOT_EVERY:-100}"
  # "nodraw": no draw ever reaches the renderer (the screen stays black).
  [ -n "$NODRAW" ] && export DQ8_GS_DRAW_FROM_VSYNC=100000000
  # Every run starts from the same copy of the memory card.
  if [ -n "$CARD" ] && [ "$OUT" != "$KEEP" ] && [ ! -d "$WORK/card" ]; then
    cp -r "$CARD" "$WORK/card" && CARD="$WORK/card"
  fi
  rm -rf "$WORK/mc0"
  mkdir -p "$WORK/mc0"
  [ -n "$CARD" ] && cp -r "$CARD/." "$WORK/mc0/"

  echo "Benchmark ($SCENE, $LABEL) running; it quits by itself. Results: $KEEP"
  # "gpu": the build with the GPU renderer (SDL3 GPU on Vulkan), pointed at
  # the PowerVR driver through our own loader manifest.
  BIN=./dq8
  GSARG=""
  if [ -n "$GPU" ] && [ -x ./dq8-gpu ]; then
    BIN=./dq8-gpu
    GSARG="--gs=sdlgpu"
    . "$GAMEDIR/gpu-env.sh"
    [ -n "$SCALE" ] && GSARG="$GSARG --scale=$SCALE"
    # The usual screenshots make the GPU renderer compose every frame on the
    # CPU as well; take a picture of what was shown every 8 s instead.
    unset DQ8_GFX_SCREENSHOT_DIR
    # Its frame rate text costs a pass over the whole screen in every frame.
    unset DQ8_SHOW_FPS
    export DQ8_GFX_NATIVE_CAPTURE="$RUN/shots/shown" DQ8_GFX_NATIVE_CAPTURE_SERIES=1
  else
    unset VK_ICD_FILENAMES DQ8_GFX_PIPELINE_DIR DQ8_GFX_NATIVE_CAPTURE DQ8_GFX_NATIVE_CAPTURE_SERIES SDL_VIDEO_DRIVER SDL_OFFSCREEN_VULKAN_DISPLAY \
      SDL_OFFSCREEN_DISPLAY_MODE SDL_VULKAN_WAIT_BEFORE_PRESENT
    export DQ8_SHOW_FPS=1
  fi
  # How long the CPU spent at each clock, before and after.
  cat /sys/devices/system/cpu/cpufreq/policy0/stats/time_in_state > "$RUN/clock-before.txt" 2>/dev/null
  # DQ8_BENCH_PRELOAD: a library to look inside the game with.
  env ${DQ8_BENCH_PRELOAD:+LD_PRELOAD="$DQ8_BENCH_PRELOAD"} $BIN "$GAMEDIR/disc/SLES_539.74" --iso="$ISO" --cd-root="$GAMEDIR/disc" --mc-root="$WORK/mc0" --language=en $GSARG ${STATEARG:+--load-state="$STATEARG"} ${SAVEARG:+--save-state-at="$SAVEARG"} &
  DQ8_PID=$!
  if [ -n "$DQ8_GFX_NATIVE_CAPTURE" ]; then
    ( while kill -0 "$DQ8_PID" 2>/dev/null; do sleep 8; touch "$DQ8_GFX_NATIVE_CAPTURE.trigger"; done ) &
  fi
  # Without memory left the console stops answering until it is switched off.
  # Each second: memory available, the game's own, temperature, written at once
  # (watch.txt). Under DQ8_BENCH_MIN_MB the game is stopped, and
  # the kernel is told to pick the game before anything else.
  echo 900 > "/proc/$DQ8_PID/oom_score_adj" 2>/dev/null
  (
    while kill -0 "$DQ8_PID" 2>/dev/null; do
      # With a swap file (swap.sh), what is still free of it counts too.
      SWAPPED=$(awk '/^SwapTotal/ {t = $2} /^SwapFree/ {print int((t - $2) / 1024)}' /proc/meminfo)
      AVAILABLE=$(awk '/^(MemAvailable|SwapFree)/ {n += $2} END {print int(n / 1024)}' /proc/meminfo)
      RSS=$(awk '/^VmRSS/ {print int($2 / 1024)}' "/proc/$DQ8_PID/status" 2>/dev/null)
      # Then the clock, and how far each cooling measure of the system is on.
      echo "$(date +%T) available ${AVAILABLE} MB, game ${RSS} MB, $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null)" \
           "$(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq /sys/class/thermal/cooling_device*/cur_state 2>/dev/null | tr '\n' ' ') swapped ${SWAPPED} MB"
      # DQ8_BENCH_SYNC=0: leave it to the system, to see what the card costs.
      [ "$OUT" != "$KEEP" ] || [ "${DQ8_BENCH_SYNC:-1}" = 0 ] || sync "$RUN/watch.txt" "$OUT/log.txt" 2>/dev/null || sync
      if [ "${AVAILABLE:-9999}" -lt "${DQ8_BENCH_MIN_MB:-120}" ]; then
        echo "too little memory left: game stopped"
        kill -9 "$DQ8_PID"
      fi
      sleep 1
    done
  ) > "$RUN/watch.txt" 2>&1 &
  # Every 30 s, who holds the memory: the system's own count, the game's, by
  # kind of mapping, its open files, and the graphics driver's where it tells
  # (memory.txt).
  (
    while kill -0 "$DQ8_PID" 2>/dev/null; do
      echo "== $(date +%T)"
      grep -E '^(MemFree|MemAvailable|Buffers|Cached|AnonPages|Slab|SUnreclaim|SwapFree|CmaFree)' /proc/meminfo | tr -s ' \n' '  '; echo
      grep -E '^(pswpin|pswpout|allocstall)' /proc/vmstat | tr '\n' ' '; echo
      grep -E '^(VmSize|VmRSS|VmData|Threads)' "/proc/$DQ8_PID/status" 2>/dev/null | tr -s ' \t\n' '  '; echo
      echo "open files: $(ls "/proc/$DQ8_PID/fd" 2>/dev/null | wc -l)"
      awk '/^[0-9a-f]+-/ {name = $6 == "" ? "anonymous" : $6}
           /^Rss:/ {rss[name] += $2; n[name]++}
           END {for (k in rss) if (rss[k] > 500) print rss[k] " kB in " n[k] " " k}' "/proc/$DQ8_PID/smaps" 2>/dev/null | sort -rn | head -n 12
      for f in /sys/kernel/debug/pvr/driver_stats /sys/kernel/debug/pvr/proc_stats/process_stats /proc/pvr/driver_stats /proc/pvr/proc_stats/process_stats; do
        [ -r "$f" ] && echo "-- $f" && cat "$f"
      done
      sleep 30
    done
  ) > "$RUN/memory.txt" 2>&1 &
  # After 4 s and then every 30, per thread: CPU time, time spent waiting for
  # a CPU, and how often it slept by itself or was pushed off (sched.txt).
  (
    REST=4
    while kill -0 "$DQ8_PID" 2>/dev/null; do
      sleep "$REST"; REST=30
      echo "== $(date +%T)"
      for t in /proc/"$DQ8_PID"/task/*; do
        echo "$(cat "$t/comm" 2>/dev/null) schedstat=$(cat "$t/schedstat" 2>/dev/null)" \
             "$(grep -E '^(voluntary|nonvoluntary)_ctxt_switches' "$t/status" 2>/dev/null | tr -s '\t\n' '  ')"
      done
    done
  ) > "$RUN/sched.txt" 2>&1 &
  wait "$DQ8_PID"
  EXITCODE=$?
  cat /sys/devices/system/cpu/cpufreq/policy0/stats/time_in_state > "$RUN/clock-after.txt" 2>/dev/null
  echo "dq8 with $LABEL: exit code $EXITCODE"
  # A state of another disc or an older version is refused before starting.
  REFUSED=""
  SAVELOG=""
  # How long loading and saving took.
  [ -n "$STATE" ] && sleep 1 && SAVELOG="
$(grep -a "\[save\]" "$OUT/log.txt" | tail -n $((1 + ${SAVE:-0})) | cut -c1-200)"
  [ -n "$STATE" ] && [ "$EXITCODE" != 0 ] && REFUSED="
failed with exit code $EXITCODE, see log.txt"
  SUMMARY="$SUMMARY
== $LABEL$REFUSED$SAVELOG
$(grep -E "RESULT|STAGE" "$RUN/perf.log")
$(grep "cpu:" "$RUN/perf.log" | tail -n 3)
$(grep "geometry thread:" "$RUN/perf.log" | tail -n 1)"
done
{
  echo "Package: $VERSION"
  date
  for p in /sys/devices/system/cpu/cpufreq/policy*; do
    echo "cpu $(cat "$p/scaling_governor" 2>/dev/null), up to $(cat "$p/scaling_max_freq" 2>/dev/null) kHz"
  done
  echo "scene $SCENE:$SUMMARY"
} | tee "$OUT/resumen.txt"
if [ "$OUT" != "$KEEP" ]; then
  echo "Copying the results to $KEEP"
  cp -r "$OUT" "$KEEP" && rm -rf "$WORK"
fi
cp "$KEEP/resumen.txt" "$GAMEDIR/bench/resumen.txt"
sync
[ -n "$SWAP_FILE" ] && swap_off
[ -n "$QUIT_PID" ] && kill "$QUIT_PID" 2>/dev/null
pm_finish
