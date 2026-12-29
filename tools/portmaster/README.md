# Dragon Quest VIII on aarch64 handhelds (PortMaster)

The game draws on the CPU (software GS); the GPU only shows the finished
frame, through SDL2 and OpenGL ES 2. That runs on handhelds such as the TrimUI
Smart Pro with Knulli.

The binary is a translation of the game's own code, so it cannot be shipped:
everyone builds it from their own disc.

## Build (Linux or WSL2, x86-64)

1. Tools: `clang`, `lld`, `llvm`, `cmake`, `ninja-build`, `mmdebstrap`, `git`.
2. Sysroot (Ubuntu 22.04 arm64, glibc 2.35) with a static FFmpeg for movies:

       git clone --depth 1 --branch n7.1 https://github.com/FFmpeg/FFmpeg ~/ffmpeg-src
       tools/portmaster/mksysroot.sh ~/dq8-sysroot ~/ffmpeg-src

3. Recompile the game from your disc as for the PC build (`setup.py`), then:

       export DQ8_SYSROOT=~/dq8-sysroot
       cmake --preset linux-arm64-portmaster -DDQ8_GAME_VERSION=SLES_539.74 \
             -DDQ8_LINK_GENERATED=ON -DDQ8_LINK_OVERLAYS=ON
       cmake --build build/linux-arm64-portmaster

4. Package:

       tools/portmaster/package.sh build/linux-arm64-portmaster out es

## A kit for players (Windows and Linux PCs)

The kit is what can be published: a compiler, the translator and the port's own
code already compiled, without anything of the game. Each player drags their disc
image onto it and gets the `ports` folder to copy.

After the build above, with the same toolchain the kit will carry
([llvm-mingw](https://github.com/mstorsjo/llvm-mingw) 20240619, LLVM 18.1.8, whose
clang writes Linux aarch64 programs too: put its `bin` first in `PATH` for the build):

    DQ8_PACKAGE_EMPTY=1 tools/portmaster/package.sh build/linux-arm64-portmaster empty en
    python3 tools/portmaster/kit/make_kit.py \
        --build build/linux-arm64-portmaster --name dq8 \
        --sysroot $DQ8_SYSROOT --toolchain llvm-mingw-linux --recompiler ps2_recomp \
        --recompiler-deps build/ps2recomp-standalone/_deps \
        --license FFmpeg-LGPL-2.1.txt=$HOME/ffmpeg-src/COPYING.LGPLv2.1 \
        --port empty/ports --disc extracted-disc --out dq8-kit-linux

A kit for Windows takes the Windows llvm-mingw, a `ps2_recomp.exe` and, with
`--python`, the `tools` folder of python.org's NuGet package. A second `--build`
and `--name` adds another program made from the same translated files, such as
`dq8-gpu`.

`make_kit.py` reads ninja's record of what each object was compiled from. Those with
anything from the disc in them are left for the player's PC, with their exact
commands; the rest go in compiled. It stops if a piece of the disc's programs shows
up in the kit. `kit.json` keeps the hash of the programs of the original build, so
`build_game.py` can tell whether the player's came out the same.

## Install

Copy `out/ports/*` into the handheld's `ports` folder and your PAL disc image
into `ports/dq8/game/`. The first launch copies about 4 MB of small files out of
the image into `ports/dq8/disc/`; everything else is read from the image.
Saves go to `ports/dq8/disc/mc0/`.

The port opens with a menu of its own: go on from the last state saved, see
the six of them, start from the game's title, the settings, or leave. While the
game runs, Select + Y or the menu key (F1 on a keyboard) pauses it and opens the
settings, with a first page that saves and loads (below) and goes back to the
start menu. The direction pad chooses and changes, the lower or the right button
accepts, the upper one goes back, the left one erases a saved state and L1 and R1
change the page. Both menus show the version, read from `ports/dq8/VERSION`.
The settings are kept in `ports/dq8/dq8.conf`, which can also be edited by hand:

| Key | Values |
| --- | --- |
| `start_menu` | `0` goes straight to the game, without the start menu (only by hand) |
| `language` | `en`, `fr`, `es`, `de`, `it` (at the next start) |
| `volume` | `0` to `100` in tens |
| `show_fps` | `1` shows the frame rate and speed in a corner |
| `aspect` | `auto` (the game's own Normal / Wide Screen option), `4:3`, `16:9`, `stretch` |
| `filter` | `smooth`, `sharp` |
| `integer_scale` | `1` shows whole multiples of the picture only |
| `frameskip` | `0` draws every frame; `auto` leaves one out whenever the game has fallen behind, never two in a row; `1` or `2` always skip that many. The game itself keeps its speed |
| `shadows` | `full`; `simple` leaves their edges hard; `off` is the fastest |
| `effects` | `full`; `simple` leaves out the glow and the blur over the picture, about a third of the graphics chip's work in a battle |
| `gs_threads` | `1` to `3` drawing threads (at the next start) |
| `geometry_thread` | `1` runs the 3D geometry on its own core (at the next start) |
| `renderer` | `cpu`; `gpu` starts `dq8-gpu` instead, when it is there (at the next start; experimental) |
| `gpu_scale` | resolution of the GPU renderer in percent: `100`, `75`, `50` (at once when the GPU renderer is on). Text and menus drawn over the 3D keep all their pixels |

`dq8-gpu` is the same program built with the SDL GPU renderer
(`DQ8_GFX_ENABLE_SDLGPU=ON` and SDL3), stripped and copied next to `dq8`. Its
own menu opens with Select + Y too, and its Display page goes back to `cpu`.

`gpu-env.sh` holds what suits a small handheld and has no place in the menu.
Any of these can be changed there, or for one test in `bench/env.sh` (`env=NAME=VALUE`):

| Variable | What it does |
| --- | --- |
| `PS2X_THREADS` | the core and priority of each thread, as in `GameThread=0/-10`; empty leaves it to the system |
| `PS2X_GEOMETRY_QUEUE_KB`, `DQ8_GS_QUEUE_MB` | room between the game's thread, the geometry's and the renderer's. More hides uneven pictures and costs memory and a little delay |
| `DQ8_GFX_UPLOAD_LIMIT` | percent of the usual limit for the memory that data for the GPU goes up in |
| `PS2X_RENEW_BELOW_MB` | with less memory than this available, the game saves to `states/renew.sav` and starts again from it (some seconds). The graphics driver's memory grows while the game runs, and the system ends the game when none is left. 0: never. Set in `Dragon Quest VIII.sh` |
| `swap.conf` (a file, not a variable) | `SWAP_FILE=/a/file`, prepared with `mkswap` on ext4 or FAT: used only while the game runs (`swap.sh`), it lets the console put its own menu aside |
| `PS2X_MEMORY_LOG` | seconds between the lines of the log that tell how much memory is left |
| `DQ8_GFX_KNOWN_PIPELINES` | the list of pipelines that comes with the game (`known-pipelines.txt`), made before it starts together with those this copy needed later |
| `PS2X_DEPTH_PROBES=0` | the game waits for the GPU when it asks whether something hides the sun, instead of getting the answer of a picture or two before |
| `DQ8_GFX_ALL_TRIANGLES=1` | also sends the triangles that lie between the pixels of the reduced picture, to compare |
| `PS2X_CATCH_UP_FIELDS` | fields (20 ms) the game may fall behind and still make up for |
| `PULSE_LATENCY_MSEC` | how far ahead the sound is handed over (ms). Less brings it closer to the picture and costs processor time |
| `HOTKEY` | the button that ends the game together with Start: `guide`, `back` or `l3`; both of the first two when PortMaster does not say (`dq8-quit`, or gptokeyb without it) |
| `PS2X_LIST_THREAD` | `0` copies the lists of 3D commands on the game's thread, as before |

### Saving anywhere

The first page of the menu in the game keeps everything exactly as it is, in the middle of a
battle or a conversation, in one of six slots, each with a picture. Loading starts the
program again at that point. Nothing can be saved while a movie plays, the
prologue included. The files are `ports/dq8/states/slot1.sav` to `slot6.sav` (up
to about 17 MB each; the `.ppm` beside each is its picture), and `--states=DIR` picks another
folder. They hold the game's memory, so never share them, and an update of the
port can make them useless: keep using the game's own save points too. A slot also
holds what the game had read of the memory card, so after loading an old slot save at a
save point with care.

## Measuring speed

`DQ8 Benchmark` (in the same Ports list) boots without input, measures the
title-screen fly-over (guest vsyncs 1400 to 2300) and quits by itself. Results
land in `ports/dq8/bench/<date-time>/`: the `RESULT` line of `perf.log` is the
score (percent of full speed and frames per second), `device.txt` describes
the device, `shots/` shows what ran. To see where the time went, symbolize the
profile against the unstripped binary of the same build, or a symbol file
exported from it:

    python3 tools/perf/symbolize_profile.py --export-symbols \
        build/linux-arm64-portmaster/src/runtime/dq8 dq8.syms.gz
    python3 tools/perf/symbolize_profile.py profile.txt --symbols dq8.syms.gz

`ports/dq8/bench/env.sh` picks other scenes and settings. With
`DQ8_BENCH_THREADS="2:state=forest 2:gpu:state=battle"` each test starts right at
its scene, from a saved state, instead of playing its way there. A scene is two
files in `ports/dq8/bench/states/`, made once on a PC and copied:

- `forest.sav`, a state saved a little before the stretch to measure:

      dq8 SLES_539.74 --iso=game.iso --save-state-at=5750:forest.sav

  (`DQ8_PAD_SCRIPT="320 CROSS 6; 400 CROSS 6"` presses buttons for you, and
  `--load-state=FILE` goes on from an earlier state.) Nothing can be saved during
  a movie. The renderer and the machine do not matter.
- `forest.conf`, what to measure, in vsyncs since the console was turned on:

      FROM=5800
      TO=6000
      PRESSES="5850 CROSS 6"        # optional
      STAGES="mouse=5800-5900"      # optional, reported on their own

A state holds the game's memory: like the binary, never share it. An update of
the port can make old states useless; the test then says so, and they have to be
saved again.

To measure any place without a PC, save there in a slot of the menu and use
`slot=1` instead of `state=`: `DQ8_BENCH_THREADS="2:slot=1 2:gpu:slot=1"`. It
measures 200 vsyncs, one second after the saved point (`FROM=+50`, `TO=+250`; a `+`
counts from the state), or what `ports/dq8/states/slot1.conf` says.

The same instrumentation works on any Linux build through environment
variables (`src/runtime/perf_monitor.h`).
