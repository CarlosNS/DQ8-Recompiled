# Sourced by the launchers before they start dq8-gpu, the build with the GPU
# renderer (SDL3 GPU on Vulkan). Needs GAMEDIR, and DISPLAY_WIDTH/HEIGHT from
# PortMaster.
# Knulli has the PowerVR's Vulkan driver but no manifest for it: ours.
[ -f "$GAMEDIR/vk/img_icd.json" ] && export VK_ICD_FILENAMES="$GAMEDIR/vk/img_icd.json"
# The pipelines the game needs, made before it starts, and the driver's
# compiled code for them, kept from one run to the next.
export DQ8_GFX_PIPELINE_DIR="${DQ8_GFX_PIPELINE_DIR:-$GAMEDIR/gpu-pipelines}"
mkdir -p "$DQ8_GFX_PIPELINE_DIR"
export DQ8_GFX_KNOWN_PIPELINES="$GAMEDIR/known-pipelines.txt"
# Knulli has no libgbm, so SDL's KMSDRM driver cannot start: use the
# offscreen driver, whose Vulkan surface our SDL3 patch puts on the
# screen through VK_KHR_display.
if ! ls /usr/lib/libgbm.so* /usr/lib/*/libgbm.so* >/dev/null 2>&1; then
  export SDL_VIDEO_DRIVER=offscreen SDL_OFFSCREEN_VULKAN_DISPLAY=1
  # The swapchain takes the window's size: make the (fullscreen) window
  # the screen's size, and wait for each frame before it goes to the
  # screen (the PowerVR showed frames half drawn).
  export SDL_OFFSCREEN_DISPLAY_MODE="${DISPLAY_WIDTH:-1280}x${DISPLAY_HEIGHT:-720}"
  export SDL_VULKAN_WAIT_BEFORE_PRESENT="${SDL_VULKAN_WAIT_BEFORE_PRESENT:-1}"
  # Pictures go to the screen without queueing behind the next one's drawing.
  export SDL_VULKAN_PRESENT_QUEUE="${SDL_VULKAN_PRESENT_QUEUE:-1}"
fi
# Four threads carry the game. Left to the system they take turns on the same
# core while another sits idle: give each its own, ahead of the rest. An empty
# PS2X_THREADS leaves it to the system. ListCopy works beside the game's. The
# sound goes first: it needs little, and whatever comes late is a crackle.
if [ "$(nproc 2>/dev/null || echo 1)" -ge 4 ]; then
  export PS2X_THREADS="${PS2X_THREADS-GameThread=0/-10,GeometryThread=1/-10,GSWorker=2/-10,GpuSubmit=3/-10,ListCopy=1+2+3/-10,Sound=1+2+3/-15}"
fi
# Room for two pictures' lists, and their GS commands, on the way from one
# thread to the next: none stops for a slow moment of another. And a picture
# that took too long may lean on the next two fields instead of on one.
export PS2X_GEOMETRY_QUEUE_KB="${PS2X_GEOMETRY_QUEUE_KB:-16384}"
export DQ8_GS_QUEUE_MB="${DQ8_GS_QUEUE_MB:-8}"
export PS2X_CATCH_UP_FIELDS="${PS2X_CATCH_UP_FIELDS:-2}"
# Memory for what goes up to the GPU, percent of the usual limit (112 MB).
export DQ8_GFX_UPLOAD_LIMIT="${DQ8_GFX_UPLOAD_LIMIT:-40}"
# Sound through PulseAudio or PipeWire: asked for 88 ms ahead instead of 25,
# they wake up 47 times a second and not 188, a tenth of a core on the Smart
# Pro. PipeWire works in blocks of the largest power of two within a quarter
# of it: 85.4 ms is the least that gives 1024 samples.
export PULSE_LATENCY_MSEC="${PULSE_LATENCY_MSEC:-88}"
# And what the game has made and not played yet: 125 ms instead of 85, for the
# moments when it falls behind.
export PS2X_AUDIO_QUEUE_MS="${PS2X_AUDIO_QUEUE_MS:-125}"
# A line in the log every ten seconds, with the cuts in the sound if there were any.
export PS2X_AUDIO_STATS="${PS2X_AUDIO_STATS:-1}"
# The window's own loop looks for a new picture every 3 ms instead of every 1:
# 0.2 pictures a second more in a town.
export DQ8_PRESENT_IDLE_US="${DQ8_PRESENT_IDLE_US:-3000}"
# Running again what stands still is quicker on the Smart Pro than comparing it.
export PS2_VU_STILL="${PS2_VU_STILL:-0}"
