# Sourced by the launchers before they start dq8-gpu, the build with the GPU
# renderer (SDL3 GPU on Vulkan). Needs GAMEDIR, and DISPLAY_WIDTH/HEIGHT from
# PortMaster.
# Knulli has the PowerVR's Vulkan driver but no manifest for it: ours.
[ -f "$GAMEDIR/vk/img_icd.json" ] && export VK_ICD_FILENAMES="$GAMEDIR/vk/img_icd.json"
# The pipelines the game needs, made before it starts, and the driver's
# compiled code for them, kept from one run to the next.
mkdir -p "$GAMEDIR/gpu-pipelines"
export DQ8_GFX_PIPELINE_DIR="$GAMEDIR/gpu-pipelines"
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
# PS2X_THREADS leaves it to the system. ListCopy works beside the game's.
if [ "$(nproc 2>/dev/null || echo 1)" -ge 4 ]; then
  export PS2X_THREADS="${PS2X_THREADS-GameThread=0/-10,GeometryThread=1/-10,GSWorker=2/-10,GpuSubmit=3/-10,ListCopy=1+2+3/-10}"
fi
