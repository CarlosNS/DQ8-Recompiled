#include <array>
#include <cstring>
// DQ8_LINK_GENERATED enables the game launcher. Without it, the executable
// reports its version so the project can build without a game dump.

#include <cstdio>

#ifndef DQ8_VERSION
#define DQ8_VERSION "0.0.0-dev"
#endif

#if defined(DQ8_LINK_GENERATED)

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <unistd.h>

#include "ps2_runtime.h"
#include "runtime/gs/gs_frame_stats.h"
#include "ThreadPlacement.h"
#include "disc_extract.h"
#include "effects.h"
#include "game_config.h"
#include "game_menu.h"
#include "perf_monitor.h"
#include "memory_guard.h"
#include "save_slots.h"
#include "game_addresses.h"
#include "ps2_recompiled_functions.h"
#include "runtime/ps2_save_state.h"
#include "runtime/ee_scheduler.h"
#include "runtime/ps2_native_iop.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_threaded_backend.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "gfx/gsdump/gs_backend_trace.h"
#include "screen_size.h"
#include "help_pictures.h"
#include "shadows.h"
#include "vu_bounds.h"
#include "../../tools/runtime/render_cadence.h"

#if defined(DQ8_HAS_SDLGPU)
#include "gfx/backends/sdlgpu/sdlgpu_backend.h"
#include "gfx/backends/sdlgpu/sdlgpu_scale.h"
#include "gfx/backends/sdlgpu/sdlgpu_submitter.h"
#include "gfx/backends/sdlgpu/sdlgpu_timing.h"
#include "game_menu_gpu.h"
#include "ui/ui_overlay.h"
#include "../../tools/runtime/gs_fan_probe.h"
#include "runtime/ps2_pad_host.h"

#include <chrono>
#include <utility>

namespace
{
    // Publish input after presenting when SDL owns the window.
    struct SdlGpuPresenter
    {
        dq8::gfx::SdlGpuBackend *backend = nullptr;
        dq8::GpuGameMenu *menu = nullptr; // on a handheld
        std::chrono::steady_clock::time_point pumped{};
    };

    bool pumpSdlGpuPresenter(void *userData)
    {
        auto &[backend, menu, pumped] = *static_cast<SdlGpuPresenter *>(userData);
        // The runtime calls this every millisecond. Asking the system for
        // events and reading the pad that often took a tenth of a core on a
        // handheld, and the game reads its pad once a field, every 20 ms.
        const auto now = std::chrono::steady_clock::now();
        if (now - pumped < std::chrono::milliseconds(8))
            return true;
        pumped = now;
        if (!backend->pumpEvents())
        {
            return false;
        }
        uint32_t held = 0u;
        uint32_t pressed = 0u;
        uint32_t sticks = 0u;
        backend->hostPadState(held, pressed, sticks);
        ps2PadPublishHostState(held, pressed, sticks);
        if (menu)
            menu->update();
        return true;
    }

    // The size the player left the window at, or 4:3 at most of the desktop.
    std::pair<uint32_t, uint32_t> initialWindowSize(const dq8::ui::Settings &settings)
    {
        if (settings.windowWidth >= 320 && settings.windowHeight >= 240)
        {
            return {static_cast<uint32_t>(settings.windowWidth), static_cast<uint32_t>(settings.windowHeight)};
        }
        SDL_Rect usable{0, 0, 1280, 960};
        SDL_GetDisplayUsableBounds(SDL_GetPrimaryDisplay(), &usable);
        const uint32_t height = static_cast<uint32_t>(std::max(448.0f, usable.h * 0.8f));
        return {height * 4u / 3u, height};
    }

    std::unique_ptr<dq8::ui::Overlay> createMenu(PS2Runtime &runtime, dq8::gfx::SdlGpuBackend &backend,
                                                 dq8::ui::Settings settings, const std::string &settingsPath,
                                                 dq8::GameConfig *config, dq8::SaveSlots &slots, bool sound)
    {
        dq8::ui::HostServices host;
        host.version = DQ8_VERSION;
        // --mute keeps the game silent whatever the menu's volume says.
        host.setVolume = [sound](float volume) { ps2_native_iop::setVolume(sound ? volume : 0.0f); };
        // The sound driver runs in step with the audio device, so stopping
        // the device stops the IOP along with the EE's clock.
        host.setPaused = [&runtime](bool paused) {
            runtime.eeScheduler().setHostPaused(paused);
            ps2_native_iop::setPaused(paused);
        };
        host.setSpeed = [&runtime](double speed) { runtime.eeScheduler().setHostSpeed(speed); };
        host.completedRenders = [] {
            return dq8::diagnostics::RenderCadenceProbe::instance().publishedCompletedRoutines();
        };
        host.guestFrame = [] { return ps2PadCurrentGuestFrame(); };
        host.readSlot = [&slots](int index) {
            dq8::SaveSlots::Slot slot = slots.read(index);
            return dq8::ui::SlotView{slot.used, slot.loadable, std::move(slot.date), std::move(slot.played),
                                     std::move(slot.picture.rgba)};
        };
        host.saveSlot = [&slots](int index, const uint8_t *rgba, int width, int height) {
            slots.save(index, dq8::SlotPicture::from(rgba, width, height));
        };
        host.loadSlot = [&slots](int index) { return slots.load(index); };
        host.slotOutcome = [&slots]() -> const char * {
            const auto outcome = slots.takeOutcome();
            if (!outcome)
                return nullptr;
            return *outcome == dq8::SaveSlots::Outcome::Saved ? "Game saved"
                   : *outcome == dq8::SaveSlots::Outcome::NotNow
                       ? "The game cannot be saved here (during a video, for example)"
                       : "The game could not be saved";
        };
        if (config)
        {
            host.saveGameSetting = [config](const char *key, const std::string &value) {
                config->set(key, value);
                config->save();
            };
        }
        if (dq8::shadowOptionKnown())
        {
            host.setShadows = [](dq8::ui::Shadows shadows) {
                dq8::setShadowMode(dq8::shadowModeOf(dq8::ui::shadowsName(shadows)));
            };
        }
        auto menu = std::make_unique<dq8::ui::Overlay>(backend, std::move(settings), settingsPath, std::move(host));
        std::string error;
        if (!menu->initialize(backend.window(), backend.windowTextureFormat(), error))
        {
            std::fprintf(stderr, "[dq8] in-game menu unavailable: %s\n", error.c_str());
            return nullptr;
        }
        menu->applySettings();
        backend.setOverlay(menu.get());
        return menu;
    }
}
#endif

#if defined(DQ8_LINK_OVERLAYS)
#include "overlay/overlay_manager.h"
#endif

namespace
{
    // Redirect the retail no-op wrappers to the surviving guest printf.
    // This matches the PCSX2 trace patch and preserves guest formatting.
    using dq8::addr::kDebugPrintfWrapper;
    using dq8::addr::kBattleLogWrapper;

    // The ELF header points at a scratchpad-address table at 0x00100008.
    // Start at the first executable instruction, crt0_start, instead.
    using dq8::addr::kDefaultEntryPoint;
}


#if defined(DQ8_GAME_PAL)
// --trace-printf diagnostics for the PAL disc: newlib's __assert and kill()
// (abort) print where the guest died, and DQ8_TRACE_HEAP logs sbrk and large
// operator new calls. The retail build sends all of this to a stderr nobody reads.
void ps2___assert_0012d4d8_0x12d4d8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void kill_00116ff8_0x116ff8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void sbrk_00116f20_0x116f20(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void FUN_00100860_0x100860(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

namespace
{
    const char *guestString(uint8_t *rdram, uint32_t address)
    {
        return address ? reinterpret_cast<const char *>(rdram + (address & 0x01FFFFFFu)) : "(null)";
    }
    // kill(pid, sig) is how the retail abort()/raise() end the game. Print a
    // heuristic guest backtrace: stack words that are return addresses (the
    // word two instructions back is a jal).
    void tracedKill(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t sp = getRegU32(ctx, 29);
        std::fprintf(stderr, "[dq8] guest kill(pid=%u, sig=%u) ra=0x%08X sp=0x%08X; stack return addresses:",
                     getRegU32(ctx, 4), getRegU32(ctx, 5), getRegU32(ctx, 31), sp);
        for (uint32_t a = sp; a < sp + 0x800u; a += 4)
        {
            uint32_t v; std::memcpy(&v, rdram + (a & 0x01FFFFFCu), 4);
            if (v < 0x00100008u || v >= 0x00486C80u || (v & 3u)) continue;
            uint32_t insn; std::memcpy(&insn, rdram + ((v - 8u) & 0x01FFFFFCu), 4);
            if ((insn >> 26) == 3u || (insn & 0xFC1F07FFu) == 0x00000009u)
                std::fprintf(stderr, " %08X@+%X", v, a - sp);
        }
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
        kill_00116ff8_0x116ff8(rdram, ctx, runtime);
    }
    void tracedSbrk(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        uint32_t cur; std::memcpy(&cur, rdram + 0x0039D174u, 4);
        const uint32_t incr = getRegU32(ctx, 4), ra = getRegU32(ctx, 31);
        sbrk_00116f20_0x116f20(rdram, ctx, runtime);
        std::fprintf(stderr, "[dq8] sbrk(0x%X) brk=0x%08X -> 0x%08X (ra=0x%08X)\n", incr, cur, getRegU32(ctx, 2), ra);
    }
    void tracedNew(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t size = getRegU32(ctx, 4), ra = getRegU32(ctx, 31);
        if (size >= 0x100000u) std::fprintf(stderr, "[dq8] operator new(0x%X) ra=0x%08X\n", size, ra);
        FUN_00100860_0x100860(rdram, ctx, runtime);
    }
    void tracedAssert(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        std::fprintf(stderr, "[dq8] guest assert: %s:%u: %s (ra=0x%08X)\n",
                     guestString(rdram, getRegU32(ctx, 4)), getRegU32(ctx, 5),
                     guestString(rdram, getRegU32(ctx, 6)), getRegU32(ctx, 31));
        std::fflush(stderr);
        ps2___assert_0012d4d8_0x12d4d8(rdram, ctx, runtime);
    }
}
#endif

// A state is loaded as a process starts, so to load one from the menu the game
// starts again, by the same name: launchers watch for it. The start menu leads
// to the game, and back, in the same way.
[[noreturn]] static void restartFrom(const dq8::SaveSlots::Start &start, std::vector<std::string> arguments,
                                     const std::vector<std::string> &environment)
{
    dq8::perf::finish();
    std::erase_if(arguments, [](const std::string &argument) {
        return argument.starts_with("--load-state=") || argument.starts_with("--save-state-at=") ||
               argument == "--start-menu";
    });
    if (!start.state.empty())
        arguments.push_back("--load-state=" + start.state);
    if (start.menu)
        arguments.push_back("--start-menu");
    std::_Exit(dq8::startAgain(arguments, environment));
}

int main(int argc, char **argv)
{
#ifdef __GLIBC__
    // Left alone, the C library raises both to 32 and 64 MB as soon as a block
    // of that size is freed, and keeps what each thread needed at its peak.
    mallopt(M_MMAP_THRESHOLD, 4 * 1024 * 1024);
    mallopt(M_TRIM_THRESHOLD, 8 * 1024 * 1024);
#endif
    // As this process got it, without what the settings add on the way.
    std::vector<std::string> environment;
    for (char **variable = environ; *variable != nullptr; ++variable)
        environment.emplace_back(*variable);
    std::string elfPath;
    std::string isoPath;
    std::string cdRoot;
    std::string mcRoot;
    uint32_t entryPoint = kDefaultEntryPoint;
    bool tracePrintf = false;
    bool sound = true;
    ThreadPlacement::applyGroup();
    std::string rasterBackend = "sw";
    std::string configPath;
    uint32_t resolutionPercent = 0u; // 0: the menu's saved setting
    std::string statePath;
    std::string statesFolder;
    bool startMenu = false;

    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg.rfind("--entry=", 0) == 0)
        {
            entryPoint = static_cast<uint32_t>(std::strtoul(arg.c_str() + 8, nullptr, 0));
        }
        else if (arg == "--trace-printf")
        {
            tracePrintf = true;
        }
        else if (arg == "--mute")
        {
            sound = false;
        }
        else if (arg.rfind("--gs=", 0) == 0)
        {
            rasterBackend = arg.substr(5);
        }
        else if (arg.rfind("--scale=", 0) == 0)
        {
            resolutionPercent = static_cast<uint32_t>(std::strtod(arg.c_str() + 8, nullptr) * 100.0 + 0.5);
        }
        else if (arg.rfind("--iso=", 0) == 0)
        {
            isoPath = arg.substr(6);
        }
        else if (arg.rfind("--language=", 0) == 0)
        {
            // Console language read by the PAL disc (en, fr, es, de, it).
            setenv("PS2X_LANGUAGE", arg.c_str() + 11, 1);
        }
        else if (arg.rfind("--config=", 0) == 0)
        {
            configPath = arg.substr(9);
        }
        else if (arg.rfind("--cd-root=", 0) == 0)
        {
            cdRoot = arg.substr(10);
        }
        else if (arg.rfind("--mc-root=", 0) == 0)
        {
            mcRoot = arg.substr(10);
        }
        else if (arg.rfind("--load-state=", 0) == 0)
        {
            statePath = arg.substr(13);
        }
        else if (arg.rfind("--states=", 0) == 0)
        {
            statesFolder = arg.substr(9);
        }
        else if (arg == "--start-menu")
        {
            startMenu = true;
        }
        else if (arg.rfind("--save-state-at=", 0) == 0)
        {
            const std::string value = arg.substr(16);
            const size_t colon = value.find(':');
            if (colon == 0u || colon == std::string::npos || colon + 1u == value.size() ||
                value.find_first_not_of("0123456789") != colon)
            {
                std::fprintf(stderr, "[dq8] %s: expected --save-state-at=VBLANK:FILE\n", arg.c_str());
                return 1;
            }
            ps2x::save::requestAtVSync(std::strtoull(value.c_str(), nullptr, 10), value.substr(colon + 1u));
        }
        else if (arg.rfind("--extract-boot-files=", 0) == 0)
        {
            // Prepares a cdrom0: directory for running from the disc image.
            return dq8::extractBootFiles(isoPath, arg.substr(21));
        }
        else if (arg == "-h" || arg == "--help")
        {
            std::printf("usage: dq8 <path-to-%s> [options]\n", dq8::addr::kGameVersion);
            std::printf(""
                        "  --entry=0xADDR   override the start PC (default 0x%08X = crt0_start)\n"
                        "  --iso=PATH       disc image for sector reads, including HD6 archives\n"
                        "  --cd-root=DIR    cdrom0: directory (default: the ELF's directory)\n"
                        "  --mc-root=DIR    memory card directory (default: mc0 next to the ELF)\n"
                        "  --extract-boot-files=DIR\n"
                        "                   with --iso before it: copy the files opened by name\n"
                        "                   (ELF, modules, overlays) out of the image into DIR, then exit\n"
                        "  --save-state-at=VBLANK:FILE\n"
                        "                   save the whole console to FILE when the game's time reaches\n"
                        "                   that vertical blank (50 a second on the PAL disc, 60 on the\n"
                        "                   NTSC-U one); can be given several times\n"
                        "  --load-state=FILE\n"
                        "                   go on from a saved state instead of starting the game\n"
                        "  --states=DIR     where the menu's save slots are kept (default: states, beside\n"
                        "                   the settings file, or the game's ELF without one)\n"
                        "  --start-menu     open on the port's own menu: go on from a saved game, change\n"
                        "                   the settings, or start the game (ignored with --load-state, and\n"
                        "                   by the desktop menu of --gs=sdlgpu)\n"
                        "  --gs=BACKEND     raster backend: sw (default) or sdlgpu\n"
                        "  --scale=N        internal resolution multiplier for --gs=sdlgpu, for this run:\n"
                        "                   1 to 8, or 0.75 or 0.5 for a slow GPU\n"
                        "                   (default: the in-game menu's setting)\n"
                        "  --mute           run the sound driver without playing anything\n"
                        "  --language=xx    console language: en, fr, es, de, it (PAL disc)\n"
                        "  --config=FILE    settings file of the built-in window's menu (Select + Y or F1)\n"
                        "  --trace-printf   restore retail debug logging through the guest formatter\n"
                        "                   Set PS2X_DECI2_LOG_LIMIT=0 to remove the log limit.\n",
                        kDefaultEntryPoint);
            return 0;
        }
        else if (elfPath.empty())
        {
            elfPath = arg;
        }
    }

    if (elfPath.empty())
    {
        std::fprintf(stderr,
                     "DQ8Recomp %s\n"
                     "usage: dq8 <path-to-%s> [--entry=0xADDR]\n",
                     DQ8_VERSION, dq8::addr::kGameVersion);
        return 1;
    }

    std::printf("DQ8Recomp %s -- loading %s, entry 0x%08X\n",
               DQ8_VERSION, elfPath.c_str(), entryPoint);

    // Declared before the runtime, whose window writes it back as it closes.
    dq8::GameConfig gameConfig(configPath);
    dq8::applyGameConfig(gameConfig);

    if (statesFolder.empty())
        statesFolder = (std::filesystem::path(configPath.empty() ? elfPath : configPath).parent_path() / "states").string();

#if defined(DQ8_GAME_PAL)
    // The PAL disc renders 512x512 for a TV to stretch to 4:3; show it that way
    // unless the caller chose another aspect. Without one, the software window
    // follows the game's Screen Size option instead (16:9 for Wide Screen).
    const bool fixedDisplayAspect = std::getenv("PS2X_DISPLAY_ASPECT") != nullptr;
    setenv("PS2X_DISPLAY_ASPECT", "1.3333", 0);
    // SLES-53974 is the PAL release: 50 Hz vblank, so the game, its 25 fps
    // movies and CD streams run at their own pace. PS2X_VIDEO_MODE=NTSC
    // brings back 60 Hz.
    setenv("PS2X_VIDEO_MODE", "PAL", 0);
#endif
    // The music streamer polls libsdr's sceSdBlockTransStatus (sdr RPC 0x8100)
    // thousands of times a second; it only reads SPU2 state, so the native IOP
    // answers repeats from a cache until IOP time or state moves.
    setenv("PS2X_IOP_QUERY_RPC", "80000701:8100", 0);
    // A cached answer means nothing changed since the last poll: space those
    // polls out (the music thread asks ~120 times a frame, each one a round of
    // thread switches). Replies with news keep the normal 150 us latency.
    setenv("PS2X_IOP_QUERY_LATENCY_US", "600", 0);
    // PS2X_GAME_CPU: keep every thread created from here on (window, audio,
    // perf monitor, raster workers) off the game thread's CPU.
    ThreadPlacement::apply(ThreadPlacement::Role::Other);
    if (dq8::addr::kGuestHeapHardLimit != 0u)
        PS2Runtime::setGuestHeapHardLimit(dq8::addr::kGuestHeapHardLimit);
    PS2Runtime runtime;
    // For ending the process with the graphics driver still open.
    std::function<void()> settleGraphics;
    dq8::SaveSlots slots(runtime, statesFolder, [&](const dq8::SaveSlots::Start &start) {
        if (settleGraphics)
            settleGraphics();
        restartFrom(start, std::vector<std::string>(argv, argv + argc), environment);
    });

#if defined(DQ8_HAS_SDLGPU)
    // Built before initialize(), because that is where the runtime would open
    // its own window: with a presenter installed it opens none, and raylib is
    // never initialised at all.
    std::unique_ptr<dq8::gfx::SdlGpuBackend> sdlBackend;
    // Declared after the runtime, so it goes before the backend it draws with.
    std::unique_ptr<dq8::ui::Overlay> menu;
    std::unique_ptr<dq8::GpuGameMenu> handheldMenu;
    SdlGpuPresenter presenter;
    std::string backendError;
    if (rasterBackend == "sdlgpu")
    {
        sdlBackend = dq8::gfx::createSdlGpuBackend(backendError);
        if (!sdlBackend)
        {
            // Said now as well: if the software fallback cannot open a
            // window either, the process ends before the later message.
            std::fprintf(stderr, "[dq8] --gs=sdlgpu: %s\n", backendError.c_str());
        }
        if (sdlBackend)
        {
            settleGraphics = [backend = sdlBackend.get()] { backend->settleForExit(); };
            dq8::perf::setBeforeExit(settleGraphics);
            dq8::ui::Settings settings;
            const std::string settingsPath = dq8::ui::defaultSettingsPath();
            if (!dq8::ui::loadSettings(settingsPath, settings))
            {
                std::fprintf(stderr, "[dq8] could not read %s; using default settings\n", settingsPath.c_str());
            }
            // dq8.conf, where the software renderer's menu can set it too.
            if (const int percent = gameConfig.getInt("gpu_scale", 0); percent > 0)
                settings.resolutionPercent = dq8::gfx::GsScale::fromPercent(static_cast<uint32_t>(percent)).percent();
            dq8::ui::parseShadows(gameConfig.get("shadows"), settings.shadows);
            // --scale is for this run; the saved setting stays as it was.
            sdlBackend->setResolutionPercent(resolutionPercent != 0u ? resolutionPercent : settings.resolutionPercent);
            const auto [width, height] = initialWindowSize(settings);
            std::string windowError;
            // Allow renderer comparisons using the runtime's presenter.
            const char *noWindow = std::getenv("DQ8_GFX_NO_WINDOW");
            if (noWindow != nullptr && *noWindow != '\0')
            {
                std::printf("[dq8] DQ8_GFX_NO_WINDOW: presenting through the runtime\n");
            }
            else if (!sdlBackend->openWindow("DQ8Recomp", width, height, windowError))
            {
                std::fprintf(stderr,
                             "[dq8] could not open a window (%s); presenting through "
                             "the runtime instead\n",
                             windowError.c_str());
            }
            else
            {
                presenter.backend = sdlBackend.get();
                runtime.setExternalPresenter(&pumpSdlGpuPresenter, &presenter);
                // Where the game has the whole screen, as the launchers of
                // handhelds say: the menu the software renderer has there too.
                const char *full = std::getenv("PS2X_FULLSCREEN");
                if (full && full[0] == '1')
                {
                    std::string menuError;
                    handheldMenu = dq8::createGpuGameMenu(runtime, *sdlBackend, gameConfig, slots, sound,
                                                          startMenu && statePath.empty(), menuError);
                    if (!handheldMenu)
                        std::fprintf(stderr, "[dq8] in-game menu unavailable: %s\n", menuError.c_str());
                    presenter.menu = handheldMenu.get();
                    sdlBackend->setOverlay(handheldMenu.get());
                }
                else
                {
                    menu = createMenu(runtime, *sdlBackend, std::move(settings), settingsPath,
                                      configPath.empty() ? nullptr : &gameConfig, slots, sound);
                }
            }
        }
    }
    auto *sdlWindowBackend = sdlBackend.get();
#endif

    // The software renderer's window; another presenter brings its own menu.
    if (!runtime.hasExternalPresenter())
        dq8::installGameMenu(runtime, gameConfig, slots, sound, startMenu && statePath.empty());

    if (!runtime.initialize("DQ8Recomp"))
    {
        std::fprintf(stderr, "[dq8] PS2Runtime::initialize() failed\n");
        return 1;
    }

    // The sound drivers from the disc run unmodified on an emulated IOP, and
    // the game's libsdr and Sound Kit reach them over SIF. Audio output starts
    // when sceSifLoadModule loads the first of them.
    ps2_native_iop::setModules(runtime, {"LIBSD.IRX", "SDRDRV.IRX", "MODHSYN.IRX", "MODMIDI.IRX",
                                         "MODMSIN.IRX", "SKSOUND.IRX", "SKHSYNTH.IRX", "SKMIDI.IRX",
                                         "SKMSIN.IRX", "PCMPLAY.IRX"});
    if (!sound)
        ps2_native_iop::setVolume(0.0f);

    // After initialize(), which is what creates GS local memory and hands it to
    // the default software backend. setRasterBackend flushes and carries local
    // memory across, so swapping here is safe.
    if (rasterBackend == "sdlgpu")
    {
#if defined(DQ8_HAS_SDLGPU)
        if (!sdlBackend)
        {
            std::fprintf(stderr,
                         "[dq8] --gs=sdlgpu: %s\n"
                         "[dq8] falling back to the software rasteriser\n",
                         backendError.c_str());
        }
        else
        {
            std::printf("[dq8] GS backend: sdlgpu (%s), video %s, internal scale %u%%, %s\n",
                        sdlBackend->driverName().c_str(),
                        sdlBackend->videoDriverName().c_str(),
                        sdlBackend->resolutionPercent(),
                        sdlBackend->hasWindow()
                            ? "presenting natively (raylib not initialised)"
                            : "presenting through the runtime");
            std::unique_ptr<GSRasterBackend> backend = std::move(sdlBackend);
            if (const char *worker = std::getenv("DQ8_GS_WORKER"); !worker || std::string(worker) != "0") {
                // 4 MiB of queued GS work. A deeper queue lets the GPU fall a
                // quarter second behind in heavy scenes, and the window then
                // shows a third of the frames. DQ8_GS_QUEUE_MB overrides it.
                backend = std::make_unique<GSThreadedBackend>(std::move(backend), [] {
                    const char *mib = std::getenv("DQ8_GS_QUEUE_MB");
                    const long value = mib ? std::atol(mib) : 0;
                    return static_cast<size_t>(value > 0 ? value : 4) * 1024u * 1024u;
                }());
                std::printf("[dq8] ordered GS worker enabled\n");
            }
            if (const char *trace = std::getenv("DQ8_GS_TRACE")) {
                const char *start = std::getenv("DQ8_GS_TRACE_START");
                const char *trigger = std::getenv("DQ8_GS_TRACE_TRIGGER");
                backend = std::make_unique<dq8::gfx::GsTraceBackend>(
                    std::move(backend), trace, start ? std::strtoul(start, nullptr, 10) : 7550u,
                    4u, trigger ? trigger : "");
            }
            runtime.gs().setRasterBackend(dq8::diagnostics::wrapGsFanProbe(
                std::move(backend), runtime.memory().getRDRAM(), PS2_RAM_SIZE));
        }
#else
        std::fprintf(stderr,
                     "[dq8] --gs=sdlgpu: this build has no SDL GPU backend "
                     "(SDL3 was not found at configure time)\n");
        return 1;
#endif
    }
    else if (rasterBackend != "sw")
    {
        std::fprintf(stderr, "[dq8] --gs=%s: expected sw or sdlgpu\n", rasterBackend.c_str());
        return 1;
    }
    else
    {
        // The software rasteriser can run on its own thread, overlapping the
        // EE (opt-in: reads of GS memory then wait for the queue to drain),
        // and its command stream can be recorded for offline replay with
        // dq8-gs-trace-replay (DQ8_GS_TRACE=FILE, from presentation
        // DQ8_GS_TRACE_START for DQ8_GS_TRACE_FRAMES frames).
        const char *worker = std::getenv("DQ8_GS_WORKER");
        const char *trace = std::getenv("DQ8_GS_TRACE");
        if ((worker && std::string(worker) == "1") || trace)
        {
            std::unique_ptr<GSRasterBackend> backend = std::make_unique<GSCpuBackend>();
            if (trace)
            {
                const char *start = std::getenv("DQ8_GS_TRACE_START");
                const char *frames = std::getenv("DQ8_GS_TRACE_FRAMES");
                const char *trigger = std::getenv("DQ8_GS_TRACE_TRIGGER");
                backend = std::make_unique<dq8::gfx::GsTraceBackend>(
                    std::move(backend), trace, start ? std::strtoul(start, nullptr, 10) : 7550u,
                    frames ? std::strtoul(frames, nullptr, 10) : 4u, trigger ? trigger : "");
            }
            if (worker && std::string(worker) == "1")
            {
                backend = std::make_unique<GSThreadedBackend>(std::move(backend), [] {
                    const char *mib = std::getenv("DQ8_GS_QUEUE_MB");
                    const long value = mib ? std::atol(mib) : 0;
                    return static_cast<size_t>(value > 0 ? value : 4) * 1024u * 1024u;
                }());
                std::printf("[dq8] software GS on its own thread\n");
            }
            runtime.gs().setRasterBackend(std::move(backend));
        }
    }

    if (!runtime.loadELF(elfPath))
    {
        std::fprintf(stderr, "[dq8] PS2Runtime::loadELF(%s) failed\n", elfPath.c_str());
        return 1;
    }

    // Both of these must come after loadELF(): it calls
    // configureIoPathsFromElf(), which overwrites cdRoot with the ELF's own
    // directory. That default is already correct when the ELF is read straight
    // out of an extracted disc tree, so --cd-root only matters when it is not.
    if (!isoPath.empty() || !cdRoot.empty() || !mcRoot.empty())
    {
        PS2Runtime::IoPaths paths = PS2Runtime::getIoPaths();
        if (!isoPath.empty())
        {
            paths.cdImage = isoPath;
        }
        if (!cdRoot.empty())
        {
            paths.cdRoot = cdRoot;
        }
        if (!mcRoot.empty())
        {
            paths.mcRoot = mcRoot;
        }
        PS2Runtime::setIoPaths(paths);
        std::printf("[dq8] cd root = %s\n", paths.cdRoot.string().c_str());
        if (!paths.cdImage.empty())
        {
            std::printf("[dq8] cd image = %s\n", paths.cdImage.string().c_str());
        }
        if (!mcRoot.empty())
        {
            std::printf("[dq8] memory card = %s\n", paths.mcRoot.string().c_str());
        }
    }

    // Keep the runtime arena above the guest allocator's ceiling to prevent overlap.
    {
        // The guest reserves most available RAM, so keep this arena small.
        constexpr uint32_t kRuntimeArenaBytes = 0x00010000u;
        const uint32_t heapTop = runtime.guestHeapHardLimit();
        const uint32_t guestCeiling = heapTop - kRuntimeArenaBytes;
        runtime.setGuestHeapCeiling(guestCeiling);
        runtime.configureGuestHeap(guestCeiling, heapTop);
        std::printf("[dq8] guest heap ends 0x%08X, runtime arena 0x%08X-0x%08X\n",
                    guestCeiling, guestCeiling, heapTop);
    }

    // loadELF() just set cpu().pc to the raw ELF header entry (see above);
    // override it with crt0_start (or the caller's --entry) before the
    // scheduler starts executing.
    runtime.cpu().pc = entryPoint;

    // DQ8's programs keep there the matrix that takes an object to the screen.
    ps2_vu_static::setStillMatrix(68u);
    if (!std::getenv("DQ8_DISABLE_VU_BOUNDS_FIX") && !dq8::installVuBoundsComparisons(runtime))
        std::fprintf(stderr, "[dq8] VU bounds comparison repair could not be installed\n");

    dq8::installHelpPictures();

    // The menus have set the mode by now; DQ8_SHADOWS is for one run.
    if (dq8::installShadowOption(runtime))
    {
        if (const char *shadows = std::getenv("DQ8_SHADOWS"))
            dq8::setShadowMode(dq8::shadowModeOf(shadows));
    }
    if (dq8::installEffectsOption(runtime))
    {
        if (const char *effects = std::getenv("DQ8_EFFECTS"))
            dq8::setSimpleEffects(std::string(effects) == "simple");
    }

    if (tracePrintf)
    {
        // Must come after loadELF(): it is what populates the function table
        // these addresses are replaced in.
        const bool redirected =
            (kDebugPrintfWrapper == 0u ||
             runtime.replaceFunction(kDebugPrintfWrapper, &FUN_00119508_0x119508)) &&
            runtime.replaceFunction(kBattleLogWrapper, &FUN_00119508_0x119508);
#if defined(DQ8_GAME_PAL)
        runtime.replaceFunction(0x0012D4D8u, &tracedAssert);
        runtime.replaceFunction(0x00116FF8u, &tracedKill);
        if (std::getenv("DQ8_TRACE_HEAP"))
        {
            runtime.replaceFunction(0x00116F20u, &tracedSbrk);
            runtime.replaceFunction(0x00100860u, &tracedNew);
        }
#endif
        if (redirected)
        {
            std::printf("[dq8] debug-printf tracing on: 0x%08X and 0x%08X -> 0x00119508\n",
                        kDebugPrintfWrapper, kBattleLogWrapper);
        }
        else
        {
            std::fprintf(stderr,
                         "[dq8] --trace-printf: replaceFunction failed; are 0x%08X/0x%08X "
                         "in the recompiled function table?\n",
                         kDebugPrintfWrapper, kBattleLogWrapper);
        }
    }

#if defined(DQ8_LINK_OVERLAYS)
    // Arena addresses must dispatch through the currently resident overlay.
    if (!dq8::overlay::install(runtime))
    {
        std::fprintf(stderr, "[dq8] overlay manager failed to install\n");
    }
#endif

    std::printf("[dq8] starting execution at 0x%08X\n", entryPoint);
#if defined(DQ8_HAS_SDLGPU)
    // Both feed the window's menu, so they are installed only with one.
    const bool hasMenu = menu != nullptr || handheldMenu != nullptr;
    if (hasMenu && dq8::installScreenSizeProbe(runtime))
        sdlWindowBackend->setGameWidescreenQuery(&dq8::gameScreenSize);
#else
    const bool hasMenu = false;
#endif
#if defined(DQ8_GAME_PAL)
    // The built-in (software) window: show the frame at 16:9 when the game is
    // set to Wide Screen, which squeezes its 3D for a TV to stretch back out.
    // The NTSC-U disc keeps square pixels unless PS2X_DISPLAY_ASPECT says so.
    if (!fixedDisplayAspect && !runtime.hasExternalPresenter() && dq8::installScreenSizeProbe(runtime))
        runtime.setDisplayAspectQuery([] { return dq8::gameScreenSize() == 1 ? 16.0f / 9.0f : 0.0f; });
#endif
    [[maybe_unused]] const bool renderCounterReady =
        dq8::diagnostics::configureRenderCadenceProbe(runtime, hasMenu);
#if defined(DQ8_HAS_SDLGPU)
    if (renderCounterReady && sdlWindowBackend && sdlWindowBackend->hasWindow())
        sdlWindowBackend->setCompletedRenderCounter([] {
            return dq8::diagnostics::RenderCadenceProbe::instance().publishedCompletedRoutines();
        });
#endif
    // DQ8_HOST_SPEED=0 runs the guest unpaced (as fast as the host can):
    // throughput measurements. Other values scale real time.
    if (const char *speed = std::getenv("DQ8_HOST_SPEED"))
        runtime.eeScheduler().setHostSpeed(std::atof(speed));
    if (!statePath.empty())
    {
        std::string error;
        if (!ps2x::save::loadAtStart(runtime, statePath, error))
        {
            std::fprintf(stderr, "[dq8] could not load %s: %s\n", statePath.c_str(), error.c_str());
            return 1;
        }
    }
    // DQ8_PERF_LOG / DQ8_PROFILE / DQ8_EXIT_AFTER (benchmark runs).
#if defined(DQ8_HAS_SDLGPU)
    if (sdlWindowBackend)
        dq8::perf::setExtraReport([last = std::array<uint64_t, 13>{}, lastPictures = GSPictureStats{}](double seconds) mutable {
            const auto &times = dq8::gfx::gpuSubmissionTimes();
            const std::array<uint64_t, 13> now{times.full.load(), times.fences.load(), times.recording.load(),
                                              times.gpu.load(), times.submitting.load(), times.pictures.load(),
                                              times.room.load(), times.textureBytes.load(),
                                              times.vertexBytes.load(), times.submissions.load(),
                                              times.shown.load(), times.acquiring.load(),
                                              times.showing.load()};
            std::array<double, 13> percent{};
            for (size_t i = 0; i < now.size(); ++i)
                percent[i] = double(now[i] - last[i]) / (1e7 * seconds);
            last = now;
            const GSPictureStats pictures = gsPictureStats();
            const uint64_t shown = std::max<uint64_t>(pictures.shown - lastPictures.shown, 1u);
            char line[600];
            std::snprintf(line, sizeof(line),
                          "GPU: renderer waited %.1f%% (jobs full), %.1f%% (results), %.1f%% (an upload buffer) and %.1f%% "
                          "(a free picture); submitting thread %.1f%% recording, %.1f%% waiting for the GPU, %.1f%% "
                          "submitting; %.0f MB of upload buffers, sending %.0f MB/s of textures and %.0f of vertices in "
                          "%.0f submissions/s; %.1f pictures/s in the window, %.0f ms after their vblank; %.1f/s drawn over "
                          "and %.1f/s left out; window thread %.1f%% waiting for a place and %.1f%% showing",
                          percent[0], percent[1], percent[6], percent[5], percent[2], percent[3], percent[4],
                          double(times.uploadBytes.load()) / (1024.0 * 1024.0), percent[7] * 1e7 / (1024.0 * 1024.0),
                          percent[8] * 1e7 / (1024.0 * 1024.0), percent[9] * 1e7, percent[10] * 1e7,
                          double(pictures.delayNanos - lastPictures.delayNanos) / (1e6 * double(shown)),
                          double(pictures.merged - lastPictures.merged) / seconds,
                          double(pictures.refused - lastPictures.refused) / seconds, percent[11], percent[12]);
            lastPictures = pictures;
            const dq8::gfx::GpuHeldMemory held = dq8::gfx::gpuHeldMemory();
            const auto megabytes = [&](int kind) { return double(held.bytes[kind]) / (1024.0 * 1024.0); };
            char memory[200];
            std::snprintf(memory, sizeof(memory),
                          "\n[perf]   GPU memory asked for: %u textures %.1f MB, %u targets %.1f MB, %u buffers %.1f MB",
                          held.count[held.kTextures], megabytes(held.kTextures), held.count[held.kTargets],
                          megabytes(held.kTargets), held.count[held.kBuffers], megabytes(held.kBuffers));
            return std::string(line) + memory;
        });
#endif
    dq8::perf::start(runtime);
    std::optional<dq8::MemoryGuard> memoryGuard(std::in_place, [&slots] { slots.renew(); });
    runtime.run();
    memoryGuard.reset();
    dq8::perf::finish();

#if defined(DQ8_HAS_SDLGPU)
    if (sdlWindowBackend)
        sdlWindowBackend->setOverlay(nullptr);
    menu.reset();
    if (handheldMenu)
        handheldMenu->close(); // may start the game again
    handheldMenu.reset();
#endif
    slots.restartIfAsked(); // the other menu did it before its window closed
    std::printf("[dq8] PS2Runtime::run() returned\n");
    return 0;
}

#else // !DQ8_LINK_GENERATED

int main(int /*argc*/, char ** /*argv*/)
{
    std::printf("DQ8Recomp %s - runtime stub "
               "(configure with -DDQ8_LINK_GENERATED=ON to link the recompiled game)\n",
               DQ8_VERSION);
    return 0;
}

#endif
