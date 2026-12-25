// dq8-quit NAME...: ends the programs with those names when a gamepad's Start
// is pressed together with Guide or Back, what PortMaster's gptokeyb does for
// the other ports. gptokeyb looks at the gamepad every millisecond, which costs 8 %
// of a core on the Smart Pro; this looks 20 times a second. Being a program of
// its own, it also works when the game has stopped answering.
//
// HOTKEY=guide, back or l3 chooses the button, as gptokeyb does.

#include "gfx/backends/sdlgpu/sdlgpu_pad_mapping.h"

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <sys/prctl.h>
#include <unistd.h>

namespace {
constexpr Uint32 kLookEveryMs = 50;
constexpr Uint32 kTimeToEndMs = 3000;

std::vector<pid_t> processesCalled(const std::vector<std::string> &names) {
    std::vector<pid_t> found;
    std::error_code error;
    for (std::filesystem::directory_iterator entry("/proc", error), end; !error && entry != end; entry.increment(error)) {
        const pid_t pid = static_cast<pid_t>(std::strtol(entry->path().filename().c_str(), nullptr, 10));
        std::string called;
        if (pid > 0 && std::getline(std::ifstream(entry->path() / "comm"), called) &&
            std::find(names.begin(), names.end(), called) != names.end())
            found.push_back(pid);
    }
    return found;
}

// False when none of them runs.
bool endProcesses(const std::vector<std::string> &names) {
    const std::vector<pid_t> running = processesCalled(names);
    if (running.empty())
        return false;
    std::printf("[quit] ending the game\n");
    std::fflush(stdout);
    for (const pid_t pid : running)
        kill(pid, SIGTERM);
    for (Uint32 waited = 0; waited < kTimeToEndMs; waited += kLookEveryMs) {
        SDL_Delay(kLookEveryMs);
        if (processesCalled(names).empty())
            return true;
    }
    for (const pid_t pid : processesCalled(names))
        kill(pid, SIGKILL);
    return true;
}

bool isHotkey(Uint8 button) {
    const char *chosen = std::getenv("HOTKEY");
    if (!chosen)
        return button == SDL_GAMEPAD_BUTTON_GUIDE || button == SDL_GAMEPAD_BUTTON_BACK;
    return (button == SDL_GAMEPAD_BUTTON_GUIDE && std::strcmp(chosen, "guide") == 0) ||
           (button == SDL_GAMEPAD_BUTTON_BACK && std::strcmp(chosen, "back") == 0) ||
           (button == SDL_GAMEPAD_BUTTON_LEFT_STICK && std::strcmp(chosen, "l3") == 0);
}
} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: dq8-quit NAME...\n");
        return 2;
    }
    // The kernel keeps 15 characters of a program's name.
    std::vector<std::string> names;
    for (int i = 1; i < argc; ++i)
        names.push_back(std::string(argv[i]).substr(0, 15));
    // Not to outlive the launcher.
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_HIDAPI, "0");
    if (!SDL_Init(SDL_INIT_GAMEPAD)) {
        std::fprintf(stderr, "[quit] %s\n", SDL_GetError());
        return 1;
    }
    SDL_SetEventEnabled(SDL_EVENT_GAMEPAD_AXIS_MOTION, false);
    SDL_SetEventEnabled(SDL_EVENT_JOYSTICK_AXIS_MOTION, false);

    // The gamepad whose hotkey, and whose Start, is held.
    SDL_JoystickID hotkey = 0, start = 0;
    for (;;) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            switch (event.type) {
            case SDL_EVENT_QUIT:
                return 0;
            case SDL_EVENT_GAMEPAD_ADDED:
                dq8::gfx::fixGamepadMapping(event.gdevice.which);
                SDL_OpenGamepad(event.gdevice.which);
                break;
            case SDL_EVENT_GAMEPAD_REMOVED:
                SDL_CloseGamepad(SDL_GetGamepadFromID(event.gdevice.which));
                if (hotkey == event.gdevice.which)
                    hotkey = 0;
                if (start == event.gdevice.which)
                    start = 0;
                break;
            case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
            case SDL_EVENT_GAMEPAD_BUTTON_UP:
                if (isHotkey(event.gbutton.button))
                    hotkey = event.gbutton.down ? event.gbutton.which : 0;
                else if (event.gbutton.button == SDL_GAMEPAD_BUTTON_START)
                    start = event.gbutton.down ? event.gbutton.which : 0;
                if (hotkey != 0 && hotkey == start && endProcesses(names))
                    return 0;
                break;
            default:
                break;
            }
        }
        SDL_Delay(kLookEveryMs);
    }
}
