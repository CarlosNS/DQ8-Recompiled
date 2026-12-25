// The menu of the port, made for a handheld and driven by the pad alone. Over
// the game, Select + Y opens the saves and the settings, or F1 or the
// controller's Guide button. With --start-menu the program opens on a start
// menu, before the game. It draws on the built-in window (installGameMenu) or
// on the GPU renderer's (game_menu_gpu.h). On a desktop that renderer has a menu of its own (src/ui).
#pragma once

#include <functional>
#include <memory>

class PS2Runtime;

namespace dq8 {

class GameConfig;
class MenuScreen;
class SaveSlots;

// Hands the runtime what dq8.conf says before it starts. A setting already in
// the environment wins, so a launcher can override the file.
void applyGameConfig(const GameConfig &config);

// Applies the settings of `config` that the running game follows, and changes
// them. All of it on the window's thread.
class GameMenu {
public:
    // What it is given must outlive it. `sound` is false when the game was
    // started without it. `setScale` changes the GPU renderer's resolution; the
    // built-in window has none, and the setting then waits for the next start.
    // `atStart` opens the start menu: the game waits, and every way out of it
    // starts the program again or ends it.
    GameMenu(PS2Runtime &runtime, GameConfig &config, SaveSlots &slots, MenuScreen &screen, bool sound,
             bool atStart, std::function<void(int percent)> setScale = {});
    ~GameMenu();

    // Often, for the pad. `menuKey`: the key that opens the menu went down.
    void update(bool menuKey);
    bool visible() const;
    // With the game's picture on the screen already.
    void paint();
    // Saves the settings, and starts the game again if a slot is to be loaded.
    void close();

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

// The menu of the built-in window. Call before PS2Runtime::initialize().
// `config` and `slots` must outlive the runtime.
void installGameMenu(PS2Runtime &runtime, GameConfig &config, SaveSlots &slots, bool sound,
                     bool atStart);

} // namespace dq8
