// The player's save states: a few numbered files the in-game menus save to
// and load from, each with a small picture of the moment beside it.
#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

class PS2Runtime;

namespace dq8 {

struct SlotPicture {
    static constexpr int kWidth = 320, kHeight = 240;
    std::vector<uint8_t> rgba; // kWidth x kHeight, or empty

    // Shrinks a picture of the screen, without black borders around it.
    static SlotPicture from(const uint8_t *rgba, int width, int height);
};

class SaveSlots {
public:
    static constexpr int kCount = 6;

    struct Slot {
        bool used = false;
        bool loadable = false; // its start reads well; load() checks the rest
        std::string date;      // when it was saved, in local time
        std::string played;    // since the console was turned on
        int64_t savedAt = 0;   // the same two as numbers: Unix time, and seconds
        uint64_t seconds = 0u;
        SlotPicture picture;
    };
    enum class Outcome { Saved, NotNow, Failed };

    // How the program starts again: from a saved state, or, with none, at the
    // start menu or at the game's own beginning.
    struct Start {
        std::string state;
        bool menu = false;
    };

    // `restart` starts the program again; it does not return.
    SaveSlots(PS2Runtime &runtime, std::string folder, std::function<void(const Start &start)> restart);

    // Slots count from 0; the player sees them from 1.
    Slot read(int slot) const;
    // Saves as soon as the running game allows it; takeOutcome() tells how it
    // went. The game must not stay paused meanwhile.
    void save(int slot, SlotPicture picture);
    bool saving() const;
    std::optional<Outcome> takeOutcome();
    // Ends the game to start again from the slot (restartIfAsked()). False when
    // the slot cannot be loaded; the game then goes on.
    bool load(int slot);
    // Ends the game to start the program again without a state.
    void startOver(bool menu);
    // Deletes what the slot holds. False when that fails.
    bool erase(int slot);

    // Saves to a file of its own and starts the game again from it, which gives
    // back the memory it had gathered. Does nothing while something is being
    // saved, or when this is no moment to save. Any thread.
    void renew();

    // Once the game has ended: starts again if load(), renew() or startOver() asked. Called with
    // the window still open, because a graphics driver that fails to close it
    // must not cost the player the load. The system closes it.
    void restartIfAsked() const;

private:
    std::string path(int slot, const char *extension) const;

    PS2Runtime &m_runtime;
    std::string m_folder;
    std::function<void(const Start &)> m_restart;
    std::optional<Start> m_start;
    mutable std::mutex m_mutex; // the two below and m_start, set by the thread that writes
    bool m_saving = false;
    std::optional<Outcome> m_outcome;
};

// Replaces this process with a new one of the same program. Only returns, with
// an exit code, when that fails.
int startAgain(const std::vector<std::string> &arguments, const std::vector<std::string> &environment);

} // namespace dq8
