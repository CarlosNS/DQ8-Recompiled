#include "save_slots.h"

#include "ps2_runtime.h"
#include "runtime/ps2_save_state.h"
#include "runtime/video_mode.h"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <utility>

#include <fcntl.h>
#include <unistd.h>

namespace dq8 {
namespace {
// The pictures are binary PPM files: nothing to link, and anything opens them.
void writePicture(const std::string &path, const SlotPicture &picture) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << "P6\n" << SlotPicture::kWidth << ' ' << SlotPicture::kHeight << "\n255\n";
    for (size_t at = 0u; at + 3u < picture.rgba.size(); at += 4u)
        file.write(reinterpret_cast<const char *>(picture.rgba.data() + at), 3);
}

SlotPicture readPicture(const std::string &path) {
    SlotPicture picture;
    std::ifstream file(path, std::ios::binary);
    std::string magic;
    int width = 0, height = 0, most = 0;
    if (!(file >> magic >> width >> height >> most) || magic != "P6" || width < 1 || height < 1 ||
        width > SlotPicture::kWidth || height > SlotPicture::kHeight || most != 255)
        return picture;
    file.get();
    std::vector<char> rgb(static_cast<size_t>(width) * height * 3u);
    if (!file.read(rgb.data(), static_cast<std::streamsize>(rgb.size())))
        return picture;
    // Those of older versions are smaller.
    picture.rgba.reserve(static_cast<size_t>(SlotPicture::kWidth) * SlotPicture::kHeight * 4u);
    for (int y = 0; y < SlotPicture::kHeight; ++y)
        for (int x = 0; x < SlotPicture::kWidth; ++x) {
            const size_t row = static_cast<size_t>(y) * height / SlotPicture::kHeight;
            const size_t from = (row * width + static_cast<size_t>(x) * width / SlotPicture::kWidth) * 3u;
            for (size_t channel = 0u; channel < 3u; ++channel)
                picture.rgba.push_back(static_cast<uint8_t>(rgb[from + channel]));
            picture.rgba.push_back(0xFFu);
        }
    return picture;
}
} // namespace

SlotPicture SlotPicture::from(const uint8_t *rgba, int width, int height) {
    SlotPicture picture;
    if (rgba == nullptr || width < kWidth || height < kHeight)
        return picture;
    const auto black = [&](int x, int y) {
        const uint8_t *pixel = rgba + (static_cast<size_t>(y) * width + x) * 4u;
        return pixel[0] + pixel[1] + pixel[2] < 12;
    };
    const auto blackColumn = [&](int x) {
        for (int y = 0; y < height; y += 4)
            if (!black(x, y))
                return false;
        return true;
    };
    const auto blackRow = [&](int y) {
        for (int x = 0; x < width; x += 4)
            if (!black(x, y))
                return false;
        return true;
    };
    // The same from both sides, so that a dark picture keeps its middle.
    int side = 0, top = 0;
    while (side < width / 4 && blackColumn(side) && blackColumn(width - 1 - side))
        ++side;
    while (top < height / 4 && blackRow(top) && blackRow(height - 1 - top))
        ++top;
    const int innerWidth = width - 2 * side, innerHeight = height - 2 * top;
    picture.rgba.resize(static_cast<size_t>(kWidth) * kHeight * 4u, 0xFFu);
    for (int y = 0; y < kHeight; ++y) {
        const int y0 = top + y * innerHeight / kHeight;
        const int y1 = std::max(y0 + 1, top + (y + 1) * innerHeight / kHeight);
        for (int x = 0; x < kWidth; ++x) {
            const int x0 = side + x * innerWidth / kWidth;
            const int x1 = std::max(x0 + 1, side + (x + 1) * innerWidth / kWidth);
            uint32_t sum[3]{};
            for (int row = y0; row < y1; ++row)
                for (int column = x0; column < x1; ++column)
                    for (int channel = 0; channel < 3; ++channel)
                        sum[channel] += rgba[(static_cast<size_t>(row) * width + column) * 4u + channel];
            const uint32_t pixels = static_cast<uint32_t>((y1 - y0) * (x1 - x0));
            for (int channel = 0; channel < 3; ++channel)
                picture.rgba[(static_cast<size_t>(y) * kWidth + x) * 4u + channel] =
                    static_cast<uint8_t>(sum[channel] / pixels);
        }
    }
    return picture;
}

SaveSlots::SaveSlots(PS2Runtime &runtime, std::string folder, std::function<void(const Start &)> restart)
    : m_runtime(runtime), m_folder(std::move(folder)), m_restart(std::move(restart)) {}

void SaveSlots::restartIfAsked() const {
    std::optional<Start> start;
    {
        std::lock_guard lock(m_mutex);
        start = m_start;
    }
    if (start)
        m_restart(*start);
}

std::string SaveSlots::path(int slot, const char *extension) const {
    return (std::filesystem::path(m_folder) / ("slot" + std::to_string(slot + 1) + extension)).string();
}

SaveSlots::Slot SaveSlots::read(int slot) const {
    Slot result;
    std::error_code ignored;
    result.used = std::filesystem::exists(path(slot, ".sav"), ignored);
    if (!result.used)
        return result;
    ps2x::save::Summary summary;
    result.loadable = ps2x::save::readSummary(path(slot, ".sav"), summary);
    if (!result.loadable)
        return result;
    const std::time_t when = static_cast<std::time_t>(summary.unixTime);
    char text[32]{};
    if (const std::tm *local = std::localtime(&when))
        std::strftime(text, sizeof(text), "%d/%m/%Y %H:%M", local);
    result.date = text;
    const auto seconds = static_cast<unsigned long long>(static_cast<double>(summary.vsync) / ps2x::videoFieldsPerSecond());
    std::snprintf(text, sizeof(text), "%llu:%02llu:%02llu", seconds / 3600u, seconds / 60u % 60u, seconds % 60u);
    result.played = text;
    result.savedAt = static_cast<int64_t>(summary.unixTime);
    result.seconds = seconds;
    result.picture = readPicture(path(slot, ".ppm"));
    return result;
}

void SaveSlots::save(int slot, SlotPicture picture) {
    {
        std::lock_guard lock(m_mutex);
        if (m_saving)
            return;
        m_saving = true;
        m_outcome.reset();
    }
    ps2x::save::request(path(slot, ".sav"), [this, slot, picture = std::move(picture)](const ps2x::save::Result &result) {
        if (result.ok)
            writePicture(path(slot, ".ppm"), picture);
        std::lock_guard lock(m_mutex);
        m_saving = false;
        m_outcome = result.ok ? Outcome::Saved
                    : result.error.find("no moment to save") != std::string::npos ? Outcome::NotNow
                                                                                    : Outcome::Failed;
    });
}

bool SaveSlots::saving() const {
    std::lock_guard lock(m_mutex);
    return m_saving;
}

std::optional<SaveSlots::Outcome> SaveSlots::takeOutcome() {
    std::lock_guard lock(m_mutex);
    return std::exchange(m_outcome, std::nullopt);
}

bool SaveSlots::load(int slot) {
    std::string error;
    if (!ps2x::save::canLoad(m_runtime, path(slot, ".sav"), error)) {
        std::fprintf(stderr, "[save] could not load %s: %s\n", path(slot, ".sav").c_str(), error.c_str());
        return false;
    }
    {
        std::lock_guard lock(m_mutex);
        m_start = Start{path(slot, ".sav"), false};
    }
    m_runtime.requestStop();
    return true;
}

void SaveSlots::startOver(bool menu) {
    {
        std::lock_guard lock(m_mutex);
        m_start = Start{{}, menu};
    }
    m_runtime.requestStop();
}

bool SaveSlots::erase(int slot) {
    std::error_code error;
    std::filesystem::remove(path(slot, ".sav"), error);
    if (error)
        return false;
    std::filesystem::remove(path(slot, ".ppm"), error); // without the state nothing shows it
    return true;
}

void SaveSlots::renew() {
    {
        std::lock_guard lock(m_mutex);
        if (m_saving || m_start)
            return;
        m_saving = true;
        m_outcome.reset();
    }
    std::error_code ignored;
    std::filesystem::create_directories(m_folder, ignored);
    const std::string file = (std::filesystem::path(m_folder) / "renew.sav").string();
    ps2x::save::request(file, [this, file](const ps2x::save::Result &result) {
        if (!result.ok)
            std::fprintf(stderr, "[save] the game could not be saved to start again: %s\n", result.error.c_str());
        std::lock_guard lock(m_mutex);
        m_saving = false;
        if (!result.ok)
            return;
        m_start = Start{file, false};
        m_runtime.requestStop();
    });
}

int startAgain(const std::vector<std::string> &arguments, const std::vector<std::string> &environment) {
    const auto pointers = [](const std::vector<std::string> &strings) {
        std::vector<char *> list;
        for (const std::string &string : strings)
            list.push_back(const_cast<char *>(string.c_str()));
        list.push_back(nullptr);
        return list;
    };
    // The real path, not /proc/self/exe, which would become the process's name.
    std::error_code error;
    const std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", error);
    const std::string program = error ? arguments.front() : self.string();
    // Whatever is still open (the disc, the graphics driver) ends here.
    for (int descriptor = 3; descriptor < 1024; ++descriptor)
        if (const int flags = fcntl(descriptor, F_GETFD); flags >= 0)
            fcntl(descriptor, F_SETFD, flags | FD_CLOEXEC);
    std::fflush(nullptr);
    execve(program.c_str(), pointers(arguments).data(), pointers(environment).data());
    std::perror("[dq8] could not start the game again");
    return 1;
}

} // namespace dq8
