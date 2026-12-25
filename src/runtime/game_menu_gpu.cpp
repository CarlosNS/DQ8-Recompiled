#include "game_menu_gpu.h"

#include "game_menu.h"
#include "game_menu_screen.h"

#include "gfx/backends/sdlgpu/sdlgpu_backend.h"

#include "ps2_runtime.h"
#include "runtime/ee_scheduler.h"
#include "runtime/gs/gs_frame_stats.h"
#include "runtime/host_options.h"
#include "runtime/video_mode.h"

#include <imgui.h>
#include <imgui_impl_sdlgpu3.h>
#include <imgui_internal.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <optional>
#include <utility>

namespace dq8 {
namespace {

ImU32 colorOf(MenuColor color) { return IM_COL32(color.r, color.g, color.b, color.a); }

// Dear ImGui only as a way to draw: the menu keeps its own state and input.
class Menu final : public GpuGameMenu, private MenuScreen {
public:
    explicit Menu(gfx::SdlGpuBackend &backend) : m_backend(backend) {}

    ~Menu() override {
        if (!m_context)
            return;
        ImGui::SetCurrentContext(m_context);
        forget(m_picture);
        for (auto &texture : m_art)
            forget(texture);
        if (m_rendererReady)
            ImGui_ImplSDLGPU3_Shutdown();
        ImGui::DestroyContext(m_context);
    }

    bool initialize(PS2Runtime &runtime, GameConfig &config, SaveSlots &slots, bool sound, bool atStart,
                    std::string &error) {
        IMGUI_CHECKVERSION();
        m_runtime = &runtime;
        m_context = ImGui::CreateContext();
        ImGui::SetCurrentContext(m_context);
        ImGuiIO &io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        ImFontConfig letters;
        letters.FontDataOwnedByAtlas = false; // it is part of the program
        int bytes = 0;
        const unsigned char *file = menuFont(bytes);
        m_font = io.Fonts->AddFontFromMemoryTTF(const_cast<unsigned char *>(file), bytes, 20.0f, &letters);
        ImGui_ImplSDLGPU3_InitInfo info;
        info.Device = m_backend.gpuDevice();
        info.ColorTargetFormat = m_backend.windowTextureFormat();
        info.MSAASamples = SDL_GPU_SAMPLECOUNT_1;
        if (!ImGui_ImplSDLGPU3_Init(&info)) {
            error = "Dear ImGui could not create its GPU resources";
            return false;
        }
        m_rendererReady = true;
        int width = 0, height = 0;
        if (SDL_GetWindowSizeInPixels(m_backend.window(), &width, &height))
            m_size = ImVec2(static_cast<float>(width), static_cast<float>(height));
        m_menu.emplace(runtime, config, slots, static_cast<MenuScreen &>(*this), sound, atStart,
                       [this](int percent) { m_backend.setResolutionPercent(static_cast<uint32_t>(percent)); });
        applyDisplayOptions();
        return true;
    }

    void update() override {
        m_menu->update(std::exchange(m_menuKey, false));
        applyDisplayOptions();
    }
    void close() override { m_menu->close(); }

    // SdlGpuOverlay
    bool handleEvent(const SDL_Event &event) override {
        const bool menuKey =
            (event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && event.gbutton.button == SDL_GAMEPAD_BUTTON_GUIDE) ||
            (event.type == SDL_EVENT_KEY_DOWN && event.key.scancode == SDL_SCANCODE_F1 && !event.key.repeat);
        m_menuKey = m_menuKey || menuKey;
        return menuKey;
    }
    bool wantsFrames() override { return m_menu->visible(); }
    // The menu reads the pad the game would, which it keeps from the game itself.
    bool capturesInput() const override { return false; }

    void render(SDL_GPUCommandBuffer *commands, SDL_GPUTexture *target, uint32_t width, uint32_t height) override {
        const bool showFps = ps2x::hostOptions().showFps.load(std::memory_order_relaxed);
        if (!m_menu->visible() && !showFps)
            return;
        ImGui::SetCurrentContext(m_context);
        m_size = ImVec2(static_cast<float>(width), static_cast<float>(height));
        ImGuiIO &io = ImGui::GetIO();
        io.DisplaySize = m_size;
        io.DeltaTime = 1.0f / 60.0f;
        ImGui_ImplSDLGPU3_NewFrame();
        ImGui::NewFrame();
        m_list = ImGui::GetBackgroundDrawList();
        if (showFps)
            drawFps();
        m_menu->paint();
        m_list = nullptr;
        ImGui::Render();
        ImDrawData *data = ImGui::GetDrawData();
        // Always: this is also where the letters reach the GPU.
        ImGui_ImplSDLGPU3_PrepareDrawData(data, commands);
        // Our copy of the pictures the GPU has now.
        for (auto &texture : m_art)
            if (texture && texture->Status == ImTextureStatus_OK && texture->Pixels)
                texture->DestroyPixels();
        if (data->TotalVtxCount == 0)
            return;
        SDL_GPUColorTargetInfo info{};
        info.texture = target;
        info.load_op = SDL_GPU_LOADOP_LOAD;
        info.store_op = SDL_GPU_STOREOP_STORE;
#ifdef SDL_DQ8_GPU_EXTENSIONS
        // The frame rate alone: a small GPU need not read and write the rest of
        // the screen again for it.
        if (!m_menu->visible()) {
            const SDL_Rect corner{0, 0, static_cast<int>(std::min(m_fpsBox.x, m_size.x)),
                                  static_cast<int>(std::min(m_fpsBox.y, m_size.y))};
            SDL_DQ8_SetNextRenderArea(commands, &corner);
        }
#endif
        if (SDL_GPURenderPass *pass = SDL_BeginGPURenderPass(commands, &info, 1u, nullptr)) {
            ImGui_ImplSDLGPU3_RenderDrawData(data, commands, pass);
            SDL_EndGPURenderPass(pass);
        }
    }

private:
    // MenuScreen
    float width() const override { return m_size.x; }
    float height() const override { return m_size.y; }
    void prepareText(int, int) override {} // Dear ImGui makes letters of any size as they are needed
    float textWidth(const char *text, float size) const override {
        return m_font->CalcTextSizeA(size, FLT_MAX, 0.0f, text).x;
    }
    void text(const char *text, float x, float y, float size, MenuColor color) override {
        m_list->AddText(m_font, size, ImVec2(x, y), colorOf(color), text);
    }
    void fill(MenuBox box, float radius, MenuColor color) override {
        m_list->AddRectFilled(ImVec2(box.x, box.y), ImVec2(box.x + box.width, box.y + box.height), colorOf(color), radius);
    }
    void outline(MenuBox box, float radius, float thickness, MenuColor color) override {
        m_list->AddRect(ImVec2(box.x, box.y), ImVec2(box.x + box.width, box.y + box.height), colorOf(color), radius,
                        thickness);
    }
    void art(MenuArt art, MenuBox piece, MenuBox box, MenuColor tint) override {
        auto &texture = m_art[static_cast<size_t>(art)];
        if (!texture) {
            const MenuImage image = loadMenuArt(art);
            if (image.rgba.empty())
                return;
            texture = std::make_unique<ImTextureData>();
            texture->Create(ImTextureFormat_RGBA32, image.width, image.height);
            std::copy(image.rgba.begin(), image.rgba.end(), static_cast<unsigned char *>(texture->GetPixels()));
            ImGui::RegisterUserTexture(texture.get());
        }
        addImage(*texture, piece, box, colorOf(tint));
    }
    void addImage(ImTextureData &texture, MenuBox piece, MenuBox box, ImU32 tint) {
        const float width = static_cast<float>(texture.Width), height = static_cast<float>(texture.Height);
        const float left = piece.width < 0.0f ? piece.x - piece.width : piece.x;
        m_list->AddImage(texture.GetTexRef(), ImVec2(box.x, box.y), ImVec2(box.x + box.width, box.y + box.height),
                         ImVec2(left / width, piece.y / height),
                         ImVec2((left + piece.width) / width, (piece.y + piece.height) / height), tint);
    }
    void forget(const std::unique_ptr<ImTextureData> &texture) {
        if (!texture)
            return;
        ImGui::UnregisterUserTexture(texture.get());
        texture->SetStatus(ImTextureStatus_WantDestroy);
        texture->UnusedFrames = 1;
        if (m_rendererReady)
            ImGui_ImplSDLGPU3_UpdateTexture(texture.get());
    }

    void setPicture(const SlotPicture &picture) override {
        if (picture.rgba.empty())
            return;
        if (!m_picture) {
            m_picture = std::make_unique<ImTextureData>();
            m_picture->Create(ImTextureFormat_RGBA32, SlotPicture::kWidth, SlotPicture::kHeight);
            ImGui::RegisterUserTexture(m_picture.get());
        }
        std::copy(picture.rgba.begin(), picture.rgba.end(), static_cast<unsigned char *>(m_picture->GetPixels()));
        if (m_picture->Status == ImTextureStatus_OK) {
            const ImTextureRect all{0, 0, static_cast<unsigned short>(m_picture->Width),
                                    static_cast<unsigned short>(m_picture->Height)};
            m_picture->UpdateRect = all;
            m_picture->Updates.resize(0);
            m_picture->Updates.push_back(all);
            m_picture->Status = ImTextureStatus_WantUpdates;
        }
    }
    void picture(MenuBox piece, MenuBox box) override {
        if (m_picture)
            addImage(*m_picture, piece, box, IM_COL32_WHITE);
    }
    void takePicture(std::function<void(SlotPicture)> done) override {
        m_backend.requestCapture(false, [done = std::move(done)](gfx::SdlGpuCapture capture) {
            done(capture.rgba.empty() ? SlotPicture{}
                                      : SlotPicture::from(capture.rgba.data(), static_cast<int>(capture.width),
                                                          static_cast<int>(capture.height)));
        });
    }
    void capture(const std::string &file) override {
        m_backend.requestCapture(true, [file](gfx::SdlGpuCapture capture) {
            if (SDL_Surface *surface = SDL_CreateSurfaceFrom(static_cast<int>(capture.width),
                                                             static_cast<int>(capture.height), SDL_PIXELFORMAT_RGBX32,
                                                             capture.rgba.data(), static_cast<int>(capture.width * 4u))) {
                SDL_SaveBMP(surface, file.c_str());
                SDL_DestroySurface(surface);
            }
        });
    }

    // What the built-in window reads on its own, for this one.
    void applyDisplayOptions() {
        const ps2x::HostOptions &options = ps2x::hostOptions();
        gfx::SdlGpuDisplayOptions display;
        switch (options.aspect.load(std::memory_order_relaxed)) {
        case ps2x::DisplayAspect::Auto: display.aspect = gfx::SdlGpuAspect::Auto; break;
        case ps2x::DisplayAspect::Standard: display.aspect = gfx::SdlGpuAspect::Standard; break;
        case ps2x::DisplayAspect::Wide: display.aspect = gfx::SdlGpuAspect::Wide; break;
        case ps2x::DisplayAspect::Stretch: display.aspect = gfx::SdlGpuAspect::Stretch; break;
        }
        display.filter = options.sharpPixels.load(std::memory_order_relaxed) ? gfx::SdlGpuFilter::Sharp
                                                                             : gfx::SdlGpuFilter::Smooth;
        display.integerScale = options.integerScale.load(std::memory_order_relaxed);
        if (m_display == display)
            return;
        m_display = display;
        m_backend.setDisplayOptions(display);
    }

    // As the built-in window shows it: the frames the game drew and its speed.
    void drawFps() {
        const auto now = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(now - m_fpsSince).count();
        if (seconds >= 1.0) {
            const uint64_t frames = gsDisplayFrameCount(), vsyncs = m_runtime->eeScheduler().currentVSyncTick();
            std::snprintf(m_fpsText, sizeof(m_fpsText), "%.1f fps  %.0f%%", double(frames - m_fpsFrames) / seconds,
                          100.0 * double(vsyncs - m_fpsVsyncs) / seconds / ps2x::videoFieldsPerSecond());
            m_fpsSince = now;
            m_fpsFrames = frames;
            m_fpsVsyncs = vsyncs;
        }
        const float size = std::max(20.0f, m_size.y / 24.0f);
        fill({4.0f, 4.0f, textWidth(m_fpsText, size) + 12.0f, size + 8.0f}, 0.0f, MenuColor{0, 0, 0, 160});
        m_fpsBox = ImVec2(textWidth(m_fpsText, size) + 20.0f, size + 16.0f);
        text(m_fpsText, 10.0f, 8.0f, size, MenuColor{253, 249, 0, 255});
    }

    gfx::SdlGpuBackend &m_backend;
    PS2Runtime *m_runtime = nullptr;
    ImGuiContext *m_context = nullptr;
    ImFont *m_font = nullptr;
    ImDrawList *m_list = nullptr; // while drawing
    ImVec2 m_size{1280.0f, 720.0f};
    std::unique_ptr<ImTextureData> m_picture;
    std::array<std::unique_ptr<ImTextureData>, kMenuArts> m_art;
    bool m_rendererReady = false;
    bool m_menuKey = false;
    std::optional<GameMenu> m_menu;
    std::optional<gfx::SdlGpuDisplayOptions> m_display;
    std::chrono::steady_clock::time_point m_fpsSince = std::chrono::steady_clock::now();
    uint64_t m_fpsFrames = 0u, m_fpsVsyncs = 0u;
    char m_fpsText[48] = "-- fps";
    ImVec2 m_fpsBox{0.0f, 0.0f}; // what it takes of the corner
};

} // namespace

std::unique_ptr<GpuGameMenu> createGpuGameMenu(PS2Runtime &runtime, gfx::SdlGpuBackend &backend, GameConfig &config,
                                               SaveSlots &slots, bool sound, bool atStart, std::string &error) {
    auto menu = std::make_unique<Menu>(backend);
    if (!menu->initialize(runtime, config, slots, sound, atStart, error))
        return nullptr;
    return menu;
}

} // namespace dq8
