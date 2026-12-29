#include "game_menu.h"

#include "effects.h"
#include "game_config.h"
#include "game_menu_screen.h"
#include "game_menu_text.h"
#include "save_slots.h"
#include "shadows.h"

#include "ps2_runtime.h"
#include "runtime/ee_scheduler.h"
#include "runtime/host_options.h"
#include "runtime/ps2_native_iop.h"
#include "runtime/ps2_pad_host.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace dq8 {
namespace {

// The pad report's buttons, active high (ps2PadHostHeld).
enum Button : uint32_t {
    kSelect = 0x0001u, kUp = 0x0010u, kRight = 0x0020u, kDown = 0x0040u, kLeft = 0x0080u,
    // Either accepts: which of the two is "A" depends on the handheld. The menu
    // shows the lower one, as the game does.
    kAccept = 0x6000u,
    // The upper button goes back and the left one erases.
    kL1 = 0x0400u, kR1 = 0x0800u, kTriangle = 0x1000u, kSquare = 0x8000u,
};

using namespace menu_text;

struct Choice {
    std::string value; // in dq8.conf
    Text label;
};

struct Row {
    int page = 0;
    Text label{};
    Text help{};
    std::string key; // empty: a button, which runs `press`
    std::vector<Choice> choices;
    std::string fallback; // the value when dq8.conf has none
    bool atRestart = false;
    bool already = false; // in effect by the time the menu is made
    std::function<void(const std::string &)> apply;
    std::function<void()> press;
    int chosen = 0;
};

const std::vector<Choice> kYesNo{{"0", kNo}, {"1", kYes}};

int frameSkipOf(const std::string &value) {
    return value == "auto" ? ps2x::kFrameSkipAuto : std::clamp(std::atoi(value.c_str()), 0, 4);
}

ps2x::DisplayAspect aspectOf(const std::string &value) {
    return value == "4:3"       ? ps2x::DisplayAspect::Standard
           : value == "16:9"    ? ps2x::DisplayAspect::Wide
           : value == "stretch" ? ps2x::DisplayAspect::Stretch
                                : ps2x::DisplayAspect::Auto;
}

double now() {
    static const auto start = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

constexpr MenuColor kWhite{255, 255, 255, 255}, kSky{238, 244, 251, 255}, kSkyDim{169, 189, 210, 255},
    kSkyOff{128, 149, 173, 255}, kGold{243, 207, 114, 255}, kShadow{0, 0, 0, 190}, kInk{44, 26, 12, 255},
    kInkSoft{74, 44, 18, 255}, kInkFaint{74, 40, 12, 102}, kWax{142, 36, 23, 255};

#include "game_menu_art.inl"
constexpr float kArtUnit = 48.0f; // pixels of the sprites in a unit
constexpr MenuBox kPageIcons[]{kArtQuill, kArtFlag, kArtSpyglass, kArtBoot};

enum class Align { Left, Center, Right };

// The package's number and commit, as "57 (5df48fd)", from the VERSION file that
// comes beside the program: "todo-57 (5df48fd, ...)". Without one, the commit
// the program was built from.
std::string portVersion() {
    std::error_code error;
    const std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", error);
    std::ifstream file(self.parent_path() / "VERSION");
    std::string name;
    if (error || !(file >> name))
        return DQ8_VERSION;
    if (const size_t number = name.rfind("todo-"); number != std::string::npos)
        name.erase(0u, number + 5u);
    std::string rest;
    std::getline(file, rest);
    if (const size_t open = rest.find('('); open != std::string::npos)
        name += " (" + rest.substr(open + 1u, rest.find_first_of(",)", open) - open - 1u) + ')';
    return name;
}
} // namespace

class GameMenu::Impl {
public:
    Impl(PS2Runtime &runtime, GameConfig &config, SaveSlots &slots, MenuScreen &screen, bool sound, bool atStart,
         std::function<void(int percent)> setScale)
        : m_runtime(runtime), m_config(config), m_slots(slots), m_screen(screen), m_sound(sound), m_atStart(atStart),
          m_setScale(std::move(setScale)) {
        // The game's own Select opens a screen of its own.
        ps2PadSetMenuButtons(kSelect, kTriangle | kSquare);
        buildRows();
        loadScript();
        for (Row &row : m_rows) {
            if (row.choices.empty())
                continue;
            const std::string value = m_config.get(row.key, row.fallback);
            for (size_t index = 0; index < row.choices.size(); ++index)
                if (row.choices[index].value == value)
                    row.chosen = static_cast<int>(index);
        }
        for (Row &row : m_rows)
            if (row.apply && !row.already)
                row.apply(row.choices[row.chosen].value);
    }

    // Reads the pad. `menuKey`: the key that opens and closes the menu went down.
    void update(bool menuKey) {
        if (m_leaving)
            return;
        if (m_atStart && m_view == View::Closed)
            show(View::Start);
        const uint32_t held = heldButtons() | scriptedButtons();
        const uint32_t pressed = held & ~m_held;
        const bool toggle = menuKey || ((held & kSelect) != 0u && (pressed & (kTriangle | kSquare)) != 0u);
        m_held = held;
        if (m_view == View::Closed) {
            if (toggle) {
                m_screen.takePicture([this](SlotPicture picture) { m_picture = std::move(picture); });
                m_page = 0;
                m_cursor = 0;
                show(View::Settings);
            }
        } else if (toggle) {
            if (m_view == View::Settings && !m_question)
                show(m_atStart ? View::Start : View::Closed);
        } else {
            press(pressed | repeated(held, pressed));
        }
        if (const auto outcome = m_slots.takeOutcome()) {
            if (*outcome == SaveSlots::Outcome::Saved)
                notice(numbered(kSaved, m_savedSlot), 2.0);
            else
                notice(text(*outcome == SaveSlots::Outcome::NotNow ? kNotNow : kSaveFailed), 4.0);
            readSlots();
        }
    }

    bool visible() const {
        return m_view != View::Closed || m_leaving || m_slots.saving() || now() < m_noticeUntil || !m_shot.empty();
    }

    void paint() {
        if (visible())
            measure();
        if (m_leaving && m_atStart)
            paintMap();
        else if (m_view == View::Start)
            paintStart();
        else if (m_view == View::Saves)
            paintSaves();
        else if (m_view == View::Settings)
            paintSettings();
        if (m_question && !m_leaving)
            paintQuestion();
        if (m_leaving) {
            if (m_loading)
                paintNotice(text(kLoading));
        } else if (m_view == View::Closed && m_slots.saving()) {
            paintNotice(text(kSaving));
        } else if (now() < m_noticeUntil) {
            paintNotice(m_notice.c_str());
        }
        if (!m_shot.empty())
            m_screen.capture(std::exchange(m_shot, {}));
    }

    void close() {
        m_config.save();
        m_slots.restartIfAsked();
    }

private:
    enum class View { Closed, Start, Saves, Settings };

    struct StartRow {
        const Text *label, *help;
        std::function<void()> press;
    };

    const char *text(const Text &text) const { return text[m_language]; }
    // With the number of the slot, which the player sees from 1, for its #.
    std::string numbered(const Text &words, int slot) const {
        std::string result = text(words);
        if (const size_t at = result.find('#'); at != std::string::npos)
            result.replace(at, 1u, std::to_string(slot + 1));
        return result;
    }

    void notice(std::string words, double seconds) {
        m_notice = std::move(words);
        m_noticeUntil = now() + seconds;
    }
    // Yes runs `yes`. It opens on No.
    void ask(std::string words, std::function<void()> yes) {
        m_question = Question{std::move(words), std::move(yes)};
    }

    // Changes what is on the screen. The game stands still under any of it.
    void show(View view) {
        const bool wasOpen = m_view != View::Closed, open = view != View::Closed;
        m_view = view;
        m_question.reset();
        m_shownAt = now();
        if (open && !wasOpen)
            readSlots();
        if (view == View::Start && !m_infos[m_latest].loadable && m_startCursor == 0)
            m_startCursor = 2; // nothing to go on from
        if (wasOpen && view != View::Settings)
            m_config.save();
        if (open == wasOpen)
            return;
        ps2PadSetCaptured(open);
        m_runtime.eeScheduler().setHostPaused(open);
        ps2_native_iop::setPaused(open);
    }
    // The game is about to end, or the program to start again.
    void leave(bool loading) {
        show(View::Closed);
        m_leaving = true;
        m_loading = loading;
        m_noticeUntil = 0.0;
    }

    void readSlots() {
        m_latest = 0;
        for (int slot = 0; slot < SaveSlots::kCount; ++slot) {
            m_infos[slot] = m_slots.read(slot);
            if (m_infos[slot].loadable &&
                (!m_infos[m_latest].loadable || m_infos[slot].savedAt > m_infos[m_latest].savedAt))
                m_latest = slot;
        }
        m_shownPicture = -1;
    }
    void load(int slot) {
        const SaveSlots::Slot &info = m_infos[slot];
        if (!info.used) {
            notice(text(kNothingHere), 2.0);
        } else if (!info.loadable) {
            notice(text(kCannotLoad), 3.0);
        } else if (m_slots.load(slot)) {
            leave(true);
        } else {
            m_infos[slot].loadable = false;
            notice(text(kCannotLoad), 3.0);
        }
    }
    void saveHere() {
        m_savedSlot = m_slot;
        m_slots.save(m_slot, m_picture);
        show(View::Closed); // it is saved as the game goes on
    }
    void eraseSaved() {
        const int slot = m_savesCursor;
        if (!m_infos[slot].used)
            return;
        ask(numbered(kAskErase, slot), [this, slot] {
            const bool erased = m_slots.erase(slot);
            readSlots();
            notice(erased ? numbered(kErased, slot) : text(kEraseFailed), 2.0);
        });
    }

    void buildRows() {
        m_startRows = {
            {&kContinue, &kContinueHelp, [this] { load(m_latest); }},
            {&kSavedGames, &kSavedGamesHelp,
             [this] {
                 m_savesCursor = m_latest;
                 show(View::Saves);
             }},
            // As a new process, which has the settings that need a new start and
            // none of the memory this menu took.
            {&kFromTitle, &kFromTitleHelp,
             [this] {
                 m_slots.startOver(false);
                 leave(true);
             }},
            {&kSettings, &kSettingsHelp,
             [this] {
                 m_page = 1;
                 m_cursor = 0;
                 show(View::Settings);
             }},
            {&kQuit, &kQuitHelp,
             [this] {
                 ask(text(kAskQuit), [this] {
                     m_runtime.requestStop();
                     leave(false);
                 });
             }},
        };

        Row slot;
        slot.label = kSlot;
        slot.key = "save_slot";
        slot.fallback = "1";
        static std::array<std::string, SaveSlots::kCount> numbers;
        for (int index = 0; index < SaveSlots::kCount; ++index) {
            numbers[index] = std::to_string(index + 1);
            slot.choices.push_back({numbers[index], same(numbers[index].c_str())});
        }
        slot.apply = [this](const std::string &value) {
            m_slot = std::clamp(std::atoi(value.c_str()) - 1, 0, SaveSlots::kCount - 1);
        };
        m_rows.push_back(std::move(slot));

        Row save;
        save.label = {"Save here", "Sauvegarder ici", "Guardar aquí", "Hier speichern", "Salva qui"};
        save.press = [this] {
            if (m_infos[m_slot].used)
                ask(numbered(kAskReplace, m_slot), [this] { saveHere(); });
            else
                saveHere();
        };
        m_rows.push_back(std::move(save));

        Row loadRow;
        loadRow.label = kLoadHint;
        loadRow.press = [this] {
            if (m_infos[m_slot].loadable)
                ask(text(kAskLoad), [this] { load(m_slot); });
            else
                load(m_slot); // says why not
        };
        m_rows.push_back(std::move(loadRow));

        Row resume;
        resume.label = {"Back to the game", "Retour au jeu", "Volver al juego", "Zurück zum Spiel", "Torna al gioco"};
        resume.press = [this] { show(View::Closed); };
        m_rows.push_back(std::move(resume));

        Row start;
        start.label = {"Start menu", "Menu de départ", "Menú de inicio", "Startmenü", "Menu iniziale"};
        start.press = [this] {
            ask(text(kAskStartMenu), [this] {
                m_slots.startOver(true);
                leave(true);
            });
        };
        m_rows.push_back(std::move(start));

        Row language;
        language.page = 1;
        language.label = {"Language", "Langue", "Idioma", "Sprache", "Lingua"};
        language.key = "language";
        language.fallback = "en";
        if (const char *current = std::getenv("PS2X_LANGUAGE"))
            language.fallback = current;
        language.help = {"The language of the game's texts and of this menu.",
                         "La langue des textes du jeu et de ce menu.",
                         "El idioma de los textos del juego y de este menú.",
                         "Die Sprache der Texte im Spiel und in diesem Menü.",
                         "La lingua dei testi del gioco e di questo menu."};
        language.atRestart = true;
        for (int index = 0; index < kLanguages; ++index)
            language.choices.push_back({kLanguageCodes[index], same(kLanguageNames[index])});
        language.apply = [this](const std::string &value) {
            for (int index = 0; index < kLanguages; ++index)
                if (value == kLanguageCodes[index])
                    m_language = index;
        };
        m_rows.push_back(std::move(language));

        if (m_sound) {
            Row volume;
            volume.page = 1;
            volume.label = {"Volume", "Volume", "Volumen", "Lautstärke", "Volume"};
            volume.help = {"The music and the sounds together.", "La musique et les sons ensemble.",
                           "La música y los sonidos a la vez.", "Musik und Geräusche zusammen.",
                           "La musica e i suoni insieme."};
            volume.key = "volume";
            volume.fallback = "100";
            static std::array<std::string, 11> labels;
            for (int step = 0; step <= 10; ++step) {
                labels[step] = std::to_string(step * 10) + " %";
                volume.choices.push_back({std::to_string(step * 10), same(labels[step].c_str())});
            }
            volume.apply = [](const std::string &value) {
                ps2_native_iop::setVolume(static_cast<float>(std::atoi(value.c_str())) / 100.0f);
            };
            m_rows.push_back(std::move(volume));
        }

        Row fps;
        fps.page = 1;
        fps.label = {"Show the fps", "Afficher les fps", "Mostrar los fps", "FPS anzeigen",
                     "Mostra gli fps"};
        fps.help = {"Frames per second and speed, top left.", "Images par seconde et vitesse, en haut à gauche.",
                    "Imágenes por segundo y velocidad, arriba a la izquierda.",
                    "Bilder pro Sekunde und Tempo, oben links.",
                    "Fotogrammi al secondo e velocità, in alto a sinistra."};
        fps.key = "show_fps";
        fps.fallback = ps2x::hostOptions().showFps ? "1" : "0";
        fps.choices = kYesNo;
        fps.apply = [](const std::string &value) { ps2x::hostOptions().showFps = value == "1"; };
        m_rows.push_back(std::move(fps));

        Row aspect;
        aspect.page = 2;
        aspect.label = {"Aspect ratio", "Format de l'image", "Formato", "Seitenverhältnis", "Formato"};
        aspect.help = {"Auto follows the game's own Normal or Wide Screen option.",
                       "Auto suit l'option Normal ou Écran large du jeu.",
                       "Auto sigue la opción Normal o Panorámica del propio juego.",
                       "Auto folgt der Option Normal oder Breitbild des Spiels.",
                       "Auto segue l'opzione Normale o Widescreen del gioco."};
        aspect.key = "aspect";
        aspect.fallback = "auto";
        aspect.choices = {{"auto", same("Auto")},
                          {"4:3", same("4:3")},
                          {"16:9", same("16:9")},
                          {"stretch", {"Whole screen", "Plein écran", "Toda la pantalla", "Ganzer Bildschirm",
                                       "Schermo intero"}}};
        aspect.apply = [](const std::string &value) { ps2x::hostOptions().aspect = aspectOf(value); };
        m_rows.push_back(std::move(aspect));

        Row filter;
        filter.page = 2;
        filter.label = {"Scaling", "Mise à l'échelle", "Suavizado", "Skalierung", "Ridimensionamento"};
        filter.help = {"Smooth blends the pixels when the picture is enlarged; Sharp keeps them as they are.",
                       "Doux mélange les pixels en agrandissant l'image ; Net les garde tels quels.",
                       "Suave mezcla los píxeles al ampliar la imagen; Nítido los deja como son.",
                       "Weich mischt die Pixel beim Vergrößern; Scharf lässt sie, wie sie sind.",
                       "Morbido fonde i pixel nell'ingrandimento; Nitido li lascia come sono."};
        filter.key = "filter";
        filter.fallback = m_setScale ? "sharp" : "smooth";
        filter.choices = {{"smooth", {"Smooth", "Doux", "Suave", "Weich", "Morbido"}},
                          {"sharp", {"Sharp", "Net", "Nítido", "Scharf", "Nitido"}}};
        filter.apply = [](const std::string &value) { ps2x::hostOptions().sharpPixels = value == "sharp"; };
        m_rows.push_back(std::move(filter));

        Row integer;
        integer.page = 2;
        integer.label = {"Whole multiples only", "Multiples entiers seulement", "Solo tamaños exactos",
                         "Nur ganze Vielfache", "Solo multipli interi"};
        integer.help = {"Even lines, with a black border around the picture.",
                        "Lignes régulières, avec un bord noir autour de l'image.",
                        "Líneas iguales, con un borde negro alrededor de la imagen.",
                        "Gleichmäßige Zeilen, mit schwarzem Rand um das Bild.",
                        "Righe uniformi, con un bordo nero attorno all'immagine."};
        integer.key = "integer_scale";
        integer.fallback = "0";
        integer.choices = kYesNo;
        integer.apply = [](const std::string &value) { ps2x::hostOptions().integerScale = value == "1"; };
        m_rows.push_back(std::move(integer));

        Row skip;
        skip.page = 3;
        skip.label = {"Frame skip", "Saut d'images", "Salto de imágenes", "Bilder überspringen", "Salto fotogrammi"};
        skip.help = {"Auto skips pictures only while the game runs behind.",
                     "Auto ne saute des images que si le jeu prend du retard.",
                     "Auto solo se salta imágenes cuando el juego va atrasado.",
                     "Auto überspringt Bilder nur, wenn das Spiel zurückfällt.",
                     "Auto salta fotogrammi solo quando il gioco è in ritardo."};
        skip.key = "frameskip";
        const int skipped = ps2x::hostOptions().frameSkip;
        skip.fallback = skipped == ps2x::kFrameSkipAuto ? "auto" : std::to_string(skipped);
        skip.choices = {{"0", kNo}, {"auto", same("Auto")}, {"1", same("1")}, {"2", same("2")}};
        skip.apply = [](const std::string &value) { ps2x::hostOptions().frameSkip = frameSkipOf(value); };
        m_rows.push_back(std::move(skip));

        // The launcher says so when the build with the GPU renderer is there.
        const char *gpuVariable = std::getenv("DQ8_GPU_BUILD");
        const bool gpuBuild = gpuVariable && std::string(gpuVariable) == "1";
        if (gpuBuild) {
            Row scale;
            scale.page = 3;
            scale.label = {"Resolution", "Résolution", "Resolución", "Auflösung", "Risoluzione"};
            scale.help = {"Lower is faster and blurrier. Only when the graphics chip draws.",
                          "Plus bas : plus rapide et plus flou. Seulement avec la puce graphique.",
                          "Cuanto más baja, más rápido y más borroso. Solo al dibujar con la gráfica.",
                          "Niedriger ist schneller und unschärfer. Nur wenn der Grafikchip zeichnet.",
                          "Più bassa: più veloce e più sfocata. Solo quando disegna la grafica."};
            scale.key = "gpu_scale";
            scale.fallback = "100";
            scale.atRestart = !m_setScale;
            scale.already = true;
            if (m_setScale)
                scale.apply = [this](const std::string &value) { m_setScale(std::atoi(value.c_str())); };
            scale.choices = {{"100", same("100 %")}, {"75", same("75 %")}, {"50", same("50 %")}};
            m_rows.push_back(std::move(scale));
        }

        if (shadowOptionKnown()) {
            Row shadows;
            shadows.page = 3;
            shadows.label = {"Shadows", "Ombres", "Sombras", "Schatten", "Ombre"};
            shadows.help = {"Simple leaves their edges hard; Off is the fastest.",
                            "Simples : bords nets ; Aucune : le plus rapide.",
                            "Sencillas deja los bordes duros; sin sombras es lo más rápido.",
                            "Einfach: harte Kanten; Aus ist am schnellsten.",
                            "Semplici: bordi netti; senza ombre è il più veloce."};
            shadows.key = "shadows";
            shadows.fallback = "full";
            shadows.choices = {{"full", {"Full", "Complètes", "Completas", "Voll", "Complete"}},
                               {"simple", {"Simple", "Simples", "Sencillas", "Einfach", "Semplici"}},
                               {"off", {"Off", "Aucune", "Apagadas", "Aus", "Spente"}}};
            shadows.apply = [](const std::string &value) { setShadowMode(shadowModeOf(value)); };
            m_rows.push_back(std::move(shadows));
        }

        if (effectsOptionKnown()) {
            Row effects;
            effects.page = 3;
            effects.label = {"Picture effects", "Effets d'image", "Efectos de imagen", "Bildeffekte",
                             "Effetti dell'immagine"};
            effects.help = {"Simple leaves out the glow and the blur: much faster in battles.",
                            "Simples : sans halo ni flou, bien plus rapide en combat.",
                            "Sencillos quita el brillo y el desenfoque: mucho más rápido en combate.",
                            "Einfach: ohne Leuchten und Unschärfe, im Kampf viel schneller.",
                            "Semplici: senza bagliore né sfocatura, molto più veloce in battaglia."};
            effects.key = "effects";
            effects.fallback = "full";
            effects.choices = {{"full", {"Full", "Complets", "Completos", "Voll", "Completi"}},
                               {"simple", {"Simple", "Simples", "Sencillos", "Einfach", "Semplici"}}};
            effects.apply = [](const std::string &value) { setSimpleEffects(value == "simple"); };
            m_rows.push_back(std::move(effects));
        }

        if (gpuBuild) {
            Row renderer;
            renderer.page = 3;
            renderer.label = {"Draw with", "Dessiner avec", "Dibujar con", "Zeichnen mit", "Disegna con"};
            renderer.help = {"The graphics chip is faster in 3D scenes.",
                             "La puce graphique est plus rapide en 3D.",
                             "La gráfica va más rápida en las zonas en 3D.",
                             "Der Grafikchip ist in 3D-Szenen schneller.",
                             "La grafica è più veloce nelle scene 3D."};
            renderer.key = "renderer";
            renderer.fallback = "cpu";
            renderer.atRestart = true;
            renderer.choices = {{"cpu", {"Processor", "Processeur", "Procesador", "Prozessor", "Processore"}},
                                {"gpu", {"Graphics chip", "Puce graphique", "Gráfica", "Grafikchip", "Grafica"}}};
            m_rows.push_back(std::move(renderer));
        }

        Row threads;
        threads.page = 3;
        threads.label = {"Drawing threads", "Threads de dessin", "Hilos de dibujo", "Zeichen-Threads",
                         "Thread di disegno"};
        threads.help = {"Processor cores that draw the picture.", "Cœurs du processeur qui dessinent l'image.",
                        "Núcleos del procesador que dibujan la imagen.",
                        "Prozessorkerne, die das Bild zeichnen.", "Core del processore che disegnano l'immagine."};
        threads.key = "gs_threads";
        threads.fallback = "2";
        threads.atRestart = true;
        threads.choices = {{"1", same("1")}, {"2", same("2")}, {"3", same("3")}};
        if (!m_setScale) // the GPU renderer has none
            m_rows.push_back(std::move(threads));

        Row geometry;
        geometry.page = 3;
        geometry.label = {"Geometry on its own core", "Géométrie sur son cœur",
                          "Geometría en otro núcleo", "Geometrie auf eigenem Kern",
                          "Geometria su altro core"};
        geometry.help = {"Shares out the 3D work. Faster in places with much detail.",
                         "Répartit le travail de la 3D. Plus rapide dans les lieux détaillés.",
                         "Reparte el trabajo del 3D. Acelera las zonas con mucho detalle.",
                         "Verteilt die 3D-Arbeit. Schneller an detailreichen Orten.",
                         "Divide il lavoro del 3D. Più veloce nelle zone dettagliate."};
        geometry.key = "geometry_thread";
        geometry.fallback = "0";
        geometry.atRestart = true;
        geometry.choices = kYesNo;
        m_rows.push_back(std::move(geometry));
    }

    // DQ8_MENU_SCRIPT drives the menu without a pad, for tests: "4 MENU; 5 DOWN;
    // 6 SHOT menu.png", in seconds since the first frame. DQ8_PAD_SCRIPT runs
    // on the game's clock, which the menu stops.
    struct Step {
        double at = 0.0;
        uint32_t buttons = 0u;
        std::string shot;
        bool done = false;
    };

    void loadScript() {
        const char *script = std::getenv("DQ8_MENU_SCRIPT");
        std::istringstream steps(script ? script : "");
        for (std::string entry; std::getline(steps, entry, ';');) {
            std::istringstream fields(entry);
            Step step;
            std::string name;
            if (!(fields >> step.at >> name))
                continue;
            static constexpr std::pair<const char *, uint32_t> kNames[] = {
                {"MENU", kSelect | kTriangle}, {"UP", kUp}, {"DOWN", kDown}, {"LEFT", kLeft}, {"RIGHT", kRight},
                {"L1", kL1}, {"R1", kR1}, {"ACCEPT", kAccept}, {"BACK", kTriangle}, {"ERASE", kSquare}};
            for (const auto &[button, mask] : kNames)
                if (name == button)
                    step.buttons = mask;
            if (name == "SHOT")
                fields >> step.shot;
            m_script.push_back(std::move(step));
        }
    }

    uint32_t scriptedButtons() {
        if (m_script.empty())
            return 0u;
        if (m_scriptStart < 0.0)
            m_scriptStart = now();
        uint32_t held = 0u;
        for (Step &step : m_script) {
            const double since = now() - m_scriptStart - step.at;
            if (since < 0.0 || step.done)
                continue;
            m_shot = step.shot.empty() ? m_shot : step.shot;
            held |= step.buttons;
            step.done = true;
        }
        return held;
    }

    // The left stick moves through the menu like the D-pad.
    static uint32_t heldButtons() {
        uint32_t held = ps2PadHostHeld();
        const uint32_t sticks = ps2PadHostSticks();
        const int x = static_cast<int>((sticks >> 8) & 0xFFu) - 128;
        const int y = static_cast<int>(sticks & 0xFFu) - 128;
        constexpr int kPushed = 80;
        if (std::max(std::abs(x), std::abs(y)) > kPushed)
            held |= std::abs(x) > std::abs(y) ? (x < 0 ? kLeft : kRight) : (y < 0 ? kUp : kDown);
        return held;
    }

    uint32_t repeated(uint32_t held, uint32_t pressed) {
        const uint32_t directions = held & (kUp | kDown | kLeft | kRight);
        const double time = now();
        if ((pressed & directions) != 0u || directions == 0u) {
            m_repeatAt = time + 0.4;
            return 0u;
        }
        if (time < m_repeatAt)
            return 0u;
        m_repeatAt = time + 0.12;
        return directions;
    }

    std::vector<int> pageRows() const {
        std::vector<int> rows;
        for (size_t index = 0; index < m_rows.size(); ++index)
            if (m_rows[index].page == m_page)
                rows.push_back(static_cast<int>(index));
        return rows;
    }
    // Saving and loading have a place of their own in the start menu.
    int firstPage() const { return m_atStart ? 1 : 0; }

    void press(uint32_t pressed) {
        if (pressed == 0u)
            return;
        const int down = (pressed & kDown) != 0u ? 1 : (pressed & kUp) != 0u ? -1 : 0;
        const auto moved = [&](int cursor, int count) { return (cursor + down + count) % count; };
        const bool accept = (pressed & kAccept) != 0u, back = (pressed & kTriangle) != 0u;
        if (m_question) {
            if ((pressed & (kUp | kDown | kLeft | kRight)) != 0u) {
                m_question->onYes = !m_question->onYes;
            } else if (back || accept) {
                const Question answered = *std::exchange(m_question, std::nullopt);
                if (accept && answered.onYes)
                    answered.yes();
            }
            return;
        }
        switch (m_view) {
        case View::Closed: break;
        case View::Start:
            m_startCursor = moved(m_startCursor, static_cast<int>(m_startRows.size()));
            if (accept)
                m_startRows[m_startCursor].press();
            break;
        case View::Saves:
            m_savesCursor = moved(m_savesCursor, SaveSlots::kCount);
            if (back)
                show(View::Start);
            else if (accept)
                load(m_savesCursor);
            else if ((pressed & kSquare) != 0u)
                eraseSaved();
            break;
        case View::Settings: pressSettings(pressed, down); break;
        }
    }

    void pressSettings(uint32_t pressed, int down) {
        if ((pressed & kTriangle) != 0u) {
            show(m_atStart ? View::Start : View::Closed);
            return;
        }
        if ((pressed & (kL1 | kR1)) != 0u) {
            const int first = firstPage(), pages = static_cast<int>(kPages.size()) - first;
            m_page = first + (m_page - first + ((pressed & kR1) != 0u ? 1 : pages - 1)) % pages;
            m_cursor = 0;
            return;
        }
        const std::vector<int> rows = pageRows();
        const int count = static_cast<int>(rows.size());
        if (down != 0) {
            m_cursor = (m_cursor + down + count) % count;
            return;
        }
        Row &row = m_rows[rows[m_cursor]];
        if (row.choices.empty()) {
            if ((pressed & kAccept) != 0u)
                row.press();
        } else if ((pressed & (kLeft | kRight | kAccept)) != 0u) {
            const int options = static_cast<int>(row.choices.size());
            // The volume stops at its ends; the rest go round.
            const int step = (pressed & kLeft) != 0u ? -1 : 1;
            row.chosen = isBar(row) ? std::clamp(row.chosen + step, 0, options - 1)
                                    : (row.chosen + step + options) % options;
            const std::string &value = row.choices[row.chosen].value;
            m_config.set(row.key, value);
            if (row.apply)
                row.apply(value);
        }
    }
    static bool isBar(const Row &row) { return row.key == "volume"; }

    // ---- Drawing. Everything is measured in units, about a line of text, that
    // follow the smallest side of the screen: a handheld's can be wide, 4:3 or
    // square, and `m_wide` tells the first from the others.

    void measure() {
        const float width = m_screen.width(), height = m_screen.height();
        m_unit = std::floor(std::max(12.0f, std::min(height / 20.0f, width / 27.0f)));
        m_width = width / m_unit;
        m_height = height / m_unit;
        m_wide = m_width > 30.0f;
        m_lift = 0.0f;
        m_screen.prepareText(static_cast<int>(std::lround(m_unit * kLetter)),
                             m_atStart ? static_cast<int>(std::lround(m_unit * kLetter * kTitleSize)) : 0);
    }
    MenuBox pixels(float x, float y, float width, float height) const {
        return {x * m_unit, (y + m_lift) * m_unit, width * m_unit, height * m_unit};
    }
    // The same, on whole pixels: thin lines keep their thickness.
    MenuBox sharp(float x, float y, float width, float height) const {
        const MenuBox box = pixels(x, y, width, height);
        return {std::round(box.x), std::round(box.y), std::max(1.0f, std::round(box.width)),
                std::max(1.0f, std::round(box.height))};
    }

    float widthOf(const char *words, float size) const {
        return m_screen.textWidth(words, size * kLetter * m_unit) / m_unit;
    }
    // `y` is the middle of the line. With `most`, words wider than that shrink
    // to it: some languages need more room than others.
    void write(const char *words, float x, float y, float size, MenuColor color, Align align = Align::Left,
               float most = 0.0f, bool shadow = false) const {
        float width = most > 0.0f || align != Align::Left ? widthOf(words, size) : 0.0f;
        if (most > 0.0f && width > most) {
            size *= most / width;
            width = most;
        }
        x -= align == Align::Right ? width : align == Align::Center ? width * 0.5f : 0.0f;
        const float left = std::round(x * m_unit), high = size * kLetter * m_unit;
        const float top = std::round((y + m_lift + size * 0.32f) * m_unit - high * kBaseline);
        if (shadow) {
            const float away = std::max(1.0f, m_unit * 0.06f);
            m_screen.text(words, left + away, top + away, high, kShadow);
        }
        m_screen.text(words, left, top, high, color);
    }
    void writeOnBlue(const char *words, float x, float y, float size, MenuColor color, Align align = Align::Left,
                     float most = 0.0f) const {
        write(words, x, y, size, color, align, most, true);
    }
    std::vector<std::string> wrapped(const std::string &words, float most, float size) const {
        std::vector<std::string> lines;
        std::istringstream stream(words);
        std::string line;
        for (std::string word; stream >> word;) {
            const std::string longer = line.empty() ? word : line + ' ' + word;
            if (!line.empty() && widthOf(longer.c_str(), size) > most) {
                lines.push_back(line);
                line = word;
            } else {
                line = longer;
            }
        }
        lines.push_back(line);
        return lines;
    }

    void sprite(MenuBox piece, float x, float y, float width, float height, MenuColor tint = kWhite) const {
        m_screen.art(MenuArt::Sprites, piece, pixels(x, y, width, height), tint);
    }
    // At its own size in units times `size`, from its middle.
    void spriteAt(MenuBox piece, float x, float y, float size, MenuColor tint = kWhite) const {
        const float width = piece.width / kArtUnit * size, height = piece.height / kArtUnit * size;
        sprite(piece, x - width * 0.5f, y - height * 0.5f, width, height, tint);
    }
    // A picture with a frame: the corners keep their shape, `edge` pixels of
    // it over `border` of the screen, and the rest stretches.
    void framed(MenuArt art, MenuBox piece, float edge, MenuBox box, float border) const {
        const float fromX[]{0.0f, edge, piece.width - edge, piece.width};
        const float fromY[]{0.0f, edge, piece.height - edge, piece.height};
        const float toX[]{0.0f, border, box.width - border, box.width};
        const float toY[]{0.0f, border, box.height - border, box.height};
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                m_screen.art(art,
                             {piece.x + fromX[column], piece.y + fromY[row], fromX[column + 1] - fromX[column],
                              fromY[row + 1] - fromY[row]},
                             {box.x + toX[column], box.y + toY[row], toX[column + 1] - toX[column],
                              toY[row + 1] - toY[row]},
                             kWhite);
    }
    // The game's blue window.
    void window(float x, float y, float width, float height) const {
        const float dark = std::round(m_unit * 0.1f);
        const MenuBox box = sharp(x, y, width, height);
        m_screen.fill({box.x + dark, box.y + dark * 1.5f, box.width + dark, box.height + dark}, 0.0f,
                      MenuColor{0, 0, 0, 90});
        framed(MenuArt::Sprites, kArtWindow, 24.0f,
               {box.x - dark, box.y - dark, box.width + 2.0f * dark, box.height + 2.0f * dark}, m_unit * 0.5f);
    }
    // Points at (x, y), and sways a little.
    void dagger(float x, float y) const {
        const float sway = static_cast<float>(std::sin(now() * 3.8)) * 0.08f;
        const float width = kArtDagger.width / kArtUnit, height = kArtDagger.height / kArtUnit;
        sprite(kArtDagger, x + sway + 0.12f - width, y - height * 0.5f, width, height);
    }
    // The saved game's picture filling the box, cut where it does not fit.
    void picture(int slot, float x, float y, float width, float height) {
        m_screen.fill(pixels(x, y, width, height), 0.0f, MenuColor{8, 16, 32, 255});
        if (m_infos[slot].picture.rgba.empty())
            return;
        if (m_shownPicture != slot) {
            m_screen.setPicture(m_infos[slot].picture);
            m_shownPicture = slot;
        }
        constexpr float kWide = SlotPicture::kWidth, kHigh = SlotPicture::kHeight;
        const float scale = std::max(width / kWide, height / kHigh);
        const float pieceWidth = width / scale, pieceHeight = height / scale;
        m_screen.picture({(kWide - pieceWidth) * 0.5f, (kHigh - pieceHeight) * 0.5f, pieceWidth, pieceHeight},
                         pixels(x, y, width, height));
    }
    // A background as large as the screen, cut where it does not fit.
    void background(MenuArt art, float width, float height) const {
        const float scale = std::max(m_screen.width() / width, m_screen.height() / height);
        const float pieceWidth = m_screen.width() / scale, pieceHeight = m_screen.height() / scale;
        m_screen.art(art, {(width - pieceWidth) * 0.5f, (height - pieceHeight) * 0.5f, pieceWidth, pieceHeight},
                     {0.0f, 0.0f, m_screen.width(), m_screen.height()}, kWhite);
    }

    struct Hint {
        MenuBox sign;
        const Text *words;
    };
    float hintsWidth(const std::vector<Hint> &hints, float size) const {
        float width = 0.9f * static_cast<float>(hints.size() - 1u);
        for (const Hint &hint : hints)
            width += 1.25f * size + widthOf(text(*hint.words), size);
        return width;
    }
    // What the buttons do. They are told by their place, not by a letter, since
    // each handheld has its own.
    void paintHints(const std::vector<Hint> &hints, float x, float y, float size, bool onBlue) const {
        for (const Hint &hint : hints) {
            spriteAt(hint.sign, x + 0.5f * size, y, size);
            write(text(*hint.words), x + 1.2f * size, y, size, onBlue ? kSky : kInk, Align::Left, 0.0f, onBlue);
            x += 1.25f * size + widthOf(text(*hint.words), size) + 0.9f;
        }
    }

    std::string whenOf(const SaveSlots::Slot &slot) const {
        const std::time_t when = static_cast<std::time_t>(slot.savedAt), today = std::time(nullptr);
        std::tm saved{}, day{};
        if (const std::tm *local = std::localtime(&when))
            saved = *local;
        if (const std::tm *local = std::localtime(&today))
            day = *local;
        const auto sameDay = [&] { return saved.tm_year == day.tm_year && saved.tm_yday == day.tm_yday; };
        char clock[16]{}, date[32]{};
        std::strftime(clock, sizeof(clock), "%H:%M", &saved);
        if (sameDay())
            return std::string(text(kToday)) + ", " + clock;
        --day.tm_mday; // mktime() makes a day of the month before of a 0
        day.tm_hour = 12;
        day.tm_isdst = -1;
        std::mktime(&day);
        if (sameDay())
            return std::string(text(kYesterday)) + ", " + clock;
        std::strftime(date, sizeof(date), "%d/%m/%Y", &saved);
        return std::string(date) + ", " + clock;
    }
    static std::string playedOf(const SaveSlots::Slot &slot) {
        char words[32];
        std::snprintf(words, sizeof(words), "%llu h %02llu min", static_cast<unsigned long long>(slot.seconds / 3600u),
                      static_cast<unsigned long long>(slot.seconds / 60u % 60u));
        return words;
    }

    // A player who reports a fault can read it off the screen.
    std::string versionWords() const { return std::string(text(kVersion)) + ' ' + m_version; }

    // Ink on the map, with light around it.
    void glowing(const char *words, float x, float y, float size, Align align, float most) const {
        for (int step = 0; step < 16; ++step) {
            const float turn = static_cast<float>(step) * 0.7854f, away = step < 8 ? 0.09f : 0.2f;
            write(words, x + std::cos(turn) * away, y + std::sin(turn) * away, size, MenuColor{236, 206, 148, 60}, align,
                  most);
        }
        write(words, x, y, size, kInk, align, most);
    }
    void paintMap() const { background(MenuArt::Map, 1280.0f, 960.0f); }
    void paintTitle(const char *title, const char *subtitle) const {
        const float x = m_wide ? 1.9f : 1.2f;
        glowing(title, x, 2.0f, kTitleSize, Align::Left, m_width - 2.0f * x);
        if (subtitle)
            glowing(subtitle, x, 3.85f, 1.05f, Align::Left, m_width - 2.0f * x);
    }
    // A saved game: its picture, when it was saved and how long it had run.
    void paintSaved(int slot, float x, float y, float width, float height) {
        window(x, y, width, height);
        const float edge = 0.45f, pictureHeight = height - 2.0f * edge - 2.9f;
        picture(slot, x + edge, y + edge, width - 2.0f * edge, pictureHeight);
        const float line = y + edge + pictureHeight + 0.85f, room = width - 1.6f;
        const SaveSlots::Slot &info = m_infos[slot];
        const std::string name = std::string(text(kSlot)) + ' ' + std::to_string(slot + 1);
        if (!info.loadable) {
            writeOnBlue(name.c_str(), x + 0.8f, line, 1.0f, kSky);
            writeOnBlue(text(info.used ? kBadSlot : kEmptySlot), x + 0.8f, line + 1.3f, 0.85f, kSkyDim, Align::Left, room);
            return;
        }
        const std::string played = playedOf(info), when = whenOf(info);
        writeOnBlue(played.c_str(), x + width - 0.8f, line, 1.0f, kSky, Align::Right, room * 0.55f);
        writeOnBlue(name.c_str(), x + 0.8f, line, 1.0f, kSky, Align::Left,
                    room - 0.4f - std::min(room * 0.55f, widthOf(played.c_str(), 1.0f)));
        writeOnBlue(when.c_str(), x + 0.8f, line + 1.3f, 0.85f, kSkyDim, Align::Left, room * 0.66f);
        writeOnBlue(text(kPlayed), x + width - 0.8f, line + 1.3f, 0.85f, kSkyDim, Align::Right, room * 0.32f);
    }

    void paintStart() {
        paintMap();
        paintTitle("Dragon Quest VIII", text(kSubtitle));
        const float side = m_wide ? 1.6f : 1.0f, top = 5.3f, foot = m_height - 2.9f, size = m_wide ? 1.12f : 1.0f;
        glowing(versionWords().c_str(), m_width - side - 0.2f, 3.85f, 0.85f, Align::Right, 11.0f);
        const float rows = static_cast<float>(m_startRows.size());
        const float step = std::min(1.85f, (std::min(foot - top - 0.9f, 11.0f) - 1.0f) / rows);
        float widest = 0.0f;
        for (const StartRow &row : m_startRows)
            widest = std::max(widest, widthOf(text(*row.label), size));
        const float width = std::min(widest + 3.4f, m_width * 0.54f), height = step * rows + 1.0f;
        window(side, top, width, height);
        for (size_t index = 0; index < m_startRows.size(); ++index) {
            const float y = top + 0.5f + step * (static_cast<float>(index) + 0.5f);
            const bool here = static_cast<int>(index) == m_startCursor;
            const bool off = index == 0u && !m_infos[m_latest].loadable;
            writeOnBlue(text(*m_startRows[index].label), side + 2.2f, y, size, off ? kSkyOff : here ? kGold : kSky,
                        Align::Left, width - 2.8f);
            if (here && !m_question)
                dagger(side + 2.0f, y);
        }
        const float x = side + width + 0.8f, savedWidth = m_width - side - x;
        const float savedHeight = std::min(foot - top - 0.9f, savedWidth * 0.72f + 3.8f);
        paintSaved(m_latest, x, top, savedWidth, m_wide ? savedHeight : std::min(savedHeight, height));
        window(side, foot, m_width - 2.0f * side, 1.9f);
        const std::vector<Hint> hints{{kArtBlueBottom, &kAcceptHint}};
        const float hintWidth = m_wide ? hintsWidth(hints, 0.9f) : 0.0f;
        if (now() >= m_noticeUntil)
            writeOnBlue(text(*m_startRows[m_startCursor].help), side + 0.9f, foot + 0.95f, m_wide ? 0.95f : 0.85f, kSky,
                        Align::Left, m_width - 2.0f * side - 2.4f - hintWidth);
        if (m_wide)
            paintHints(hints, m_width - side - 0.8f - hintWidth, foot + 0.95f, 0.9f, true);
    }

    void paintSaves() {
        paintMap();
        paintTitle(text(kSavedGames), nullptr);
        const float side = m_wide ? 1.6f : 1.0f, top = 3.8f, foot = m_height - 2.9f;
        const float height = std::min(foot - top - 0.8f, 14.0f), width = m_wide ? 14.0f : 12.3f;
        const float step = (height - 0.8f) / static_cast<float>(SaveSlots::kCount);
        window(side, top, width, height);
        for (int slot = 0; slot < SaveSlots::kCount; ++slot) {
            const float y = top + 0.4f + step * (static_cast<float>(slot) + 0.5f);
            const bool here = slot == m_savesCursor;
            const SaveSlots::Slot &info = m_infos[slot];
            const MenuColor color = here ? kGold : kSky;
            writeOnBlue(std::to_string(slot + 1).c_str(), side + 2.2f, y, 1.05f, color);
            const std::string words = info.loadable ? whenOf(info) : text(info.used ? kBadSlot : kEmptySlot);
            const float size = m_wide ? 1.05f : 0.95f, room = width - 4.4f;
            writeOnBlue(words.c_str(), side + 3.6f, y, size, info.loadable ? color : kSkyOff, Align::Left, room);
            const bool latest = slot == m_latest && info.loadable &&
                                widthOf(words.c_str(), size) + widthOf(text(kLatest), 0.8f) + 0.4f < room;
            if (latest)
                writeOnBlue(text(kLatest), side + width - 0.8f, y, 0.8f, kSkyDim, Align::Right);
            if (here && !m_question)
                dagger(side + 2.0f, y);
        }
        const float x = side + width + 0.8f, savedWidth = m_width - side - x;
        paintSaved(m_savesCursor, x, top, savedWidth, std::min(height, savedWidth * 0.75f + 3.8f));
        window(side, foot, m_width - 2.0f * side, 1.9f);
        if (now() < m_noticeUntil)
            return;
        std::vector<Hint> hints;
        if (m_infos[m_savesCursor].loadable)
            hints.push_back({kArtBlueBottom, &kLoadHint});
        if (m_infos[m_savesCursor].used)
            hints.push_back({kArtBlueLeft, &kEraseHint});
        hints.push_back({kArtBlueTop, &kBackHint});
        paintHints(hints, side + 0.8f, foot + 0.95f, 0.95f, true);
    }

    void paintTab(int page, float x, float bottom, float width) const {
        const bool here = page == m_page;
        const float top = here ? 0.55f : 0.85f, corner = 1.0f, height = bottom - top;
        const MenuBox piece = here ? kArtTabOn : kArtTab;
        const float cut = kArtUnit * corner, spread = 0.17f; // its foot is wider than its place
        sprite({piece.x, piece.y, cut, piece.height}, x - spread, top, corner, height);
        sprite({piece.x + cut, piece.y, piece.width - 2.0f * cut, piece.height}, x - spread + corner, top,
               width + 2.0f * spread - 2.0f * corner, height);
        sprite({piece.x + piece.width - cut, piece.y, cut, piece.height}, x + width + spread - corner, top, corner, height);
        const float icon = m_wide ? 1.2f : 0.0f, room = width - icon - 0.75f;
        const float size = m_wide ? 0.95f : 0.86f;
        const float words = std::min(room, widthOf(text(kPages[page]), size)), y = here ? 1.6f : 1.75f;
        const float left = x + (width - words - icon) * 0.5f;
        const MenuColor color = here ? kInk : MenuColor{31, 17, 7, 255};
        if (m_wide)
            spriteAt(kPageIcons[page], left + 0.48f, y, 0.95f, color);
        write(text(kPages[page]), left + icon, y, size, color, Align::Left, room);
    }

    // The arrows on both sides of a value; one that leads nowhere is faint.
    void paintArrows(float left, float right, float y, bool less, bool more) const {
        const float width = 0.45f, height = 0.72f;
        const MenuBox flipped{kArtArrow.x, kArtArrow.y, -kArtArrow.width, kArtArrow.height};
        sprite(flipped, left, y - height * 0.5f, width, height, less ? kWax : kInkFaint);
        sprite(kArtArrow, right - width, y - height * 0.5f, width, height, more ? kWax : kInkFaint);
    }

    void paintSettings() {
        if (m_atStart)
            background(MenuArt::Leather, 640.0f, 480.0f);
        else
            m_screen.fill({0.0f, 0.0f, m_screen.width(), m_screen.height()}, 0.0f, MenuColor{14, 7, 3, 158});
        // A sheet with a tab for each page, as in the game's own menu.
        const float left = m_wide ? 1.0f : 0.4f, top = 2.35f, width = m_width - 2.0f * left;
        const float height = std::min(m_height - top - 0.5f, 22.0f);
        const float opening = std::max(0.0f, 1.0f - static_cast<float>(now() - m_shownAt) / 0.16f);
        m_lift = (m_height - top - 0.5f - height) * 0.5f - opening * opening * 0.8f;
        const int first = firstPage(), tabs = static_cast<int>(kPages.size()) - first;
        const float side = 1.9f, tabWidth = std::min(8.4f, (width - 2.0f * side) / static_cast<float>(tabs));
        const float tabsLeft = (m_width - tabWidth * static_cast<float>(tabs)) * 0.5f;
        const auto tabAt = [&](int page) { return tabsLeft + tabWidth * static_cast<float>(page - first); };
        for (int page = first; page < first + tabs; ++page)
            if (page != m_page)
                paintTab(page, tabAt(page), top + 0.55f, tabWidth);
        framed(MenuArt::Sheet, {0.0f, 0.0f, 1206.0f, 618.0f}, 108.0f, pixels(left, top, width, height), m_unit * 3.0f);
        paintTab(m_page, tabAt(m_page), top + 0.55f, tabWidth);
        for (const auto &[name, x] : {std::pair{"L1", tabsLeft - side + 0.97f},
                                      std::pair{"R1", tabsLeft + tabWidth * static_cast<float>(tabs) + side - 0.97f}}) {
            spriteAt(kArtPlate, x, 1.55f, 0.92f);
            write(name, x, 1.53f, 0.68f, MenuColor{240, 217, 168, 255}, Align::Center);
        }

        const std::vector<int> rows = pageRows();
        const Row &selected = m_rows[rows[m_cursor]];
        const bool saves = m_page == 0, beside = m_wide || saves;
        const float pad = m_wide ? 1.3f : 0.95f, x = left + pad, inside = width - 2.0f * pad;
        const float rowsTop = top + 1.25f, bottom = top + height - 2.0f;
        const float rowsWidth = beside ? inside * (m_wide ? 0.56f : 0.5f) : inside;
        const float step = std::min(m_wide ? 1.95f : saves ? 1.75f : 1.55f,
                                    (bottom - rowsTop - (beside ? 0.2f : 4.0f)) / static_cast<float>(rows.size()));
        for (size_t index = 0; index < rows.size(); ++index)
            paintRow(m_rows[rows[index]], x, rowsTop + step * (static_cast<float>(index) + 0.5f), rowsWidth, step,
                     static_cast<int>(index) == m_cursor);

        const float noteX = beside ? x + rowsWidth + (m_wide ? 1.0f : 0.6f) : x;
        const float noteY = beside ? rowsTop : rowsTop + step * static_cast<float>(rows.size()) + 0.45f;
        const float noteWidth = beside ? x + inside - noteX : inside;
        const float noteHeight = bottom - noteY - (beside ? 0.35f : 0.1f);
        if (saves)
            paintSlot(noteX, noteY, noteWidth, noteHeight);
        else
            paintNote(selected, noteX, noteY, noteWidth, noteHeight);
        m_screen.fill(sharp(x, bottom, inside, 0.05f), 0.0f, MenuColor{74, 40, 12, 140});
        const Hint act = selected.choices.empty() ? Hint{kArtInkBottom, &kAcceptHint} : Hint{kArtInkSides, &kChangeHint};
        paintHints({act, {kArtInkTop, &kBackHint}}, x + 0.1f, bottom + 0.72f, m_wide ? 0.9f : 0.85f, false);
        write(versionWords().c_str(), x + inside - 0.1f, bottom + 0.72f, 0.8f, kInkSoft, Align::Right, 11.0f);
    }

    void paintRow(const Row &row, float x, float y, float width, float step, bool here) const {
        if (here)
            sprite(kArtBand, x, y - step * 0.46f, width, step * 0.92f);
        m_screen.fill(sharp(x, y + step * 0.5f, width, 0.035f), 0.0f, kInkFaint);
        const float right = x + width - 0.3f;
        float room = width - 2.1f;
        if (isBar(row)) {
            const float part = 0.34f, start = right - 0.8f - 10.0f * part;
            for (int bar = 0; bar < 10; ++bar)
                m_screen.fill(sharp(start + part * static_cast<float>(bar), y - 0.32f, part * 0.72f, 0.64f), 0.0f,
                              bar < row.chosen ? kWax : kInkFaint);
            if (here)
                paintArrows(start - 0.7f, right, y, row.chosen > 0, row.chosen < 10);
            room -= 10.0f * part + 1.8f;
        } else if (!row.choices.empty()) {
            const char *value = text(row.choices[row.chosen].label);
            const float words = std::min(widthOf(value, 1.0f), width * 0.45f);
            write(value, right - 0.75f, y, 1.0f, here ? kInk : kInkSoft, Align::Right, width * 0.45f);
            if (here)
                paintArrows(right - words - 1.5f, right, y, true, true);
            room -= words + 1.4f;
        }
        write(text(row.label), x + 1.75f, y, 1.0f, kInk, Align::Left, room);
        if (here && !m_question)
            dagger(x + 1.5f, y);
    }

    // Beside the rows, or under them: what the option does and, where there is
    // room, the values it has.
    void paintNote(const Row &row, float x, float y, float width, float height) const {
        m_screen.fill(pixels(x, y, width, height), 0.0f, MenuColor{255, 240, 206, 87});
        m_screen.outline(sharp(x, y, width, height), 0.0f, std::max(1.0f, std::round(m_unit * 0.05f)),
                         MenuColor{74, 40, 12, 153});
        const float pad = 0.7f, room = width - 2.0f * pad, size = m_wide ? 0.95f : 0.85f;
        float line = y + (m_wide ? 1.0f : 0.8f);
        if (m_wide) {
            write(text(row.label), x + pad, line, 1.08f, kInk, Align::Left, room);
            line += 1.45f;
        }
        for (const std::string &words : wrapped(text(row.help), room, size)) {
            write(words.c_str(), x + pad, line, size, kInk);
            line += size * 1.28f;
        }
        const float list = 1.22f * static_cast<float>(row.choices.size());
        if (!isBar(row) && line + 0.55f + list < y + height - (row.atRestart ? 1.0f : 0.0f)) {
            line += 0.55f;
            for (size_t index = 0; index < row.choices.size(); ++index) {
                const bool chosen = static_cast<int>(index) == row.chosen;
                spriteAt(kArtRing, x + pad + 0.35f, line, 1.0f, kInkSoft);
                if (chosen)
                    spriteAt(kArtDisc, x + pad + 0.35f, line, 0.75f, kWax);
                write(text(row.choices[index].label), x + pad + 1.05f, line, 0.95f, chosen ? kInk : kInkSoft, Align::Left,
                      room - 1.05f);
                line += 1.22f;
            }
        }
        if (row.atRestart)
            write(text(kAtRestart), x + pad, y + height - (m_wide ? 0.75f : 0.6f), m_wide ? 0.85f : 0.8f, kWax,
                  Align::Left, room);
    }

    // Beside the rows of the first page: what the chosen slot holds.
    void paintSlot(float x, float y, float width, float height) {
        const float pictureHeight = std::min(width * 0.75f, height - 2.8f), edge = 0.12f;
        m_screen.fill(pixels(x - edge, y - edge, width + 2.0f * edge, pictureHeight + 2.0f * edge), 0.0f,
                      MenuColor{58, 32, 8, 255});
        picture(m_slot, x, y, width, pictureHeight);
        const SaveSlots::Slot &info = m_infos[m_slot];
        const float line = y + pictureHeight + 0.95f;
        if (!info.loadable) {
            write(text(info.used ? kBadSlot : kEmptySlot), x, line, 0.95f, kInkSoft, Align::Left, width);
            return;
        }
        write(whenOf(info).c_str(), x, line, 0.95f, kInk, Align::Left, width);
        write((playedOf(info) + ' ' + text(kPlayed)).c_str(), x, line + 1.2f, 0.85f, kInkSoft, Align::Left, width);
    }

    void paintQuestion() {
        m_lift = 0.0f;
        m_screen.fill({0.0f, 0.0f, m_screen.width(), m_screen.height()}, 0.0f, MenuColor{5, 3, 2, 115});
        const float width = std::min(m_width - 2.0f, 19.0f);
        const std::vector<std::string> lines = wrapped(m_question->words, width - 2.4f, 1.0f);
        const float height = 3.7f + 1.35f * static_cast<float>(lines.size());
        const float x = (m_width - width) * 0.5f, y = (m_height - height) * 0.5f;
        window(x, y, width, height);
        for (size_t index = 0; index < lines.size(); ++index)
            writeOnBlue(lines[index].c_str(), x + 1.2f, y + 1.3f + 1.35f * static_cast<float>(index), 1.0f, kSky);
        for (const bool yes : {true, false}) {
            const float left = x + width * 0.5f + (yes ? -3.0f : 2.0f), line = y + height - 1.4f;
            const bool here = m_question->onYes == yes;
            writeOnBlue(text(yes ? kYes : kNo), left, line, 1.08f, here ? kGold : kSky);
            if (here)
                dagger(left - 0.2f, line);
        }
    }

    // A line over the running game, or in the start menu's window at the foot.
    void paintNotice(const char *words) {
        m_lift = 0.0f;
        const float middle = m_height - 1.95f, side = m_wide ? 1.6f : 1.0f;
        if (m_view == View::Start || m_view == View::Saves) {
            writeOnBlue(words, side + 0.9f, middle, 0.95f, kGold, Align::Left, m_width - 2.0f * side - (m_wide ? 8.0f : 1.8f));
            return;
        }
        const float width = std::min(widthOf(words, 1.0f) + 2.2f, m_width - 1.0f);
        window((m_width - width) * 0.5f, middle - 1.05f, width, 2.1f);
        writeOnBlue(words, m_width * 0.5f, middle, 1.0f, kSky, Align::Center, width - 1.6f);
    }

    // The font is measured by its line, 1.393 times its letters' size, with the
    // letters' foot at 0.683 of it.
    static constexpr float kLetter = 0.93f * 1.393f, kBaseline = 0.6834f, kTitleSize = 2.1f;

    struct Question {
        std::string words;
        std::function<void()> yes;
        bool onYes = false;
    };

    PS2Runtime &m_runtime;
    GameConfig &m_config;
    SaveSlots &m_slots;
    MenuScreen &m_screen;
    bool m_sound;
    bool m_atStart;
    std::function<void(int percent)> m_setScale; // none: at the next start
    std::vector<StartRow> m_startRows;
    std::vector<Row> m_rows;
    const std::string m_version = portVersion();
    int m_language = kEnglish;
    View m_view = View::Closed;
    double m_shownAt = 0.0;
    bool m_leaving = false, m_loading = false;
    int m_startCursor = 0, m_savesCursor = 0;
    int m_page = 0, m_cursor = 0;
    int m_slot = 0; // the one the first page of the settings saves to
    std::array<SaveSlots::Slot, SaveSlots::kCount> m_infos;
    int m_latest = 0;
    int m_shownPicture = -1; // the slot whose picture the screen has
    SlotPicture m_picture;   // the game's when the menu was opened
    int m_savedSlot = 0;
    std::optional<Question> m_question;
    std::string m_notice;
    double m_noticeUntil = 0.0;
    uint32_t m_held = 0u;
    double m_repeatAt = 0.0;
    std::vector<Step> m_script;
    double m_scriptStart = -1.0;
    std::string m_shot;
    float m_unit = 1.0f, m_width = 0.0f, m_height = 0.0f; // the screen's sides, in units
    float m_lift = 0.0f;                                  // moves what is drawn, in units
    bool m_wide = false;
};

GameMenu::GameMenu(PS2Runtime &runtime, GameConfig &config, SaveSlots &slots, MenuScreen &screen, bool sound,
                   bool atStart, std::function<void(int percent)> setScale)
    : m_impl(std::make_unique<Impl>(runtime, config, slots, screen, sound, atStart, std::move(setScale))) {}
GameMenu::~GameMenu() = default;
void GameMenu::update(bool menuKey) { m_impl->update(menuKey); }
bool GameMenu::visible() const { return m_impl->visible(); }
void GameMenu::paint() { m_impl->paint(); }
void GameMenu::close() { m_impl->close(); }

void applyGameConfig(const GameConfig &config) {
    const auto pass = [&](const char *key, const char *variable) {
        if (const std::string value = config.get(key); !value.empty())
            setenv(variable, value.c_str(), 0);
    };
    pass("language", "PS2X_LANGUAGE");
    pass("gs_threads", "DQ8_GS_THREADS");
    pass("geometry_thread", "PS2X_GEOMETRY_THREAD");
}

} // namespace dq8
