#include "game_menu.h"

#include "effects.h"
#include "game_config.h"
#include "game_menu_screen.h"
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
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace dq8 {
namespace {

// The pad report's buttons, active high (ps2PadHostHeld).
enum Button : uint32_t {
    kSelect = 0x0001u, kUp = 0x0010u, kRight = 0x0020u, kDown = 0x0040u, kLeft = 0x0080u,
    // Either accepts: which of the two is "A" depends on the handheld.
    kAccept = 0x6000u,
    kL1 = 0x0400u, kR1 = 0x0800u, kTriangle = 0x1000u, kSquare = 0x8000u,
};

// The languages of the PAL disc; the menu speaks the one the game is set to.
enum Language { kEnglish, kFrench, kSpanish, kGerman, kItalian, kLanguages };
constexpr std::array<const char *, kLanguages> kLanguageCodes{"en", "fr", "es", "de", "it"};
constexpr std::array<const char *, kLanguages> kLanguageNames{"English", "Français", "Español", "Deutsch", "Italiano"};

using Text = std::array<const char *, kLanguages>;
constexpr Text same(const char *text) { return {text, text, text, text, text}; }

constexpr Text kTitle{"Settings", "Réglages", "Ajustes", "Einstellungen", "Impostazioni"};
constexpr Text kHints{"L1/R1: page    Left/Right: change    Select + Y: close",
                      "L1/R1 : page    Gauche/Droite : changer    Select + Y : fermer",
                      "L1/R1: página    Izq./Der.: cambiar    Select + Y: cerrar",
                      "L1/R1: Seite    Links/Rechts: ändern    Select + Y: schließen",
                      "L1/R1: pagina    Sin./Des.: cambiare    Select + Y: chiudere"};
constexpr Text kAtRestart{"Applied the next time the game starts.", "Appliqué au prochain démarrage du jeu.",
                          "Se aplica la próxima vez que arranque el juego.", "Gilt ab dem nächsten Start des Spiels.",
                          "Si applica al prossimo avvio del gioco."};
constexpr Text kSaving{"Saving...", "Sauvegarde...", "Guardando...", "Speichern...", "Salvataggio..."};
constexpr Text kSaved{"Saved in slot", "Sauvegardé dans l'emplacement", "Guardado en la ranura", "Gespeichert in Platz",
                      "Salvato nello slot"};
constexpr Text kNotNow{"The game cannot be saved here (during a video, for example).",
                       "Impossible de sauvegarder ici (pendant une vidéo, par exemple).",
                       "Aquí no se puede guardar (durante un vídeo, por ejemplo).",
                       "Hier kann nicht gespeichert werden (etwa während eines Videos).",
                       "Qui non si può salvare (durante un video, per esempio)."};
constexpr Text kSaveFailed{"Could not save. Is the card full?", "Échec de la sauvegarde. Carte pleine ?",
                           "No se ha podido guardar. ¿Está llena la tarjeta?",
                           "Speichern fehlgeschlagen. Ist die Karte voll?", "Salvataggio non riuscito. Scheda piena?"};
constexpr Text kEmptySlot{"Empty", "Vide", "Vacía", "Leer", "Vuoto"};
constexpr Text kBadSlot{"Damaged, or saved by another version of the port.",
                        "Endommagé, ou sauvegardé par une autre version du portage.",
                        "Dañada, o guardada con otra versión del port.",
                        "Beschädigt oder von einer anderen Version des Ports.",
                        "Danneggiato, o salvato da un'altra versione del port."};
constexpr Text kConfirmOverwrite{"Press again to replace what this slot holds.",
                                 "Appuyez encore pour remplacer cet emplacement.",
                                 "Pulsa otra vez para sustituir lo que hay en esta ranura.",
                                 "Erneut drücken, um diesen Platz zu ersetzen.",
                                 "Premi di nuovo per sostituire questo slot."};
constexpr Text kConfirmLoad{"Press again to load. Unsaved progress is lost.",
                            "Appuyez encore pour charger. La progression non sauvegardée sera perdue.",
                            "Pulsa otra vez para cargar. Se pierde lo que no hayas guardado.",
                            "Zum Laden erneut drücken. Nicht Gespeichertes geht verloren.",
                            "Premi di nuovo per caricare. I progressi non salvati andranno persi."};
constexpr Text kConfirmQuit{"Press again to quit. Unsaved progress is lost.",
                            "Appuyez encore pour quitter. La progression non sauvegardée sera perdue.",
                            "Pulsa otra vez para salir. Se pierde lo que no hayas guardado.",
                            "Zum Beenden erneut drücken. Nicht Gespeichertes geht verloren.",
                            "Premi di nuovo per uscire. I progressi non salvati andranno persi."};
constexpr Text kOn{"Yes", "Oui", "Sí", "Ja", "Sì"};
constexpr Text kOff{"No", "Non", "No", "Nein", "No"};

constexpr std::array<Text, 4> kPages{{
    {"Saves", "Parties", "Partida", "Stände", "Partita"},
    {"Game", "Jeu", "Juego", "Spiel", "Gioco"},
    {"Screen", "Écran", "Pantalla", "Bild", "Schermo"},
    {"Performance", "Performances", "Rendimiento", "Leistung", "Prestazioni"},
}};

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

const std::vector<Choice> kYesNo{{"0", kOff}, {"1", kOn}};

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

constexpr MenuColor kPanel{16, 24, 58, 245}, kBorder{214, 220, 236, 255}, kGold{240, 200, 96, 255},
    kWhite{240, 242, 250, 255}, kMuted{160, 168, 196, 255}, kRowShade{255, 255, 255, 28};
} // namespace

class GameMenu::Impl {
public:
    Impl(PS2Runtime &runtime, GameConfig &config, SaveSlots &slots, MenuScreen &screen, bool sound,
         std::function<void(int percent)> setScale)
        : m_runtime(runtime), m_config(config), m_slots(slots), m_screen(screen), m_sound(sound),
          m_setScale(std::move(setScale)) {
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
        const uint32_t held = heldButtons() | scriptedButtons();
        const uint32_t pressed = held & ~m_held;
        const bool toggle = menuKey || ((held & kSelect) != 0u && (pressed & (kTriangle | kSquare)) != 0u);
        m_held = held;
        if (toggle && !m_open)
            m_screen.takePicture([this](SlotPicture picture) { m_picture = std::move(picture); });
        if (toggle)
            setOpen(!m_open);
        else if (m_open)
            navigate(pressed | repeated(held, pressed));
        if (const auto outcome = m_slots.takeOutcome()) {
            m_notice = *outcome == SaveSlots::Outcome::Saved ? text(kSaved) + (" " + std::to_string(m_savedSlot + 1))
                       : *outcome == SaveSlots::Outcome::NotNow ? text(kNotNow)
                                                                : text(kSaveFailed);
            m_noticeUntil = now() + (*outcome == SaveSlots::Outcome::Saved ? 2.0 : 4.0);
            readSlot();
        }
    }

    bool visible() const { return m_open || m_slots.saving() || now() < m_noticeUntil || !m_shot.empty(); }

    void paint() {
        if (m_open)
            paintPanel();
        else if (m_slots.saving())
            paintNotice(text(kSaving));
        else if (now() < m_noticeUntil)
            paintNotice(m_notice.c_str());
        if (!m_shot.empty())
            m_screen.capture(std::exchange(m_shot, {}));
    }

    void close() {
        m_config.save();
        m_slots.restartIfAsked();
    }

private:
    const char *text(const Text &text) const { return text[m_language]; }

    // The first press only asks `question`; true for the second one in a row.
    bool confirmed(const Text &question) {
        if (m_confirm == &question)
            return true;
        m_confirm = &question;
        return false;
    }

    void buildRows() {
        Row slot;
        slot.label = {"Slot", "Emplacement", "Ranura", "Platz", "Slot"};
        slot.key = "save_slot";
        slot.fallback = "1";
        static std::array<std::string, SaveSlots::kCount> numbers;
        for (int index = 0; index < SaveSlots::kCount; ++index) {
            numbers[index] = std::to_string(index + 1);
            slot.choices.push_back({numbers[index], same(numbers[index].c_str())});
        }
        slot.apply = [this](const std::string &value) {
            m_slot = std::clamp(std::atoi(value.c_str()) - 1, 0, SaveSlots::kCount - 1);
            readSlot();
        };
        m_rows.push_back(std::move(slot));

        Row save;
        save.label = {"Save here", "Sauvegarder ici", "Guardar aquí", "Hier speichern", "Salva qui"};
        save.press = [this] {
            if (m_slotInfo.used && !confirmed(kConfirmOverwrite))
                return;
            m_savedSlot = m_slot;
            m_slots.save(m_slot, m_picture);
            setOpen(false); // it is saved as the game goes on
        };
        m_rows.push_back(std::move(save));

        Row load;
        load.label = {"Load", "Charger", "Cargar", "Laden", "Carica"};
        load.press = [this] {
            if (!m_slotInfo.loadable || !confirmed(kConfirmLoad))
                return;
            if (m_slots.load(m_slot))
                setOpen(false);
            else {
                m_slotInfo.loadable = false; // the page says so
                m_confirm = nullptr;
            }
        };
        m_rows.push_back(std::move(load));

        Row resume;
        resume.label = {"Back to the game", "Retour au jeu", "Volver al juego", "Zurück zum Spiel", "Torna al gioco"};
        resume.press = [this] { setOpen(false); };
        m_rows.push_back(std::move(resume));

        Row quit;
        quit.label = {"Quit the game", "Quitter le jeu", "Salir del juego", "Spiel beenden", "Esci dal gioco"};
        quit.press = [this] {
            if (!confirmed(kConfirmQuit))
                return;
            setOpen(false);
            m_runtime.requestStop();
        };
        m_rows.push_back(std::move(quit));

        Row language;
        language.page = 1;
        language.label = {"Language", "Langue", "Idioma", "Sprache", "Lingua"};
        language.key = "language";
        language.fallback = "en";
        if (const char *current = std::getenv("PS2X_LANGUAGE"))
            language.fallback = current;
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
        fps.label = {"Show the frame rate", "Afficher les images par seconde", "Mostrar los fps", "Bildrate anzeigen",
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
        skip.choices = {{"0", kOff}, {"auto", same("Auto")}, {"1", same("1")}, {"2", same("2")}};
        skip.apply = [](const std::string &value) { ps2x::hostOptions().frameSkip = frameSkipOf(value); };
        m_rows.push_back(std::move(skip));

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
        geometry.label = {"3D geometry on its own core", "Géométrie 3D sur son propre cœur",
                          "Geometría 3D en otro núcleo", "3D-Geometrie auf eigenem Kern",
                          "Geometria 3D su un altro core"};
        geometry.help = {"Experimental: can speed up places with a lot of 3D.",
                         "Expérimental : peut accélérer les lieux riches en 3D.",
                         "Experimental: puede acelerar las zonas con mucho 3D.",
                         "Experimentell: kann Orte mit viel 3D beschleunigen.",
                         "Sperimentale: può velocizzare le zone con molto 3D."};
        geometry.key = "geometry_thread";
        geometry.fallback = "0";
        geometry.atRestart = true;
        geometry.choices = kYesNo;
        m_rows.push_back(std::move(geometry));

        // The launcher says so when the build with the GPU renderer is there.
        const char *gpuBuild = std::getenv("DQ8_GPU_BUILD");
        if (!gpuBuild || std::string(gpuBuild) != "1")
            return;
        Row renderer;
        renderer.page = 3;
        renderer.label = {"Draw with", "Dessiner avec", "Dibujar con", "Zeichnen mit", "Disegna con"};
        renderer.help = {"Experimental: the graphics chip can be faster in 3D scenes.",
                         "Expérimental : la puce graphique peut être plus rapide en 3D.",
                         "Experimental: la gráfica puede ir más rápida en las zonas 3D.",
                         "Experimentell: Der Grafikchip kann in 3D-Szenen schneller sein.",
                         "Sperimentale: la grafica può essere più veloce nelle scene 3D."};
        renderer.key = "renderer";
        renderer.fallback = "cpu";
        renderer.atRestart = true;
        renderer.choices = {{"cpu", {"Processor", "Processeur", "Procesador", "Prozessor", "Processore"}},
                            {"gpu", {"Graphics chip", "Puce graphique", "Gráfica", "Grafikchip", "Grafica"}}};
        m_rows.push_back(std::move(renderer));

        Row scale;
        scale.page = 3;
        scale.label = {"Graphics chip resolution", "Résolution (puce graphique)", "Resolución con la gráfica",
                       "Auflösung (Grafikchip)", "Risoluzione con la grafica"};
        scale.help = {"Lower is faster and blurrier.", "Plus bas : plus rapide et plus flou.",
                      "Cuanto más baja, más rápido y más borroso.", "Niedriger ist schneller und unschärfer.",
                      "Più bassa: più veloce e più sfocata."};
        scale.key = "gpu_scale";
        scale.fallback = "100";
        scale.atRestart = !m_setScale;
        scale.already = true;
        if (m_setScale)
            scale.apply = [this](const std::string &value) { m_setScale(std::atoi(value.c_str())); };
        scale.choices = {{"100", same("100 %")}, {"75", same("75 %")}, {"50", same("50 %")}};
        m_rows.push_back(std::move(scale));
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
                {"L1", kL1}, {"R1", kR1}, {"ACCEPT", kAccept}};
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

    void setOpen(bool open) {
        if (m_open == open)
            return;
        m_open = open;
        m_confirm = nullptr;
        ps2PadSetCaptured(open);
        m_runtime.eeScheduler().setHostPaused(open);
        ps2_native_iop::setPaused(open);
        if (!open)
            m_config.save();
    }

    std::vector<int> pageRows() const {
        std::vector<int> rows;
        for (size_t index = 0; index < m_rows.size(); ++index)
            if (m_rows[index].page == m_page)
                rows.push_back(static_cast<int>(index));
        return rows;
    }

    void navigate(uint32_t pressed) {
        if (pressed == 0u)
            return;
        const int pages = static_cast<int>(kPages.size());
        if ((pressed & (kL1 | kR1)) != 0u) {
            m_page = (m_page + ((pressed & kR1) != 0u ? 1 : pages - 1)) % pages;
            m_cursor = 0;
            m_confirm = nullptr;
            return;
        }
        const std::vector<int> rows = pageRows();
        const int count = static_cast<int>(rows.size());
        if ((pressed & (kUp | kDown)) != 0u) {
            m_cursor = (m_cursor + ((pressed & kDown) != 0u ? 1 : count - 1)) % count;
            m_confirm = nullptr;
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
            row.chosen = row.key == "volume" ? std::clamp(row.chosen + step, 0, options - 1)
                                             : (row.chosen + step + options) % options;
            const std::string &value = row.choices[row.chosen].value;
            m_config.set(row.key, value);
            if (row.apply)
                row.apply(value);
        }
    }

    float width(const char *string, float size) const { return m_screen.textWidth(string, size); }
    void write(const char *string, float x, float y, float size, MenuColor color) const {
        m_screen.text(string, std::floor(x), std::floor(y), size, color);
    }

    void readSlot() {
        m_slotInfo = m_slots.read(m_slot);
        m_slotPictureStale = true;
    }

    float unitSize() const {
        const float width = m_screen.width(), height = m_screen.height();
        return std::floor(std::max(12.0f, std::min(height / 20.0f, width / 27.0f)));
    }

    // A line over the running game, at the bottom.
    void paintNotice(const char *notice) {
        const float unit = unitSize();
        m_screen.prepareText(static_cast<int>(unit));
        const float wide = width(notice, unit) + unit * 1.6f;
        const MenuBox box{std::floor((m_screen.width() - wide) * 0.5f), std::floor(m_screen.height() - unit * 2.6f), wide,
                          unit * 1.8f};
        m_screen.fill(box, unit * 0.36f, MenuColor{16, 24, 58, 230});
        write(notice, box.x + unit * 0.8f, box.y + unit * 0.4f, unit, kWhite);
    }

    void paintPanel() {
        if (std::exchange(m_slotPictureStale, false))
            m_screen.setPicture(m_slotInfo.picture);
        const float screenWidth = m_screen.width();
        const float screenHeight = m_screen.height();
        // Everything in units of a line of text, sized for the smallest side.
        const float unit = unitSize();
        m_screen.prepareText(static_cast<int>(unit));
        m_screen.fill({0.0f, 0.0f, screenWidth, screenHeight}, 0.0f, MenuColor{0, 0, 0, 130});
        const float panelWidth = std::min(screenWidth - unit, unit * 26.0f);
        // Room for the fullest page, so that the panel keeps its size.
        size_t mostRows = 5u;
        for (int page = 0; page < static_cast<int>(kPages.size()); ++page)
            mostRows = std::max<size_t>(mostRows, std::count_if(m_rows.begin(), m_rows.end(),
                                                                [page](const Row &row) { return row.page == page; }));
        const float panelHeight = unit * std::min(19.5f, 6.8f + 1.65f * static_cast<float>(mostRows));
        const MenuBox panel{std::floor((screenWidth - panelWidth) * 0.5f),
                            std::floor((screenHeight - panelHeight) * 0.5f), panelWidth, panelHeight};
        m_screen.fill(panel, unit * 0.4f, kPanel);
        m_screen.outline(panel, unit * 0.4f, std::max(2.0f, unit * 0.1f), kBorder);

        const float left = panel.x + unit * 1.1f;
        const float right = panel.x + panel.width - unit * 1.1f;
        float y = panel.y + unit * 0.7f;
        write(text(kTitle), left, y, unit * 1.2f, kGold);
        // Pages, right-aligned on the title's line.
        float x = right;
        for (int page = static_cast<int>(kPages.size()) - 1; page >= 0; --page) {
            const char *name = text(kPages[page]);
            x -= width(name, unit);
            write(name, x, y + unit * 0.15f, unit, page == m_page ? kWhite : kMuted);
            if (page == m_page)
                m_screen.fill({x, y + unit * 1.3f, width(name, unit), std::max(2.0f, unit * 0.1f)}, 0.0f, kGold);
            x -= unit * 1.1f;
        }
        y += unit * 2.2f;

        const std::vector<int> rows = pageRows();
        for (size_t index = 0; index < rows.size(); ++index) {
            const Row &row = m_rows[rows[index]];
            const bool here = static_cast<int>(index) == m_cursor;
            // Beside the slot's picture the rows end where it starts.
            const float shade = right - left + (m_page == 0 && index > 0u ? -unit * 8.4f : unit * 0.8f);
            if (here)
                m_screen.fill({left - unit * 0.4f, y - unit * 0.25f, shade, unit * 1.5f}, unit * 0.22f, kRowShade);
            write(text(row.label), left, y, unit, here ? kGold : kWhite);
            if (!row.choices.empty()) {
                const std::string value = std::string("<  ") + text(row.choices[row.chosen].label) + "  >";
                write(value.c_str(), right - width(value.c_str(), unit), y, unit, here ? kGold : kWhite);
            }
            y += unit * 1.65f;
        }

        const Row &selected = m_rows[rows[m_cursor]];
        const float small = unit * 0.8f;
        const float foot = panel.y + panel.height;
        const std::string slotLine = !m_slotInfo.used       ? text(kEmptySlot)
                                     : !m_slotInfo.loadable ? text(kBadSlot)
                                                            : m_slotInfo.date + "    " + m_slotInfo.played;
        const char *help = m_confirm        ? text(*m_confirm)
                           : m_page == 0    ? slotLine.c_str()
                                            : selected.help[m_language];
        if (help)
            write(help, left, foot - unit * 3.9f, small, m_confirm ? kGold : kWhite);
        if (m_page == 0) {
            // The slot's picture, right of the buttons.
            const float height = unit * 6.3f;
            const MenuBox frame{std::floor(right - height * 4.0f / 3.0f), std::floor(panel.y + unit * 4.6f),
                                std::floor(height * 4.0f / 3.0f), std::floor(height)};
            m_screen.fill(frame, 0.0f, MenuColor{0, 0, 0, 160});
            if (!m_slotInfo.picture.rgba.empty())
                m_screen.picture(frame);
            m_screen.outline(frame, 0.0f, std::max(1.0f, unit * 0.06f), kMuted);
        }
        if (selected.atRestart)
            write(text(kAtRestart), left, foot - unit * 2.9f, small, kMuted);
        m_screen.fill({left, std::floor(foot - unit * 1.8f), right - left, 1.0f}, 0.0f, kMuted);
        write(text(kHints), left, foot - unit * 1.4f, small, kMuted);
    }

    PS2Runtime &m_runtime;
    GameConfig &m_config;
    SaveSlots &m_slots;
    MenuScreen &m_screen;
    bool m_sound;
    std::function<void(int percent)> m_setScale; // none: at the next start
    std::vector<Row> m_rows;
    int m_slot = 0;
    SaveSlots::Slot m_slotInfo;
    bool m_slotPictureStale = true;
    SlotPicture m_picture;
    int m_savedSlot = 0;
    std::string m_notice;
    double m_noticeUntil = 0.0;
    int m_language = kEnglish;
    bool m_open = false;
    const Text *m_confirm = nullptr; // the question waiting for a second press
    int m_page = 0;
    int m_cursor = 0;
    uint32_t m_held = 0u;
    double m_repeatAt = 0.0;
    std::vector<Step> m_script;
    double m_scriptStart = -1.0;
    std::string m_shot;
};

GameMenu::GameMenu(PS2Runtime &runtime, GameConfig &config, SaveSlots &slots, MenuScreen &screen, bool sound,
                   std::function<void(int percent)> setScale)
    : m_impl(std::make_unique<Impl>(runtime, config, slots, screen, sound, std::move(setScale))) {}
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
