// What the menu says, in the languages of the PAL disc. It speaks the one the
// game is set to.
#pragma once

#include <array>
#include <cstddef>

namespace dq8::menu_text {

enum Language { kEnglish, kFrench, kSpanish, kGerman, kItalian, kLanguages };
inline constexpr std::array<const char *, kLanguages> kLanguageCodes{"en", "fr", "es", "de", "it"};
inline constexpr std::array<const char *, kLanguages> kLanguageNames{"English", "Français", "Español", "Deutsch",
                                                                     "Italiano"};

using Text = std::array<const char *, kLanguages>;
constexpr Text same(const char *text) { return {text, text, text, text, text}; }

inline constexpr Text kSubtitle{"The Journey of the Cursed King", "L'Odyssée du roi maudit",
                                "El periplo del Rey Maldito", "Die Reise des verwunschenen Königs",
                                "L'Odissea del Re maledetto"};

// The start menu.
inline constexpr Text kContinue{"Continue", "Continuer", "Continuar", "Fortsetzen", "Continua"};
inline constexpr Text kSavedGames{"Saved games", "Parties sauvegardées", "Partidas guardadas", "Spielstände",
                                  "Partite salvate"};
inline constexpr Text kFromTitle{"Start from the title", "Démarrer au titre", "Empezar desde el título",
                                 "Beim Titel beginnen", "Inizia dal titolo"};
inline constexpr Text kSettings{"Settings", "Réglages", "Ajustes", "Einstellungen", "Impostazioni"};
inline constexpr Text kQuit{"Quit", "Quitter", "Salir", "Beenden", "Esci"};
inline constexpr Text kContinueHelp{"Go on from the last game you saved.", "Reprend la dernière partie sauvegardée.",
                                    "Sigue en la última partida que guardaste.",
                                    "Weiter mit dem letzten Spielstand.",
                                    "Riprende l'ultima partita salvata."};
inline constexpr Text kSavedGamesHelp{"Choose another game, or erase those you do not want.",
                                      "Choisissez une autre partie, ou effacez-en.",
                                      "Elige otra partida, o borra las que no quieras.",
                                      "Einen anderen Spielstand wählen oder löschen.",
                                      "Scegli un'altra partita, o cancellane."};
inline constexpr Text kFromTitleHelp{"The game as always, with its adventure logs.",
                                     "Le jeu normal, avec ses journaux d'aventure.",
                                     "Arranca el juego normal, con sus registros de aventura.",
                                     "Das normale Spiel mit seinen Abenteuerlogbüchern.",
                                     "Il gioco normale, con i suoi diari d'avventura."};
inline constexpr Text kSettingsHelp{"Language, volume, screen and performance.",
                                    "Langue, volume, écran et performances.",
                                    "Idioma, volumen, pantalla y rendimiento.",
                                    "Sprache, Lautstärke, Bild und Leistung.",
                                    "Lingua, volume, schermo e prestazioni."};
inline constexpr Text kQuitHelp{"Back to the console's list of games.", "Retour à la liste des jeux de la console.",
                                "Vuelve a la lista de juegos de la consola.", "Zurück zur Spieleliste der Konsole.",
                                "Torna all'elenco dei giochi della console."};

// Saved games.
inline constexpr Text kSlot{"Slot", "Emplacement", "Ranura", "Platz", "Slot"};
inline constexpr Text kEmptySlot{"Empty", "Vide", "Vacía", "Leer", "Vuoto"};
inline constexpr Text kLatest{"Latest", "Dernière", "Última", "Neuester", "Ultima"};
inline constexpr Text kPlayed{"played", "de jeu", "jugados", "gespielt", "di gioco"};
inline constexpr Text kToday{"Today", "Aujourd'hui", "Hoy", "Heute", "Oggi"};
inline constexpr Text kYesterday{"Yesterday", "Hier", "Ayer", "Gestern", "Ieri"};
inline constexpr Text kBadSlot{"Damaged or old", "Abîmé ou ancien", "Dañada o antigua", "Beschädigt oder alt",
                               "Danneggiato o vecchio"};
inline constexpr Text kCannotLoad{"Damaged, or saved by another version of the port.",
                                  "Endommagé, ou sauvegardé par une autre version du portage.",
                                  "Dañada, o guardada con otra versión del port.",
                                  "Beschädigt oder von einer anderen Version des Ports.",
                                  "Danneggiato, o salvato da un'altra versione del port."};
inline constexpr Text kNothingHere{"This slot is empty.", "Cet emplacement est vide.", "Esta ranura está vacía.",
                                   "Dieser Platz ist leer.", "Questo slot è vuoto."};

// What the buttons do.
inline constexpr Text kAcceptHint{"Accept", "Accepter", "Aceptar", "Annehmen", "Accetta"};
inline constexpr Text kChangeHint{"Change", "Changer", "Cambiar", "Ändern", "Cambia"};
inline constexpr Text kBackHint{"Back", "Retour", "Volver", "Zurück", "Indietro"};
inline constexpr Text kLoadHint{"Load", "Charger", "Cargar", "Laden", "Carica"};
inline constexpr Text kEraseHint{"Erase", "Effacer", "Borrar", "Löschen", "Cancella"};

// Questions; # is the number of the slot.
inline constexpr Text kYes{"Yes", "Oui", "Sí", "Ja", "Sì"};
inline constexpr Text kNo{"No", "Non", "No", "Nein", "No"};
inline constexpr Text kAskReplace{"Replace what is in slot #?", "Remplacer le contenu de l'emplacement # ?",
                                  "¿Sustituir lo que hay en la ranura #?", "Den Inhalt von Platz # ersetzen?",
                                  "Sostituire il contenuto dello slot #?"};
inline constexpr Text kAskLoad{"Load this game? Unsaved progress is lost.",
                               "Charger cette partie ? La progression non sauvegardée sera perdue.",
                               "¿Cargar esta partida? Se pierde lo que no hayas guardado.",
                               "Diesen Spielstand laden? Nicht Gespeichertes geht verloren.",
                               "Caricare questa partita? I progressi non salvati andranno persi."};
inline constexpr Text kAskErase{"Erase the game in slot #? This cannot be undone.",
                                "Effacer la partie de l'emplacement # ? C'est définitif.",
                                "¿Borrar la partida de la ranura #? No se puede deshacer.",
                                "Den Spielstand auf Platz # löschen? Das ist endgültig.",
                                "Cancellare la partita dello slot #? È definitivo."};
inline constexpr Text kAskStartMenu{"Go to the start menu? Unsaved progress is lost.",
                                    "Aller au menu de départ ? La progression non sauvegardée sera perdue.",
                                    "¿Volver al menú de inicio? Se pierde lo que no hayas guardado.",
                                    "Zum Startmenü? Nicht Gespeichertes geht verloren.",
                                    "Andare al menu iniziale? I progressi non salvati andranno persi."};
inline constexpr Text kAskQuit{"Quit the game?", "Quitter le jeu ?", "¿Salir del juego?", "Das Spiel beenden?",
                               "Uscire dal gioco?"};

// Notices.
inline constexpr Text kSaving{"Saving...", "Sauvegarde...", "Guardando...", "Speichern...", "Salvataggio..."};
inline constexpr Text kLoading{"Loading...", "Chargement...", "Cargando...", "Laden...", "Caricamento..."};
inline constexpr Text kSaved{"Saved in slot #", "Sauvegardé dans l'emplacement #", "Guardado en la ranura #",
                             "Gespeichert auf Platz #", "Salvato nello slot #"};
inline constexpr Text kErased{"Slot # erased", "Emplacement # effacé", "Ranura # borrada", "Platz # gelöscht",
                              "Slot # cancellato"};
inline constexpr Text kNotNow{"The game cannot be saved here (during a video, for example).",
                              "Impossible de sauvegarder ici (pendant une vidéo, par exemple).",
                              "Aquí no se puede guardar (durante un vídeo, por ejemplo).",
                              "Hier kann nicht gespeichert werden (etwa während eines Videos).",
                              "Qui non si può salvare (durante un video, per esempio)."};
inline constexpr Text kSaveFailed{"Could not save. Is the card full?", "Échec de la sauvegarde. Carte pleine ?",
                                  "No se ha podido guardar. ¿Está llena la tarjeta?",
                                  "Speichern fehlgeschlagen. Ist die Karte voll?",
                                  "Salvataggio non riuscito. Scheda piena?"};
inline constexpr Text kEraseFailed{"Could not erase it.", "Impossible de l'effacer.", "No se ha podido borrar.",
                                   "Löschen fehlgeschlagen.", "Impossibile cancellare."};

// The pages of the settings.
inline constexpr std::array<Text, 4> kPages{{
    {"Saves", "Parties", "Partida", "Stände", "Partita"},
    {"Game", "Jeu", "Juego", "Spiel", "Gioco"},
    {"Screen", "Écran", "Pantalla", "Bild", "Schermo"},
    {"Performance", "Performances", "Rendimiento", "Leistung", "Prestazioni"},
}};
inline constexpr Text kVersion{"Version", "Version", "Versión", "Version", "Versione"};
inline constexpr Text kAtRestart{"Applied at the next start.", "Appliqué au prochain démarrage.",
                                 "Se aplica al reiniciar el juego.", "Gilt ab dem nächsten Start.",
                                 "Si applica al prossimo avvio."};

} // namespace dq8::menu_text
