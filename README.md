# CAP – Clone Any Playstyle

[![CI](https://github.com/erwinsmithsurvey-collab/CAP/actions/workflows/ci.yml/badge.svg)](https://github.com/erwinsmithsurvey-collab/CAP/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Platform: Windows](https://img.shields.io/badge/platform-Windows-lightgrey)

**English** · [Deutsch](#deutsch)

**Play for a few minutes and an AI learns to play like you. In any game.**

CAP is a game-agnostic **behavior cloning** toolkit. It watches you play the way a person sitting next to you would:
it only sees the screen, your keys and your mouse. From that it trains a small convolutional network that then plays
on its own. CAP knows nothing about any specific game; everything game-specific lives in a small TOML **profile**.

```
 you play ──► record ──► train ──► play ──► your clone plays
             frames,      CNN       you can    │
             keys, mouse,           take over ◄┘ corrections make it better (DAgger)
             on-screen text
```

### Features

- **Vision:** captures the game window, even if it moves or is resized
- **Keyboard and mouse:** learns keys, mouse buttons and mouse movement (aiming, looking around). Mouse input is read
  via Windows *Raw Input*, so it also works in 3D games that lock the cursor.
- **Text sense:** finds words from your profile on screen (OCR via EasyOCR), e.g. rarities, warnings or enemy names,
  and learns how *you* react to them.
- **Corrections (DAgger):** while the clone plays, just take over. Your corrections are recorded and weighted double
  in the next training run.
- **Calibrated style:** per-key thresholds are tuned so the clone presses each key **as often as you do**; mouse
  direction and distance are sampled from the predicted distribution instead of always taking the most likely bin.
- **Test bench (`cap pruefen`):** checks whether the clone really reacts to the screen or just memorized a routine:
  leave-one-session-out evaluation, shuffled-frame ablation, a nearest-neighbor "copycat" baseline and key-press
  style statistics.
- **Safe by design:** reads pixels only and sends only keyboard/mouse input. No memory reading, no game modification.
  F10 quits, moving the mouse to the top-left corner is an emergency stop, and the clone only acts while the game
  window is in the foreground.

### Quick start (Windows, Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
# NVIDIA GPU (optional, incl. RTX 50xx):
.venv\Scripts\python -m pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m cap selbsttest            # self-test without any game

.venv\Scripts\python -m cap neu "My Game" --fenster "Window title"   # create profile
.venv\Scripts\python -m cap aufnehmen  -p mygame    # record (F8 on/off, F10 save)
.venv\Scripts\python -m cap trainieren -p mygame    # train
.venv\Scripts\python -m cap spielen    -p mygame    # clone plays (F8 on/off, take over to correct)
.venv\Scripts\python -m cap pruefen    -p mygame    # does it really play, or just copy?
```

Commands and identifiers are German (`aufnehmen` = record, `trainieren` = train, `spielen` = play,
`pruefen` = evaluate); the full command reference is below.

### Fair play

CAP is meant for learning, research and games where nobody is disadvantaged.
**Do not use it in competitive or multiplayer games against other people.** Many games forbid automation in their
terms of service. You are responsible for your account.

### Roadmap

- Goals and rewards: let the clone practice on its own (reinforcement learning on top of imitation)
- Learning a map to navigate to places on purpose
- Linux and macOS support

Contributions are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Deutsch

**Spiel ein paar Minuten, und eine KI lernt, so zu spielen wie du. In jedem Spiel.**

CAP schaut dir beim Spielen über die Schulter: Es sieht nur den Bildschirm, deine Tasten und deine Maus,
genau wie ein Mensch neben dir. Daraus trainiert es ein neuronales Netz, das danach selbst spielt.
CAP kennt kein einziges Spiel. Alles Spielspezifische steht in einem kleinen **Profil**, das du selbst anlegst.

```
 du spielst ──► aufnehmen ──► trainieren ──► spielen ──► dein Klon spielt
               Bild, Tasten,   neuronales     du kannst     │
               Maus, Texte     Netz           eingreifen ◄──┘ Korrekturen machen ihn besser
```

## Was CAP kann

- **Sehen:** nimmt das Spielfenster auf, auch wenn es sich bewegt oder die Größe ändert
- **Tastatur und Maus:** lernt Tasten, Mausklicks und Mausbewegungen (Zielen, Umschauen). Die Maus wird über
  *Raw Input* gelesen und funktioniert deshalb auch in 3D-Spielen, die den Mauszeiger festhalten.
- **Lesen (Text-Sinn):** sucht Wörter, die du im Profil einträgst, live im Bild, z. B. Seltenheiten, Warnungen
  oder Gegnernamen. Der Klon lernt, wie *du* auf diese Wörter reagierst.
- **Korrigieren:** Während der Klon spielt, greifst du einfach ein. Deine Korrektur wird aufgenommen und
  zählt beim nächsten Training doppelt.
- **Sicher:** liest nur Pixel, sendet nur Tasten und Maus. CAP verändert kein Spiel und liest keinen Spielspeicher.
  F10 beendet, Maus in die linke obere Bildschirmecke ist die Notbremse, und gespielt wird nur,
  solange das Spielfenster vorne ist.

## Fair Play

CAP ist zum Lernen, Experimentieren und für Spiele gedacht, in denen niemand benachteiligt wird.
**Benutze CAP nicht in Wettkampf-Spielen oder gegen andere Spieler.** Viele Spiele und Plattformen verbieten
automatisches Spielen in ihren Regeln, auch wenn es niemandem schadet. Lies die Regeln deines Spiels.
Du bist selbst für deinen Account verantwortlich. Zum Testen am besten einen Zweit-Account oder ein eigenes Spiel benutzen.

## Installation (Windows)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m cap selbsttest
```
Die dritte Zeile installiert PyTorch für NVIDIA-Grafikkarten (auch RTX 50xx). Ohne NVIDIA-Karte kannst du sie weglassen.

## Schnellstart

```powershell
# 1. Profil für dein Spiel anlegen (danach profile/meinspiel.toml öffnen und anpassen)
.venv\Scripts\python -m cap neu "Mein Spiel" --fenster "Fenstertitel des Spiels"

# 2. Spielen und aufnehmen lassen: ins Spiel klicken, F8 = Aufnahme an/aus, F10 = speichern
.venv\Scripts\python -m cap aufnehmen -p meinspiel

# 3. Trainieren
.venv\Scripts\python -m cap trainieren -p meinspiel

# 4. Klon spielen lassen: ins Spiel klicken, F8 = KI an/aus, selbst eingreifen = korrigieren
.venv\Scripts\python -m cap spielen -p meinspiel

# 5. Pruefen: spielt der Klon selbst, oder kopiert er nur? (am besten mit 2 oder mehr Aufnahmen)
.venv\Scripts\python -m cap pruefen -p meinspiel
```

## Ein Profil

```toml
name = "Mein Spiel"
fenster = "Roblox"          # Teil des Fenstertitels
fps = 10                    # Blicke pro Sekunde
bild = [160, 90]            # Bildgröße für die KI
stapel = 3                  # so viele Bilder hintereinander sieht die KI
tasten = ["w", "a", "s", "d", "space"]

[maus]
an = true
tasten = ["links", "rechts"]

[text]
woerter = ["SELTEN", "EPISCH", "LEGENDAER"]   # Wörter, auf die die KI achten soll
bereich = [0.3, 0.3, 0.7, 0.6]                # wo gesucht wird (links, oben, rechts, unten)
```
Die Vorlage mit allen Erklärungen: [`profile/vorlage.toml`](profile/vorlage.toml).
Deine eigenen Profile, Aufnahmen und Modelle werden nicht ins Repo hochgeladen (siehe `.gitignore`).

## Alle Befehle

| Befehl | Was er macht |
|---|---|
| `python -m cap neu "Name" --fenster "Titel"` | Profil anlegen |
| `python -m cap aufnehmen -p name` | zuschauen und aufnehmen |
| `python -m cap trainieren -p name [--runden 15]` | lernen |
| `python -m cap spielen -p name [--schwelle 0.5] [--maus-faktor 1.0]` | Klon spielt, du kannst eingreifen |
| `python -m cap pruefen -p name [--runden 10] [--faelle 3]` | messen, ob der Klon selbst spielt oder nur kopiert |
| `python -m cap text -p name` | live zeigen, welche Profil-Wörter erkannt werden (F8 = Screenshot) |
| `python -m cap textbild -p name bild.png` | Texterkennung an einem Bild testen |
| `python -m cap zeigen -p name` | ein Bild so speichern, wie die KI es sieht |
| `python -m cap selbsttest` | prüft Installation, Training und Vorhersage |

## Wie es funktioniert

1. **Zuschauen:** 10-mal pro Sekunde wird das Spielfenster verkleinert und mit deinen Tasten, Maustasten,
   deiner Mausbewegung und den erkannten Wörtern gespeichert.
2. **Lernen:** Ein Faltungsnetz (CNN) bekommt die letzten Bilder und die erkannten Wörter und soll vorhersagen,
   was du getan hast: welche Tasten, und wie weit die Maus in welche Richtung ging (in 11 Stufen).
3. **Nachmachen:** Beim Training wird für jede Taste ausgemessen, ab welcher Sicherheit der Klon drücken soll,
   damit er sie **genauso oft drückt wie du**. Genauso bei der Maus: Er bewegt sie ungefähr so oft wie du,
   und Richtung und Weite werden aus seinen Wahrscheinlichkeiten ausgelost. Ist er unsicher, schaut er mal
   links, mal rechts, statt die Kamera stur im Kreis zu drehen.
4. **Korrigieren:** Wenn der Klon in eine Lage kommt, die du ihm nie gezeigt hast, macht er Fehler. Deine Korrekturen
   zeigen ihm genau diese Lagen. (In der Forschung heißt diese Idee *DAgger*.)

## Pruefstand: spielt der Klon selbst?

Ein Klon kann im normalen Test gut aussehen und trotzdem nur auswendig gelernt haben, weil der normale Test
das Ende derselben Aufnahme nimmt. `python -m cap pruefen` ist strenger:

| Messung | Wie | Woran man ein Problem erkennt |
|---|---|---|
| **Neue Sitzung** | Eine ganze Aufnahme wird beim Lernen weggelassen und nur zum Pruefen benutzt | Der Klon ist dort viel schlechter als in der gleichen Sitzung |
| **Schaut aufs Bild** | Dieselbe Pruefung mit vertauschten Bildern | Er wird kaum schlechter: Er spielt eine feste Routine ab, statt zu reagieren |
| **Mehr als auswendig** | Vergleich mit einem reinen Kopierer, der das aehnlichste Trainingsbild sucht und nachmacht | Der Kopierer ist genauso gut: Der Klon hat nichts Allgemeines gelernt |
| **Stil** | Wie oft und wie lange druecken du und der Klon jede Taste? | Er haelt Tasten viel laenger oder kuerzer als du |

Jedes Ergebnis landet in `modelle/<profil>_pruefung.json`, damit du siehst, ob eine Aenderung wirklich hilft.
Fuer eine ehrliche Pruefung brauchst du mindestens **zwei Aufnahmen** an verschiedenen Orten oder in verschiedenen Runden.

## Experimente

| Was du änderst | Frage |
|---|---|
| `stapel` | Spielt der Klon besser, wenn er mehr Bilder hintereinander sieht? |
| `bild` | Wie klein darf das Bild sein, bevor die KI nichts mehr erkennt? |
| `fps` | Hilft es, öfter hinzuschauen? |
| `--schwelle` | Ohne: Der Klon drückt jede Taste so oft wie du. Mit 0.3 = mutiger Klon, 0.7 = vorsichtiger Klon |
| `--maus-faktor` | 0.5 = ruhigere Kamera, 1.5 = wildere Kamera |
| `--runden` | Ab wann lernt die KI nur noch auswendig? (Der Test-Wert steigt wieder.) |
| Korrektur-Runden | Wie viel besser wird der Klon nach 1, 2, 3 Runden? |
| `[text] woerter` | Spielt der Klon klüger, wenn er Texte lesen kann? |

## Grenzen und nächste Schritte

CAP ahmt nach, es versteht nicht, *warum* du etwas tust. Es hat kein Ziel. Geplant:
- **Ziele und Belohnung:** Der Klon übt selbst und wird durch Belohnung besser (Reinforcement Learning).
- **Karte lernen:** Orte wiedererkennen, um gezielt irgendwohin zu gehen.
- **Linux und macOS**

## Projektstruktur

```
cap/
  __main__.py    Befehle
  profil.py      Spielprofile laden und anlegen
  fenster.py     Spielfenster finden und aufnehmen
  eingabe.py     Tastatur und Maus lesen (Raw Input) und senden
  sinne.py       Text-Sinn (Texterkennung mit EasyOCR)
  modell.py      das neuronale Netz
  daten.py       Aufnahmen speichern und laden
  aufnehmen.py   zuschauen
  trainieren.py  lernen
  spielen.py     nachmachen und korrigieren
  pruefen.py     Pruefstand: selbst spielen oder nur kopieren?
  sehen.py       hineinschauen: was sieht und liest die KI?
  selbsttest.py  Test ohne Spiel
profile/
  vorlage.toml   Vorlage für neue Profile
```

## Lizenz

MIT, siehe [LICENSE](LICENSE).
