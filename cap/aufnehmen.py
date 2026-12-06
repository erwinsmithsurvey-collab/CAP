"""Die KI schaut dir beim Spielen zu: Bild, Tasten, Maus und (optional) Texte."""
import time

import numpy as np

from .daten import Sammler
from .eingabe import TASTE_ENDE, TASTE_START, Maus, Tastatur
from .fenster import Kamera, finde_fenster, ist_vorne
from .sinne import TextSinn


def aufnehmen(profil):
    hwnd, titel = finde_fenster(profil.fenster)
    if not hwnd:
        print(f'Kein Fenster mit "{profil.fenster}" im Titel gefunden. Starte zuerst das Spiel.')
        return
    sinn = TextSinn(profil.text_woerter, profil.text_bereich)
    print(f'Profil: {profil.name}   Spielfenster: "{titel}"')
    print(f"Aufgenommen wird: {', '.join(profil.aktionen)}" + (" + Mausbewegung" if profil.maus else ""))
    if len(sinn):
        print(f"Text-Sinn achtet auf: {', '.join(profil.text_woerter)}  (lade Texterkennung ...)")
        sinn.leser()
    print(f"\n{TASTE_START.upper()} = Aufnahme an/aus   {TASTE_ENDE.upper()} = speichern und beenden\n")

    kamera, tastatur = Kamera(hwnd, profil.bild), Tastatur()
    maus = Maus() if profil.maus else None
    tasten = [a for a in profil.aktionen if not a.startswith("maus_")]
    maustasten = [a[5:] for a in profil.aktionen if a.startswith("maus_")]
    daten, aufnahme, neues_stueck = Sammler(), False, True
    try:
        while True:
            t0 = time.perf_counter()
            if TASTE_ENDE in (e := tastatur.ereignisse()):
                break
            if TASTE_START in e:
                aufnahme, neues_stueck = not aufnahme, True
                print("\nAufnahme LAEUFT" if aufnahme else "\nAufnahme pausiert")
            bewegung = maus.nimm() if maus else (0, 0)
            if aufnahme and ist_vorne(hwnd) and (voll := kamera.voll()) is not None:
                if not neues_stueck:
                    daten.maus_nachtragen(*bewegung)
                aktion = np.concatenate([tastatur.vektor(tasten), maus.vektor(maustasten) if maus else np.zeros(0, np.uint8)])
                daten.neu(kamera.klein(voll), aktion, sinn.vektor(voll), neues_stueck)
                neues_stueck = False
                if len(daten) % profil.fps == 0:
                    print(f"\r  {len(daten) / profil.fps:5.0f} Sekunden aufgenommen", end="", flush=True)
            else:
                neues_stueck = True
            rest = 1 / profil.fps - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)
    except KeyboardInterrupt:
        pass
    finally:
        tastatur.stopp()
        if maus:
            maus.stopp()
        daten.speichere(profil, "aufnahme")
