"""Dein Klon spielt. Du kannst jederzeit eingreifen, und deine Korrektur wird aufgenommen."""
import time
from collections import deque

import numpy as np
import torch

from .daten import Sammler
from .eingabe import TASTE_ENDE, TASTE_START, Maus, Steuerung, Tastatur
from .fenster import Kamera, finde_fenster, ist_vorne
from .modell import lade_modell, maus_bewegung
from .sinne import TextSinn


def spielen(profil, schwelle=None, maus_faktor=1.0):
    if not profil.modell_datei.exists():
        print("Noch kein Modell fuer dieses Profil. Zuerst: python -m cap trainieren")
        return
    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    netz, stand = lade_modell(profil.modell_datei, geraet)
    if stand["aktionen"] != profil.aktionen or stand["woerter"] != profil.text_woerter:
        print("Das Profil wurde seit dem Training geaendert. Bitte neu trainieren.")
        return
    hwnd, titel = finde_fenster(profil.fenster)
    if not hwnd:
        print(f'Kein Fenster mit "{profil.fenster}" im Titel gefunden. Starte zuerst das Spiel.')
        return
    sinn = TextSinn(profil.text_woerter, profil.text_bereich)
    if len(sinn):
        print("Lade Texterkennung ...")
        sinn.leser()
    print(f'Profil: {profil.name}   Spielfenster: "{titel}"')
    print(f"{TASTE_START.upper()} = KI an/aus   {TASTE_ENDE.upper()} = beenden   Selbst eingreifen = du uebernimmst")
    print("Notbremse: Maus in die linke obere Bildschirmecke\n")

    kamera, tastatur = Kamera(hwnd, profil.bild), Tastatur()
    maus = Maus()
    steuerung = Steuerung(tastatur, maus)
    tasten = [a for a in profil.aktionen if not a.startswith("maus_")]
    maustasten = [a[5:] for a in profil.aktionen if a.startswith("maus_")]
    # Ab welcher Sicherheit gedrueckt wird: beim Training ausgemessen, oder fest mit --schwelle
    schwellen = np.array(stand.get("schwellen") or [0.5] * len(profil.aktionen))
    if schwelle is not None:
        schwellen[:] = schwelle
    gedrueckt = np.zeros(len(profil.aktionen), bool)
    zufall = np.random.default_rng()
    verlauf = deque(maxlen=profil.stapel)
    korrektur, ki_an, neues_stueck = Sammler(), False, True
    try:
        while True:
            t0 = time.perf_counter()
            if TASTE_ENDE in (e := tastatur.ereignisse()):
                break
            if TASTE_START in e:
                ki_an = not ki_an
                steuerung.alle_los()
                gedrueckt[:] = False
                print("\nKI SPIELT" if ki_an else "\nKI aus")
            bewegung = maus.nimm()
            voll = kamera.voll() if ist_vorne(hwnd) else None
            if voll is None:
                steuerung.alle_los()
                neues_stueck = True
                time.sleep(0.1)
                continue
            bild, sinne = kamera.klein(voll), sinn.vektor(voll)
            verlauf.append(bild)

            if ki_an and len(verlauf) == profil.stapel:
                mensch = np.concatenate([tastatur.vektor(tasten), maus.vektor(maustasten)])
                if mensch.any() or (profil.maus and abs(bewegung[0]) + abs(bewegung[1]) > 3):
                    # Du greifst ein: KI laesst los, dein Spielzug wird gespeichert
                    steuerung.alle_los()
                    gedrueckt[:] = False
                    if not neues_stueck:
                        korrektur.maus_nachtragen(*bewegung)
                    korrektur.neu(bild, mensch, sinne, neues_stueck)
                    neues_stueck = False
                    print(f"\r  Du korrigierst ... ({len(korrektur)} Bilder)                     ", end="", flush=True)
                else:
                    if not neues_stueck:
                        korrektur.maus_nachtragen(*bewegung)
                    neues_stueck = True
                    x = torch.from_numpy(np.concatenate(list(verlauf), axis=2)).permute(2, 0, 1).float().div(255)
                    s = torch.from_numpy(sinne.astype(np.float32))
                    with torch.no_grad():
                        ak, ma = netz(x.unsqueeze(0).to(geraet), s.unsqueeze(0).to(geraet))
                    p = torch.sigmoid(ak)[0].cpu().numpy()
                    # Etwas Abstand zur Schwelle, damit eine Taste nicht staendig an/aus flackert
                    gedrueckt = np.where(gedrueckt, p > schwellen - 0.05, p > schwellen + 0.05)
                    for k, name in enumerate(profil.aktionen):
                        steuerung.setze(name, bool(gedrueckt[k]))
                    anzeige = " ".join(f"{n}:{'X' if gedrueckt[k] else '.'}" for k, n in enumerate(profil.aktionen))
                    if ma is not None:
                        dx, dy = maus_bewegung(torch.softmax(ma[0], -1).cpu().numpy(), stand.get("maus_schwellen"), zufall) * maus_faktor
                        steuerung.bewege(dx, dy)
                        anzeige += f"  maus:{dx:+4.0f},{dy:+4.0f}"
                    if len(sinn) and sinne.any():
                        anzeige += "  sieht: " + ",".join(w for w, v in zip(profil.text_woerter, sinne) if v)
                    print(f"\r  {anzeige}          ", end="", flush=True)
            rest = 1 / profil.fps - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)
    except KeyboardInterrupt:
        pass
    except steuerung.notbremse:
        print("\nNotbremse ausgeloest.")
    finally:
        steuerung.alle_los()
        tastatur.stopp()
        maus.stopp()
        if len(korrektur):
            korrektur.speichere(profil, "korrektur")
            print("Trainiere neu (python -m cap trainieren), damit der Klon aus deinen Korrekturen lernt.")
