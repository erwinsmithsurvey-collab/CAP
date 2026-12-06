"""Hineinschauen: Was sieht und liest die KI?"""
import time

import numpy as np

from .eingabe import TASTE_ENDE, TASTE_START, Tastatur
from .fenster import Kamera, finde_fenster
from .profil import WURZEL
from .sinne import TextSinn, zeichne


def text_live(profil):
    """Zeigt live, welche Profil-Woerter im Suchbereich stehen. Drueckt keine Tasten."""
    if not profil.text_woerter:
        print("Dieses Profil hat keine Woerter unter [text] woerter = [...].")
        return
    hwnd, titel = finde_fenster(profil.fenster)
    if not hwnd:
        print(f'Kein Fenster mit "{profil.fenster}" im Titel gefunden.')
        return
    sinn = TextSinn(profil.text_woerter, profil.text_bereich)
    print(f'Spielfenster: "{titel}". Lade Texterkennung ...')
    sinn.leser()
    print(f"Bereit.  {TASTE_START.upper()} = Screenshot mit allem Gelesenen   {TASTE_ENDE.upper()} = beenden\n")
    kamera, tastatur = Kamera(hwnd, profil.bild), Tastatur()
    letzte, gesehen = None, {}
    try:
        while True:
            e = tastatur.ereignisse()
            if TASTE_ENDE in e:
                break
            voll = kamera.voll()
            if voll is None:
                time.sleep(0.3)
                continue
            if TASTE_START in e:
                ordner = WURZEL / "sichtungen"
                ordner.mkdir(exist_ok=True)
                datei = ordner / f"sicht_{time.strftime('%H%M%S')}.png"
                zeichne(voll, sinn.lies(voll), datei)
                print(f"\n  Gespeichert: sichtungen/{datei.name}")
            v = sinn.vektor(voll)
            jetzt = tuple(w for w, an in zip(profil.text_woerter, v) if an)
            if jetzt != letzte:
                letzte = jetzt
                for w in jetzt:
                    gesehen[w] = gesehen.get(w, 0) + 1
                print(f"{time.strftime('%H:%M:%S')}  sieht: {', '.join(jetzt) if jetzt else '-'}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        tastatur.stopp()
        if gesehen:
            print("\nGesehen: " + ", ".join(f"{w} x{gesehen[w]}" for w in profil.text_woerter if w in gesehen))


def text_bild(profil, pfad):
    """Texterkennung an einem gespeicherten Bild testen."""
    from PIL import Image
    voll = np.asarray(Image.open(pfad).convert("RGB"))
    sinn = TextSinn(profil.text_woerter, profil.text_bereich)
    funde = sinn.lies(voll)
    for text, box, sicher, i in funde:
        extra = f"  -> {profil.text_woerter[i]}" if i is not None else ""
        print(f"{text!r:34} sicher {sicher:.0%}{extra}")
    print("\nIm Suchbereich gesehen:", [w for w, an in zip(profil.text_woerter, sinn.vektor(voll)) if an] or "-")
    zeichne(voll, funde, WURZEL / "erkannt.png")
    print("Gespeichert: erkannt.png")


def zeige_aufnahme(profil):
    """Speichert ein Bild aus der neuesten Aufnahme so, wie die KI es sieht."""
    from PIL import Image
    dateien = sorted(profil.daten_ordner.glob("*.npz"), key=lambda p: p.stat().st_mtime)
    if not dateien:
        print("Keine Aufnahme fuer dieses Profil.")
        return
    d = np.load(dateien[-1])
    b = d["bilder"][len(d["bilder"]) // 2]
    h, w, _ = b.shape
    print(f"{dateien[-1].name}: {len(d['bilder'])} Bilder, je {w} x {h} Pixel x 3 Farben = {w * h * 3} Zahlen")
    Image.fromarray(b).resize((w * 5, h * 5), Image.NEAREST).save(WURZEL / "ki_sicht.png")
    print("Gespeichert: ki_sicht.png")
