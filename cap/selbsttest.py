"""Prueft Installation, Training und Vorhersage ohne Spiel.

Kuenstliche Aufgabe, die alle Teile der KI braucht:
- Block links im Bild  -> Taste "a" und Maus nach links
- Block rechts im Bild -> Taste "d" und Maus nach rechts
- Text-Sinn meldet "ZIEL" -> linke Maustaste
"""
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .daten import Sammler
from .modell import lade_modell, maus_bewegung
from .profil import Profil
from .pruefen import pruefe
from .trainieren import trainiere


def selbsttest():
    print(f"PyTorch {torch.__version__}, Grafikkarte: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'keine (CPU)'}")
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        prof = Profil(name="selbsttest", fenster="-", bild=(96, 54), stapel=2, tasten=["a", "d"],
                      maus=True, maus_tasten=["links"], text_woerter=["ZIEL"])

        def beispiel(links, ziel):
            b = rng.integers(0, 60, (54, 96, 3), dtype=np.uint8)
            x = 8 if links else 70
            b[20:34, x:x + 16] = 255
            aktion = np.array([links, not links, ziel], np.uint8)
            return b, aktion, np.array([ziel], np.uint8), (-50 if links else 50)

        s = Sammler()
        for i in range(1200):
            links, ziel = bool(rng.random() < .5), bool(rng.random() < .3)
            b, a, sinn, dx = beispiel(links, ziel)
            s.neu(b, a, sinn, i % 40 == 0)
            s.maus_nachtragen(dx, 0)
        alt = Profil.daten_ordner
        Profil.daten_ordner = property(lambda self: tmp)
        try:
            s.speichere(prof, "aufnahme")
        finally:
            Profil.daten_ordner = alt
        datei = trainiere(prof, runden=5, ordner=tmp, modell_datei=tmp / "m.pt")
        if not datei:
            return False

        netz, stand = lade_modell(datei, "cpu")
        t = stand["schwellen"]
        ok = {"Tasten": 0, "Maus": 0, "Text-Sinn": 0}
        for k in range(20):
            links, ziel = k % 2 == 0, k % 4 < 2
            b, _, sinn, _ = beispiel(links, ziel)
            x = torch.from_numpy(np.concatenate([b, b], axis=2)).permute(2, 0, 1).float().div(255).unsqueeze(0)
            with torch.no_grad():
                ak, ma = netz(x, torch.from_numpy(sinn.astype(np.float32)).unsqueeze(0))
            p = torch.sigmoid(ak)[0].numpy()
            dx = maus_bewegung(torch.softmax(ma[0], -1).numpy(), stand["maus_schwellen"])[0]
            ok["Tasten"] += int((p[0] > t[0]) == links and (p[1] > t[1]) != links)
            ok["Maus"] += int((dx < -10) == links and (dx > 10) != links)
            ok["Text-Sinn"] += int((p[2] > t[2]) == ziel)
    print("\nSelbsttest mit 20 neuen Bildern:")
    for name, n in ok.items():
        print(f"  {name:>10}: {n}/20 richtig")
    gut = all(n >= 18 for n in ok.values())
    gut = pruefstand_test(rng) and gut
    print("ALLES OK" if gut else "Etwas stimmt nicht")
    return gut


def pruefstand_test(rng):
    """Der Pruefstand muss zwei Klone auseinanderhalten:
    einen, der auf das Bild reagiert, und einen, dessen Spieler eine feste Routine abspult."""
    print("\nPruefstand-Test ...")
    werte = {}
    for art in ("reagiert", "routine"):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            prof = Profil(name=f"pruef-{art}", fenster="-", bild=(48, 27), stapel=1, tasten=["a", "d"], maus=False)
            alt = Profil.daten_ordner
            Profil.daten_ordner = property(lambda self: tmp)
            try:
                for sitzung in range(2):
                    s = Sammler()
                    for i in range(500):
                        links = bool(rng.random() < .5)
                        b = rng.integers(0, 60, (27, 48, 3), dtype=np.uint8)
                        x = 4 if links else 34
                        b[10:18, x:x + 10] = 255
                        if art == "routine":  # Tasten folgen nur der Zeit, nicht dem Bild
                            links = (i // 7) % 2 == 0
                        s.neu(b, np.array([links, not links], np.uint8), np.zeros(0, np.uint8), i == 0)
                    s.speichere(prof, "aufnahme")
                    time.sleep(1.1)  # Dateiname enthaelt die Sekunde
            finally:
                Profil.daten_ordner = alt
            b = pruefe(prof, runden=3, ordner=tmp, bericht_datei=tmp / "bericht.json", ausgabe=False)
            werte[art] = b["schaut_aufs_bild"] if b else None
    ok = (werte["reagiert"] is not None and werte["routine"] is not None
          and werte["reagiert"] > 0.2 and werte["routine"] < 0.1)
    zahl = lambda w: "-" if w is None else f"{w * 100:+.0f}"
    print(f"  Schaut aufs Bild: reagierender Klon {zahl(werte['reagiert'])}, Routine-Klon {zahl(werte['routine'])}"
          f"  -> {'erkannt' if ok else 'NICHT erkannt'}")
    return ok
