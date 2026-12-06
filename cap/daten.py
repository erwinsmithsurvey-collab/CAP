"""Aufnahmen speichern und laden."""
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .modell import zu_stufe


class Sammler:
    """Sammelt Bild fuer Bild, was die KI gesehen und was der Mensch getan hat."""

    def __init__(self):
        self.bilder, self.aktionen, self.sinne, self.dx, self.dy, self.start = [], [], [], [], [], []

    def __len__(self):
        return len(self.bilder)

    def neu(self, bild, aktionen, sinne, neues_stueck):
        self.bilder.append(bild)
        self.aktionen.append(aktionen)
        self.sinne.append(sinne)
        self.dx.append(0)
        self.dy.append(0)
        self.start.append(1 if neues_stueck else 0)

    def maus_nachtragen(self, dx, dy):
        """Die Mausbewegung NACH einem Bild ist die Reaktion auf dieses Bild."""
        if self.bilder:
            self.dx[-1], self.dy[-1] = dx, dy

    def speichere(self, profil, art):
        if not self.bilder:
            print("Nichts aufgenommen, nichts gespeichert.")
            return None
        ordner = profil.daten_ordner
        ordner.mkdir(parents=True, exist_ok=True)
        datei = ordner / f"{art}_{time.strftime('%Y%m%d_%H%M%S')}.npz"
        a = np.stack(self.aktionen)
        np.savez_compressed(datei, bilder=np.stack(self.bilder), aktionen=a, sinne=np.stack(self.sinne),
                            dx=np.array(self.dx, np.int32), dy=np.array(self.dy, np.int32),
                            start=np.array(self.start, np.uint8), namen=np.array(profil.aktionen),
                            woerter=np.array(profil.text_woerter, dtype=str))
        n = len(self.bilder)
        print(f"\nGespeichert: {datei.name}  ({n} Bilder = {n / profil.fps:.0f} Sekunden)")
        for name, anteil in zip(profil.aktionen, a.mean(axis=0)):
            print(f"  {name:>12}: in {anteil * 100:4.1f} % der Bilder gedrueckt")
        if profil.maus:
            bewegt = (np.abs(self.dx) + np.abs(self.dy) > 3).mean()
            print(f"  {'Maus':>12}: in {bewegt * 100:4.1f} % der Bilder bewegt")
        return datei


def lade_aufnahmen(profil, ordner=None):
    """Liste von Aufnahmen und Indizes (aufnahme, bild) fuer Training und Test."""
    ordner = Path(ordner or profil.daten_ordner)
    aufnahmen, training, test = [], [], []
    for datei in sorted(ordner.glob("*.npz")):
        d = np.load(datei)
        if list(d["namen"]) != profil.aktionen or list(d["woerter"]) != profil.text_woerter:
            print(f"  uebersprungen (Profil wurde seitdem geaendert): {datei.name}")
            continue
        stueck = np.cumsum(d["start"])
        s = profil.stapel
        gueltig = [i for i in range(s - 1, len(d["bilder"])) if stueck[i - s + 1] == stueck[i]]
        if not gueltig:
            continue
        k = len(aufnahmen)
        aufnahmen.append({key: d[key] for key in ("bilder", "aktionen", "sinne", "dx", "dy")})
        aufnahmen[-1].update(name=datei.name, gueltig=gueltig)
        grenze = int(len(gueltig) * 0.85)
        faktor = 2 if datei.name.startswith("korrektur") else 1
        training += [(k, i) for i in gueltig[:grenze]] * faktor
        test += [(k, i) for i in gueltig[grenze:]]
        print(f"  {datei.name}: {len(gueltig)} Beispiele" + ("  (Korrektur, zaehlt doppelt)" if faktor == 2 else ""))
    return aufnahmen, training, test


class Beispiele(Dataset):
    def __init__(self, aufnahmen, liste, stapel, verwackeln, bilder_von=None):
        """bilder_von: andere Liste gleicher Laenge, aus der die Bilder kommen (Rest bleibt).
        Damit prueft der Pruefstand, ob die KI ueberhaupt aufs Bild schaut."""
        self.a, self.liste, self.stapel, self.verwackeln = aufnahmen, liste, stapel, verwackeln
        self.bilder_von = bilder_von

    def __len__(self):
        return len(self.liste)

    def __getitem__(self, n):
        k, i = self.liste[n]
        a = self.a[k]
        bk, bi = self.bilder_von[n] if self.bilder_von is not None else (k, i)
        x = torch.from_numpy(np.concatenate(self.a[bk]["bilder"][bi - self.stapel + 1:bi + 1], axis=2)).permute(2, 0, 1).float() / 255
        if self.verwackeln:
            # Helligkeit und Lage leicht veraendern, damit die KI nicht einzelne Bilder auswendig lernt
            x = (x * (0.8 + 0.4 * torch.rand(1))).clamp(0, 1)
            r = 4
            h, w = x.shape[1:]
            gross = torch.nn.functional.pad(x.unsqueeze(0), (r, r, r, r), mode="replicate")[0]
            oy, ox = np.random.randint(0, 2 * r + 1, 2)
            x = gross[:, oy:oy + h, ox:ox + w]
        stufen = zu_stufe([a["dx"][i], a["dy"][i]])
        return (x, torch.from_numpy(a["sinne"][i].astype(np.float32)),
                torch.from_numpy(a["aktionen"][i].astype(np.float32)), torch.from_numpy(stufen).long())
