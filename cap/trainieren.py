"""Die KI lernt aus deinen Aufnahmen."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .daten import Beispiele, lade_aufnahmen
from .modell import STUFEN, CapNetz, speichere_modell


def trainiere(profil, runden=15, ordner=None, modell_datei=None, stapelgroesse=64):
    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    modell_datei = modell_datei or profil.modell_datei
    print(f"Profil: {profil.name}. Lade Aufnahmen ...")
    aufnahmen, training, test = lade_aufnahmen(profil, ordner)
    if len(training) < 100:
        print("Zu wenig Daten. Nimm mit 'python -m cap aufnehmen' mindestens 2 bis 3 Minuten auf.")
        return None
    print(f"\n{len(training)} Beispiele zum Lernen, {len(test)} zum Testen. Rechne auf: {geraet}\n")

    lern = DataLoader(Beispiele(aufnahmen, training, profil.stapel, True), batch_size=stapelgroesse, shuffle=True)
    pruef = DataLoader(Beispiele(aufnahmen, test, profil.stapel, False), batch_size=256)

    # Seltene Aktionen staerker gewichten, sonst lernt die KI "nie druecken"
    a = np.array([aufnahmen[k]["aktionen"][i] for k, i in training], np.float32)
    an = a.sum(axis=0)
    pos_gewicht = torch.tensor(np.clip((len(a) - an) / np.maximum(an, 1), 1, 10), device=geraet)
    akt_fn = nn.BCEWithLogitsLoss(pos_weight=pos_gewicht)
    if profil.maus:  # "Maus steht still" ist sehr haeufig: andere Stufen etwas staerker gewichten
        from .modell import zu_stufe
        st = np.concatenate([zu_stufe([aufnahmen[k]["dx"][i] for k, i in training]),
                             zu_stufe([aufnahmen[k]["dy"][i] for k, i in training])])
        haeufig = np.bincount(st, minlength=len(STUFEN)) + 1
        maus_fn = nn.CrossEntropyLoss(weight=torch.tensor((haeufig.sum() / haeufig) ** 0.5, dtype=torch.float32, device=geraet))

    netz = CapNetz(profil.stapel, len(profil.text_woerter), len(profil.aktionen), profil.maus).to(geraet)
    opt = torch.optim.AdamW(netz.parameters(), lr=1e-3, weight_decay=1e-4)
    bester = float("inf")

    def verlust(x, s, y, m):
        ak, ma = netz(x, s)
        v = akt_fn(ak, y)
        if ma is not None:
            v = v + 0.5 * (maus_fn(ma[:, 0], m[:, 0]) + maus_fn(ma[:, 1], m[:, 1]))
        return v, ak, ma

    for runde in range(1, runden + 1):
        netz.train()
        summe = 0.0
        for x, s, y, m in lern:
            x, s, y, m = x.to(geraet), s.to(geraet), y.to(geraet), m.to(geraet)
            v, _, _ = verlust(x, s, y, m)
            opt.zero_grad()
            v.backward()
            opt.step()
            summe += v.item() * len(x)

        netz.eval()
        tv, n = 0.0, 0
        richtig = torch.zeros(len(profil.aktionen))
        maus_richtig = torch.zeros(2)
        with torch.no_grad():
            for x, s, y, m in pruef:
                x, s, y, m = x.to(geraet), s.to(geraet), y.to(geraet), m.to(geraet)
                v, ak, ma = verlust(x, s, y, m)
                tv += v.item() * len(x)
                n += len(x)
                richtig += ((torch.sigmoid(ak) > 0.5).float() == y).float().sum(0).cpu()
                if ma is not None:
                    maus_richtig += (ma.argmax(-1) == m).float().sum(0).cpu()
        tv /= max(n, 1)
        zeile = "  ".join(f"{name}:{richtig[k] / max(n, 1) * 100:3.0f}%" for k, name in enumerate(profil.aktionen))
        if profil.maus:
            zeile += f"  maus-x:{maus_richtig[0] / max(n, 1) * 100:3.0f}%  maus-y:{maus_richtig[1] / max(n, 1) * 100:3.0f}%"
        merk = ""
        if tv < bester:
            bester = tv
            speichere_modell(netz, profil, modell_datei, {"runde": runde, "test_verlust": tv, "beispiele": len(training)})
            merk = "  <- bestes bisher, gespeichert"
        print(f"Runde {runde:2d}/{runden}  Lernen {summe / len(training):.3f}  Test {tv:.3f}  {zeile}{merk}")

    print(f"\nFertig. Modell: {modell_datei}")
    return modell_datei
