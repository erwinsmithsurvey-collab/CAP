"""Die KI lernt aus deinen Aufnahmen."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .daten import Beispiele, lade_aufnahmen
from .modell import MITTE, CapNetz, speichere_modell, zu_stufe


def schwellen_ausmessen(p, rate):
    """Pro Taste die Schwelle so legen, dass die KI genauso oft drueckt wie du.

    Beim Lernen werden seltene Tasten staerker gewichtet, damit die KI sie ueberhaupt lernt.
    Dadurch sind ihre Wahrscheinlichkeiten aber zu hoch, und bei 50 % wuerde sie viel zu oft druecken.
    Darum wird die Schwelle hier an deiner echten Druck-Haeufigkeit ausgerichtet:
    Drueckst du W in 40 % der Bilder, drueckt die KI W in den 40 % der Bilder, wo sie sich am sichersten ist.
    """
    schwellen = []
    for k in range(p.shape[1]):
        if rate[k] <= 0:
            schwellen.append(1.0)  # nie gedrueckt -> nie druecken
            continue
        t = float(np.quantile(p[:, k], 1 - rate[k]))
        schwellen.append(min(max(t, 0.02), 0.98))
    return np.array(schwellen)


def trefferquote(p, y, schwellen):
    """Wie oft liegt die KI richtig? Mittel aus "gedrueckt erkannt" und "nicht gedrueckt erkannt",
    damit eine Taste, die fast nie gedrueckt wird, nicht einfach durch "nie druecken" 99 % bekommt."""
    aus = []
    for k in range(p.shape[1]):
        an, vor = y[:, k] > 0.5, p[:, k] > schwellen[k]
        if an.all() or not an.any():
            aus.append(None)
        else:
            aus.append(((vor[an]).mean() + (~vor[~an]).mean()) / 2)
    return aus


def trainiere(profil, runden=15, ordner=None, modell_datei=None, stapelgroesse=64):
    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    modell_datei = modell_datei or profil.modell_datei
    print(f"Profil: {profil.name}. Lade Aufnahmen ...")
    aufnahmen, training, test = lade_aufnahmen(profil, ordner)
    if len(training) < 100:
        print("Zu wenig Daten. Nimm mit 'python -m cap aufnehmen' mindestens 2 bis 3 Minuten auf.")
        return None
    print(f"\n{len(training)} Beispiele zum Lernen, {len(test)} zum Testen. Rechne auf: {geraet}")
    sekunden = len(training) / profil.fps
    if sekunden < 15 * 60:
        print(f"Tipp: Das sind erst {sekunden / 60:.0f} Minuten. Mit 20 bis 30 Minuten abwechslungsreichem Spielen wird der Klon viel besser.")
    print()

    def merken(netz, info, schwellen, maus_schwellen):
        speichere_modell(netz, profil, modell_datei, info, schwellen, maus_schwellen)

    lerne(profil, aufnahmen, training, test, runden, stapelgroesse, geraet, merken)
    print("\nTreffer = wie gut die KI im Test erkennt, wann du drueckst und wann nicht (50 % = Raten, '-' = im Test nie gedrueckt)")
    print(f"Fertig. Modell: {modell_datei}")
    return modell_datei


def lerne(profil, aufnahmen, training, test, runden, stapelgroesse, geraet, beim_besten, ausgabe=True):
    """Trainiert ein Netz. Immer wenn es im Test so gut ist wie nie zuvor, wird beim_besten aufgerufen
    mit (netz, info, schwellen, maus_schwellen)."""
    lern = DataLoader(Beispiele(aufnahmen, training, profil.stapel, True), batch_size=stapelgroesse, shuffle=True)
    pruef = DataLoader(Beispiele(aufnahmen, test, profil.stapel, False), batch_size=256)

    # Seltene Aktionen staerker gewichten, sonst lernt die KI "nie druecken"
    a = np.array([aufnahmen[k]["aktionen"][i] for k, i in training], np.float32)
    rate = a.mean(axis=0)
    an = a.sum(axis=0)
    pos_gewicht = torch.tensor(np.clip((len(a) - an) / np.maximum(an, 1), 1, 10), device=geraet)
    akt_fn = nn.BCEWithLogitsLoss(pos_weight=pos_gewicht)
    # Maus ohne Gewichtung: die Wahrscheinlichkeiten sollen ehrlich sein ("meistens still")
    maus_fn = nn.CrossEntropyLoss()
    maus_rate = None
    if profil.maus:  # wie oft du die Maus pro Achse bewegst
        maus_rate = np.array([(zu_stufe([aufnahmen[k][ach][i] for k, i in training]) != MITTE).mean()
                              for ach in ("dx", "dy")])

    netz = CapNetz(profil.stapel, len(profil.text_woerter), len(profil.aktionen), profil.maus).to(geraet)
    opt = torch.optim.AdamW(netz.parameters(), lr=1e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=runden)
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
        plan.step()

        netz.eval()
        tv, n = 0.0, 0
        P, Y, M = [], [], []
        maus_richtig = torch.zeros(2)
        with torch.no_grad():
            for x, s, y, m in pruef:
                x, s, y, m = x.to(geraet), s.to(geraet), y.to(geraet), m.to(geraet)
                v, ak, ma = verlust(x, s, y, m)
                tv += v.item() * len(x)
                n += len(x)
                P.append(torch.sigmoid(ak).cpu())
                Y.append(y.cpu())
                if ma is not None:
                    maus_richtig += (ma.argmax(-1) == m).float().sum(0).cpu()
                    M.append(torch.softmax(ma, -1).cpu())
        tv /= max(n, 1)
        P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
        schwellen = schwellen_ausmessen(P, rate)
        treffer = trefferquote(P, Y, schwellen)
        maus_schwellen = schwellen_ausmessen(1 - torch.cat(M).numpy()[:, :, MITTE], maus_rate) if M else None
        zeile = "  ".join(f"{name}:" + ("  - " if t is None else f"{t * 100:3.0f}%")
                          for name, t in zip(profil.aktionen, treffer))
        if profil.maus:
            zeile += f"  maus-x:{maus_richtig[0] / max(n, 1) * 100:3.0f}%  maus-y:{maus_richtig[1] / max(n, 1) * 100:3.0f}%"
        merk = ""
        if tv < bester:
            bester = tv
            gute = [t for t in treffer if t is not None]
            beim_besten(netz, {"runde": runde, "test_verlust": tv, "beispiele": len(training),
                               "treffer": float(np.mean(gute)) if gute else None}, schwellen, maus_schwellen)
            merk = "  <- bestes bisher, gespeichert"
        if ausgabe:
            print(f"Runde {runde:2d}/{runden}  Lernen {summe / len(training):.3f}  Test {tv:.3f}  {zeile}{merk}")

