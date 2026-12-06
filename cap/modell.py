"""Das neuronale Netz von CAP.

Eingang:  die letzten Bilder (Stapel) + die Sinne (z. B. welche Woerter gerade zu sehen sind)
Ausgang:  fuer jede Taste/Maustaste "druecken oder nicht" + wie weit die Maus nach links/rechts und oben/unten geht
"""
import numpy as np
import torch
import torch.nn as nn

# Mausbewegung pro Bild wird in Stufen eingeteilt (in Maus-Einheiten). Stufen statt einer einzigen Zahl,
# weil Menschen mal schnell, mal gar nicht bewegen. Eine Zahl wuerde das zu einem lahmen Mittelwert verwischen.
STUFEN = np.array([-300, -120, -50, -20, -7, 0, 7, 20, 50, 120, 300], dtype=np.float32)


MITTE = int(np.argmin(np.abs(STUFEN)))  # die Stufe "Maus steht still"


def zu_stufe(wert):
    return np.abs(STUFEN[None, :] - np.asarray(wert, np.float32)[:, None]).argmin(axis=1)


def _logit(v):
    v = np.clip(np.asarray(v, np.float64), 1e-6, 1 - 1e-6)
    return np.log(v / (1 - v))


def tasten_entscheiden(p, schwellen, gedrueckt, abstand=0.5):
    """Welche Tasten sind jetzt gedrueckt? Mit etwas Abstand zur Schwelle, damit nichts flackert:
    Zum Druecken muss die KI etwas sicherer sein als die Schwelle, zum Loslassen etwas unsicherer.

    Der Abstand wird in "Logits" gemessen und nicht als feste 0.05. Sonst gibt es bei Schwellen nahe 0 oder 1
    (die KI ist sich sehr sicher) eine Falle: Bei Schwelle 0.02 wuerde eine Taste nie mehr losgelassen
    (p > -0.03 ist immer wahr), bei Schwelle 0.98 nie gedrueckt (p > 1.03 ist nie wahr).
    """
    lp, ls = _logit(p), _logit(schwellen)
    return np.where(gedrueckt, lp > ls - abstand, lp > ls + abstand)


def maus_bewegung(wahrsch, schwellen=None, zufall=None):
    """Aus den Wahrscheinlichkeiten der Stufen (2 x Stufen) eine Bewegung machen.

    Erst wird entschieden, OB sich die Maus bewegt: wenn die Wahrscheinlichkeit fuer "bewegen"
    ueber der Schwelle liegt (beim Training so ausgemessen, dass die KI so oft bewegt wie du).
    Ohne Schwelle: nur wenn "stillstehen" nicht am wahrscheinlichsten ist.
    Dann WOHIN und WIE WEIT: mit zufall wird eine Bewegungsstufe ausgelost, sonst der Mittelwert.
    Auslosen ist beim Spielen besser: Ist die KI unsicher, schaut sie mal links, mal rechts,
    statt immer ein Stueck in dieselbe Richtung zu schieben und die Kamera im Kreis zu drehen.
    """
    wahrsch = np.asarray(wahrsch, np.float64)
    aus = np.zeros(2)
    for achse in range(2):
        w = wahrsch[achse].copy()
        if schwellen is None:
            if w.argmax() == MITTE:
                continue
        elif 1 - w[MITTE] <= schwellen[achse]:
            continue
        w[MITTE] = 0
        if zufall is None:
            aus[achse] = (w * STUFEN).sum() / w.sum()
        else:  # eine Stufe auslosen, so oft wie die KI sie fuer richtig haelt
            aus[achse] = STUFEN[zufall.choice(len(STUFEN), p=w / w.sum())]
    return aus


class CapNetz(nn.Module):
    def __init__(self, stapel, anzahl_sinne, anzahl_aktionen, maus):
        super().__init__()
        self.sehen = nn.Sequential(
            nn.Conv2d(stapel * 3, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(),
        )
        self.denken = nn.Sequential(nn.Linear(128 * 12 + anzahl_sinne, 256), nn.ReLU(), nn.Dropout(0.3))
        # Die Sinne gehen zusaetzlich direkt zu den Entscheidungen, damit sie neben den
        # vielen Bild-Merkmalen nicht untergehen ("Wort gesehen -> klicken" ist so leicht zu lernen)
        self.aktionen = nn.Linear(256 + anzahl_sinne, anzahl_aktionen)
        self.maus = nn.Linear(256 + anzahl_sinne, 2 * len(STUFEN)) if maus else None

    def forward(self, bilder, sinne):
        sinne = sinne * 5.0  # Verstaerkung: ein einzelnes Wort soll so schnell lernen wie tausend Bildpunkte
        f = torch.cat([self.sehen(bilder), sinne], dim=1)
        h = torch.cat([self.denken(f), sinne], dim=1)
        maus = self.maus(h).view(-1, 2, len(STUFEN)) if self.maus is not None else None
        return self.aktionen(h), maus


def speichere_modell(netz, profil, datei, info, schwellen, maus_schwellen=None):
    """schwellen: pro Taste, ab welcher Sicherheit die KI drueckt (beim Training ausgemessen).
    maus_schwellen: pro Achse, ab welcher Sicherheit die KI die Maus bewegt."""
    datei.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"gewichte": netz.state_dict(), "aktionen": profil.aktionen, "woerter": profil.text_woerter,
                "stapel": profil.stapel, "bild": profil.bild, "maus": profil.maus, "info": info,
                "schwellen": [float(t) for t in schwellen],
                "maus_schwellen": None if maus_schwellen is None else [float(t) for t in maus_schwellen]}, datei)


def lade_modell(datei, geraet):
    s = torch.load(datei, map_location=geraet, weights_only=False)
    netz = CapNetz(s["stapel"], len(s["woerter"]), len(s["aktionen"]), s["maus"]).to(geraet)
    netz.load_state_dict(s["gewichte"])
    netz.eval()
    return netz, s
