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


def zu_stufe(wert):
    return np.abs(STUFEN[None, :] - np.asarray(wert, np.float32)[:, None]).argmin(axis=1)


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


def speichere_modell(netz, profil, datei, info):
    datei.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"gewichte": netz.state_dict(), "aktionen": profil.aktionen, "woerter": profil.text_woerter,
                "stapel": profil.stapel, "bild": profil.bild, "maus": profil.maus, "info": info}, datei)


def lade_modell(datei, geraet):
    s = torch.load(datei, map_location=geraet, weights_only=False)
    netz = CapNetz(s["stapel"], len(s["woerter"]), len(s["aktionen"]), s["maus"]).to(geraet)
    netz.load_state_dict(s["gewichte"])
    netz.eval()
    return netz, s
