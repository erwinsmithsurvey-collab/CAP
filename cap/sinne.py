"""Zusaetzliche Sinne fuer die KI.

Text-Sinn: Sucht die Woerter aus dem Profil in einem Bereich des Bildes. Das Ergebnis ist eine Liste
von 0 und 1 (Wort gesehen oder nicht), die das Netz zusaetzlich zum Bild bekommt. So kann der Klon
lernen, wie du auf bestimmte Texte reagierst, z. B. erst zu klicken, wenn ein bestimmtes Wort erscheint.
"""
import difflib

import numpy as np


def normal(text):
    t = text.upper().strip()
    for a, b in (("Ä", "AE"), ("Ö", "OE"), ("Ü", "UE"), ("ß", "SS")):
        t = t.replace(a, b)
    return "".join(c for c in t if c.isalnum() or c == " ").strip()


class TextSinn:
    def __init__(self, woerter, bereich):
        self.woerter = list(woerter)
        self._normal = [normal(w) for w in self.woerter]
        self.bereich = tuple(bereich)
        self._leser = None

    def __len__(self):
        return len(self.woerter)

    def leser(self):
        if self._leser is None:
            import easyocr
            import torch
            self._leser = easyocr.Reader(["de", "en"], gpu=torch.cuda.is_available(), verbose=False)
        return self._leser

    def passt(self, text):
        """Index des passenden Wortes oder None. Verzeiht kleine Lesefehler, kurze Woerter muessen genau passen."""
        t = normal(text)
        if not t:
            return None
        if t in self._normal:
            return self._normal.index(t)
        lang = [w for w in self._normal if len(w) >= 4]
        if len(t) >= 4 and lang:
            treffer = difflib.get_close_matches(t, lang, n=1, cutoff=0.75)
            if treffer:
                return self._normal.index(treffer[0])
        for i, w in enumerate(self._normal):  # Wort steckt in einem laengeren Text, z. B. "2LEGENDAER"
            if len(w) >= 5 and w in t:
                return i
        return None

    def ausschnitt(self, voll):
        h, w = voll.shape[:2]
        x1, y1, x2, y2 = self.bereich
        return voll[int(h * y1):int(h * y2), int(w * x1):int(w * x2)]

    def lies(self, bild):
        """Alle Texte im Bild: Liste von (text, box, sicherheit, wort_index)."""
        funde = []
        for ecken, text, sicher in self.leser().readtext(np.ascontiguousarray(bild)):
            xs, ys = [p[0] for p in ecken], [p[1] for p in ecken]
            funde.append((text, (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))), float(sicher), self.passt(text)))
        return funde

    def vektor(self, voll):
        """1 fuer jedes Profil-Wort, das gerade im Suchbereich steht."""
        v = np.zeros(len(self.woerter), np.uint8)
        if not self.woerter:
            return v
        for _, _, _, i in self.lies(self.ausschnitt(voll)):
            if i is not None:
                v[i] = 1
        return v


def zeichne(bild, funde, datei):
    from PIL import Image, ImageDraw
    img = Image.fromarray(bild)
    d = ImageDraw.Draw(img)
    for text, box, sicher, i in funde:
        farbe = (0, 255, 0) if i is not None else (255, 255, 0)
        d.rectangle(box, outline=farbe, width=3)
        d.text((box[0], box[3] + 2), f"{text} ({sicher:.0%})", fill=farbe)
    img.save(datei)
