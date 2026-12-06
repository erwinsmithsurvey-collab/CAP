"""Spielfenster finden und aufnehmen (Windows)."""
import ctypes
import ctypes.wintypes as wt

import numpy as np

user32 = ctypes.windll.user32
try:  # richtige Pixel bei Bildschirm-Skalierung
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


def finde_fenster(titel):
    """Sichtbares Fenster, dessen Titel `titel` enthaelt. Genau passender Titel zuerst."""
    gefunden = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
    def pruefe(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                puffer = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, puffer, n + 1)
                if titel.lower() in puffer.value.lower():
                    gefunden.append((hwnd, puffer.value))
        return True

    user32.EnumWindows(pruefe, 0)
    gefunden.sort(key=lambda f: f[1].lower() != titel.lower())
    return gefunden[0] if gefunden else (None, None)


def fenster_bereich(hwnd):
    r = wt.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(r))
    p = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(p))
    return {"left": p.x, "top": p.y, "width": r.right, "height": r.bottom}


def ist_vorne(hwnd):
    return user32.GetForegroundWindow() == hwnd


class Kamera:
    def __init__(self, hwnd, groesse):
        import mss
        self.sct, self.hwnd, self.groesse = mss.mss(), hwnd, tuple(groesse)

    def voll(self):
        """Ganzes Spielfenster in voller Aufloesung (RGB) oder None, wenn minimiert."""
        b = fenster_bereich(self.hwnd)
        if b["width"] < 16 or b["height"] < 16:
            return None
        return np.ascontiguousarray(np.asarray(self.sct.grab(b))[:, :, 2::-1])

    def klein(self, voll):
        from PIL import Image
        return np.asarray(Image.fromarray(voll).resize(self.groesse, Image.BILINEAR), dtype=np.uint8)
