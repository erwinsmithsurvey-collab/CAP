"""Eingaben lesen (deine Tastatur und Maus) und Eingaben senden (die KI).

Die Maus wird ueber "Raw Input" gelesen: Das sind die echten Bewegungen der Maus, auch wenn ein Spiel
den Mauszeiger in der Mitte festhaelt (wie beim Zielen in 3D-Spielen).
Eingaben, die CAP selbst sendet, werden beim Lesen ignoriert, damit die KI sich nicht selbst aufnimmt.
"""
import ctypes
import ctypes.wintypes as wt
import threading

import numpy as np

TASTE_START, TASTE_ENDE = "f8", "f10"

# ---------------------------------------------------------------------------
# Tastatur
# ---------------------------------------------------------------------------


class Tastatur:
    def __init__(self):
        from pynput import keyboard
        self._kb = keyboard
        self.gedrueckt, self.ki_haelt, self._ereignisse = set(), set(), []
        self._l = keyboard.Listener(on_press=self._drueck, on_release=self._los)
        self._l.start()

    def _name(self, key):
        if isinstance(key, self._kb.Key):
            return key.name
        if isinstance(key, self._kb.KeyCode) and key.char:
            return key.char.lower()
        return None

    def _drueck(self, key, *rest):
        if rest and rest[0]:  # von einem Programm gesendet
            return
        n = self._name(key)
        if n:
            if n in (TASTE_START, TASTE_ENDE) and n not in self.gedrueckt:
                self._ereignisse.append(n)
            self.gedrueckt.add(n)

    def _los(self, key, *rest):
        if rest and rest[0]:
            return
        n = self._name(key)
        if n:
            self.gedrueckt.discard(n)

    def vektor(self, namen):
        return np.array([1 if n in self.gedrueckt and n not in self.ki_haelt else 0 for n in namen], np.uint8)

    def ereignisse(self):
        e, self._ereignisse = self._ereignisse, []
        return e

    def stopp(self):
        self._l.stop()


# ---------------------------------------------------------------------------
# Maus ueber Raw Input
# ---------------------------------------------------------------------------
user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
WM_INPUT, WM_QUIT, RID_INPUT, RIDEV_INPUTSINK, RIM_TYPEMOUSE = 0x00FF, 0x0012, 0x10000003, 0x00000100, 0
KNOEPFE = {"links": (0x0001, 0x0002), "rechts": (0x0004, 0x0008), "mitte": (0x0010, 0x0020)}


class RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [("dwType", wt.DWORD), ("dwSize", wt.DWORD), ("hDevice", wt.HANDLE), ("wParam", wt.WPARAM)]


class RAWMOUSE(ctypes.Structure):
    _fields_ = [("usFlags", ctypes.c_ushort), ("_pad", ctypes.c_ushort), ("usButtonFlags", ctypes.c_ushort),
                ("usButtonData", ctypes.c_ushort), ("ulRawButtons", ctypes.c_ulong), ("lLastX", ctypes.c_long),
                ("lLastY", ctypes.c_long), ("ulExtraInformation", ctypes.c_ulong)]


class RAWINPUT(ctypes.Structure):
    _fields_ = [("header", RAWINPUTHEADER), ("mouse", RAWMOUSE)]


class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [("usUsagePage", ctypes.c_ushort), ("usUsage", ctypes.c_ushort), ("dwFlags", wt.DWORD), ("hwndTarget", wt.HWND)]


class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", wt.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON), ("hCursor", wt.HANDLE), ("hbrBackground", wt.HBRUSH),
                ("lpszMenuName", wt.LPCWSTR), ("lpszClassName", wt.LPCWSTR)]


user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID]
user32.CreateWindowExW.restype = wt.HWND
user32.GetRawInputData.argtypes = [wt.HANDLE, wt.UINT, wt.LPVOID, ctypes.POINTER(wt.UINT), wt.UINT]
user32.GetRawInputData.restype = wt.UINT
user32.PostThreadMessageW.argtypes = [wt.DWORD, wt.UINT, wt.WPARAM, wt.LPARAM]
kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
kernel32.GetModuleHandleW.restype = wt.HMODULE
user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(RAWINPUTDEVICE), wt.UINT, wt.UINT]
user32.RegisterRawInputDevices.restype = wt.BOOL


class Maus(threading.Thread):
    """Sammelt echte Mausbewegungen (dx, dy) und Maustasten. Von CAP gesendete Eingaben zaehlen nicht."""

    def __init__(self):
        super().__init__(daemon=True)
        self._lock = threading.Lock()
        self._dx = self._dy = 0
        self.gedrueckt, self.ki_haelt = set(), set()
        self._tid, self.ok, self.ignoriert = None, False, 0
        self._bereit = threading.Event()
        self.start()
        self._bereit.wait(2)

    def run(self):
        self._tid = kernel32.GetCurrentThreadId()
        self._proc = WNDPROC(self._wndproc)
        hinst = kernel32.GetModuleHandleW(None)
        wc = WNDCLASSW(lpfnWndProc=self._proc, hInstance=hinst, lpszClassName="CAPRawMaus")
        user32.RegisterClassW(ctypes.byref(wc))
        hwnd = user32.CreateWindowExW(0, "CAPRawMaus", None, 0, 0, 0, 0, 0, wt.HWND(-3), None, hinst, None)
        dev = RAWINPUTDEVICE(1, 2, RIDEV_INPUTSINK, hwnd)
        self.ok = bool(hwnd) and bool(user32.RegisterRawInputDevices(ctypes.byref(dev), 1, ctypes.sizeof(dev)))
        self._bereit.set()
        msg = wt.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def _wndproc(self, hwnd, msg, wparam, lparam):
        if msg == WM_INPUT:
            ri = RAWINPUT()
            size = wt.UINT(ctypes.sizeof(ri))
            if user32.GetRawInputData(lparam, RID_INPUT, ctypes.byref(ri), ctypes.byref(size),
                                      ctypes.sizeof(RAWINPUTHEADER)) != 0xFFFFFFFF:
                # hDevice 0 = von einem Programm gesendet (z. B. der KI) -> ignorieren
                if ri.header.dwType == RIM_TYPEMOUSE and not ri.header.hDevice:
                    self.ignoriert += 1
                elif ri.header.dwType == RIM_TYPEMOUSE:
                    m = ri.mouse
                    with self._lock:
                        if not (m.usFlags & 1):  # relative Bewegung
                            self._dx += m.lLastX
                            self._dy += m.lLastY
                        for name, (runter, hoch) in KNOEPFE.items():
                            if m.usButtonFlags & runter:
                                self.gedrueckt.add(name)
                            if m.usButtonFlags & hoch:
                                self.gedrueckt.discard(name)
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def nimm(self):
        """Bewegung seit dem letzten Aufruf."""
        with self._lock:
            d, self._dx, self._dy = (self._dx, self._dy), 0, 0
        return d

    def vektor(self, namen):
        return np.array([1 if n in self.gedrueckt and n not in self.ki_haelt else 0 for n in namen], np.uint8)

    def stopp(self):
        if self._tid:
            user32.PostThreadMessageW(self._tid, WM_QUIT, 0, 0)


# ---------------------------------------------------------------------------
# Eingaben senden (die KI)
# ---------------------------------------------------------------------------


class Steuerung:
    def __init__(self, tastatur, maus):
        import pydirectinput
        pydirectinput.PAUSE = 0
        pydirectinput.FAILSAFE = True  # Maus in die Ecke oben links = Notbremse
        self.pdi, self.tastatur, self.maus = pydirectinput, tastatur, maus
        self.notbremse = getattr(pydirectinput, "FailSafeException", RuntimeError)

    def setze(self, aktion, an):
        if aktion.startswith("maus_"):
            knopf, haelt = aktion[5:], self.maus.ki_haelt
            name = {"links": "left", "rechts": "right", "mitte": "middle"}[knopf]
            if an and knopf not in haelt:
                haelt.add(knopf)
                self.pdi.mouseDown(button=name)
            elif not an and knopf in haelt:
                haelt.discard(knopf)
                self.pdi.mouseUp(button=name)
        else:
            haelt = self.tastatur.ki_haelt
            if an and aktion not in haelt:
                haelt.add(aktion)
                self.pdi.keyDown(aktion)
            elif not an and aktion in haelt:
                haelt.discard(aktion)
                self.pdi.keyUp(aktion)

    def bewege(self, dx, dy):
        dx, dy = int(round(dx)), int(round(dy))
        if dx or dy:
            self.pdi.moveRel(dx, dy, relative=True)

    def alle_los(self):
        alte = self.pdi.FAILSAFE
        self.pdi.FAILSAFE = False
        for k in list(self.tastatur.ki_haelt):
            self.setze(k, False)
        for k in list(self.maus.ki_haelt):
            self.setze("maus_" + k, False)
        self.pdi.FAILSAFE = alte
