"""Spielprofile: Alles, was an einem Spiel besonders ist, steht in einer kleinen .toml-Datei.

Der Code von CAP kennt kein einziges Spiel. Ein Profil sagt ihm, welches Fenster er anschauen,
welche Tasten er lernen und welche Woerter er lesen soll.
"""
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

WURZEL = Path(__file__).resolve().parent.parent
VORLAGE = WURZEL / "profile" / "vorlage.toml"


def kurzname(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "profil"


@dataclass
class Profil:
    name: str = "Unbenannt"
    fenster: str = ""
    fps: int = 10
    bild: tuple = (160, 90)
    stapel: int = 3
    tasten: list = field(default_factory=lambda: ["w", "a", "s", "d", "space"])
    maus: bool = True
    maus_tasten: list = field(default_factory=lambda: ["links", "rechts"])
    text_woerter: list = field(default_factory=list)
    text_bereich: tuple = (0.3, 0.3, 0.7, 0.6)
    datei: Path | None = None

    @property
    def aktionen(self):
        """Alles, was die KI an/aus schalten kann: Tasten und Maustasten."""
        return list(self.tasten) + [f"maus_{m}" for m in (self.maus_tasten if self.maus else [])]

    @property
    def daten_ordner(self):
        return WURZEL / "aufnahmen" / kurzname(self.name)

    @property
    def modell_datei(self):
        return WURZEL / "modelle" / f"{kurzname(self.name)}.pt"


def lade(pfad):
    pfad = Path(pfad)
    if not pfad.exists() and not pfad.suffix:
        pfad = WURZEL / "profile" / f"{pfad}.toml"
    with open(pfad, "rb") as f:
        d = tomllib.load(f)
    text = d.get("text", {})
    maus = d.get("maus", {})
    p = Profil(
        name=d.get("name", pfad.stem),
        fenster=d.get("fenster", ""),
        fps=int(d.get("fps", 10)),
        bild=tuple(d.get("bild", (160, 90))),
        stapel=int(d.get("stapel", 3)),
        tasten=[str(t).lower() for t in d.get("tasten", ["w", "a", "s", "d", "space"])],
        maus=bool(maus.get("an", True)),
        maus_tasten=list(maus.get("tasten", ["links", "rechts"])),
        text_woerter=[str(w) for w in text.get("woerter", [])],
        text_bereich=tuple(text.get("bereich", (0.3, 0.3, 0.7, 0.6))),
        datei=pfad,
    )
    if not p.fenster:
        raise ValueError(f"{pfad.name}: 'fenster' fehlt (Teil des Fenstertitels deines Spiels)")
    return p


def neues_profil(name, fenster):
    """Legt profile/<name>.toml aus der Vorlage an."""
    ziel = WURZEL / "profile" / f"{kurzname(name)}.toml"
    if ziel.exists():
        raise FileExistsError(f"{ziel.name} gibt es schon")
    text = VORLAGE.read_text(encoding="utf-8")
    text = text.replace('name = "Mein Spiel"', f'name = "{name}"').replace('fenster = "Roblox"', f'fenster = "{fenster}"')
    ziel.write_text(text, encoding="utf-8")
    return ziel
