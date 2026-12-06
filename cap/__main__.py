"""CAP - Clone Any Playstyle

  python -m cap neu "Mein Spiel" --fenster "Fenstertitel"   Profil fuer ein Spiel anlegen
  python -m cap aufnehmen   -p meinspiel                     dir beim Spielen zuschauen
  python -m cap trainieren  -p meinspiel                     daraus lernen
  python -m cap spielen     -p meinspiel                     dein Klon spielt
  python -m cap pruefen     -p meinspiel                     messen: spielt der Klon selbst oder kopiert er nur?
  python -m cap text        -p meinspiel                     live zeigen, welche Woerter erkannt werden
  python -m cap textbild    -p meinspiel bild.png            Texterkennung an einem Bild testen
  python -m cap zeigen      -p meinspiel                     ein Bild so speichern, wie die KI es sieht
  python -m cap selbsttest                                   pruefen, ob alles installiert ist
"""
import argparse
import sys

from . import profil as profile


def main():
    p = argparse.ArgumentParser(prog="python -m cap", description="CAP - Clone Any Playstyle",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = p.add_subparsers(dest="befehl", required=True)
    n = sub.add_parser("neu", help="Profil fuer ein Spiel anlegen")
    n.add_argument("name")
    n.add_argument("--fenster", required=True, help="Teil des Fenstertitels")
    for name in ("aufnehmen", "trainieren", "spielen", "pruefen", "text", "textbild", "zeigen"):
        s = sub.add_parser(name)
        s.add_argument("-p", "--profil", required=True, help="Name oder Pfad des Profils (profile/<name>.toml)")
        if name == "trainieren":
            s.add_argument("--runden", type=int, default=15)
        if name == "pruefen":
            s.add_argument("--runden", type=int, default=10)
            s.add_argument("--faelle", type=int, default=3,
                           help="so viele Aufnahmen werden nacheinander zum Pruefen weggelassen (je ein Training)")
        if name == "spielen":
            s.add_argument("--schwelle", type=float, default=None,
                           help="feste Schwelle fuer alle Tasten (0.3 = mutig, 0.7 = vorsichtig). "
                                "Ohne: so oft druecken wie du beim Aufnehmen")
            s.add_argument("--maus-faktor", type=float, default=1.0, help="Mausbewegung der KI verstaerken/abschwaechen")
        if name == "textbild":
            s.add_argument("bild")
    sub.add_parser("selbsttest")
    a = p.parse_args()

    if a.befehl == "neu":
        ziel = profile.neues_profil(a.name, a.fenster)
        print(f"Angelegt: profile/{ziel.name}. Oeffne die Datei und passe Tasten und Woerter an.")
        return
    if a.befehl == "selbsttest":
        from .selbsttest import selbsttest
        sys.exit(0 if selbsttest() else 1)

    prof = profile.lade(a.profil)
    if a.befehl == "aufnehmen":
        from .aufnehmen import aufnehmen
        aufnehmen(prof)
    elif a.befehl == "trainieren":
        from .trainieren import trainiere
        trainiere(prof, runden=a.runden)
    elif a.befehl == "pruefen":
        from .pruefen import pruefe
        pruefe(prof, runden=a.runden, faelle=a.faelle)
    elif a.befehl == "spielen":
        from .spielen import spielen
        spielen(prof, schwelle=a.schwelle, maus_faktor=a.maus_faktor)
    elif a.befehl == "text":
        from .sehen import text_live
        text_live(prof)
    elif a.befehl == "textbild":
        from .sehen import text_bild
        text_bild(prof, a.bild)
    elif a.befehl == "zeigen":
        from .sehen import zeige_aufnahme
        zeige_aufnahme(prof)


if __name__ == "__main__":
    main()
