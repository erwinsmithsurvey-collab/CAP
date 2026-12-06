"""Pruefstand: Spielt der Klon selbst, oder kopiert er nur?

Ein Klon kann im normalen Test gut aussehen und trotzdem nur auswendig gelernt haben, denn der normale
Test nimmt das Ende derselben Aufnahme, also dieselbe Runde, dieselbe Karte, dieselben Gegner.
Der Pruefstand ist strenger und misst drei Dinge:

1. NEUE SITZUNG: Eine ganze Aufnahme wird beim Lernen weggelassen und nur zum Pruefen benutzt.
   So sieht der Klon Lagen, die er wirklich noch nie gesehen hat.
2. SCHAUT AUFS BILD: Dieselbe Pruefung noch einmal, aber mit vertauschten Bildern. Wird der Klon dabei
   kaum schlechter, hat er das Bild nicht gebraucht: Er spielt eine feste Routine ab ("immer W halten").
3. MEHR ALS AUSWENDIG: Vergleich mit einem reinen Kopierer, der zu jedem Bild das aehnlichste Bild aus
   dem Training sucht und genau das macht, was du dort gemacht hast. Ist der Klon nicht besser als dieser
   Kopierer, hat er nichts Allgemeines ueber deinen Stil gelernt.

Dazu ein Stil-Vergleich: Wie oft und wie lange druecken du und der Klon jede Taste?
Jedes Ergebnis wird in modelle/<profil>_pruefung.json gespeichert, damit man Verbesserungen sieht.
"""
import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .daten import Beispiele, lade_aufnahmen
from .modell import MITTE, CapNetz, maus_bewegung, tasten_entscheiden
from .trainieren import lerne, trefferquote


def _mittel(werte):
    werte = [w for w in werte if w is not None]
    return float(np.mean(werte)) if werte else None


def _vorhersagen(netz, aufnahmen, liste, profil, geraet, bilder_von=None):
    lader = DataLoader(Beispiele(aufnahmen, liste, profil.stapel, False, bilder_von), batch_size=256)
    P, Y, M = [], [], []
    with torch.no_grad():
        for x, s, y, _ in lader:
            ak, ma = netz(x.to(geraet), s.to(geraet))
            P.append(torch.sigmoid(ak).cpu())
            Y.append(y)
            if ma is not None:
                M.append(torch.softmax(ma, -1).cpu())
    return torch.cat(P).numpy(), torch.cat(Y).numpy(), (torch.cat(M).numpy() if M else None)


def _merkmale(aufnahmen, liste):
    """Kleines Bild (letztes Bild, 16x12) plus Sinne: damit sucht der Kopierer das aehnlichste Bild."""
    aus = []
    for k, i in liste:
        b = torch.from_numpy(aufnahmen[k]["bilder"][i]).permute(2, 0, 1).float().unsqueeze(0) / 255
        b = F.adaptive_avg_pool2d(b, (12, 16)).flatten()
        b = b - b.mean()
        s = torch.from_numpy(aufnahmen[k]["sinne"][i].astype(np.float32)) * 3
        aus.append(torch.cat([b, s]))
    return torch.stack(aus)


def kopierer_treffer(aufnahmen, training, pruef, rng, hoechstens=6000):
    """Der reine Kopierer: zu jedem Pruefbild das naechste Trainingsbild suchen und dessen Tasten nehmen."""
    training = sorted(set(training))
    if len(training) > hoechstens:
        training = [training[j] for j in rng.choice(len(training), hoechstens, replace=False)]
    a, b = _merkmale(aufnahmen, training), _merkmale(aufnahmen, pruef)
    naechste = torch.cat([torch.cdist(b[j:j + 512], a).argmin(1) for j in range(0, len(b), 512)]).numpy()
    vor = np.array([aufnahmen[training[n][0]]["aktionen"][training[n][1]] for n in naechste], np.float32)
    echt = np.array([aufnahmen[k]["aktionen"][i] for k, i in pruef], np.float32)
    return trefferquote(vor, echt, [0.5] * vor.shape[1])


def _laeufe(an):
    """Laenge aller Stuecke, in denen eine Taste ununterbrochen gedrueckt ist (in Bildern)."""
    laengen, n = [], 0
    for x in an:
        if x:
            n += 1
        elif n:
            laengen.append(n)
            n = 0
    if n:
        laengen.append(n)
    return laengen


def stil_vergleich(P, Y, M, schwellen, maus_schwellen, pruef, aufnahmen, profil, rng):
    """Wie oft und wie lange druecken du und der Klon? Der Klon entscheidet Bild fuer Bild wie beim Spielen
    (mit derselben Regel gegen Flackern, siehe tasten_entscheiden)."""
    gedrueckt = np.zeros(P.shape[1], bool)
    klon = []
    for p in P:
        gedrueckt = tasten_entscheiden(p, schwellen, gedrueckt)
        klon.append(gedrueckt.copy())
    klon = np.array(klon)
    stil = {}
    for k, name in enumerate(profil.aktionen):
        du, ki = _laeufe(Y[:, k] > 0.5), _laeufe(klon[:, k])
        stil[name] = {"du_anteil": float((Y[:, k] > 0.5).mean()), "klon_anteil": float(klon[:, k].mean()),
                      "du_dauer": float(np.mean(du)) / profil.fps if du else 0.0,
                      "klon_dauer": float(np.mean(ki)) / profil.fps if ki else 0.0}
    if M is not None:
        bewegt_ki = np.mean([np.abs(maus_bewegung(m, maus_schwellen, rng)).sum() > 3 for m in M])
        bewegt_du = np.mean([abs(aufnahmen[k]["dx"][i]) + abs(aufnahmen[k]["dy"][i]) > 3 for k, i in pruef])
        stil["maus"] = {"du_anteil": float(bewegt_du), "klon_anteil": float(bewegt_ki)}
    return stil


def _faelle(aufnahmen, hoechstens):
    """Welche Aufnahmen werden zum Pruefen weggelassen? Korrekturen nie (sie sind keine ganze Sitzung)."""
    echte = [k for k, a in enumerate(aufnahmen) if not a["name"].startswith("korrektur")]
    if len(echte) >= 2:
        return [(k, None) for k in echte[-hoechstens:]]
    if echte:  # nur eine Aufnahme: ihr letztes Viertel weglassen, mit Abstand davor
        return [(echte[0], 0.75)]
    return []


def _aufteilen(aufnahmen, weg, ab, stapel):
    """Lernen, Zwischentest (zum Auswaehlen der besten Runde) und Pruefung. Die Pruefung bleibt unberuehrt."""
    training, zwischen, pruef = [], [], []
    for k, a in enumerate(aufnahmen):
        g = a["gueltig"]
        if k == weg:
            if ab is None:
                pruef += [(k, i) for i in g]
                continue
            schnitt = int(len(g) * ab)
            pruef += [(k, i) for i in g[schnitt:]]
            g = g[:max(schnitt - 2 * stapel, 0)]  # Abstand, damit kein Bild doppelt vorkommt
        grenze = int(len(g) * 0.85)
        faktor = 2 if a["name"].startswith("korrektur") else 1
        training += [(k, i) for i in g[:grenze]] * faktor
        zwischen += [(k, i) for i in g[grenze:]]
    return training, zwischen, pruef


def _zeige(name, wert, gut, mittel_grenze, text_gut, text_mittel, text_schlecht):
    if wert is None:
        print(f"  {name:<22}  -     (nicht messbar)")
        return
    urteil = text_gut if wert >= gut else text_mittel if wert >= mittel_grenze else text_schlecht
    print(f"  {name:<22} {wert * 100:+5.1f}  {urteil}")


def pruefe(profil, runden=10, faelle=3, ordner=None, bericht_datei=None, stapelgroesse=64, ausgabe=True):
    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    print(f"Profil: {profil.name}. Lade Aufnahmen ...")
    aufnahmen, _, _ = lade_aufnahmen(profil, ordner)
    plan = _faelle(aufnahmen, faelle)
    if not plan:
        print("Keine Aufnahmen gefunden. Zuerst: python -m cap aufnehmen")
        return None
    if plan[0][1] is not None:
        print("\nHinweis: Es gibt nur eine Aufnahme. Geprueft wird mit ihrem letzten Viertel. Das ist nicht ganz ehrlich,"
              "\nweil es dieselbe Sitzung ist. Nimm eine zweite Aufnahme auf (anderer Ort, andere Runde), dann wird es streng.")

    ergebnisse = []
    for nr, (weg, ab) in enumerate(plan, 1):
        training, zwischen, pruef = _aufteilen(aufnahmen, weg, ab, profil.stapel)
        if len(training) < 100 or not zwischen or not pruef:
            print(f"\nFall {nr}: zu wenig Daten, uebersprungen.")
            continue
        print(f"\nFall {nr}/{len(plan)}: Pruefung mit {aufnahmen[weg]['name']} ({len(pruef)} Bilder), "
              f"gelernt mit {len(training)} Beispielen. Rechne auf {geraet} ...")
        bestes = {}

        def merken(netz, info, schwellen, maus_schwellen):
            bestes.update(gewichte=copy.deepcopy(netz.state_dict()), info=info,
                          schwellen=schwellen, maus_schwellen=maus_schwellen)

        lerne(profil, aufnahmen, training, zwischen, runden, stapelgroesse, geraet, merken, ausgabe=ausgabe)
        netz = CapNetz(profil.stapel, len(profil.text_woerter), len(profil.aktionen), profil.maus).to(geraet)
        netz.load_state_dict(bestes["gewichte"])
        netz.eval()
        schwellen = bestes["schwellen"]

        P, Y, M = _vorhersagen(netz, aufnahmen, pruef, profil, geraet)
        treffer = trefferquote(P, Y, schwellen)
        vertauscht = [pruef[j] for j in rng.permutation(len(pruef))]
        Pb, _, _ = _vorhersagen(netz, aufnahmen, pruef, profil, geraet, bilder_von=vertauscht)
        blind = trefferquote(Pb, Y, schwellen)
        kopie = kopierer_treffer(aufnahmen, training, pruef, rng)
        maus = None
        if M is not None:
            echt = np.array([[aufnahmen[k]["dx"][i], aufnahmen[k]["dy"][i]] for k, i in pruef])
            bewegt = np.abs(echt).sum(1) > 3
            if bewegt.any():  # trifft der Klon die Richtung, wenn du die Maus bewegst?
                richtung = M[:, :, MITTE + 1:].sum(-1) > M[:, :, :MITTE].sum(-1)
                ok = [(richtung[bewegt, a] == (echt[bewegt, a] > 0))[np.abs(echt[bewegt, a]) > 3] for a in range(2)]
                maus = _mittel([float(o.mean()) if len(o) else None for o in ok])
        ergebnisse.append({
            "pruefung": aufnahmen[weg]["name"], "bilder": len(pruef),
            "zwischentest": bestes["info"]["treffer"], "neu": _mittel(treffer), "blind": _mittel(blind),
            "kopierer": _mittel(kopie), "maus_richtung": maus,
            "tasten": {n: {"klon": t, "blind": b, "kopierer": c}
                       for n, t, b, c in zip(profil.aktionen, treffer, blind, kopie)},
            "stil": stil_vergleich(P, Y, M, schwellen, bestes["maus_schwellen"], pruef, aufnahmen, profil, rng),
        })

    if not ergebnisse:
        print("Zu wenig Daten fuer den Pruefstand. Nimm mindestens 2 bis 3 Minuten auf.")
        return None
    return _bericht(profil, ergebnisse, runden, bericht_datei)


def _bericht(profil, ergebnisse, runden, bericht_datei):
    m = {key: _mittel([e[key] for e in ergebnisse]) for key in ("zwischentest", "neu", "blind", "kopierer", "maus_richtung")}
    bericht = {"zeit": time.strftime("%Y-%m-%d %H:%M"), "runden": runden, "faelle": len(ergebnisse), **m,
               "schaut_aufs_bild": None if m["neu"] is None or m["blind"] is None else m["neu"] - m["blind"],
               "mehr_als_auswendig": None if m["neu"] is None or m["kopierer"] is None else m["neu"] - m["kopierer"],
               "verlust_neue_sitzung": None if m["neu"] is None or m["zwischentest"] is None else m["zwischentest"] - m["neu"],
               "einzeln": ergebnisse}

    print("\n" + "=" * 70)
    print(f"PRUEFSTAND  {profil.name}   ({len(ergebnisse)} Fall/Faelle, 50 % = Raten)")
    print("=" * 70)
    for name, key in (("Klon, gleiche Sitzung", "zwischentest"), ("Klon, NEUE Sitzung", "neu"),
                      ("Klon, Bilder vertauscht", "blind"), ("Reiner Kopierer", "kopierer"),
                      ("Maus-Richtung", "maus_richtung")):
        print(f"  {name:<24} {'-' if m[key] is None else f'{m[key] * 100:4.0f} %'}")
    print("\nWas das heisst (Unterschied in Prozentpunkten):")
    _zeige("Schaut aufs Bild", bericht["schaut_aufs_bild"], 0.10, 0.03,
           "gut: er reagiert auf das, was er sieht",
           "schwach: er nutzt das Bild nur ein bisschen",
           "PROBLEM: er ignoriert das Bild und spielt eine feste Routine ab")
    _zeige("Mehr als auswendig", bericht["mehr_als_auswendig"], 0.05, 0.0,
           "gut: er hat etwas Allgemeines ueber deinen Stil gelernt",
           "knapp: kaum besser als stures Nachmachen",
           "PROBLEM: ein reiner Kopierer ist genauso gut oder besser")
    v = bericht["verlust_neue_sitzung"]
    if v is not None:
        urteil = ("gut: er kommt auch in neuen Lagen zurecht" if v < 0.05 else
                  "merklich: in neuen Lagen wird er schwaecher" if v < 0.12 else
                  "PROBLEM: in neuen Lagen bricht er ein, er hat die alte Sitzung auswendig gelernt")
        print(f"  {'Verlust in neuer Sitzung':<22} {-v * 100:+5.1f}  {urteil}")

    print("\nStil: wie oft (Anteil der Bilder) und wie lange (Sekunden am Stueck)")
    print(f"  {'':>12}   du: oft / lang     Klon: oft / lang")
    for name in list(profil.aktionen) + (["maus"] if "maus" in ergebnisse[0]["stil"] else []):
        werte = [e["stil"][name] for e in ergebnisse]
        du, ki = np.mean([w["du_anteil"] for w in werte]), np.mean([w["klon_anteil"] for w in werte])
        if name == "maus":
            print(f"  {'Maus':>12}   {du * 100:4.0f} %             {ki * 100:4.0f} %")
            continue
        dd, kd = np.mean([w["du_dauer"] for w in werte]), np.mean([w["klon_dauer"] for w in werte])
        print(f"  {name:>12}   {du * 100:4.0f} % / {dd:4.1f} s     {ki * 100:4.0f} % / {kd:4.1f} s")

    datei = bericht_datei or profil.modell_datei.with_name(profil.modell_datei.stem + "_pruefung.json")
    frueher = []
    if datei.exists():
        try:
            frueher = json.loads(datei.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            frueher = []
    if frueher and frueher[-1].get("neu") is not None and m["neu"] is not None:
        alt = frueher[-1]
        print(f"\nIm Vergleich zur letzten Pruefung ({alt['zeit']}): NEUE Sitzung {alt['neu'] * 100:.0f} % -> {m['neu'] * 100:.0f} %")
    datei.parent.mkdir(parents=True, exist_ok=True)
    datei.write_text(json.dumps(frueher + [bericht], indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nGespeichert: {datei}")
    return bericht
