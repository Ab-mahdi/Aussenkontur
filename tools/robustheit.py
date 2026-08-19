"""Robustheit messen: dieselbe Zeichnung gedreht und skaliert.

Erzeugt die Tabelle im README, statt sie zu tippen. Läuft ohne API-Key – gemessen
wird die Geometriestufe. Die Ansicht wird über den Schraffur-Score gewählt, damit
kein Modellaufruf im Spiel ist und die Zahl nachvollziehbar bleibt.

    python tools/robustheit.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drawing import ContourExtractor, Validator, load_sheet  # noqa: E402
from drawing.contour import find_hatch  # noqa: E402

DREHTEIL = Path(__file__).resolve().parents[1] / "data" / "Drehteil.jpg"
SOLL_VERHAELTNIS = 385 / 248  # Länge zu Durchmesser der Schnittansicht
TOLERANZ = 0.08

DREHUNGEN = [round(-35 + 2.5 * i, 1) for i in range(29)]  # jede halbe Stufe, nicht nur runde Winkel
SKALEN = [0.5, 0.6, 0.75, 0.85, 0.95, 1.0, 1.15, 1.25, 1.5, 2.0, 3.0]


def rotate(image: np.ndarray, degrees: float) -> np.ndarray:
    """Drehen ohne Beschneiden – die Leinwand wächst mit, Rand bleibt weiß.

    Das Ergebnis hängt an dieser Wahl: eine feste Leinwand würde das Blatt
    anschneiden und wäre eine andere, härtere Aufgabe. Deshalb steht die Methode
    hier im Repo statt nur die Zahl im README.
    """
    h, w = image.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float) @ m[:, :2].T + m[:, 2]
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    m[:, 2] -= lo
    return cv2.warpAffine(image, m, tuple(np.ceil(hi - lo).astype(int)),
                          flags=cv2.INTER_CUBIC, borderValue=255)


def measure(image: np.ndarray, workdir: Path) -> tuple[bool, str]:
    path = workdir / "variante.png"
    cv2.imwrite(str(path), image)
    sheet = load_sheet(path)

    scored = [(find_hatch(box.crop(sheet.ink)), box) for box in sheet.views]
    hatch, box = max(scored, key=lambda t: t[0].score if t[0] else -1.0)
    if hatch is None:
        box = max(sheet.views, key=lambda b: b.area)

    ext = ContourExtractor().extract(sheet, box)
    report = Validator().check(sheet, ext, None)
    _, _, w, h = cv2.boundingRect(ext.points.astype(np.int32))
    ok = abs(w / h - SOLL_VERHAELTNIS) < TOLERANZ * SOLL_VERHAELTNIS
    return ok, f"{w}x{h} px, {ext.method}, Konfidenz {report.confidence:.2f}"


def sweep(name: str, varianten: list, bauen) -> tuple[int, int]:
    original = cv2.imread(str(DREHTEIL), cv2.IMREAD_GRAYSCALE)
    treffer = 0
    with tempfile.TemporaryDirectory() as tmp:
        for wert in varianten:
            ok, info = measure(bauen(original, wert), Path(tmp))
            treffer += ok
            if not ok:
                print(f"  {name} {wert:>6}: {info}")
    return treffer, len(varianten)


def main() -> int:
    print("Drehung")
    gedreht = sweep("Drehung", DREHUNGEN, lambda img, d: rotate(img, d) if d else img)
    print("Skalierung")
    skaliert = sweep("Skalierung", SKALEN, lambda img, f: img if f == 1.0 else cv2.resize(
        img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC))

    print(f"\nDrehung {DREHUNGEN[1]}° … {DREHUNGEN[-1]}°: {gedreht[0]} / {gedreht[1]}")
    print(f"Skalierung {SKALEN[0]}× … {SKALEN[-1]}×: {skaliert[0]} / {skaliert[1]}")
    print("\nEntscheidend ist nicht die Quote, sondern dass kein Fehler still ist:")
    print("jeder Aussetzer oben zeigt seine Konfidenz.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
