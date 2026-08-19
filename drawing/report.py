"""Schichten ④ und ⑤: prüfen, zu einer Konfidenz verdichten, ausgeben.

Getrennt gehalten von der Extraktion: was die Kontur erzeugt hat, darf nicht
mitentscheiden, ob sie geglaubt wird.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .contour import Extraction
from .interpret import Scale
from .sheet import Sheet

if TYPE_CHECKING:  # nur fuer Typen: pipeline importiert report, andersherum waere es zirkulaer
    from .pipeline import Result


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    weight: float = 1.0
    critical: bool = False


@dataclass
class Report:
    checks: list[Check]
    confidence: float
    threshold: float
    needs_review: bool = False  # unabhängig von der Schwelle, nicht per CLI abschaltbar

    @property
    def ok(self) -> bool:
        return self.confidence >= self.threshold and not self.needs_review

    def as_dict(self) -> dict:
        return {
            "confidence": round(self.confidence, 3),
            "threshold": self.threshold,
            "needs_review": self.needs_review,
            "status": "ok" if self.ok else "unsicher – bitte manuell prüfen",
            "checks": [
                {"name": c.name, "ok": c.ok, "detail": c.detail, "critical": c.critical} for c in self.checks
            ],
        }


def _segments_cross(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> bool:
    def side(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float(np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])))

    d1, d2 = side(p3, p4, p1), side(p3, p4, p2)
    d3, d4 = side(p1, p2, p3), side(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0  # nur echte Kreuzung, Berührung zählt nicht


def edge_support(ink: np.ndarray, points: np.ndarray, tol: float) -> tuple[float, float, float]:
    """Wie gut liegt die Kontur auf gezeichneten Linien?

    Liefert (Anteil auf Linie, längste freie Strecke in px, Umfang). Kurze freie
    Strecken sind erlaubt – eine geschlossene Bohrungsmündung ist zu Recht ohne
    Tinte. Eine lange freie Strecke heißt: hier wurde Geometrie erfunden.
    """
    distance = cv2.distanceTransform(cv2.bitwise_not(ink), cv2.DIST_L2, 3)
    h, w = ink.shape
    on_line, longest, run, total = 0, 0.0, 0.0, 0

    for a, b in zip(points, np.roll(points, -1, axis=0)):
        steps = max(int(np.hypot(*(b - a))), 1)
        for t in np.linspace(0, 1, steps, endpoint=False):
            x, y = np.round(a + (b - a) * t).astype(int)
            total += 1
            if distance[min(max(y, 0), h - 1), min(max(x, 0), w - 1)] <= tol:
                on_line += 1
                run = 0.0
            else:
                run += 1.0
                longest = max(longest, run)
    return on_line / max(total, 1), longest, float(total)


def axis_symmetry(body: np.ndarray, horizontal: bool) -> float:
    """Deckungsgrad des Materials mit seiner Spiegelung an der Bauteilachse."""
    x, y, w, h = cv2.boundingRect(body)
    part = body[y : y + h, x : x + w]
    mirrored = cv2.flip(part, 0 if horizontal else 1)
    union = np.count_nonzero(cv2.bitwise_or(part, mirrored))
    return float(np.count_nonzero(cv2.bitwise_and(part, mirrored)) / max(union, 1))


def hatch_inside(ext: Extraction) -> float:
    """Anteil der Schraffur, der innerhalb der extrahierten Kontur liegt."""
    lines = np.zeros(ext.body.shape, np.uint8)
    for x1, y1, x2, y2 in ext.hatch.segments:
        cv2.line(lines, (x1, y1), (x2, y2), 255, 1)
    filled = np.zeros(ext.body.shape, np.uint8)
    cv2.fillPoly(filled, [ext.points - ext.box.origin], 255)
    # Schraffurlinien enden auf der Umrisslinie, die selbst Breite hat
    k = max(3, int(0.01 * min(ext.body.shape))) | 1
    filled = cv2.dilate(filled, np.ones((k, k), np.uint8))
    total = np.count_nonzero(lines)
    return float(np.count_nonzero(cv2.bitwise_and(lines, filled)) / max(total, 1))


def hint_agreement(ext: Extraction) -> float:
    """Überlappung der gemessenen Kontur mit dem groben Umriss der Zweitquelle."""
    shape = ext.body.shape
    ours, theirs = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    cv2.fillPoly(ours, [ext.points - ext.box.origin], 255)
    cv2.fillPoly(theirs, [ext.hint.astype(np.int32)], 255)
    union = np.count_nonzero(cv2.bitwise_or(ours, theirs))
    return float(np.count_nonzero(cv2.bitwise_and(ours, theirs)) / max(union, 1))


def self_intersecting(points: np.ndarray) -> bool:
    n = len(points)
    for i in range(n):
        a1, a2 = points[i], points[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i:  # benachbarte Segmente teilen einen Punkt
                continue
            if _segments_cross(a1, a2, points[j], points[(j + 1) % n]):
                return True
    return False


# Empirisch gesetzt, nicht pro Aufruf variiert – deshalb Konstanten statt Parameter.
MIN_EDGE_SUPPORT = 0.85
MAX_FREE_RUN = 0.2
MIN_SYMMETRY = 0.85
MIN_HATCH_INSIDE = 0.9
MIN_HINT_AGREEMENT = 0.6
NO_PROOF_CEILING = 0.5  # ohne Materialbeweis nie über die Standardschwelle


class Validator:
    """Prüft die Kontur gegen die Zeichnung und fasst das zu einer Konfidenz zusammen."""

    def __init__(self, threshold: float = 0.6):
        self.threshold = threshold

    def check(self, sheet: Sheet, ext: Extraction, scale: Scale | None) -> Report:
        checks = self._shape_checks(sheet, ext) + self._evidence_checks(sheet, ext)
        if scale is not None:
            checks.append(self._scale_check(scale))

        total = sum(c.weight for c in checks)
        confidence = sum(c.weight for c in checks if c.ok) / total

        # Ohne Beleg für die Materialfläche ist das Ergebnis geraten. Das ist kein
        # Schwellwertproblem, sondern fehlende Evidenz – deshalb ein eigenes Flag,
        # das --threshold nicht unterlaufen kann.
        needs_review = not self._material_is_evidenced(ext)
        if needs_review:
            confidence = min(confidence, NO_PROOF_CEILING)
        if any(c.critical and not c.ok for c in checks):
            confidence = 0.0
        return Report(checks, confidence, self.threshold, needs_review)

    @staticmethod
    def _hint_is_independent(ext: Extraction) -> bool:
        """Hat der Umriss die Flächen ausgewählt, bestätigt er nur sich selbst.

        Nur wenn die Auswahl aus einer anderen Quelle kam (Schraffur), ist die
        Deckung mit dem Umriss eine echte zweite Meinung.
        """
        return ext.hint is not None and ext.method != "hint"

    @classmethod
    def _material_is_evidenced(cls, ext: Extraction) -> bool:
        # Zwei Belege aus der Zeichnung selbst: die Schraffur sagt „hier ist
        # Material", die Strichbreite sagt „diese Linie ist eine Körperkante"
        # (ISO 128, mindestens 2:1 gegen alles Beschreibende).
        if ext.hatch is not None or ext.method == "edges":
            return True
        return cls._hint_is_independent(ext) and hint_agreement(ext) >= MIN_HINT_AGREEMENT

    def _shape_checks(self, sheet: Sheet, ext: Extraction) -> list[Check]:
        """Ist das überhaupt ein plausibler Bauteilumriss?"""
        pts = ext.points
        sw, sh = sheet.size
        x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
        area = cv2.contourArea(pts.astype(np.int32))
        margin = min(x, y, sw - (x + w), sh - (y + h))
        blobs = ext.blob_count
        rectangularity = area / max(w * h, 1)
        aspect = w / max(h, 1)
        fills_view = (w * h) / max(ext.box.area, 1)
        crossing = self_intersecting(pts)

        checks = [
            Check(
                "geschlossen",
                len(pts) >= 3 and not crossing,
                "Selbstüberschneidung" if crossing else f"{len(pts)} Punkte, überschneidungsfrei",
                critical=True,
            ),
            Check("ein_umriss", blobs == 1, f"{blobs} Materialbereich(e)", critical=True),
            Check(
                "nicht_am_bildrand",
                margin > 0.01 * sheet.diag,
                f"Abstand zum Blattrand {margin} px",
                critical=True,
            ),
            Check(
                "plausible_flaeche",
                0.003 < area / (sw * sh) < 0.5,
                f"{area / (sw * sh):.1%} der Blattfläche",
            ),
            Check("plausibles_seitenverhaeltnis", 0.05 < aspect < 20, f"b/h = {aspect:.2f}"),
            Check("plausible_punktzahl", 4 <= len(pts) <= 5000, f"{len(pts)} Punkte"),
            Check(
                # Ein glatter Zylinderstift ist selbst rechteckig; verdächtig wird es
                # erst, wenn das Rechteck die ganze Ansicht ausfüllt – dann ist es der
                # von Maßlinien aufgespannte Kasten.
                "kein_rahmen_oder_masslinie",
                not (rectangularity > 0.97 and fills_view > 0.8),
                f"Rechteckigkeit {rectangularity:.2f}, füllt {fills_view:.0%} der Ansicht",
            ),
        ]
        if ext.hatch is not None:
            symmetry = axis_symmetry(ext.body, ext.axis_horizontal)
            # Nur der Schnitt eines Drehteils muss zur Achse symmetrisch sein. Bei
            # einer Ansicht ohne Schnitt wäre der Check ein Fehlalarm auf jedem
            # Bauteil, das schlicht nicht rotationssymmetrisch ist.
            checks.append(Check(
                "symmetrie_zur_achse",
                symmetry >= MIN_SYMMETRY,
                f"{symmetry:.0%} deckungsgleich mit der Spiegelung an der "
                f"{'waagerechten' if ext.axis_horizontal else 'senkrechten'} Achse",
                weight=2.0,
            ))
        return checks

    def _evidence_checks(self, sheet: Sheet, ext: Extraction) -> list[Check]:
        """Deckt sich die Kontur mit dem, was gezeichnet ist?"""
        checks = [
            Check(
                "materialbeweis",
                self._material_is_evidenced(ext),
                "Schraffur belegt die Materialfläche" if ext.hatch is not None
                else "Strichbreite trennt Körperkante von Maßlinie" if ext.method == "edges"
                else "zweite Quelle bestätigt die Fläche" if self._material_is_evidenced(ext)
                else "kein Beleg – Materialfläche geraten, Konfidenz gedeckelt",
                weight=2.0,
            )
        ]
        if ext.hint is not None:
            agreement = hint_agreement(ext)
            independent = self._hint_is_independent(ext)
            checks.append(
                Check(
                    "deckung_mit_zweitquelle",
                    agreement >= MIN_HINT_AGREEMENT and independent,
                    f"{agreement:.0%} Überlappung mit dem groben Umriss" if independent
                    else f"{agreement:.0%} – zählt nicht, der Umriss hat die Flächen selbst gewählt",
                    weight=2.0,
                )
            )
        if ext.hatch is not None:
            inside = hatch_inside(ext)
            checks.append(
                Check(
                    # Fängt Teilkonturen und den Maßlinienkasten: die Schraffur markiert
                    # das Material, also muss sie innerhalb der Kontur liegen.
                    "schraffur_innerhalb_kontur",
                    inside >= MIN_HATCH_INSIDE,
                    f"{inside:.1%} der Schraffur liegt in der Kontur",
                    weight=2.0,
                    critical=True,
                )
            )

        tol = max(2.0, 0.0015 * sheet.diag)
        support, free_run, perimeter = edge_support(sheet.ink, ext.points, tol)
        checks.append(
            Check(
                "kontur_folgt_zeichnung",
                support >= MIN_EDGE_SUPPORT and free_run <= MAX_FREE_RUN * perimeter,
                f"{support:.1%} auf gezeichneten Linien, längste freie Strecke "
                f"{free_run:.0f} px ({free_run / max(perimeter, 1):.1%} des Umfangs)",
                weight=2.0,
                critical=True,  # liegt die Kontur nicht auf Linien, ist sie erfunden
            )
        )
        return checks

    def _scale_check(self, scale: Scale) -> Check:
        # Mit nur einer Zuordnung ist die Streuung per Konstruktion 0 – das ist
        # kein Beleg, sondern fehlende Evidenz.
        provable = len(scale.assignments) >= 2
        return Check(
            "masse_konsistent",
            scale.consistent,
            f"Abweichung zwischen Maßen {scale.residual:.1%}" if provable
            else "nur eine Zuordnung, Maßstab nicht überprüfbar",
            weight=2.0,
        )


def write_all(directory: Path, name: str, result: Result) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / f"{name}.json", result)
    write_svg(directory / f"{name}.svg", result)
    write_overlay(directory / f"{name}_overlay.png", result)



def write_json(path: Path, result: Result) -> None:
    ext, scale = result.extraction, result.scale
    points = ext.points
    x, y, w, h = cv2.boundingRect(points.astype(np.int32))
    data = {
        "source": result.sheet.path.name,
        "image_size_px": dict(zip(("width", "height"), result.sheet.size)),
        "view": {
            "index": result.view_index,
            "box_px": {"x": ext.box.x, "y": ext.box.y, "w": ext.box.w, "h": ext.box.h},
            "selected_because": result.view_reason,
            "method": ext.method,
            "axis": "horizontal" if ext.axis_horizontal else "vertical",
            "material_blobs": ext.blob_count,
            "hatch_angle_deg": round(ext.hatch.angle, 1) if ext.hatch else None,
        },
        "contour": {
            "closed": True,
            "point_count": len(points),
            "bbox_px": {"x": x, "y": y, "w": w, "h": h},
            "area_px2": round(float(cv2.contourArea(points.astype(np.int32))), 1),
            "points_px": points.tolist(),
        },
        "scale": None,
        "dimensions_read": [{"text": t.text, "kind": t.kind, "value": t.value} for t in result.tokens],
        "validation": result.report.as_dict(),
    }
    if scale is not None and scale.consistent:
        origin = points.min(axis=0)
        data["contour"]["points_mm"] = np.round((points - origin) * scale.mm_per_px, 3).tolist()
        data["scale"] = {
            "mm_per_px": round(scale.mm_per_px, 6),
            "residual": round(scale.residual, 4),
            "assignments": [
                {"feature": a.feature, "value_mm": a.value_mm, "size_px": round(a.size_px, 1)}
                for a in scale.assignments
            ],
        }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_svg(path: Path, result: Result) -> None:
    width, height = result.sheet.size
    points = " ".join(f"{x},{y}" for x, y in result.extraction.points)
    scale = result.scale
    note = f"\n  <desc>mm_per_px={scale.mm_per_px:.6f}</desc>" if scale else ""
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"'
        f' width="{width}" height="{height}"'
        f' data-confidence="{result.report.confidence:.3f}">{note}\n'
        f'  <polygon points="{points}" fill="none" stroke="#d00" stroke-width="3"/>\n'
        f"</svg>\n",
        encoding="utf-8",
    )


def write_overlay(path: Path, result: Result) -> None:
    ext, report = result.extraction, result.report
    vis = cv2.cvtColor(result.sheet.gray, cv2.COLOR_GRAY2BGR)
    box = ext.box
    cv2.rectangle(vis, (box.x, box.y), (box.x + box.w, box.y + box.h), (200, 160, 0), 2)
    cv2.polylines(vis, [ext.points.astype(np.int32)], True, (0, 0, 255), 3)
    colour = (0, 150, 0) if report.ok else (0, 120, 255)
    cv2.putText(vis, f"Konfidenz {report.confidence:.2f}", (box.x, max(30, box.y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
    cv2.imwrite(str(path), vis)
