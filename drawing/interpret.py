"""Deutung der Zeichnung: welche Ansicht ist gemeint, wo liegt das Bauteil grob,
welche Maßzahlen stehen da – und was bedeuten sie zueinander.

Alles hier ist Auslegung, nicht Messung. Keine Antwort ist eine Koordinate: ein
Index in die Ansichtsliste, ein grobes Polygon zur Flächenauswahl, ein paar
Strings. Die Geometrie entsteht ausschließlich in contour.py.
"""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np

from .sheet import Box, Sheet


def ask_json(image_png: bytes, prompt: str, model: str, max_tokens: int = 2048) -> dict:
    """Bild und Frage an Claude, Antwort als JSON.

    Wirft bei jedem Problem – die Aufrufer fangen und fallen deterministisch
    zurück, damit der CV-Kern in jedem Fall weiterläuft.
    """
    import anthropic  # optionale Abhängigkeit, erst beim Aufruf nötig

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY nicht gesetzt")

    message = anthropic.Anthropic().messages.create(
        model=model,
        max_tokens=max_tokens,
        output_config={"effort": "low"},  # sonst geht das Budget ans Nachdenken
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(image_png).decode()}},
            {"type": "text", "text": prompt},
        ]}],
    )
    if message.stop_reason == "refusal":
        raise RuntimeError("Modell hat die Antwort verweigert")

    text = "".join(block.text for block in message.content if block.type == "text")
    found = re.search(r"\{.*\}", text, re.S)
    if not found:
        raise ValueError("keine JSON-Antwort erhalten")
    return json.loads(found.group())


PROMPT = """Du siehst eine technische Zeichnung eines Drehteils. Die farbig
nummerierten Rahmen markieren die automatisch gefundenen Ansichten.

Welche Ansicht zeigt die Außenkontur (Längsprofil) des Bauteils am besten?
Bevorzuge eine bemaßte Schnittansicht gegenüber Stirnansicht oder 3D-Isometrie.

Antworte nur mit JSON: {"index": <Zahl>, "reason": "<kurz>"}"""


class ViewSelector(Protocol):
    def choose(self, sheet: Sheet) -> tuple[int, str]: ...


class ClaudeViewSelector:
    """Fragt das VLM, welche der gefundenen Ansichten die relevante ist.

    Zurück kommt ein Index in die Liste des CV-Kerns – keine Koordinate. Liegt er
    außerhalb, ist die Antwort unbrauchbar und der Lauf bricht ab, statt still
    die falsche Ansicht zu vermessen.
    """

    def __init__(self, model: str = "claude-opus-5"):
        self.model = model

    def choose(self, sheet: Sheet) -> tuple[int, str]:
        data = ask_json(mark_views(sheet), PROMPT, self.model)
        index, reason = int(data["index"]), str(data.get("reason", ""))
        if not 0 <= index < len(sheet.views):
            raise ValueError(f"Ansicht {index} gibt es nicht ({len(sheet.views)} gefunden)")
        return index, reason


def mark_views(sheet: Sheet) -> bytes:
    """Blatt mit nummerierten Kandidatenrahmen als PNG."""
    vis = cv2.cvtColor(sheet.gray, cv2.COLOR_GRAY2BGR)
    for i, b in enumerate(sheet.views):
        cv2.rectangle(vis, (b.x, b.y), (b.x + b.w, b.y + b.h), (0, 0, 255), 3)
        cv2.putText(vis, str(i), (b.x + 8, b.y + 48), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
    scale = min(1.0, 1400 / max(vis.shape[:2]))
    if scale < 1.0:
        vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".png", vis)[1].tobytes()


OUTLINE_PROMPT = """Dieses Bild ist eine einzelne Ansicht aus einer technischen Zeichnung ({w} x {h} Pixel).

Umfahre die AUSSENKONTUR des Bauteils selbst. Ignoriere Maßlinien, Maßhilfslinien,
Maßzahlen, Mittellinien und Schraffur – die gehören nicht zum Bauteilumriss.

Grob reicht: 6 bis 20 Punkte, ±10 Pixel Genauigkeit. Wichtig ist nur, dass das
Polygon das Bauteil umschließt und die Bemaßung außen vor lässt.

Antworte nur mit JSON: {{"polygon": [[x, y], [x, y], ...]}}"""


class OutlineHinter(Protocol):
    """Zweite, unabhängige Quelle dafür, *wo* das Bauteil liegt.

    Der Umriss ist grob und geht nie in die Ausgabe ein. Er wählt nur aus, welche
    der vom CV-Kern gefundenen Flächen zum Bauteil gehören – die Kante kommt
    weiterhin ausschließlich aus der gezeichneten Linie.
    """

    def outline(self, sheet: Sheet, box: Box) -> np.ndarray | None: ...


class ClaudeOutlineHinter:
    def __init__(self, model: str = "claude-opus-5"):
        self.model = model

    def outline(self, sheet: Sheet, box: Box) -> np.ndarray | None:
        try:
            return self._ask(box.crop(sheet.gray))
        except Exception:
            return None

    def _ask(self, crop: np.ndarray) -> np.ndarray:
        h, w = crop.shape[:2]
        png = cv2.imencode(".png", crop)[1].tobytes()
        data = ask_json(png, OUTLINE_PROMPT.format(w=w, h=h), self.model, max_tokens=4096)
        polygon = np.array(data["polygon"], np.int32)
        if len(polygon) < 3:
            raise ValueError("Polygon zu klein")
        return polygon


NUMBER = re.compile(r"(\d+(?:[.,]\d+)?)")


@dataclass
class Token:
    text: str
    kind: str  # diameter | length | thread | radius | other
    value: float | None


@dataclass
class Assignment:
    feature: str
    value_mm: float
    size_px: float

    @property
    def mm_per_px(self) -> float:
        return self.value_mm / self.size_px


MAX_SCALE_SPREAD = 0.05  # darüber widersprechen sich die Maße


@dataclass
class Scale:
    mm_per_px: float
    residual: float  # Streuung der Einzelschätzungen, 0 = perfekt konsistent
    assignments: list[Assignment] = field(default_factory=list)

    @property
    def consistent(self) -> bool:
        """Ist der Maßstab belegt?

        Zwei Maße desselben Bauteils müssen auf wenige Prozent übereinstimmen.
        Tun sie das nicht, gehört eines davon zu etwas anderem – der Textausschnitt
        greift bewusst über die Ansicht hinaus, weil Maße außerhalb stehen, und
        fängt dabei manchmal ein Maß der Nachbaransicht mit ein.

        Mit nur *einer* Zuordnung ist die Streuung per Konstruktion 0. Das ist
        fehlende Evidenz, kein Beleg – dann entstehen keine Millimeter.
        """
        return len(self.assignments) >= 2 and self.residual <= MAX_SCALE_SPREAD


class TextReader(Protocol):
    def read(self, sheet: Sheet, box: Box) -> list[Token]: ...


def classify_dimension(text: str) -> Token:
    t = text.strip()
    kind = "other"
    if re.match(r"^M\s*\d", t, re.I):
        kind = "thread"
    elif re.match(r"^R\s*\d", t):
        kind = "radius"
    elif re.search(r"[Ø⌀ø]", t) or t.upper().startswith("DIA"):
        kind = "diameter"
    elif NUMBER.match(t):
        kind = "length"
    m = NUMBER.search(t)
    value = float(m.group(1).replace(",", ".")) if m else None
    return Token(t, kind, value)


def crop_around(sheet: Sheet, box: Box, pad_fraction: float) -> np.ndarray:
    """Ausschnitt mit Rand – die Maße stehen außerhalb der Ansicht."""
    pad = int(pad_fraction * max(box.w, box.h))
    x0, y0 = max(0, box.x - pad), max(0, box.y - pad)
    return sheet.gray[y0 : box.y + box.h + pad, x0 : box.x + box.w + pad]


class ClaudeTextReader:
    """VLM als OCR-Ersatz. Liest nur Text, keine Geometrie."""

    PROMPT = (
        "Lies alle Maßangaben in diesem Ausschnitt einer technischen Zeichnung. "
        'Antworte nur mit JSON: {"dimensions": ["Ø20 h7", "15", "M5x0.75", ...]} '
        "in der Schreibweise der Zeichnung, ohne Interpretation."
    )

    def __init__(self, model: str = "claude-opus-5"):
        self.model = model

    def read(self, sheet: Sheet, box: Box) -> list[Token]:
        try:
            return self._ask(sheet, box)
        except Exception:
            return []  # kein Key, kein Netz, kaputte Antwort – Kontur bleibt in Pixeln

    def _ask(self, sheet: Sheet, box: Box) -> list[Token]:
        png = cv2.imencode(".png", crop_around(sheet, box, 0.2))[1].tobytes()
        data = ask_json(png, self.PROMPT, self.model)
        return [classify_dimension(str(d)) for d in data.get("dimensions", [])]


def outer_steps(points: np.ndarray, horizontal: bool = True, tolerance: float = 0.04) -> list[float]:
    """Absatzdurchmesser der Kontur als Plateaus quer zur Achse (Pixel), absteigend."""
    x, y, w, h = cv2.boundingRect(points.astype(np.int32))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [points.astype(np.int32) - [x, y]], 255)
    if not horizontal:
        mask, w, h = cv2.transpose(mask), h, w
    heights = (mask > 0).sum(axis=0).astype(float)

    steps: list[float] = []
    run_value, run_len = None, 0
    for value in np.round(heights / (tolerance * h)) * tolerance * h:
        if run_value is not None and abs(value - run_value) < tolerance * h:
            run_len += 1
        else:
            if run_value and run_len > tolerance * w:
                steps.append(run_value)
            run_value, run_len = value, 1
    if run_value and run_len > tolerance * w:
        steps.append(run_value)

    merged: list[float] = []
    for value in sorted(steps, reverse=True):
        if not merged or abs(merged[-1] - value) > tolerance * h:
            merged.append(float(value))
    return merged


def fit_scale(points: np.ndarray, tokens: list[Token], horizontal: bool = True,
              tolerance: float = 0.15) -> Scale | None:
    """Größtes Längenmaß verankert den Maßstab; Ø werden nur Absätzen zugeordnet,
    die dazu passen. So bleibt z. B. ein Bohrungsdurchmesser unzugeordnet."""
    _, _, bw, bh = cv2.boundingRect(points.astype(np.int32))
    w = bw if horizontal else bh
    diameters = sorted({t.value for t in tokens if t.kind == "diameter" and t.value}, reverse=True)
    lengths = sorted({t.value for t in tokens if t.kind == "length" and t.value}, reverse=True)
    steps = outer_steps(points, horizontal)

    used: set[float] = set()
    if lengths:
        anchor = Assignment("Gesamtlänge", lengths[0], float(w))
    elif diameters and steps:
        anchor = Assignment(f"Ø{diameters[0]:g}", diameters[0], steps[0])
        used.add(diameters[0])
    else:
        return None

    assignments = [anchor]
    for value in diameters:
        if value in used or not steps:
            continue
        # bestpassenden Absatz wählen, nicht den erstbesten – bei einer Absatzwelle
        # liegen mehrere Stufen innerhalb der Toleranz
        step = min(steps, key=lambda s: abs(value / s - anchor.mm_per_px))
        if abs(value / step - anchor.mm_per_px) < tolerance * anchor.mm_per_px:
            assignments.append(Assignment(f"Ø{value:g}", value, step))
            used.add(value)
            steps.remove(step)

    # Der Anker ist die belastbarste Messung: die Bounding-Box-Breite *ist* die
    # Gesamtlänge. Die übrigen Zuordnungen prüfen ihn, sie verschieben ihn nicht.
    deviations = [abs(a.mm_per_px - anchor.mm_per_px) / anchor.mm_per_px for a in assignments[1:]]
    return Scale(float(anchor.mm_per_px), float(max(deviations, default=0.0)), assignments)
