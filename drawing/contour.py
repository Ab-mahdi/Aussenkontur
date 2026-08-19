"""Deterministischer CV-Kern: Außenkontur einer Ansicht extrahieren."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .sheet import Box, Sheet


@dataclass
class Hatch:
    """Regelmäßige Parallelschraffur = Schnittflächen-Material."""

    angle: float
    spacing: float
    segments: np.ndarray  # N x 4
    score: float


@dataclass
class Extraction:
    points: np.ndarray  # N x 2, Blattkoordinaten
    box: Box
    method: str
    body: np.ndarray  # gefüllte Materialmaske im ROI
    hatch: Hatch | None
    blob_count: int  # Materialbereiche vor der Reduktion auf den größten
    axis_horizontal: bool
    hint: np.ndarray | None = None  # grober Umriss der Zweitquelle, ROI-Koordinaten


def _hatch_in_band(segs: np.ndarray, angles: np.ndarray, center: float, shape: tuple[int, int],
                   merge: float, min_inliers: float, min_lines: int,
                   min_coverage: float) -> Hatch | None:
    """Ein Winkelband auf Schraffur prüfen. Jede Schranke wirft einen Fehltreffer."""
    sel = segs[np.abs((angles - center + 90) % 180 - 90) <= 5]
    if len(sel) < min_lines:
        return None

    radians = np.radians(center)
    normal = np.array([-np.sin(radians), np.cos(radians)])
    mids = np.column_stack([(sel[:, 0] + sel[:, 2]) / 2, (sel[:, 1] + sel[:, 3]) / 2])
    offsets = np.sort(mids @ normal)
    lines = [offsets[0]]  # Hough liefert pro Schraffurlinie mehrere Segmente
    for value in offsets[1:]:
        if value - lines[-1] > merge:
            lines.append(value)
    if len(lines) < min_lines:
        return None

    gaps = np.diff(lines)
    spacing = float(np.median(gaps))
    inliers = float((np.abs(gaps - spacing) <= 0.35 * spacing).mean())
    if inliers < min_inliers or spacing > 0.2 * min(shape):
        return None
    if spacing < 2 * merge:
        return None  # so eng verläuft keine gezeichnete Schraffur – das ist Moiré

    # Eine Schraffurlinie reicht weiter als bis zur Nachbarlinie; ein Kreisbogen
    # nicht. Gemessen wird die Reichweite der Linie selbst – die Länge der
    # Hough-Fragmente hängt an der Abtastung, nicht an der Zeichnung.
    direction = np.array([np.cos(radians), np.sin(radians)])
    ends = np.stack([sel[:, :2] @ direction, sel[:, 2:] @ direction], axis=1)
    owner = np.searchsorted(lines, mids @ normal, side="right") - 1
    reach = [np.ptp(ends[owner == k]) for k in set(owner.tolist())]
    if float(np.median(reach)) < spacing:
        return None

    # Echte Schraffur überzieht die Ansicht. Ohne diese Normierung gewinnt ein
    # enges Bündel Artefaktlinien allein durch seine Anzahl. Bezug ist die Breite
    # der ROI quer zur Schraffur, nicht ihre kurze Kante.
    across = shape[1] * abs(normal[0]) + shape[0] * abs(normal[1])
    coverage = float((lines[-1] - lines[0]) / across)
    if coverage < min_coverage:
        return None
    return Hatch(float(center), spacing, sel, len(lines) * inliers * coverage)


def find_hatch(roi: np.ndarray, min_inliers: float = 0.6, min_lines: int = 5,
               axis_guard: float = 15.0, min_coverage: float = 0.3,
               angle_support: float = 4.0) -> Hatch | None:
    """Schraffur = viele parallele Linien mit gleichmäßigem Abstand, schräg zur Blattachse.

    Alle Grenzen hängen an der ROI-Kante, damit dieselbe Zeichnung in anderer
    Auflösung dasselbe Ergebnis liefert. Die Bänder überlappen, sonst zerschneidet
    die Rasterung eine Schraffur, die zufällig auf einer Bandgrenze liegt.
    """
    span = min(roi.shape)
    min_len = max(6, int(0.025 * span))
    segs = cv2.HoughLinesP(roi, 1, np.pi / 360, min_len, minLineLength=min_len,
                           maxLineGap=max(2, int(0.006 * span)))
    if segs is None:
        return None
    segs = segs[:, 0]
    angles = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 180

    found = [hatch for center in range(0, 180, 2)
             # ISO 128: Schraffur liegt schräg zu den Hauptkanten
             if min(center % 90, 90 - center % 90) >= axis_guard
             and (hatch := _hatch_in_band(segs, angles, center, roi.shape, max(2.0, 0.01 * span),
                                          min_inliers, min_lines, min_coverage))]
    if not found:
        return None

    # Echte Schraffur ist wirklich parallel und übersteht ein verdrehtes Band;
    # ein Bündel Kreissehnen trifft nur zufällig genau einen Winkel. Nachbarbänder
    # zählen deshalb mit.
    best = max(found, key=lambda h: h.score)
    support = sum(h.score for h in found if abs(h.angle - best.angle) <= angle_support)
    return Hatch(best.angle, best.spacing, best.segments, support)


def axis_is_horizontal(body: np.ndarray) -> bool:
    """Rotationsachse des Drehteils über Spiegelsymmetrie, nicht über das Seitenverhältnis.

    Der Schnitt eines Drehteils ist zur Achse symmetrisch – auch bei Scheiben,
    wo die Bounding-Box höher als breit ist und das Seitenverhältnis lügt.
    """
    x, y, w, h = cv2.boundingRect(body)
    part = body[y : y + h, x : x + w]
    horizontal = np.count_nonzero(cv2.bitwise_and(part, cv2.flip(part, 0)))
    vertical = np.count_nonzero(cv2.bitwise_and(part, cv2.flip(part, 1)))
    return bool(horizontal >= vertical)


@dataclass
class Faces:
    """Die von Linien umschlossenen Flächen einer Ansicht (planare Facetten)."""

    labels: np.ndarray
    stats: np.ndarray

    @property
    def ids(self) -> range:
        return range(1, len(self.stats))  # 0 ist der Hintergrund

    def mask(self, i: int) -> np.ndarray:
        return self.labels == i

    def area(self, i: int) -> int:
        return int(self.stats[i, cv2.CC_STAT_AREA])

    def largest(self) -> np.ndarray:
        body = np.zeros(self.labels.shape, np.uint8)
        if self.ids:
            body[self.mask(max(self.ids, key=self.area))] = 255
        return body


def enclosed_faces(roi: np.ndarray) -> Faces:
    closed = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    padded = cv2.copyMakeBorder(closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(padded, np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8), (0, 0), 255)
    faces = cv2.bitwise_not(padded)[1:-1, 1:-1]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(faces, 8)
    return Faces(labels, stats)


def stroke_width(ink: np.ndarray) -> float:
    """Breite der Körperkanten – der natürliche Längenmaßstab der Zeichnung.

    Nicht der Median: ISO 128 zeichnet Körperkanten dick, Maß-, Hilfs- und
    Mittellinien dünn, und von den dünnen gibt es mehr. Der Median folgt der
    Mehrheit und unterschätzt genau die Linie, über die gebrückt werden muss.
    """
    d = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    return 2 * float(np.percentile(d[ink > 0], 75)) if np.any(ink) else 1.0


def _ridge_widths(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linienbreite je Gratpixel. Auf dem Rand gemessen wäre jede Linie gleich dünn."""
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.float32)) - 1e-3) & (ink > 0) & (dist > 0.9)
    return ridge, 2 * dist[ridge]


def body_edges(ink: np.ndarray, min_minority: float = 0.15,
               min_ratio: float = 1.9) -> np.ndarray | None:
    """Nur die Körperkanten, ohne Maß-, Hilfs-, Hinweis- und Mittellinien.

    ISO 128 zeichnet Körperkanten mindestens doppelt so breit wie alles
    Beschreibende. Otsu teilt in zwei Klassen – aber Otsu teilt *immer*, auch
    reines Rauschen. Deshalb muss die Abstufung der Norm nachweisbar sein: beide
    Klassen ausreichend besetzt und ihr Breitenverhältnis mindestens 2:1. Ecken
    und Kreuzungen einer einfarbigen Zeichnung erreichen nur etwa 1,5:1 und
    fallen damit durch. Ohne Nachweis gibt die Funktion None zurück statt zu raten.
    """
    ridge, widths = _ridge_widths(ink)
    if len(widths) < 50:
        return None
    scaled = (np.clip(widths, 0, 20) / 20 * 255).astype(np.uint8)
    level, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    heavy = scaled > level  # Otsu schlägt den Wert level noch der dünnen Klasse zu
    if min(int(heavy.sum()), int((~heavy).sum())) < min_minority * len(widths):
        return None
    if float(np.median(widths[heavy])) < min_ratio * float(np.median(widths[~heavy])):
        return None
    limit = (int(level) + 1) / 255 * 20

    spread = np.zeros(ink.shape, np.float32)
    spread[ridge] = widths
    spread = cv2.dilate(spread, np.ones((9, 9), np.float32))  # Breite auf die ganze Linie
    return np.where((ink > 0) & (spread >= limit), 255, 0).astype(np.uint8)


def bridge_kernel(ink: np.ndarray) -> np.ndarray:
    """Matrix, die gerade über eine gezeichnete Linie reicht.

    Material beiderseits einer Kante gehört zum selben Bauteil – die Linie ist
    die Kante, nicht die Trennung. Deshalb hängt der Radius an der Strichstärke
    und nicht an einer festen Pixelzahl.
    """
    return np.ones((2 * int(np.ceil(stroke_width(ink))) + 1,) * 2, np.uint8)


def _absorb_pockets(body: np.ndarray, faces: Faces, roi: np.ndarray,
                    enclosed: float = 0.7) -> np.ndarray:
    """Innenliegende Freiräume (Bohrungen, Nuten) zur Silhouette schlagen.

    Gefragt ist, welcher Anteil des Flächenrands Material hinter sich hat. Der
    Bezug ist der Rand selbst, nicht ein Ring um ihn – sonst verwässert die
    gezeichnete Trennlinie das Maß, je weiter man sucht.
    """
    reach = max(5, int(round(5 * stroke_width(roi)))) | 1
    probe, thin = np.ones((reach, reach), np.uint8), np.ones((3, 3), np.uint8)
    pending = [i for i in faces.ids if not np.any(body[faces.mask(i)])]

    changed = True
    while changed:  # verschachtelte Flächen von außen nach innen aufsammeln
        changed = False
        near = cv2.dilate(body, probe)
        for i in list(pending):
            face = (faces.mask(i) * 255).astype(np.uint8)
            edge = cv2.subtract(face, cv2.erode(face, thin))
            if np.count_nonzero(cv2.bitwise_and(edge, near)) / max(np.count_nonzero(edge), 1) > enclosed:
                body = cv2.bitwise_or(body, face)
                pending.remove(i)
                changed = True
    return body


def _seal_axial_openings(body: np.ndarray) -> np.ndarray:
    """Angeschnittene Bohrungen an den Stirnflächen mit einer geraden Sehne schließen.
    Radiale Nuten gehören zur Außenkontur und bleiben offen."""
    contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return body
    outline = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(outline, returnPoints=False)
    if len(hull) < 3 or len(outline) < 4:
        return body
    defects = cv2.convexityDefects(outline, hull)
    if defects is None:
        return body

    bx, by, w, h = cv2.boundingRect(outline)
    horizontal = axis_is_horizontal(body)
    length, across = (w, h) if horizontal else (h, w)
    tol = max(3, int(0.03 * length))

    axis = 0 if horizontal else 1
    lo, hi = (bx, bx + w) if horizontal else (by, by + h)

    out = body.copy()
    for start, end, _far, fixpt_depth in defects[:, 0]:
        p, q = outline[start][0], outline[end][0]
        depth, mouth = fixpt_depth / 256.0, float(np.hypot(*(p - q)))
        in_face_plane = abs(int(p[axis]) - int(q[axis])) <= tol
        at_face = min(p[axis], q[axis]) <= lo + tol or max(p[axis], q[axis]) >= hi - tol
        if not (in_face_plane and at_face):
            continue  # schräge oder mittige Öffnung -> Absatz oder echte Nut
        if depth < 0.08 * across or not 1 < mouth < 0.8 * across:
            continue
        notch = outline[start : end + 1] if start <= end else np.vstack([outline[start:], outline[: end + 1]])
        cv2.fillPoly(out, [notch.reshape(-1, 2)], 255)
    return out


def _largest_region(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return mask
    i = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    return ((labels == i) * 255).astype(np.uint8)


def _separate_parts(mask: np.ndarray, min_fraction: float = 0.1) -> int:
    """Zählt getrennte Bauteile, nicht Bruchstücke desselben.

    Bruchstücke eines Bauteils trennt nur eine gezeichnete Linie oder ein
    Interpolationsartefakt – wenige Pixel. Zwei echte Bauteile trennt sichtbarer
    Zwischenraum. Deshalb vor dem Zählen leicht aufweiten.
    """
    grown = cv2.dilate(mask, np.ones((max(3, int(0.01 * min(mask.shape))) | 1,) * 2, np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(grown, 8)
    if n < 2:
        return 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    return int(np.count_nonzero(areas >= min_fraction * areas.max()))


class ContourExtractor:
    """Einzige Quelle der Geometrie. Läuft ohne VLM/OCR."""

    def __init__(self, coverage: float = 0.5, simplify: float = 0.0015):
        self.coverage = coverage
        self.simplify = simplify

    def extract(self, sheet: Sheet, box: Box, hint: np.ndarray | None = None) -> Extraction:
        roi = box.crop(sheet.ink)
        hatch = find_hatch(roi)
        # Ohne Schnitt hilft die Strichbreite: Maß- und Hilfslinien fallen weg und
        # zerschneiden das Bauteil nicht mehr. Die Schraffur selbst ist dünn, dieser
        # Weg darf also erst greifen, wenn kein Schnitt vorliegt.
        edges = None if hatch is not None else body_edges(roi)
        work = roi if edges is None else edges
        faces = enclosed_faces(work)

        body, method = self._material(roi, work, edges, faces, hatch, hint)
        if method != "hatch":
            hatch = None

        # Erst Schraffurlinien überbrücken, dann Hohlräume aufnehmen, dann erneut
        # überbrücken: die beiden Wände eines Rohrs sind erst über die
        # eingeschlossene Bohrung ein Bauteil, nicht zwei.
        body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, bridge_kernel(work))
        body = cv2.morphologyEx(_absorb_pockets(body, faces, work), cv2.MORPH_CLOSE, bridge_kernel(work))
        blobs = _separate_parts(body)  # zählen, bevor auf einen Bereich reduziert wird
        body = self._silhouette(_largest_region(body), faces, work)

        return Extraction(
            points=self._outer_polygon(body) + box.origin,
            box=box,
            method=method,
            body=body,
            hatch=hatch,
            blob_count=blobs,
            axis_horizontal=axis_is_horizontal(body),
            hint=hint,
        )

    def _material(self, roi: np.ndarray, work: np.ndarray, edges: np.ndarray | None,
                  faces: Faces, hatch: Hatch | None,
                  hint: np.ndarray | None) -> tuple[np.ndarray, str]:
        """Welche Fläche ist Material? Vier Wege, nach Stärke des Belegs geordnet."""
        if hatch is not None:
            body = self._body_from_hatch(roi, hatch, faces)
            if np.any(body):
                return body, "hatch"
        if edges is not None:
            body = self._body_from_edges(edges)
            if np.any(body):
                return body, "edges"
        if hint is not None:
            # Der grobe Umriss wählt nur die Flächen aus. Jede Kante der Ausgabe
            # kommt weiter aus der Tinte, keine Koordinate des Modells.
            body = self._body_from_hint(work, faces, hint)
            if np.any(body):
                return body, "hint"
        return faces.largest(), "fill"  # letzter Ausweg, reine Vermutung

    def _body_from_edges(self, edges: np.ndarray) -> np.ndarray:
        """Silhouette aus den Körperkanten allein.

        Keine Flächenauswahl: innere Kanten zerlegen das Bauteil in Teilflächen,
        von denen keine das Bauteil ist. Genommen wird der zusammenhängende
        Kantenzug und alles, was er umschließt. Nach außen offene Nuten bleiben
        offen – sie erreichen den Bildrand.
        """
        outline = _largest_region(cv2.morphologyEx(edges, cv2.MORPH_CLOSE, bridge_kernel(edges)))
        padded = cv2.copyMakeBorder(outline, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        cv2.floodFill(padded, np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8), (0, 0), 255)
        return cv2.bitwise_or(outline, cv2.bitwise_not(padded)[1:-1, 1:-1])

    def _body_from_hint(self, roi: np.ndarray, faces: Faces, hint: np.ndarray) -> np.ndarray:
        region = np.zeros(roi.shape, np.uint8)
        cv2.fillPoly(region, [hint.astype(np.int32)], 255)
        body = np.zeros(roi.shape, np.uint8)
        for i in faces.ids:
            face = faces.mask(i)
            if np.count_nonzero(region[face]) / faces.area(i) > self.coverage:
                body[face] = 255
        return body

    def _silhouette(self, body: np.ndarray, faces: Faces, roi: np.ndarray) -> np.ndarray:
        body = _seal_axial_openings(_absorb_pockets(body, faces, roi))
        return _largest_region(cv2.morphologyEx(body, cv2.MORPH_CLOSE, bridge_kernel(roi)))

    def _outer_polygon(self, body: np.ndarray) -> np.ndarray:
        contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError("keine Kontur in der gewählten Ansicht gefunden")
        contour = max(contours, key=cv2.contourArea)
        eps = max(1.5, self.simplify * cv2.arcLength(contour, True))
        return cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)

    def _body_from_hatch(self, roi: np.ndarray, hatch: Hatch, faces: Faces) -> np.ndarray:
        lines = np.zeros_like(roi)
        for x1, y1, x2, y2 in hatch.segments:
            cv2.line(lines, (x1, y1), (x2, y2), 255, 1)

        # geodätisch wachsen: über Schraffurlinien hinweg, aber nicht über den Umriss
        allowed = cv2.bitwise_or(cv2.bitwise_not(roi), lines)
        k = np.ones((3, 3), np.uint8)
        seed = lines.copy()
        for _ in range(int(hatch.spacing / 2) + 2):
            seed = cv2.bitwise_and(cv2.dilate(seed, k), allowed)

        # Flächen unter einem Viertel Schraffurquadrat sind Splitter an Pfeilspitzen
        # und Linienkreuzungen, kein Material.
        min_area = hatch.spacing ** 2 / 4
        body = np.zeros_like(roi)
        for i in faces.ids:
            area, face = faces.area(i), faces.mask(i)
            if area >= min_area and np.count_nonzero(seed[face]) / area > self.coverage:
                body[face] = 255
        return body
