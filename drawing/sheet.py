"""Zeichnungsblatt: laden, binarisieren, Ansichten lokalisieren."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    def crop(self, img: np.ndarray) -> np.ndarray:
        return img[self.y : self.y + self.h, self.x : self.x + self.w]

    @property
    def origin(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.int32)

    @property
    def area(self) -> int:
        return self.w * self.h


@dataclass
class Sheet:
    path: Path
    gray: np.ndarray
    ink: np.ndarray  # Rahmen, Schriftfeld und Text bereits entfernt
    views: list[Box]
    skew_deg: float = 0.0  # korrigierte Schräglage; alle Koordinaten gelten im geraden Bild

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.gray.shape
        return w, h

    @property
    def diag(self) -> float:
        w, h = self.size
        return float(np.hypot(w, h))


def binarize(gray: np.ndarray) -> np.ndarray:
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if bw.mean() > 127:  # negativ gescannt: helle Linien auf dunklem Grund
        bw = cv2.bitwise_not(bw)
    return bw


def drop_frame_and_text(bw: np.ndarray) -> np.ndarray:
    """Kleine Komponenten (Text, Striche, Pfeile) und den Blattrahmen verwerfen."""
    h, w = bw.shape
    diag = np.hypot(w, h)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    keep = np.zeros_like(bw)
    for i in range(1, n):
        cw, ch = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if max(cw, ch) < 0.02 * diag:
            continue
        if cw > 0.9 * w or ch > 0.9 * h:  # Rahmen; Schriftfeld hängt daran
            continue
        keep[labels == i] = 255
    return keep


def find_views(ink: np.ndarray, min_area_frac: float = 0.005) -> list[Box]:
    """Zusammenhängende Ansichten über Dilatation gruppieren."""
    h, w = ink.shape
    d = max(3, int(0.015 * np.hypot(w, h)))
    merged = cv2.dilate(ink, np.ones((d, d), np.uint8))
    n, labels, _, _ = cv2.connectedComponentsWithStats(merged, 8)

    boxes = []
    for i in range(1, n):
        pts = cv2.findNonZero(((labels == i) & (ink > 0)).astype(np.uint8))
        if pts is None:
            continue
        x, y, bw_, bh = cv2.boundingRect(pts)
        if bw_ * bh < min_area_frac * w * h:
            continue
        boxes.append(Box(x, y, bw_, bh))
    boxes.sort(key=lambda b: -b.area)
    return boxes


def estimate_skew(ink: np.ndarray, max_deg: float = 40.0) -> float:
    """Schräglage aus der Vorzugsrichtung der langen Linien.

    Technische Zeichnungen bestehen überwiegend aus achsparallelen Linien –
    Rahmen, Maßlinien, Bauteilkanten. Deren gemeinsame Abweichung von 0°/90° ist
    die Schieflage des Blattes.
    """
    span = min(ink.shape)
    segs = cv2.HoughLinesP(ink, 1, np.pi / 720, int(0.05 * span),
                           minLineLength=int(0.05 * span), maxLineGap=3)
    if segs is None:
        return 0.0
    segs = segs[:, 0]
    angles = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 90
    deviation = np.where(angles > 45, angles - 90, angles)  # -45..45 gegen die nächste Achse
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])

    inside = np.abs(deviation) <= max_deg
    if not np.any(inside):
        return 0.0
    hist, edges = np.histogram(deviation[inside], bins=int(4 * max_deg) + 1,
                               range=(-max_deg, max_deg), weights=lengths[inside])
    peak = float(edges[int(np.argmax(hist))] + (edges[1] - edges[0]) / 2)
    return peak if abs(peak) > 0.4 else 0.0


def rotate(image: np.ndarray, degrees: float, border: int) -> np.ndarray:
    h, w = image.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64) @ m[:, :2].T + m[:, 2]
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    m[:, 2] -= lo
    size = np.ceil(hi - lo).astype(int)
    return cv2.warpAffine(image, m, tuple(size), flags=cv2.INTER_CUBIC, borderValue=border)


def load_sheet(path: str | Path) -> Sheet:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Bild nicht lesbar: {path}")

    skew = estimate_skew(drop_frame_and_text(binarize(gray)))
    if skew:
        gray = rotate(gray, skew, border=int(np.median(gray[0])))
    ink = drop_frame_and_text(binarize(gray))
    return Sheet(Path(path), gray, ink, find_views(ink), skew)
