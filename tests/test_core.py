"""Tests entlang der Zusagen des Systems, nicht entlang der Funktionen.

Jeder Test hält eine Eigenschaft fest, die einmal gefehlt hat und das Ergebnis
still falsch gemacht hätte.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from drawing import ContourExtractor, Validator, fit_scale, load_sheet
from drawing.contour import body_edges, bridge_kernel, find_hatch, stroke_width
from drawing.report import self_intersecting
from drawing.sheet import binarize
from drawing.interpret import classify_dimension, outer_steps

DREHTEIL = str(Path(__file__).resolve().parents[1] / "data" / "Drehteil.jpg")


def stepped_shaft(tmp_path, hatched=True):
    """Absatzwelle mit Bemaßung, durchgehend gleiche Strichbreite – wie ein Scan,
    dem die Abstufung nach ISO 128 verlorengegangen ist."""
    img = np.full((600, 800), 255, np.uint8)
    poly = np.array([[200, 200], [500, 200], [500, 260], [640, 260],
                     [640, 340], [500, 340], [500, 400], [200, 400]], np.int32)
    cv2.rectangle(img, (20, 20), (780, 580), 0, 2)
    if hatched:
        hatch, inside = np.full_like(img, 255), np.zeros_like(img)
        for x in range(-400, 900, 20):
            cv2.line(hatch, (x, 0), (x + 600, 600), 0, 1)
        cv2.fillPoly(inside, [poly], 255)
        img[(inside > 0) & (hatch == 0)] = 0
    cv2.polylines(img, [poly], True, 0, 2)
    cv2.line(img, (200, 480), (640, 480), 0, 2)   # Maßlinie
    cv2.line(img, (200, 400), (200, 490), 0, 2)   # Hilfslinien berühren die Kontur
    cv2.line(img, (640, 340), (640, 490), 0, 2)
    path = str(tmp_path / "welle.png")
    cv2.imwrite(path, img)
    return path, cv2.boundingRect(poly)


def extract(path):
    sheet = load_sheet(path)
    return sheet, ContourExtractor().extract(sheet, max(sheet.views, key=lambda b: b.area))


def test_binarize_handles_inverted_scan():
    img = np.full((100, 100), 255, np.uint8)
    img[40:60, 10:90] = 0
    assert binarize(img)[50, 50] == 255
    assert binarize(cv2.bitwise_not(img))[50, 50] == 255


def test_stroke_width_follows_the_body_edges_not_the_thin_majority():
    """ISO 128: Körperkanten dick, Maßlinien dünn – und von den dünnen gibt es
    mehr. Ein Median folgt der Mehrheit und unterschätzt die Kante, über die
    gebrückt werden muss. Gemessene Folge: 156 px tiefer Schlitz in der Kontur."""
    img = np.full((400, 400), 255, np.uint8)
    cv2.rectangle(img, (100, 100), (300, 300), 0, 5)
    cv2.line(img, (200, 100), (200, 300), 0, 5)
    for y in range(20, 400, 12):
        cv2.line(img, (10, y), (390, y), 0, 1)
    ink = binarize(img)
    assert stroke_width(ink) > 3.0
    assert bridge_kernel(ink).shape[0] >= 9


def test_hatch_marks_the_material_not_the_biggest_face(tmp_path):
    """Maßhilfslinien schließen mit der Kontur Flächen ein. Nur die Schraffur
    sagt, welche davon Material ist."""
    path, expected = stepped_shaft(tmp_path, hatched=True)
    sheet, ext = extract(path)
    assert ext.method == "hatch"
    got = cv2.boundingRect(ext.points.astype(np.int32))
    assert all(abs(a - b) < 12 for a, b in zip(got, expected))


def test_line_width_separates_the_part_from_its_dimensioning(tmp_path):
    """Ohne Schnitt trägt die Strichbreite: ISO 128 zeichnet Körperkanten
    mindestens doppelt so breit wie alles Beschreibende."""
    img = np.full((600, 800), 255, np.uint8)
    poly = np.array([[150, 150], [650, 150], [650, 300], [500, 300], [500, 450], [150, 450]], np.int32)
    cv2.polylines(img, [poly], True, 0, 5)
    cv2.line(img, (400, 150), (400, 450), 0, 5)     # innere Körperkante
    for y in (80, 520):
        cv2.line(img, (150, y), (650, y), 0, 1)
    cv2.line(img, (100, 300), (700, 300), 0, 1)     # Mittellinie quer durchs Teil
    cv2.line(img, (700, 60), (560, 140), 0, 1)      # Hinweislinie ins Bauteil
    cv2.rectangle(img, (20, 20), (780, 580), 0, 2)
    path = str(tmp_path / "bracket.png")
    cv2.imwrite(path, img)

    sheet, ext = extract(path)
    assert ext.method == "edges"
    # Die größte umschlossene Fläche wäre nur eine Hälfte – gefragt ist der ganze Umriss.
    got = cv2.boundingRect(ext.points.astype(np.int32))
    assert all(abs(a - b) < 15 for a, b in zip(got, cv2.boundingRect(poly)))


def test_a_uniform_line_drawing_does_not_pretend_to_have_classes():
    """Otsu teilt immer, auch Rauschen. Ohne nachweisbare 2:1-Abstufung muss die
    Trennung aussteigen statt zu raten."""
    img = np.full((600, 800), 255, np.uint8)
    cv2.rectangle(img, (150, 150), (650, 450), 0, 2)
    for y in (80, 520):
        cv2.line(img, (150, y), (650, y), 0, 2)
    assert body_edges(binarize(img)) is None


def test_extraction_without_any_evidence_falls_back(tmp_path):
    path, expected = stepped_shaft(tmp_path, hatched=False)
    sheet, ext = extract(path)
    assert ext.method == "fill"
    got = cv2.boundingRect(ext.points.astype(np.int32))
    assert all(abs(a - b) < 20 for a, b in zip(got, expected))


def test_same_drawing_scaled_and_rotated_gives_the_same_contour(tmp_path):
    """Der Fehlermodus, der die erste Fassung wertlos machte: Skalierung oder
    Drehung kippte die Schraffur-Erkennung, ohne dass die Konfidenz fiel."""
    src = cv2.imread(DREHTEIL, cv2.IMREAD_GRAYSCALE)
    schraeg = cv2.warpAffine(src, cv2.getRotationMatrix2D((880, 620), 20, 1.0),
                             (1753, 1240), borderValue=255)
    variants = {
        "original": (src, 1.554),
        "rot180": (cv2.rotate(src, cv2.ROTATE_180), 1.554),
        "rot90": (cv2.rotate(src, cv2.ROTATE_90_CLOCKWISE), 1 / 1.554),
        "schraeg20": (schraeg, 1.554),
        "halb": (cv2.resize(src, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), 1.554),
    }
    for name, (img, expected) in variants.items():
        path = str(tmp_path / f"{name}.png")
        cv2.imwrite(path, img)
        sheet, ext = extract(path)
        _, _, w, h = cv2.boundingRect(ext.points.astype(np.int32))
        assert ext.method == "hatch", name
        assert abs(w / h - expected) < 0.08, f"{name}: b/h {w / h:.2f} statt {expected:.2f}"
        assert Validator().check(sheet, ext, None).ok, name


def test_underresolved_drawing_is_flagged_not_silently_wrong(tmp_path):
    """Bei dieser Auflösung ist die Schraffur weg. Das Ergebnis darf dann nicht
    als gesichert durchgehen, egal wie gut die Formprüfungen aussehen."""
    path = str(tmp_path / "klein.png")
    cv2.imwrite(path, cv2.resize(cv2.imread(DREHTEIL, cv2.IMREAD_GRAYSCALE), None,
                                 fx=.25, fy=.25, interpolation=cv2.INTER_AREA))
    sheet, ext = extract(path)
    report = Validator().check(sheet, ext, None)
    assert ext.method != "hatch"
    assert report.needs_review and not report.ok


def test_section_contour_matches_the_part():
    sheet = load_sheet(DREHTEIL)
    view = next(v for v in sheet.views if find_hatch(v.crop(sheet.ink)))
    ext = ContourExtractor().extract(sheet, view)
    _, _, w, h = cv2.boundingRect(ext.points.astype(np.int32))
    assert 1.3 < w / h < 1.8  # 31 mm Länge zu Ø20
    assert Validator().check(sheet, ext, None).ok


def test_self_intersecting_detects_figure_eight():
    assert not self_intersecting(np.array([[0, 0], [10, 0], [10, 10], [0, 10]]))
    assert self_intersecting(np.array([[0, 0], [10, 10], [10, 0], [0, 10]]))


def test_a_nonsense_hint_cannot_buy_confidence(tmp_path):
    """Wer die Flächen ausgewählt hat, darf sie nicht bestätigen. Ungeprüft hob
    ein Unsinn-Rechteck die Konfidenz von 0,50 auf 1,00."""
    path, _ = stepped_shaft(tmp_path, hatched=False)
    sheet = load_sheet(path)
    view = max(sheet.views, key=lambda v: v.area)
    nonsense = np.array([[0, 0], [view.w - 1, 0], [view.w - 1, view.h - 1], [0, view.h - 1]], np.int32)
    report = Validator().check(sheet, ContourExtractor().extract(sheet, view, nonsense), None)
    assert report.needs_review and report.confidence <= 0.5


def test_the_review_flag_survives_any_threshold(tmp_path):
    """Fehlende Evidenz ist kein Schwellwertproblem – --threshold darf sie nicht
    wegschalten können."""
    path, _ = stepped_shaft(tmp_path, hatched=False)
    sheet, ext = extract(path)
    assert not Validator(threshold=0.0).check(sheet, ext, None).ok


@pytest.mark.parametrize("text,kind,value", [
    ("Ø20 h7", "diameter", 20.0), ("M5x0,75", "thread", 5.0),
    ("18,5", "length", 18.5), ("R40,5", "radius", 40.5),
])
def test_classify_dimension_text(text, kind, value):
    token = classify_dimension(text)
    assert (token.kind, token.value) == (kind, value)


def test_scale_needs_dimensions_that_agree():
    """Der Textausschnitt greift über die Ansicht hinaus und fängt dabei Maße der
    Nachbaransicht. Widersprechen sie sich, darf keine mm-Zahl entstehen."""
    poly = np.array([[0, 0], [300, 0], [300, 30], [400, 30], [400, 70], [300, 70], [300, 100], [0, 100]])
    assert len(outer_steps(poly)) == 2

    scale = fit_scale(poly, [classify_dimension("40"), classify_dimension("Ø10")])
    assert scale.mm_per_px == pytest.approx(0.1, rel=0.15)
    assert scale.consistent
    assert scale.assignments[0].feature == "Gesamtlänge"
