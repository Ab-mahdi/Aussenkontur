"""Verdrahtung der Schichten. Kennt nur die Schnittstellen, nicht die Implementierungen."""

from __future__ import annotations

from dataclasses import dataclass, field

from .contour import ContourExtractor, Extraction
from .report import Report, Validator
from .sheet import Sheet
from .interpret import OutlineHinter, Scale, TextReader, Token, ViewSelector, fit_scale


@dataclass
class Result:
    sheet: Sheet
    extraction: Extraction
    report: Report
    scale: Scale | None
    tokens: list[Token]
    view_index: int
    view_reason: str


@dataclass
class Pipeline:
    selector: ViewSelector
    reader: TextReader
    validator: Validator
    hinter: OutlineHinter | None = None
    extractor: ContourExtractor = field(default_factory=ContourExtractor)

    def run(self, sheet: Sheet) -> Result:
        index, reason = self.selector.choose(sheet)
        view = sheet.views[index]
        hint = self.hinter.outline(sheet, view) if self.hinter else None
        extraction = self.extractor.extract(sheet, view, hint)

        tokens = self.reader.read(sheet, view)
        scale = fit_scale(extraction.points, tokens, extraction.axis_horizontal) if tokens else None
        report = self.validator.check(sheet, extraction, scale)
        return Result(sheet, extraction, report, scale, tokens, index, reason)

