"""CLI: Außenkontur eines Drehteils aus einer technischen Zeichnung extrahieren."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from drawing import (ClaudeOutlineHinter, ClaudeTextReader, ClaudeViewSelector, Pipeline,
                     Result, Validator, load_sheet, write_all)

try:
    from dotenv import load_dotenv
except ImportError:  # wie überall hier: fehlendes Paket darf den Lauf nicht stoppen
    def load_dotenv() -> None:
        """Ohne python-dotenv zählt nur die gesetzte Umgebungsvariable."""

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path, help="Zeichnung oder Ordner mit Zeichnungen")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--model", default="claude-opus-5")
    p.add_argument("--threshold", type=float, default=0.6)
    return p.parse_args(argv)


def collect_drawings(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return [path]


def output_names(paths: list[Path]) -> dict[Path, str]:
    """Gleiche Namen mit anderer Endung dürfen sich nicht überschreiben."""
    stems = [p.stem for p in paths]
    return {p: p.stem if stems.count(p.stem) == 1 else f"{p.stem}_{p.suffix.lstrip('.')}"
            for p in paths}


def report_to_stdout(result: Result) -> None:
    sheet, report = result.sheet, result.report
    print(f"  Ansicht {result.view_index} von {len(sheet.views)}: {result.view_reason}")
    print(f"  Methode: {result.extraction.method}, {len(result.extraction.points)} Konturpunkte")
    if result.scale and result.scale.consistent:
        print(f"  Maßstab: {result.scale.mm_per_px:.4f} mm/px aus " +
              ", ".join(f"{a.feature}={a.value_mm:g}mm" for a in result.scale.assignments))
    elif result.scale and len(result.scale.assignments) < 2:
        print("  Maßstab: nur ein Maß zugeordnet, nicht überprüfbar – Kontur bleibt in Pixeln")
    elif result.scale:
        print(f"  Maßstab verworfen: gelesene Maße widersprechen sich um "
              f"{result.scale.residual:.0%} – Kontur bleibt in Pixeln")
    else:
        print("  Maßstab: keine Maße gelesen – Kontur bleibt in Pixeln")
    for check in report.checks:
        print(f"    [{'x' if check.ok else ' '}] {check.name}: {check.detail}")
    print(f"  Konfidenz {report.confidence:.2f} -> {report.as_dict()['status']}")


def summarise(results: list[tuple[Path, Result | None]], threshold: float) -> None:
    print("\nZusammenfassung")
    for path, result in results:
        if result is None:
            print(f"    –   {path.name}  fehlgeschlagen")
        else:
            print(f"  {result.report.confidence:.2f}  {path.name}  {result.report.as_dict()['status']}")
    ok = sum(1 for _, r in results if r and r.report.ok)
    print(f"  {ok} von {len(results)} über der Schwelle {threshold}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()  # ANTHROPIC_API_KEY aus .env; eine bereits gesetzte Variable gewinnt
    args = parse_args(argv)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY fehlt – in .env eintragen oder als Umgebungsvariable setzen",
              file=sys.stderr)
        return 2
    drawings = collect_drawings(args.image)
    if not drawings:
        print(f"Keine Zeichnung in {args.image}", file=sys.stderr)
        return 2

    pipeline = Pipeline(selector=ClaudeViewSelector(args.model),
                        reader=ClaudeTextReader(args.model),
                        validator=Validator(args.threshold),
                        hinter=ClaudeOutlineHinter(args.model))
    names = output_names(drawings)

    results: list[tuple[Path, Result | None]] = []
    for path in drawings:
        print(f"\n{path.name}")
        try:
            sheet = load_sheet(path)
            if not sheet.views:
                raise ValueError("keine Ansicht gefunden")
            result = pipeline.run(sheet)
            write_all(args.out, names[path], result)
            report_to_stdout(result)
        except Exception as exc:  # eine kaputte Zeichnung darf den Stapel nicht stoppen
            print(f"  Fehler: {exc}", file=sys.stderr)
            result = None
        results.append((path, result))

    if len(results) > 1:
        summarise(results, args.threshold)
    print(f"\nAusgabe in {args.out.resolve()}")

    if any(r is None for _, r in results):
        return 2
    return 0 if all(r.report.ok for _, r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
