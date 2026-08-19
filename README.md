# Außenkontur aus technischer Zeichnung

Extrahiert die Außenkontur des Bauteils aus dem Bild einer technischen Zeichnung
und schreibt sie als Punktliste, SVG und Overlay – mit Prüfbericht und
Konfidenzwert.

![Ergebnis](results/Drehteil_overlay.png)

## Der Ansatz

Die Kontur muss man nicht suchen – sie steht bereits als Linie im Bild. Die
eigentliche Aufgabe ist zu entscheiden, **welche Fläche das Bauteil ist**.
Maßhilfslinien berühren die Kontur und schließen mit ihr weitere Flächen ein; die
größte davon ist oft nicht das Teil. Steht die Materialfläche fest, ist die
Außenkontur einfach deren Rand.

![Aufbau](docs/minimal.png)

Damit das nicht an einem einzelnen Merkmal hängt, prüft das System vier Wege und
nimmt den, den die Zeichnung hergibt:

| Weg | Grundlage | Beleg |
|---|---|---|
| `hatch` | Schraffur ist nach ISO 128 eine Schnittfläche | ✔ |
| `edges` | Körperkanten sind normgemäß doppelt so breit wie Maßlinien | ✔ |
| `hint` | ein VLM wählt Flächen aus – es zeichnet nichts | – |
| `fill` | größte umschlossene Fläche | Vermutung |

Die Geometrie kommt ausschließlich aus OpenCV. Das Modell beantwortet nur Fragen,
deren Antwort überprüfbar ist: welche Ansicht gemeint ist, welche Flächen zum
Teil gehören, welche Zahlen an den Maßlinien stehen. Ein Index, eine Auswahl,
ein paar Strings – nie eine Koordinate. Gemessen: lässt man dasselbe Modell die
Kontur direkt zeichnen, liegt sie 17× weiter daneben und ist nicht nachprüfbar.

## Ausführen

```bash
pip install -r requirements.txt
python extract.py data                             # die Aufgabenzeichnung
python extract.py data/extra --out results/extra   # eigene Prüfzeichnungen
```

Braucht `ANTHROPIC_API_KEY`, als Umgebungsvariable oder in einer `.env`. Fehlt er,
bricht die CLI mit einer Meldung ab, statt still etwas anderes zu rechnen. Die
fertigen Ergebnisse liegen in `results/` und sind ohne Key ansehbar.

Pro Zeichnung entstehen `<name>.json` (Punktliste in px und mm, Prüfbericht),
`<name>.svg` und `<name>_overlay.png`. Exit-Code: `0` alles über der Schwelle,
`1` mindestens eine unsicher, `2` nicht auswertbar.

```
$ python extract.py data

Drehteil.jpg
  Ansicht 0 von 3: Bemaßte Längsschnittansicht A-A zeigt Außenkontur und alle Längenmaße
  Methode: hatch, 26 Konturpunkte
  Maßstab: 0.0803 mm/px aus Gesamtlänge=31mm, Ø12=12mm
    [x] geschlossen: 26 Punkte, überschneidungsfrei
    ... 10 weitere Prüfungen ...
    [x] kontur_folgt_zeichnung: 100.0% auf gezeichneten Linien
    [x] masse_konsistent: Abweichung zwischen Maßen 0.4%
  Konfidenz 1.00 -> ok
```

## Struktur

```
extract.py             CLI
drawing/
  sheet.py             laden, geraderichten, aufräumen, Ansichten finden
  contour.py           Schraffur, Strichbreite, Material, Außenkontur
  interpret.py         Ansichtswahl, Flächenauswahl, Maßtexte lesen
  report.py            Prüfungen, Konfidenz, JSON/SVG/Overlay
  pipeline.py          verdrahtet die Schichten
tools/robustheit.py    erzeugt die Robustheitstabelle unten
tests/test_core.py     17 Tests, laufen ohne API-Key
data/Drehteil.jpg      die Aufgabenzeichnung
data/extra/            eigene Prüfzeichnungen
results/               Ergebnisse, liegen fertig bei
```

## Wie der CV-Kern arbeitet

**Aufräumen** – Otsu mit automatischer Polarität, Blatt geradedrehen, Rahmen und
Text verwerfen, Ansichten über Zusammenhangskomponenten finden.

**Materialfläche bestimmen** – die Ansicht per Flood-Fill in umschlossene Flächen
zerlegen, dann einen der vier Wege gehen. Bei `hatch` wächst ein Seed von den
Schraffurlinien geodätisch: über die Schraffur hinweg, aber nicht über den Umriss.

**Rand nehmen** – Bohrungen und Nuten innen absorbieren, angeschnittene Bohrungen
mit einer Sehne schließen, radiale Nuten offen lassen. Dann `approxPolyDP`.

Keine Pixelkonstante ist hartkodiert; alle Schwellen hängen an der Bilddiagonale,
der ROI-Kante, dem Schraffurabstand oder der Strichstärke. Letztere wird als
**oberes Quartil** gemessen, nicht als Median: ISO 128 zeichnet Körperkanten dick
und alles Beschreibende dünn, und von den dünnen gibt es mehr. Der Median folgt
der Mehrheit und unterschätzt genau die Linie, über die gebrückt werden muss –
gemessene Folge: ein 156 px tiefer Schlitz in der Kontur.

## Validierung

| Prüfung | K.-o. | prüft |
|---|:-:|---|
| `geschlossen` | ✔ | keine Selbstüberschneidung |
| `ein_umriss` | ✔ | genau ein Materialbereich, gezählt vor der Reduktion |
| `nicht_am_bildrand` | ✔ | Kontur nicht abgeschnitten |
| `schraffur_innerhalb_kontur` | ✔ | ≥ 90 % der Schraffur liegt in der Kontur |
| `kontur_folgt_zeichnung` | ✔ | ≥ 85 % der Kontur auf gezeichneten Linien |
| `materialbeweis` | | belegt oder geraten? |
| `deckung_mit_zweitquelle` | | Überlappung mit dem groben Umriss ≥ 60 % |
| `symmetrie_zur_achse` | | nur bei Schnittansichten – sonst ein Fehlalarm |
| `masse_konsistent` | | zwei Maße müssen auf ≤ 5 % übereinstimmen |
| `kein_rahmen_oder_masslinie` | | Rechteck über 80 % der Ansicht ist der Maßkasten |
| `plausible_flaeche` / `_seitenverhaeltnis` / `_punktzahl` | | grobe Plausibilität |

Die zwei wichtigsten prüfen gegen das Bild statt gegen Plausibilitätsgrenzen.
`kontur_folgt_zeichnung` schlägt an, sobald Geometrie erfunden wurde;
`schraffur_innerhalb_kontur` fängt Teilkonturen und den Maßlinienkasten.

**Ohne Materialbeweis wird die Konfidenz auf 0,5 gedeckelt** und eine Prüfflagge
gesetzt, die auch `--threshold 0` nicht wegnimmt. Fehlende Evidenz ist kein
Schwellwertproblem. Beleg ist die Schraffur, die nachgewiesene
Strichbreiten-Abstufung, oder eine Zweitquelle, die zustimmt – letztere aber nur,
wenn sie die Flächen **nicht selbst ausgewählt** hat. Sonst bestätigt sie sich
selbst; der Check meldet das offen als nicht zählend.

Ebenso beim Maßstab: zwei Maße, die sich widersprechen, führen zu **keiner**
Millimeterzahl statt zu einer falschen. Anlass war eine Zeichnung, bei der ein
Maß der Nachbaransicht in den Textausschnitt rutschte und den Maßstab 42 % falsch
verankerte. Ein Maßstab aus nur *einer* Zuordnung gilt ebenfalls als unbelegt –
seine Streuung ist per Konstruktion 0.

## Gemessene Robustheit

Diese Tabelle wird erzeugt, nicht getippt: `python tools/robustheit.py`. Gemessen
wird die Geometriestufe ohne Modellaufruf, die Drehmethode steht im Skript.

| Störung | richtig |
|---|---|
| Drehung −35° … +35°, alle 2,5° | **29 / 29** |
| Skalierung 0,5× … 3,0× | **10 / 11** – bei 3,0× erzeugt die Interpolation Scheinlinien, gemeldet mit 0,50 |

Wichtiger als die Quote: **kein Fehler ist still.** Jeder Aussetzer landet bei
Konfidenz 0,00 oder 0,50 mit Prüfflagge.

**Aufgabenzeichnung**: 386 × 248 px → **31,0 × 19,9 mm** gegen gezeichnete 31 mm
und Ø20, Maßstreuung 0,4 %, Konfidenz **1,00**.

**Eigene Prüfzeichnungen** (`data/extra/`) – nicht Teil der Aufgabe, sondern
Härtetest:

| Zeichnung | Weg | Ergebnis | Konfidenz |
|---|---|---|---|
| Gehäuseteil, ISO-Strichbreiten | `edges` | Umriss korrekt | **0,87** |
| Winkelstück, einfarbig gezeichnet | `hint` | Umriss korrekt, nicht belegbar | 0,50 |
| Lehrbuchseite als Thumbnail | `hint` | Fuß fehlt | 0,50 |

Beim Thumbnail (300 × 388 px, zwei Aufgaben auf einem Blatt) trägt weder
Schraffur noch Strichbreite. Das Ergebnis ist falsch – und wird als unsicher
gemeldet.

## Grenzen

- **Auflösung**: unter ~0,35× der Vorlage bricht die Schraffur-Erkennung; über
  ~2,5× erzeugt Interpolation Scheinlinien.
- **Halbschnitt**: die Schraffur belegt nur die halbe Fläche, die Kontur wird zu
  klein. Wird abgewiesen, aber nicht gelöst.
- **Pfeilspitzen** liegen per Konstruktion auf der Kontur und sind lokal nicht
  von Material zu unterscheiden – sie sind dick, massiv und berühren das Teil.
- **Ungeschnittene Ansichten ohne ISO-Strichbreiten**: Maßhilfslinien zerschneiden
  das Bauteil, die größte Fläche ist nicht das Teil. Gemeldet, nicht gelöst.
- **Testbasis**: drei Zeichnungen. Die Schwellen sind daran abgestimmt; dass es
  breiter trägt, ist nicht belegt.
- Die Konfidenz ist ein gewichteter Bestanden-Anteil, **keine kalibrierte
  Wahrscheinlichkeit** – dafür bräuchte es gelabelte Zeichnungen.

Vier deterministische Auswege wurden gebaut, gemessen und verworfen: Liniendicke
auf gescannten Blättern (dort sind alle Linien 1–3 px), Löschen von Maßlinien
über ihre Pfeilspitzen (zerstört Bauteilkanten), Nähe zu Pfeilspitzen als
Warnsignal (antikorreliert), und die Paarung gegenüberliegender Pfeilspitzen aus
der Literatur (löscht die Maßlinie, während die Hilfslinien schneiden).

## Nächste Schritte

1. **Testsatz** – 15–20 Zeichnungen mit bekannter Soll-Kontur. Ohne den bleibt
   jede Aussage über Generalisierung eine Momentaufnahme, und die Konfidenz lässt
   sich nicht kalibrieren.
2. **Gelernte Linienklassifikation** – jede Linie als Kontur, Maß oder Text
   einstufen ([arXiv 2212.00290](https://arxiv.org/abs/2212.00290)). Das löst die
   verbleibenden Fälle; die Validierungsschicht bliebe unverändert. Ein on-prem
   betriebenes Modell darf dafür trainiert werden, ein gehosteter Dienst nicht –
   das entscheidet, ob Punkt 1 nur zum Messen oder auch zum Lernen dient.
3. **Flächenauswahl statt Polygon** – das Modell sollte nummerierte Flächen
   auswählen statt Koordinaten zu malen. Dieselbe Idee wie bei der Ansichtswahl,
   dort schon bewährt.
