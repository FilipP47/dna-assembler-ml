# Przeglad projektu

Krotki opis problemu, potoku, modulow i zalozen symulacji.

## Problem

Klasyczny asembler na grafie de Bruijna przechodzi graf zachlannie i konczy kontig w kazdym wezle z out-degree >= 2, bo nie wie, ktora galaz kontynuuje genom. Asembler w tym repozytorium robi tak tylko w domyslnym trybie `--resolver cut`; w trybie `--resolver model` przedluza kontig galezia wybrana przez model. Projekt sprawdza, czy maly model CNN potrafi wskazac poprawna galaz na podstawie lokalnej sekwencji. Junction to wezel, w ktorym co najmniej 2 galezie maja pokrycie >= 2 (REQ024). Etykiety pochodza z genomu referencyjnego, wiec problem jest uczeniem nadzorowanym.

## Potok

1. Symulator losuje odczyty z genomu referencyjnego (`src/pipeline/simulator/`).
2. Z odczytow powstaje graf de Bruijna; wezly to (k-1)-mery, krawedzie to k-mery (`src/core/graph/`).
3. Przejscie grafu w wezlach z out-degree >= 2 pyta resolver galezi: domyslny `--resolver cut` tnie tam kontig, a `maxcov`, `oracle` i `model` moga go przedluzyc (REQ047, REQ052; opis w [assembler.md](assembler.md)). Kontigi trafiaja do `contigs.fasta` (REQ001).
4. Przy `--resolver cut` generator wyznacza dla kazdego junctionu poprawna galaz przez wyszukanie kontekstu w referencji (REQ003) i zapisuje wiersz do `data/training/<genom>_training.csv` (REQ002, REQ048).
5. Python wczytuje CSV, buduje pary (poprawna, bledna galaz) i trenuje model mv1 (`ml/`).
6. Ewaluacja liczy junction accuracy i porownuje ja z baseline max-coverage, takze zero-shot na genomach spoza treningu.
7. `main.py export` zapisuje checkpoint jako model ONNX `models/mv1_group_a_farthest.onnx` (REQ051), a `training/golden.py` zapisuje zlote wejscia i oceny do `tests/fixtures/mv1_golden.json` ([ml.md](ml.md)).
8. Asembler zbudowany z `--features ml` wczytuje plik ONNX przez `tract-onnx` i ocenia nim galezie w `--resolver model` (REQ052, REQ053).
9. `experiments/eval_contigs.py` sklada kontigi kazdym resolverem i ocenia je programem QUAST wzgledem referencji ([scripts.md](scripts.md)).

## Moduly

| Modul | Jezyk | Rola |
|---|---|---|
| `src/core/` | Rust | k-mery, graf de Bruijna, kontigi, N50 |
| `src/pipeline/` | Rust | symulator, asembler, resolvery galezi (`ModelResolver` tylko z feature `ml`), analiza junctionow, generator danych treningowych |
| `src/infra/` | Rust | konfiguracja, odczyt i zapis FASTA |
| `src/main.rs` | Rust | CLI: `simulate`, `assemble`, `pipeline` |
| `tests/` | Rust | test end-to-end CLI (`cli_pipeline.rs`); `fixtures/mv1_golden.json`: zlote wejscia i oceny modelu dla testow `--features ml` |
| `models/` | ONNX | `mv1_group_a_farthest.onnx`: model mv1 dla `--resolver model` |
| `ml/data/` | Python | loader CSV, dataset par, augmentacja, podzialy train/val |
| `ml/models/` | Python | model mv1 (Siamese CNN) |
| `ml/training/` | Python | trening, metryki, ewaluacja, predykcje, provenance, eksport ONNX (`export.py`), zlote wejscia (`golden.py`) |
| `ml/analysis/` | Python | rozbicie bledow modelu i baseline |
| `experiments/hpc/` | Bash, Python | SLURM/Docker, podzialy genomow A/B, agregacja wynikow |
| `experiments/eval_contigs.py` | Python | ocena kontigow kazdego resolvera programem QUAST |

Asembler w Rust jest glownym komponentem: produkuje kontigi i dane. Czesc ML w `ml/` ma wiecej kodu: ok. 10 600 linii Pythona wobec ok. 5300 linii Rust z testami, ok. 4700 wobec ok. 3600 bez testow (`wc -l` plikow `.py` w `ml/` oraz `.rs` w `src/` i `tests/`; bez testow to bez `ml/tests/` i bez modulow `#[cfg(test)]`). Jezyki wymieniaja dane przez pliki: CSV treningowe (Rust do Pythona), model ONNX w `models/` (Python do Rusta) i zlote wejscia `tests/fixtures/mv1_golden.json` (Python do testow Rusta).

## Zalozenia symulacji

Symulator jest uproszczony (REQ023, `src/pipeline/simulator/random.rs`):

- odczyty bez bledow sekwencjonowania, dokladne podciagi referencji,
- odczyty tylko z jednej nici (forward), bez reverse complement,
- stala dlugosc odczytu, domyslnie 150 bp,
- start odczytu z rozkladu jednostajnego, liczba odczytow `ceil(dlugosc_genomu * coverage / read_length)`,
- pokrycie 100x i k=21 w eksperymentach; domyslne wartosci CLI to 30x i k=31,
- rekordy FASTA sklejane w jedna sekwencje bez separatora (REQ029).

Przejscie grafu jest deterministyczne: te same odczyty daja te same kontigi i ten sam CSV (REQ019). Dane w `data/training/` i wyniki w raportach powstaly wczesniej, gdy kolejnosc zalezala od HashMap. Ponowne wygenerowanie CSV obecnym kodem daje inne pliki i inna liczbe oznaczonych wierszy ([assembler.md](assembler.md), Znane ograniczenia).

## Wyniki

Na jednym organizmie (S. cerevisiae) model nie bije baseline max-coverage, baseline ok. 58% ([reports/single-organism.md](reports/single-organism.md)). Trening na 90 szczepach E. coli daje zero-shot na nowych szczepach ok. 72% wobec ok. 56% baseline (grupa A), a na poziomie rodziny Enterobacteriaceae transferu nie ma (grupa B) ([reports/transfer-a-b.md](reports/transfer-a-b.md)). Strojenie mv1 podnosi wynik grupy A do 80-85%, w grupie B nie wykryto transferu ([reports/model-tuning.md](reports/model-tuning.md)). Ocene kontigow z `--resolver model` programem QUAST podaje [README](../README.md), sekcja "Ocena kontigow (QUAST)". Pojecia wyjasnia [glossary.md](glossary.md).
