# Przegląd projektu

Krótki opis problemu, potoku, modułów i założeń symulacji.

## Problem

Asembler na grafie de Bruijna kończy kontig w rozgałęzieniu (węźle z out-degree ≥ 2), bo z samego grafu nie wynika, która gałąź kontynuuje genom. Junction to rozgałęzienie, w którym co najmniej 2 gałęzie mają pokrycie ≥ 2 (REQ024); tylko w junctionie resolver gałęzi może przedłużyć kontig, w pozostałych rozgałęzieniach zawsze go tnie.

W trybie `--resolver cut` kontig jest cięty w każdym rozgałęzieniu, a w trybie `--resolver model` gałąź w junctionie wybiera model CNN na podstawie lokalnej sekwencji. Uczenie jest nadzorowane: etykiety (poprawna gałąź) pochodzą z genomu referencyjnego.

## Potok

### Generowanie danych i trening

1. Symulator losuje odczyty z genomu referencyjnego (`src/pipeline/simulator/`).
2. Z odczytów powstaje graf de Bruijna; węzły to (k-1)-mery, krawędzie to k-mery (`src/core/graph/`).
3. Przejście grafu pyta resolver gałęzi w każdym rozgałęzieniu poza węzłami z flagą `unknown_successor` (w sekwencji wejściowej bezpośrednio po (k-1)-merze węzła stoi zasada spoza ACGT, np. N), w których kontig jest zawsze cięty (REQ050). Domyślny `--resolver cut` tnie kontig, a `maxcov`, `oracle` i `model` mogą go przedłużyć tylko w junctionie (REQ047, REQ052; opis w [assembler.md](assembler.md)). Kontigi trafiają do `contigs.fasta` (REQ001).
4. Z flagą `--gen-train-data`, dozwoloną z `--resolver cut` albo `oracle` (REQ048), generator wyznacza przy każdej decyzji w junctionie poprawną gałąź przez wyszukanie kontekstu w referencji (REQ003) i zapisuje wiersz do `data/training/<genom>_training.csv` (REQ002).
5. Python wczytuje CSV, buduje pary (poprawna, błędna gałąź) i trenuje model mv1 (`ml/`).
6. Ewaluacja liczy junction accuracy i porównuje ją z baseline max-coverage, w tym zero-shot, czyli na genomach spoza treningu.

### Model w asemblerze i ocena

1. Wytrenowany checkpoint eksportuje `main.py export` do modelu ONNX `models/mv1_group_a_farthest.onnx` (REQ051), a `training/golden.py` zapisuje wejścia wzorcowe i oceny do `tests/fixtures/mv1_golden.json` ([ml.md](ml.md)).
2. Asembler zbudowany z `--features ml` wczytuje plik ONNX przez `tract-onnx` i ocenia nim gałęzie w `--resolver model` (REQ052, REQ053).
3. `experiments/eval_contigs.py` składa kontigi każdym resolverem i ocenia je programem QUAST względem referencji ([scripts.md](scripts.md)).

### Determinizm

Przejście grafu jest deterministyczne: te same odczyty dają te same kontigi i ten sam CSV (REQ019).

## Moduły

| Moduł | Język | Rola |
|---|---|---|
| `src/core/` | Rust | k-mery, graf de Bruijna, kontigi, N50 |
| `src/pipeline/` | Rust | symulator, asembler, resolvery gałęzi (`ModelResolver` tylko z feature `ml`), analiza junctionów, generator danych treningowych |
| `src/infra/` | Rust | konfiguracja, odczyt i zapis FASTA |
| `src/main.rs` | Rust | CLI: `simulate`, `assemble`, `pipeline` |
| `tests/` | Rust | test end-to-end CLI (`cli_pipeline.rs`); `fixtures/mv1_golden.json`: wejścia wzorcowe i oceny modelu dla testów `--features ml` |
| `models/` | ONNX | `mv1_group_a_farthest.onnx`: model mv1 dla `--resolver model` |
| `ml/data/` | Python | wczytywanie CSV, dataset par, augmentacja, podziały train/val |
| `ml/models/` | Python | model mv1 (syjamska sieć CNN) |
| `ml/training/` | Python | trening, metryki, ewaluacja, predykcje, metadane pochodzenia przebiegu, eksport ONNX (`export.py`), wejścia wzorcowe (`golden.py`) |
| `ml/analysis/` | Python | rozbicie błędów modelu i baseline |
| `experiments/hpc/` | Bash, Python | SLURM/Docker, podziały genomów A/B, agregacja wyników |
| `experiments/eval_contigs.py` | Python | ocena kontigów każdego resolvera programem QUAST |

Asembler w Rust produkuje kontigi i dane treningowe, a model uczony w Pythonie wraca do asemblera jako plik ONNX. Języki wymieniają dane przez pliki: CSV treningowe (z Rusta do Pythona), model ONNX w `models/` (z Pythona do Rusta) i wejścia wzorcowe `tests/fixtures/mv1_golden.json` (z Pythona do testów Rusta).

## Założenia symulacji

Symulator jest uproszczony (REQ023, `src/pipeline/simulator/random.rs`):

- odczyty bez błędów sekwencjonowania, dokładne podciągi referencji
- odczyty tylko z jednej nici, bez nici komplementarnej
- stała długość odczytu, domyślnie 150 bp
- start odczytu z rozkładu jednostajnego, liczba odczytów `ceil(długość genomu × pokrycie / długość odczytu)`
- pokrycie 100x i k=21 w eksperymentach; domyślne wartości CLI to 30x i k=31
- rekordy FASTA łączone w jedną sekwencję z jednym `N` między rekordami (REQ029); `N` wlicza się do długości genomu we wzorze na liczbę odczytów, a żaden k-mer ani kontekst etykiety nie przechodzi przez granicę rekordów

## Wyniki

Wyniki: [README](../README.md), sekcje "Wyniki" i "Ocena kontigów (QUAST)". Przebieg badań i raporty: [reports/README.md](reports/README.md). Pojęcia: [glossary.md](glossary.md).
