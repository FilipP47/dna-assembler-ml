# dna-assembler-ml

De novo asembler DNA na grafie de Bruijna (Rust) z niewielkim modelem PyTorch, ktory uczy sie wskazywac galaz kontynuujaca genom w junctionie (wezel, w ktorym co najmniej 2 galezie maja pokrycie >= 2, REQ024).

Rust symuluje odczyty, buduje graf, domyslnie tnie kontigi w wezlach z out-degree >= 2 i zapisuje po jednym wierszu treningowym na junction do `data/training/*.csv`. Python (`ml/`) czyta te CSV, trenuje model mv1 i ocenia go wzgledem baseline max-coverage.

Dokumentacja: [docs/README.md](docs/README.md).

## Stan projektu

W repozytorium jest asembler w Rust (graf de Bruijna, symulator odczytow, generator danych treningowych), model MV1 w Pythonie (`ml/`) oraz wyniki ewaluacji zero-shot w [docs/reports/](docs/reports/README.md). Domyslnie asembler tnie kontigi w kazdym junctionie (`--resolver cut`); `--resolver maxcov` i `--resolver oracle` lacza je heurystyka pokrycia albo wyrocznia z referencji, a `--resolver model` wyborem modelu mv1 z pliku ONNX (build z `--features ml`, [docs/assembler.md](docs/assembler.md)). Model jest trenowany w Pythonie na plikach CSV i eksportowany do ONNX (`models/mv1_group_a_farthest.onnx`); asembler uruchamia go przez `tract-onnx` w buildzie z feature `ml`, opcjonalnie z progiem pewnosci `--min-margin` (domyslnie 0, bez progu). Ocene kontigow z modelem (QUAST) robi `experiments/eval_contigs.py` ([docs/scripts.md](docs/scripts.md)); wyniki dla grupy A sa w sekcji "Ocena kontigow (QUAST)".

## Szybki start

Budowanie (binarka w `target/release/dna-assembler`):

```
cargo build --release
```

Genomy `genomes/*.fna` nie sa w repozytorium. Trzeba je pobrac z NCBI jako nieskompresowany FASTA; nazwa pliku wyznacza nazwe CSV (`data/training/<nazwa>_training.csv`). Sekwencje uzyte w projekcie:

| Plik | Organizm | Sekwencje RefSeq |
|---|---|---|
| `genomes/cerevisiae.fna` | *S. cerevisiae* S288C | 17: NC_001133.9, NC_001134.8, NC_001135.5, NC_001136.10, NC_001137.3, NC_001138.5, NC_001139.9, NC_001140.6, NC_001141.2, NC_001142.9, NC_001143.9, NC_001144.5, NC_001145.3, NC_001146.8, NC_001147.6, NC_001148.4, NC_001224.1 |
| `genomes/ecoli.fna` | *E. coli* K-12 MG1655 | NC_000913.3 |
| `genomes/bsubtilis.fna` | *B. subtilis* 168 | NC_000964.3 |
| `genomes/hpylori.fna` | *H. pylori* 26695 | NC_000915.1 |
| `genomes/mtuberculosis.fna` | *M. tuberculosis* H37Rv | NC_000962.3 |

Pobranie przez E-utilities (kilka akcesji po przecinku daje jeden plik wielorekordowy):

```
curl -s "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000915.1&rettype=fasta&retmode=text" \
  > genomes/hpylori.fna
```

Asemblacja z modelem z `models/` (`--resolver model`, build z feature `ml` z silnikiem `tract-onnx`; opis resolverow w [docs/assembler.md](docs/assembler.md)):

```
cargo build --release --features ml
./target/release/dna-assembler pipeline --reference genomes/ecoli.fna --k 21 --coverage 100 \
  --resolver model --model models/mv1_group_a_farthest.onnx --results-dir results/ecoli_model
```

Na koncu przejscia asembler wypisuje liczniki modelu (decyzje, ciecia przy < 2 kandydatach, roznice wzgledem `maxcov`). Prog pewnosci `--min-margin` opisuje [docs/assembler.md](docs/assembler.md).

Generowanie danych treningowych (k=21, pokrycie 100x; domyslne wartosci CLI to k=31 i 30x):

```
./target/release/dna-assembler pipeline --reference genomes/cerevisiae.fna \
  --k 21 --coverage 100 --gen-train-data --results-dir results/cerevisiae_k21
```

Srodowisko Pythona i testy (na GPU: `uv sync --no-group cpu --group cu128`):

```
cd ml && uv sync
uv run pytest
```

Trening i ewaluacja zero-shot na innym genomie:

```
cd ml
uv run python3 main.py train --data_path ../data/training/cerevisiae_training.csv --run_name cerevisiae
uv run python3 main.py evaluate --model_path ../results/checkpoints/mv1_siamese_cnn_cerevisiae_best.pt \
  --test_csv ../data/training/ecoli_training.csv --output_json ../results/eval_ecoli.json
```

Trening zapisuje checkpoint, `<run_name>_metrics.json` (config, commit, metryki) i `training_history.csv` w `--ckpt_dir`. Ewaluacja zapisuje JSON i predykcje per junction (`<output_json>_predictions.csv`). Pelna lista flag: `uv run python3 main.py train --help`. Walidacja przy domyslnym `--split_by row` jest zawyzona, bo wiersze z tym samym `node_seq` trafiaja do train i val (REQ022); `--split_by node_seq` tego unika.

Genomy grup A i B pobieraja skrypty w `experiments/hpc/`; uruchomienie i odtwarzalnosc opisuje [experiments/hpc/README.md](experiments/hpc/README.md).

## Wyniki

### Junction accuracy zero-shot

Junction accuracy zero-shot na 10 genomach testowych, srednia z 3 seedow. "Po strojeniu" to konfiguracja no_rc.

| Zbior | Przed strojeniem | Po strojeniu | Baseline max-coverage |
|---|---|---|---|
| Grupa A (E. coli), farthest | 71,7% | 80,4% | 56,3% |
| Grupa A (E. coli), random | 71,9% | 85,3% | 56,9% |
| Grupa B (Enterobacteriaceae), farthest | 54,9% | 53,9% | 55,4% |
| Grupa B (Enterobacteriaceae), random | 53,6% | 64,5% (niestabilne miedzy seedami, std 4-6 pp, brak wniosku) | 55,0% |

Baseline: srednia po organizmach (baseline puli dla B farthest to 56,02%, patrz [docs/data.md](docs/data.md)); wynik modelu jest wazony pula junctionow.

Kolumna "przed strojeniem" to konfiguracja bazowa z raportu transferu (inny kod, harmonogram i starsza wersja modelu), wiec nie jest to porownanie 1:1. W grupie B nie wykryto transferu. Na jednym organizmie (S. cerevisiae) model nie bije baseline (ok. 58%). Szczegoly: [docs/reports/README.md](docs/reports/README.md) (przeglad), [docs/reports/transfer-a-b.md](docs/reports/transfer-a-b.md), [docs/reports/model-tuning.md](docs/reports/model-tuning.md). Jeden organizm: [docs/reports/single-organism.md](docs/reports/single-organism.md).

### Ocena kontigow (QUAST)

Grupa A farthest, 10 genomow testowych, k=21, pokrycie 100x, seed 42, QUAST z `--min-contig 500`; srednie po genomach. Skrypt: `experiments/eval_contigs.py` ([docs/scripts.md](docs/scripts.md)); `model@X` to `--resolver model --min-margin X`.

| Resolver | Kontigi | N50 | NGA50 | GF % | Misasemblacje | Decyzje uciete progiem |
|---|---|---|---|---|---|---|
| `cut` | 686 | 12 768 | 12 114 | 95,26 | 1,8 | - |
| `maxcov` | 485 | 19 031 | 14 470 | 96,40 | 109,4 | - |
| `model` | 417 | 22 188 | 18 093 | 96,53 | 68,0 | 0% |
| `model@0.72` | 479 | 20 494 | 17 477 | 96,31 | 49,6 | 10,9% |
| `model@2.17` | 507 | 18 759 | 16 329 | 95,99 | 38,0 | 27,7% |
| `model@5.63` | 532 | 17 162 | 15 686 | 95,66 | 22,4 | 54,2% |
| `model@11.34` | 580 | 15 510 | 14 507 | 95,48 | 10,0 | 79,5% |
| `oracle` | 472 | 20 691 | 19 630 | 96,33 | 2,3 | - |

NGA50 modelu bez progu jest wyzsze niz `cut` i `maxcov` w 10 z 10 genomow. Misasemblacji model ma mniej niz `maxcov` (10 z 10 genomow), ale nadal duzo: srednio 68,0 wobec 1,8 dla `cut` i 2,3 dla `oracle`. Prog `--min-margin` zmniejsza liczbe misasemblacji kosztem NGA50. Progi to kwantyle 10, 25, 50 i 75% marginesow decyzji jednego genomu (GCF_002587005.1), te same dla wszystkich genomow; to analiza czulosci, a nie strojenie progu. N50 modelu moze byc zawyzone przez bledne polaczenia, dlatego porownanie opiera sie na NGA50 i misasemblacjach.

## Model w repozytorium

`models/mv1_group_a_farthest.onnx` to model mv1 wyeksportowany do ONNX jako ocena pojedynczej galezi (wejscia `context` 4x150 i `branch` 4x100, wyjscie `score`, dynamiczny tylko batch; [docs/ml.md](docs/ml.md), export). Asembler uzywa go w `--resolver model` (komenda w sekcji "Szybki start").

| Plik | md5 |
|---|---|
| checkpoint zrodlowy `mv1_siamese_cnn_h32_no_rc_s42_best.pt` (poza repo) | `87fc2b517ca5649a904ee9f65ac9b8ab` |
| `models/mv1_group_a_farthest.onnx` | `db6abcc26dd2b53d457916fe8774e438` |

Checkpoint to wariant no_rc z ziarnem 42 (przebieg `h32_no_rc_s42`, zestaw `h32_variants` w `experiments/hpc/tuning_sets.tsv`, commit `fbb99b2`): trening na grupie A, podzial farthest, 150 epok, harmonogram cosine z 3 epokami rozgrzewki, 4 bloki z polaczeniami residual, bez pokrycia (`--no_cov`), `context_len` 150, `branch_len` 100, augmentacja bez wariantow RC (`--augment --no_rc`). Najlepsza epoka 134, val junction accuracy 84,2%. Zero-shot na `group_a/farthest_test` (10 genomow, 6345 junctionow) ten przebieg ma 80,27%, a srednia wariantu no_rc z trzech ziaren to 80,39% +/- 0,33 pp ([docs/reports/model-tuning.md](docs/reports/model-tuning.md), sekcja 9). Plik `.pt` nie jest w repo.

Wejscia i oceny PyTorch dla 37 stalych przypadkow (88 ocen galezi) sa w `tests/fixtures/mv1_golden.json`. Maksymalna roznica ocen PyTorch i ONNX Runtime to 3,2e-5 (`ml/training/golden.py` przy tworzeniu pliku), a PyTorch i tract 2,2e-5 (test `golden_scores_match_pytorch` w `src/pipeline/model_resolver.rs`, `cargo test --features ml`); wybor galezi jest ten sam we wszystkich przypadkach, a tolerancja w obu sprawdzeniach to 1e-4. Odtworzenie (grupa zaleznosci `export`):

```
cd ml
uv sync --group export
uv run --no-sync python3 main.py export --model_path <checkpoint.pt> --output_onnx ../models/mv1_group_a_farthest.onnx
uv run --no-sync python3 -m training.golden --model_path <checkpoint.pt> \
  --onnx ../models/mv1_group_a_farthest.onnx --csv ../data/training/ecoli_training.csv \
  --output_json ../tests/fixtures/mv1_golden.json
```

Eksport i plik JSON sa powtarzalne bit w bit dla tego samego checkpointu i `uv.lock`.

## Znane ograniczenia

- Rekordy wielorekordowego FASTA sa sklejane w jedna sekwencje bez separatora, wiec na granicach rekordow powstaja sztuczne k-mery i junctiony (REQ029, [docs/assembler.md](docs/assembler.md)).
- CSV w `data/training/` i wyniki w raportach powstaly, zanim galezie za junctionem zaczely startowac od junctionu; wtedy galaz mogla rozpasc sie na kilka kontigow, a kontekst czesci wierszy byl krotszy ([docs/assembler.md](docs/assembler.md), REQ046).
- Przejscie grafu jest deterministyczne (REQ019), ale CSV w `data/training/` i wyniki w raportach powstaly wczesniej, przy kolejnosci zaleznej od `HashMap`; ponowne wygenerowanie da inne pliki, a liczba oznaczonych junctionow moze sie roznic o ok. 1%.
- Asembler liczy tylko N50, bez NG50; NG50 w raporcie pochodzi z zewnetrznej oceny (QUAST, [docs/reports/single-organism.md](docs/reports/single-organism.md)).
- Generator zapisuje staly kontekst do 100 nt, wiec `--context_len` powyzej 100 w treningu to dopelnienie zerami ([docs/data.md](docs/data.md)).
- Symulator jest uproszczony: odczyty o stalej dlugosci, bez bledow, tylko z nici prostej (REQ023, [docs/overview.md](docs/overview.md)).
- Augmentacja RC odwraca kontekst i galaz osobno, wiec nie jest widokiem junctionu z nici przeciwnej; wyniki po strojeniu uzywaja konfiguracji bez niej (no_rc, [docs/model-mv1.md](docs/model-mv1.md)).
- Model w `models/` trenowano na CSV wygenerowanych starszym przejsciem po grafie (przed REQ046, REQ049 i REQ050); asembler uzywa go bez ponownego treningu.
- Ocena kontigow obejmuje 10 genomow testowych grupy A farthest, jedno ziarno odczytow (seed 42) i jeden model (jedno ziarno treningu); grupy B nie oceniano na poziomie kontigow.
- Asembler nie ma domyslnego progu pewnosci modelu (`--min-margin 0`); progi w ocenie kontigow to analiza czulosci, nie strojenie.
- W ocenie kontigow plazmidy sa czescia referencji, wiec NG50, NGA50 i GF sa liczone wzgledem chromosomu i plazmidow.

## Dane i licencja

Genomy referencyjne pochodza z publicznych baz NCBI (RefSeq/GenBank) i nie sa w repozytorium; repozytorium zawiera tylko numery akcesji. Obowiazuja warunki NCBI: https://www.ncbi.nlm.nih.gov/home/about/policies/. Kod i wagi modelu sa na licencji MIT ([LICENSE](LICENSE)). Dane treningowe zawieraja cechy wyliczone z genomow NCBI RefSeq.

## Odtworzenie wynikow

Skrypty z `experiments/hpc/` uruchamia sie z tego katalogu (zob. [experiments/hpc/README.md](experiments/hpc/README.md)); surowe wyniki i archiwa opisuje tam sekcja "Mapa wynikow". Commit to stan kodu, z ktorego uruchomiono przebiegi.

| Wynik | Skrypt / komenda | Commit |
|---|---|---|
| Jeden organizm, S. cerevisiae (ok. 58%, [single-organism.md](docs/reports/single-organism.md)) | dane: komenda `pipeline` z "Szybki start"; analiza: `ml/experiments/05_cerevisiae_model_analysis.ipynb`, `repeat_len_analysis.py`, `cov_ratio_analysis.py` | stan przed f2483ea (dokladny commit nieznany) |
| Transfer A/B przed strojeniem, wrzesien 2026 ([transfer-a-b.md](docs/reports/transfer-a-b.md), 4.1 i 4.3) | `submit_all.sh` (generacja, `train_full_array.sh`, `evaluate_zero_shot.sh`, `repeat_variant_array.sh`, `evaluate_repeats.sh`); zestawienie: `collect_results.py`, `collect_repeats.py`, `baseline_max_coverage.py` | stan repo przy dodaniu raportu (83df68b, 2026-09-07) |
| Odtworzenie A farthest, seed 42, i determinizm (joby 99076 i 108011, ten sam checkpoint; transfer-a-b.md, 7.8) | `train_full_array.sh`, `evaluate_zero_shot.sh`, `compare_reproduction.py --variant group_a_farthest` | fc41b9a |
| Strojenie, etapy 1-3 na A farthest ([model-tuning.md](docs/reports/model-tuning.md), 4 i 8) | `sbatch --export=ALL,TUNE_SET=glasser --array=1-27%2 tune_array.sh`; `aggregate_tuning.py`, `verify_tuning.py` | 4e63f03 |
| Strojenie, warianty na A farthest, w tym no_rc 80,4% (model-tuning.md, 9) | `sbatch --export=ALL,TUNE_SET=h32_variants --nodelist=h32 --array=1-21 tune_array.sh`; `aggregate_tuning.py`, `verify_tuning.py`, `bootstrap_ci.py` | fbb99b2 |
| Potwierdzenia na A random, B farthest i B random (model-tuning.md, 10) | `sbatch --export=ALL,TUNE_SET=h32_confirm --nodelist=h32 --array=1-27 tune_array.sh`; `aggregate_tuning.py --base-of ctrl`, `verify_tuning.py`, `bootstrap_ci.py` | abc0fab |

## Wymagania (Doorstop)

Wymagania sa w Doorstopie w `reqs/`: `CAT` (kategorie), `REQ` (wymagania) i `TST` (testy). Komendy z katalogu glownego repo:

```
uv run --project ml doorstop --error-all          # walidacja
uv run --project ml doorstop review all           # po zatwierdzeniu zmienionej tresci
uv run --project ml doorstop clear all            # po zatwierdzeniu zmienionych linkow
uv run --project ml doorstop publish all ./public # HTML i traceability.csv
```

CI publikuje ten HTML jako artefakt `requirements-html` ([docs/scripts.md](docs/scripts.md), sekcja "Kontrole").
