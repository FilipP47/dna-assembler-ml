# Projekt

## Stan projektu

W repozytorium jest asembler w Rust (graf de Bruijna, symulator odczytow, generator danych treningowych), model MV1 w Pythonie (`ml/`) oraz wyniki ewaluacji zero-shot w [docs/reports/](docs/reports/README.md). Model nie jest jeszcze wlaczony do asemblera: asembler nadal tnie kontigi w kazdym junctionie, a model jest trenowany i oceniany osobno na plikach CSV. Wpiecie modelu w asembler to kolejny krok potrzebny do zakonczenia projektu.

## Znane ograniczenia

- Rekordy wielorekordowego FASTA sa sklejane w jedna sekwencje bez separatora, wiec na granicach rekordow powstaja sztuczne k-mery i junctiony (REQ029, [docs/assembler.md](docs/assembler.md)).
- Drugie przejscie grafu bierze nieodwiedzone krawedzie w kolejnosci `HashMap`, wiec kontig moze zaczac sie w srodku galezi, a galaz rozpasc sie na kilka kontigow ([docs/assembler.md](docs/assembler.md)).
- Kolejnosc przejscia grafu zalezy od `HashMap` z losowym `RandomState`, przez co liczba oznaczonych junctionow rozni sie o ok. 1% miedzy uruchomieniami (REQ019).
- Asembler liczy tylko N50, bez NG50; NG50 w raporcie pochodzi z zewnetrznej oceny (QUAST, [docs/reports/single-organism.md](docs/reports/single-organism.md)).
- Generator zapisuje staly kontekst do 100 nt, wiec `--context_len` powyzej 100 w treningu to dopelnienie zerami ([docs/data.md](docs/data.md)).
- Symulator jest uproszczony: odczyty o stalej dlugosci, bez bledow, tylko z nici prostej (REQ023, [docs/overview.md](docs/overview.md)).
- Augmentacja RC odwraca kontekst i galaz osobno, wiec nie jest widokiem junctionu z nici przeciwnej; wyniki po strojeniu uzywaja konfiguracji bez niej (no_rc, [docs/model-mv1.md](docs/model-mv1.md)).

## Dane i licencja

Kod jest udostepniony na licencji MIT ([LICENSE](LICENSE)). Genomy referencyjne pochodza z publicznych baz NCBI (RefSeq/GenBank) i nie sa w repozytorium; repozytorium zawiera tylko numery akcesji. Obowiazuja warunki NCBI: https://www.ncbi.nlm.nih.gov/home/about/policies/. Zasady udostepniania wag modelu i plikow CSV z danymi treningowymi sa do ustalenia.

De novo asembler DNA na grafie de Bruijna (Rust) z niewielkim modelem PyTorch, ktory uczy sie wskazywac galaz kontynuujaca genom w junctionie (wezel, w ktorym co najmniej 2 galezie maja pokrycie >= 2, REQ024). Rust symuluje odczyty, buduje graf, tnie kontigi w wezlach z out-degree >= 2 i zapisuje po jednym wierszu treningowym na junction do `data/training/*.csv`. Python (`ml/`) czyta te CSV, trenuje model mv1 i ocenia go wzgledem baseline max-coverage.

Dokumentacja: [docs/README.md](docs/README.md).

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

Junction accuracy zero-shot na 10 genomach testowych, srednia z 3 seedow. "Po strojeniu" to konfiguracja no_rc.

| Zbior | Przed strojeniem | Po strojeniu | Baseline max-coverage |
|---|---|---|---|
| Grupa A (E. coli), farthest | 71,7% | 80,4% | 56,3% |
| Grupa A (E. coli), random | 71,9% | 85,3% | 56,9% |
| Grupa B (Enterobacteriaceae), farthest | 54,9% | 53,9% | 55,4% |
| Grupa B (Enterobacteriaceae), random | 53,6% | 64,5% (niestabilne miedzy seedami, std 4-6 pp, brak wniosku) | 55,0% |

Baseline: srednia po organizmach (baseline puli dla B farthest to 56,02%, patrz [docs/data.md](docs/data.md)); wynik modelu jest wazony pula junctionow.

Kolumna "przed strojeniem" to konfiguracja bazowa z raportu transferu (inny kod, harmonogram i starsza wersja modelu), wiec nie jest to porownanie 1:1. W grupie B nie wykryto transferu. Na jednym organizmie (S. cerevisiae) model nie bije baseline (ok. 58%). Szczegoly: [docs/reports/README.md](docs/reports/README.md) (przeglad), [docs/reports/transfer-a-b.md](docs/reports/transfer-a-b.md), [docs/reports/model-tuning.md](docs/reports/model-tuning.md). Jeden organizm: [docs/reports/single-organism.md](docs/reports/single-organism.md).

## Odtworzenie wynikow

Skrypty z `experiments/hpc/` uruchamia sie z tego katalogu (zob. [experiments/hpc/README.md](experiments/hpc/README.md)); surowe wyniki i archiwa opisuje tam sekcja "Mapa wynikow". Commit to stan kodu, z ktorego uruchomiono przebiegi.

| Wynik | Skrypt / komenda | Commit |
|---|---|---|
| Jeden organizm, S. cerevisiae (ok. 58%, [single-organism.md](docs/reports/single-organism.md)) | dane: komenda `pipeline` z "Szybki start"; analiza: `ml/experiments/05_cerevisiae_model_analysis.ipynb`, `repeat_len_analysis.py`, `cov_ratio_analysis.py` | do ustalenia |
| Transfer A/B przed strojeniem, wrzesien 2026 ([transfer-a-b.md](docs/reports/transfer-a-b.md), 4.1 i 4.3) | `submit_all.sh` (generacja, `train_full_array.sh`, `evaluate_zero_shot.sh`, `repeat_variant_array.sh`, `evaluate_repeats.sh`); zestawienie: `collect_results.py`, `collect_repeats.py`, `baseline_max_coverage.py` | do ustalenia |
| Odtworzenie A farthest, seed 42, i determinizm (joby 99076 i 108011, ten sam checkpoint; transfer-a-b.md, 7.8) | `train_full_array.sh`, `evaluate_zero_shot.sh`, `compare_reproduction.py --variant group_a_farthest` | fc41b9a |
| Strojenie, etapy 1-3 na A farthest ([model-tuning.md](docs/reports/model-tuning.md), 4 i 8) | `sbatch --export=ALL,TUNE_SET=glasser --array=1-27%2 tune_array.sh`; `aggregate_tuning.py`, `verify_tuning.py` | 4e63f03 |
| Strojenie, warianty na A farthest, w tym no_rc 80,4% (model-tuning.md, 9) | `sbatch --export=ALL,TUNE_SET=h32_variants --nodelist=h32 --array=1-21 tune_array.sh`; `aggregate_tuning.py`, `verify_tuning.py`, `bootstrap_ci.py` | fbb99b2 |
| Potwierdzenia na A random, B farthest i B random (model-tuning.md, 10) | `sbatch --export=ALL,TUNE_SET=h32_confirm --nodelist=h32 --array=1-27 tune_array.sh`; `aggregate_tuning.py --base-of ctrl`, `verify_tuning.py`, `bootstrap_ci.py` | abc0fab |

"Do ustalenia": przebiegi nie zapisywaly hasha commitu, a raporty go nie podaja.

## Wymagania

Wymagania sa w Doorstopie w `reqs/`: `CAT` (kategorie), `REQ` (wymagania) i `TST` (testy). Komendy z katalogu glownego repo:

```
uv run --project ml doorstop --error-all          # walidacja
uv run --project ml doorstop review all           # po zatwierdzeniu zmienionej tresci
uv run --project ml doorstop clear all            # po zatwierdzeniu zmienionych linkow
uv run --project ml doorstop publish all ./public # HTML i traceability.csv
```
