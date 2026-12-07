# Skrypty

Wszystkie skrypty i narzedzia poza CLI `ml/main.py`. Sciezki bez katalogu sa wzgledem `experiments/hpc/`. Flagi `ml/main.py` opisuje [ml.md](ml.md), uruchamianie na SLURM i w Dockerze [experiments/hpc/README.md](../experiments/hpc/README.md).

## Dane i podzialy

Skrypty pobierania sa w `data/genomes_ecoli/` (A) i `data/genomes_enterobacteriaceae/` (B). Repo ma gotowe listy z faktycznego przebiegu, wiec pobieranie od zera jest opcjonalne.

| Skrypt | Co robi | Wejscie | Wyjscie | Kiedy uzyc |
|---|---|---|---|---|
| `groupA_download_and_mash.sh` | Filtr Complete Genome, losowanie 200 kandydatow, pobranie, filtr rozmiaru, szkice i macierz Mash | `assembly_summary.txt` (lokalnie) | `fasta/`, `filtered_accessions.txt`, `distance_matrix_triangle.txt` | Nowa pula A od zera |
| `groupB_filter_and_sample.sh` | Pobranie `assembly_summary_bacteria.txt`, losowanie do 20 genomow na rodzaj | NCBI RefSeq | `sampled_pool.tsv` | Nowa pula B od zera |
| `groupB_download_and_mash.sh` | Pobranie, filtr rozmiaru, szkice i macierz Mash | `sampled_pool.tsv` | `fasta/`, `accession_to_genus.tsv`, `genome_sizes.tsv`, `distance_matrix_triangle.txt` | Po `groupB_filter_and_sample.sh` |
| `data/genomes_ecoli/select_split.py` | Dedup, pula 100, wybor farthest i random | macierz Mash, opcjonalnie `--genus-map` | `output/*.txt` | Po Mash, dla A i B |
| `organize_splits.sh`, `organize_splits_B.sh` | Symlinki CSV wedlug list podzialu | `output/*.txt`, `data/training/*_training.csv` | `data/training/group_{a,b}/{farthest,random}_{train,test}/` | Po generacji CSV, przed treningiem |
| `prepare_solo_org_list.sh` | Unia genomow testowych farthest i random | `output/test_*_10.txt` | `solo_organisms.txt` | Przed `generate_task_lists.sh` |
| `generate_task_lists.sh` | Listy zadan powtorzen (4 warianty x 3 seedy) i solo (5 seedow na genom) | `solo_organisms.txt` | `repeat_variant_tasks.txt`, `solo_tasks.txt` w katalogu repo | Przed powtorzeniami i solo |

## Lancuch transferu A/B

Kazde `*_array.sh` to opakowanie SLURM dla `tasks/<zadanie>.sh`; `run_local.sh` uruchamia te same zadania bez SLURM.

| Skrypt | Co robi | Wejscie | Wyjscie | Kiedy uzyc |
|---|---|---|---|---|
| `config.sh` | Wspolne zmienne: `HPC_USER`, `HPC_HOST`, `ROOT`, `DEVICE`, `CORES`, `SEEDS`, `MASH_BIN`, katalogi; wczytuje opcjonalny `config.local.sh` (szablon `config.example.sh`) | zmienne srodowiska | zmienne eksportowane | Zrodlowany przez pozostale skrypty |
| `build.sh` | `cargo build --release` | kod Rust | `target/release/dna-assembler` | Przed generacja CSV |
| `groupA_full_gen_array.sh`, `groupB_full_gen_array.sh` (`tasks/gen_group_{a,b}.sh`) | CSV dla jednego genomu puli | `full_pool_100.txt`, FASTA | `data/training/<akcesja>_training.csv` | Generacja danych A/B |
| `train_full_array.sh` (`tasks/train_full.sh`) | Trening 4 wariantow (A/B x farthest/random) | `group_*/*_train/` | `results/checkpoints/` | Glowny wynik transferu |
| `evaluate_zero_shot.sh` (`tasks/eval_zero_shot.sh`) | Zero-shot 4 wariantow | checkpointy, `group_*/*_test/` | `results/eval_<wariant>/*.json` | Po treningu |
| `repeat_variant_array.sh` (`tasks/train_repeat.sh`) | Trening 4 wariantow z 3 seedami | `repeat_variant_tasks.txt` | `results/checkpoints_repeats/` | Powtorzenia |
| `evaluate_repeats.sh` (`tasks/eval_repeats.sh`) | Zero-shot powtorzen | jw. | `results/eval_repeats/<wariant>_seed<seed>/` | Po powtorzeniach |
| `solo_train_array.sh` (`tasks/train_solo.sh`) | Trening na jednym genomie testowym | `solo_tasks.txt` | `results/checkpoints_solo/` | Odniesienie solo |
| `submit_all.sh` | Caly lancuch przez `sbatch --dependency=afterok` | listy w repo | jak kroki | Pelny przebieg na SLURM |
| `run_local.sh` | Zadanie `tasks/*.sh` rownolegle przez `xargs -P` | nazwa zadania, liczba indeksow | jak zadanie | Bez SLURM, w Dockerze |
| `smoke_test_docker.sh` | Generacja, trening 2 epoki, ewaluacja na 3 malych genomach | `genomes/*.fna` w obrazie | `work/` | Test obrazu Docker |
| `smoke_test_train.sh` | `uv sync`, import i krotki trening na CPU | `group_a/farthest_train` | `results/checkpoints_smoke/` | Test srodowiska na HPC |

## Strojenie na HPC

| Skrypt | Co robi | Wejscie | Wyjscie | Kiedy uzyc |
|---|---|---|---|---|
| `tuning_sets.tsv` | Konfiguracje sweepu: `set`, `name`, flagi treningu i ewaluacji, katalogi danych | - | - | Nowa konfiguracja to nowy wiersz |
| `tasks/tune.sh` | Indeks tablicy na (konfiguracja, seed), trening i ewaluacja; `DRY_RUN=1`, `SMOKE=1` | `TUNE_SET`, `SLURM_ARRAY_TASK_ID` | `results/tuning/<cfg>_s<seed>/{checkpoints,eval}` | Wywolywany przez `tune_array.sh` |
| `tune_array.sh` | Opakowanie SLURM: moduly, venv, linie `klucz=wartosc` w logu | jw., venv `$SCRATCH/venv-tune` | `logs/tune_<job>_<task>.out` | Sweep na glasser lub h32 |

Zestawy: `glasser` (9 konfiguracji, etapy 1-3), `h32_variants` (7), `h32_confirm` (9).

## Weryfikacja i agregacja

| Skrypt | Co robi | Wejscie | Wyjscie | Kiedy uzyc |
|---|---|---|---|---|
| `verify_tuning.py` | Niezalezna kontrola przebiegow zestawu z TSV (pliki, liczby, commit, wezel, flagi) | `--set`, `--root`, opcjonalnie `--commit`, `--smoke` | stdout, kod wyjscia 1 przy bledzie | Po kazdym sweepie |
| `aggregate_tuning.py` | Trafnosc wazona `n_junctions` na konfiguracje, srednia i std po seedach, roznice do bazy, baseline `maxcov%` | `results/tuning`, baza lub `--set --base-of` | tabela na stdout | Tabele raportu strojenia |
| `collect_results.py` | Tabela zero-shot 4 wariantow | `results/eval_*/*.json` | stdout | Po `evaluate_zero_shot.sh` |
| `collect_repeats.py` | Srednia i std po 3 seedach | `results/eval_repeats/` | stdout | Po `evaluate_repeats.sh` |
| `collect_solo.py` | Srednia solo per genom i grupa | `results/checkpoints_solo/*_best.pt` | stdout | Po solo |
| `compare_reproduction.py` | Porownanie powtorzonej ewaluacji z JSON w `experiments/hpc/results/eval_<wariant>/`, tolerancja 2 pp | `--variant` | stdout, kod wyjscia 1 | Odtworzenie A farthest |

## Statystyka

| Skrypt | Co robi | Wejscie | Wyjscie | Kiedy uzyc |
|---|---|---|---|---|
| `bootstrap_ci.py` | 95% CI trafnosci i sparowane roznice `--pair A B`, poziom junction i genome | `results/tuning`, `--set` | stdout, `bootstrap_ci_<set>[_s<seed>].csv` | Czy roznica konfiguracji jest istotna |
| `distance_vs_accuracy.py` | Trafnosc per genom testowy A a odleglosc Mash do treningu, Spearman z testem permutacyjnym | `--run <split>:<config>=<katalog>` | stdout, opcjonalnie `--csv` | Luka farthest-random |

Oba wymagaja numpy: `uv run --no-sync --project ../../ml python3 <skrypt>`.

## Analiza

| Skrypt | Co robi | Wejscie | Wyjscie | Kiedy uzyc |
|---|---|---|---|---|
| `baseline_max_coverage.py` | Baseline max-coverage na 40 plikach testowych A/B, filtry jak loader | `data/training/group_*/*_test/` | stdout, `results/baseline_results.json` | Baseline zbiorow testowych |
| `ml/analysis/error_analysis.py` | Trafnosc modelu i baseline w kubelkach (`repeat_len`, `cov_tie`, ...) | `*_predictions.csv` | `error_analysis.csv`, `*_summary.txt` | Rozbicie bledow przebiegu |
| `analyze_repeat_len.py` | Trafnosc wg `repeat_len` i `cov_ratio_max`, A farthest | checkpoint, CSV testowe | stdout | Rozbicie starego modelu transferu |
| `analyze_repeat_len_all.py` | Jak wyzej dla 4 wariantow | checkpointy 4 wariantow | stdout | jw. |
| `investigate_best_organisms.py` | Cechy genomow testowych A farthest a trafnosc (Pearson) | CSV testowe, macierz Mash | stdout | Rozrzut miedzy genomami |
| `ml/experiments/05_cerevisiae_model_analysis.ipynb` | Baseline, 5-fold CV, sweep `context_len`, bledy wg dlugosci kontekstu | `cerevisiae_training.csv` | wyjscia notebooka | Wyniki jednego organizmu |
| `ml/experiments/repeat_len_analysis.py` | `repeat_len` labeled a ambiguous | `cerevisiae_k21_training.csv` | stdout | jw. |
| `ml/experiments/cov_ratio_analysis.py` | Predykcje out-of-fold, model a heurystyka wg `cov_ratio_max`, router | jw. | stdout, `oof_predictions.csv` | jw. |

Szczegoly notebooka i skryptow cerevisiae: `ml/experiments/README.md`.

`repeat_len_analysis.py` i `cov_ratio_analysis.py` czytaja `data/training/cerevisiae_k21_training.csv`, a komenda z [ml.md](ml.md), sekcja "Uruchomienie", tworzy `cerevisiae_training.csv`. Przed uruchomieniem trzeba zmienic nazwe pliku albo sciezke `DATA` w skrypcie.

## Ewaluacja kontigow

`experiments/eval_contigs.py` (tylko biblioteka standardowa) porownuje resolvery `cut`, `maxcov`, `model` i `oracle` na poziomie kontigow. Dla kazdego genomu z listy (domyslnie 10 genomow testowych grupy A farthest, `data/genomes_ecoli/output/test_farthest_10.txt`) pobiera referencje z NCBI, symuluje jeden zestaw odczytow (k=21, pokrycie 100x, seed 42, jak przy generowaniu danych grupy A), sklada go kazdym resolverem przez `assemble` (`oracle` z `--reference`, `model` z `--model models/mv1_group_a_farthest.onnx`), kasuje odczyty i uruchamia QUAST z referencja dwa razy: z domyslnym progiem QUAST (`--min-contig 500`) i dla wszystkich kontigow (`--min-contig` rowne k). Gotowe kroki sa pomijane, wiec przerwany przebieg mozna wznowic. Genomy ida rownolegle, domyslnie `min(nproc - 1, MemAvailable / 5 GiB)` zadan (jedno skladanie to ok. 4 GiB). Skrypt buduje binarke z `--features ml` i przerywa przed startem, gdy wolnego miejsca jest mniej niz `--min-free-gb` (domyslnie 20 GB).

```
python3 experiments/eval_contigs.py \
  --quast ~/dna-assembler-results/eval-integration/quast-venv/bin/quast.py
```

QUAST nie jest zaleznoscia projektu; wystarczy osobny venv, np. `uv venv quast-venv && uv pip install --python quast-venv/bin/python quast`. Wyniki trafiaja do `--out-dir` (domyslnie `~/dna-assembler-results/eval-integration`, poza repo): `results.tsv` (genom, resolver, wariant QUAST, liczba kontigow, N50, NG50, NGA50, Total length, Genome fraction, misasemblacje, dlugosc kontigow z misasemblacjami, mismatche na 100 kbp), `summary.tsv` (srednia i mediana po genomach oraz liczba genomow, w ktorych `model` ma wyzsze NGA50 i mniej misasemblacji niz `cut` i `maxcov`) i `model_counters.tsv` (liczniki `--resolver model` z logu).

Z `--min-margins X1 X2 ...` skrypt sklada tylko `--resolver model --min-margin X` dla kazdego progu (resolver `model@X`, katalogi `runs/<acc>/model@X`), na odczytach symulowanych ponownie z tym samym seedem (te same odczyty), bez powtarzania `cut`, `maxcov`, `model` i `oracle`. Wyniki: `results_threshold.tsv` (kolumny jak w `results.tsv` oraz `decisions` i `cut_by_margin` z linii `Model:`), `summary_threshold.tsv` i `model_counters_threshold.tsv`.

## Kontrole

| Skrypt | Co robi | Wejscie | Wyjscie | Kiedy uzyc |
|---|---|---|---|---|
| `check_sbatch_paths.sh` | Szuka w skryptach z `#SBATCH` `dirname "${BASH_SOURCE...}"` bez `SLURM_SUBMIT_DIR` | `**/*.sh` | stderr, kod wyjscia 1 | Przed commitem nowego skryptu SLURM |
| `check_uv_flags.sh` | `uv run` z `--no-sync`, `uv sync` z `--frozen`, `UV_NO_SYNC=1` w `Dockerfile` | `**/*.sh`, `Dockerfile` | jw. | Przed commitem zmian z `uv` |
| `.github/workflows/ci.yml` | Job `rust`: `fmt --check`, `clippy`, `cargo test`, `cargo doc` z `RUSTDOCFLAGS=-D warnings`. Job `rust-ml`: `clippy`, `cargo test` i `cargo doc` z `--features ml`. Job `python`: `ruff format --check`, `ruff check` (takze `experiments/hpc/*.py`), `pytest`, `doorstop --error-all`, `doorstop publish` do HTML zapisywanego jako artefakt `requirements-html`. Job `hpc-scripts`: kazdy `experiments/hpc/check_*.sh` | push na `main`, PR | wynik CI | Automatycznie |

CI uruchamia `check_*.sh` w jobie `hpc-scripts`; lokalnie mozna je wywolac recznie przed commitem. Testy skryptow z `experiments/hpc/` sa w `ml/tests/hpc/`.

### Doorstop

Wymagania sa w Doorstopie w `reqs/`: `CAT` (kategorie), `REQ` (wymagania) i `TST` (testy). Komendy z katalogu glownego repo:

```
uv run --project ml doorstop --error-all          # walidacja
uv run --project ml doorstop review all           # po zatwierdzeniu zmienionej tresci
uv run --project ml doorstop clear all            # po zatwierdzeniu zmienionych linkow
uv run --project ml doorstop publish all ./public # HTML i traceability.csv
```
