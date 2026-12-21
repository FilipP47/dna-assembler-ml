# Skrypty

Wszystkie skrypty i narzędzia poza `ml/main.py`. W kolumnie „Skrypt” ścieżki bez katalogu są względem `experiments/hpc/`; pozostałe skrypty mają pełną ścieżkę od korzenia repozytorium. Ścieżki wejść i wyjść `data/...`, `results/...` i `genomes/...` są względem `$ROOT` (`config.sh`; domyślnie korzeń repozytorium). Flagi `ml/main.py` opisuje [ml.md](ml.md), uruchamianie na SLURM i w Dockerze [experiments/hpc/README.md](../experiments/hpc/README.md).

## Dane i podziały

Skrypty pobierania są w `experiments/hpc/data/genomes_ecoli/` (A) i `experiments/hpc/data/genomes_enterobacteriaceae/` (B). Repo ma gotowe listy z faktycznego przebiegu, więc pobieranie od zera jest opcjonalne.

| Skrypt | Co robi | Wejście | Wyjście | Kiedy użyć |
|---|---|---|---|---|
| `data/genomes_ecoli/groupA_download_and_mash.sh` | Filtr Complete Genome, losowanie 200 kandydatów, pobranie, filtr rozmiaru, szkice i macierz Mash | `assembly_summary.txt` (lokalnie) | `fasta/`, `filtered_accessions.txt`, `distance_matrix_triangle.txt` | Nowa pula A od zera |
| `data/genomes_enterobacteriaceae/groupB_filter_and_sample.sh` | Pobranie `assembly_summary_bacteria.txt`, losowanie do 20 genomów na rodzaj | NCBI RefSeq | `sampled_pool.tsv` | Nowa pula B od zera |
| `data/genomes_enterobacteriaceae/groupB_download_and_mash.sh` | Pobranie, filtr rozmiaru, szkice i macierz Mash | `sampled_pool.tsv` | `fasta/`, `accession_to_genus.tsv`, `genome_sizes.tsv`, `distance_matrix_triangle.txt` | Po `groupB_filter_and_sample.sh` |
| `data/genomes_ecoli/select_split.py` | Usunięcie prawie identycznych genomów, losowanie puli 100 (nie jest zapisywana; pula faktycznego przebiegu jest w `full_pool_100.txt`), wybór farthest i random ([data.md](data.md), sekcja "Grupy A i B") | macierz Mash, opcjonalnie `--genus-map` | `output/*.txt` | Po Mash, dla A i B |
| `organize_splits.sh`, `organize_splits_B.sh` | Symlinki CSV według list podziału | `output/*.txt`, `data/training/*_training.csv` | `data/training/group_{a,b}/{farthest,random}_{train,test}/` | Po generacji CSV, przed treningiem |
| `prepare_solo_org_list.sh` | Unia genomów testowych farthest i random | `output/test_*_10.txt` | `solo_organisms.txt` | Przed `generate_task_lists.sh` |
| `generate_task_lists.sh` | Listy zadań powtórzeń (4 warianty x 3 ziarna) i solo (5 ziaren na genom) | `solo_organisms.txt` | `repeat_variant_tasks.txt`, `solo_tasks.txt` w `$ROOT` | Przed powtórzeniami i solo |

## Łańcuch transferu A/B

Każde `*_array.sh` to opakowanie SLURM dla `tasks/<zadanie>.sh`; `run_local.sh` uruchamia te same zadania bez SLURM.

| Skrypt | Co robi | Wejście | Wyjście | Kiedy użyć |
|---|---|---|---|---|
| `config.sh` | Wspólne zmienne: `HPC_USER`, `HPC_HOST`, `ROOT`, `DEVICE`, `CORES`, `SEEDS`, `MASH_BIN`, katalogi; wczytuje opcjonalny `config.local.sh` (szablon `config.example.sh`) | zmienne środowiska | zmienne eksportowane | Źródłowany przez pozostałe skrypty |
| `build.sh` | `cargo build --release --locked --features ml`, pod `sbatch` z `--offline` | kod Rust, toolchain z `rust-toolchain.toml` | `target/release/dna-assembler` | Przed generacją CSV i testem dymnym asemblacji |
| `groupA_full_gen_array.sh`, `groupB_full_gen_array.sh` (`tasks/gen_group_{a,b}.sh`) | CSV dla jednego genomu puli | `full_pool_100.txt`, FASTA | `data/training/<akcesja>_training.csv` | Generacja danych A/B |
| `train_full_array.sh` (`tasks/train_full.sh`) | Trening 4 wariantów (A/B x farthest/random) | `group_*/*_train/` | `results/checkpoints/` | Główny wynik transferu |
| `evaluate_zero_shot.sh` (`tasks/eval_zero_shot.sh`) | Zero-shot 4 wariantów | checkpointy, `group_*/*_test/` | `results/eval_<wariant>/*.json` | Po treningu |
| `repeat_variant_array.sh` (`tasks/train_repeat.sh`) | Trening 4 wariantów z 3 ziarnami | `repeat_variant_tasks.txt` | `results/checkpoints_repeats/` | Powtórzenia |
| `evaluate_repeats.sh` (`tasks/eval_repeats.sh`) | Zero-shot powtórzeń | jw. | `results/eval_repeats/<wariant>_seed<ziarno>/` | Po powtórzeniach |
| `solo_train_array.sh` (`tasks/train_solo.sh`) | Trening na jednym genomie testowym | `solo_tasks.txt` | `results/checkpoints_solo/` | Odniesienie solo |
| `submit_all.sh` | Cały łańcuch przez `sbatch --dependency=afterok` | listy w repo | jak kroki | Pełny przebieg na SLURM |
| `run_local.sh` | Zadanie `tasks/*.sh` równolegle przez `xargs -P` | nazwa zadania, liczba indeksów | jak zadanie | Bez SLURM, w Dockerze |
| `smoke_test_docker.sh` | Generacja, trening 2 epoki, ewaluacja na 3 małych genomach | `genomes/*.fna` w obrazie | `work/` | Test obrazu Docker |
| `smoke_test_train.sh` | `uv sync`, import i krótki trening na CPU | `group_a/farthest_train` | `results/checkpoints_smoke/` | Test środowiska na HPC |

## Strojenie na HPC

| Skrypt | Co robi | Wejście | Wyjście | Kiedy użyć |
|---|---|---|---|---|
| `tuning_sets.tsv` | Konfiguracje sweepu: `set`, `name`, flagi treningu i ewaluacji, katalogi danych | - | - | Nowa konfiguracja to nowy wiersz |
| `tasks/tune.sh` | Indeks tablicy na (konfiguracja, ziarno), trening i ewaluacja; `DRY_RUN=1`, `SMOKE=1` | `TUNE_SET`, `SLURM_ARRAY_TASK_ID` | `results/tuning/<cfg>_s<ziarno>/{checkpoints,eval}` | Wywoływany przez `tune_array.sh` |
| `tune_array.sh` | Opakowanie SLURM: moduły, venv, linie `klucz=wartość` w logu | jw., venv `$SCRATCH/venv-tune` | `logs/tune_<job>_<task>.out` | Sweep na glasser lub h32 |

Zestawy w `tuning_sets.tsv` ([reports/model-tuning.md](reports/model-tuning.md)):

- `glasser` (9 konfiguracji): etapy 1-3 strojenia na węźle glasser, trening i test na grupie A farthest (sekcje 3, 4 i 8).
- `h32_variants` (7 konfiguracji, w tym `h32_ctrl` i `h32_no_rc`): warianty modelu i protokołu względem konfiguracji kontrolnej ctrl na węźle h32, grupa A farthest (sekcja 9).
- `h32_confirm` (9 konfiguracji): ctrl, no_rc i noaug trenowane i testowane na A random, B farthest i B random (sekcja 10).

## Dane z resolverów oracle i cut

Opis, założenia limitów czasu i kolejność poleceń: [experiments/hpc/README.md](../experiments/hpc/README.md), sekcja "Dane z resolverów oracle i cut".

| Skrypt | Co robi | Wejście | Wyjście | Kiedy użyć |
|---|---|---|---|---|
| `smoke_test_assembly.sh` | Jeden genom z `cut`, `oracle`, `maxcov` i `model`, z `--decision-log` i `--cut-inside-repeat`; liczba kontigów, N50, liczniki, kontrola zasad `N`; różna liczba wierszy CSV z `cut` i `oracle` daje tylko ostrzeżenie | binarka, FASTA (`REFERENCE`) | `results/smoke_assembly/summary.tsv` | Po `build.sh`, przed generacją |
| `resolver_data_gen_array.sh` (`tasks/gen_resolver_data.sh`) | CSV jednego genomu z `--resolver $DATA_VARIANT` (`oracle`: pule A i B, `cut`: pula A); limit 40 min (uzasadnienie: [experiments/hpc/README.md](../experiments/hpc/README.md), sekcja "Generacja CSV") | `full_pool_100.txt`, FASTA | `data/training/<wariant>/<akcesja>_training.csv` | Generacja danych |
| `organize_resolver_data.sh` | Sprawdzenie, że każdy genom puli ma niepusty CSV (inaczej lista braków i kod 1), potem symlinki CSV według list podziału | `output/*.txt`, CSV | `data/training/<wariant>/group_{a,b}/<podział>_{train,test}/` | Po generacji, przed treningiem |
| `resolver_data_runs.tsv` | 15 przebiegów: nazwa, podział, dane, ziarno, flagi treningu i ewaluacji; kolejność wierszy to kolejność zadań | - | - | Czytany przez trening i ewaluację |
| `resolver_data_train_array.sh` (`tasks/train_resolver_data.sh`) | Trening jednego wiersza `resolver_data_runs.tsv`; w logu `git_head`, węzeł, procesor, GPU | `<podział>_train/` | `results/resolver_data/<run_name>/checkpoints/` | Po `organize_resolver_data.sh` |
| `resolver_data_eval_array.sh` (`tasks/eval_resolver_data.sh`) | Trafność na CSV testowych z `TEST_VARIANT=oracle` albo `cut` | checkpoint, `<podział>_test/` | `results/resolver_data/<run_name>/eval_<wariant>/` | Po treningu |

## Ewaluacja asemblacji na genomach testowych

Konfiguracje, odczyty, QUAST, dnaasm, zasoby z uzasadnieniem i kolejność poleceń: [experiments/hpc/README.md](../experiments/hpc/README.md), sekcja "Ewaluacja asemblacji na genomach testowych". Ścieżka `<ewaluacja>` to katalog ewaluacji (`EVAL_DIR`, domyślnie `results/assembly_eval`).

| Skrypt | Co robi | Wejście | Wyjście | Kiedy użyć |
|---|---|---|---|---|
| `assembly_eval_tasks.py` | Listy zadań: 38 unikalnych genomów testowych czterech podziałów, 190 zadań bez modeli, 600 zadań z modelami | `output/test_*_10.txt`, `resolver_data_runs.tsv` | `<ewaluacja>/genomes.tsv`, `tasks_baseline.tsv`, `tasks_model.tsv` | Na węźle logowania, przed tablicami |
| `onnx_export_array.sh` (`tasks/export_onnx.sh`) | Eksport najlepszego checkpointu każdego z 15 przebiegów przez `ml/main.py export`, na CPU | `results/resolver_data/<run_name>/checkpoints/*best.pt`, venv `$SCRATCH/venv-export` | `results/resolver_data/onnx/<run_name>.onnx`, `<run_name>.md5` | Po treningu na CSV oracle i cut |
| `assembly_eval_reads_array.sh` (`tasks/assembly_eval_reads.sh`) | Jeden zestaw odczytów na genom (`simulate`, pokrycie 100x, ziarno 42) z md5 | `genomes.tsv`, FASTA | `<ewaluacja>/reads/<akcesja>.fasta`, `.fasta.md5` | Przed tablicami asemblacji |
| `assembly_eval_array.sh` (`tasks/assembly_eval.sh`) | Jeden wiersz pliku zadań (`EVAL_TASKS=baseline` albo `model`): asemblacja pod `time -v`, kontrola md5 odczytów i modelu, w przebiegu głównym QUAST z `--min-contig 500` i 21 | plik zadań, odczyty, ONNX, QUAST | `<ewaluacja>/runs/<akcesja>/<konfiguracja>[@<przebieg>]/<main\|analysis>/` | Po odczytach (i eksporcie dla modeli) |
| `tasks/assembly_eval_lib.sh` | Wspólne parametry (k, pokrycie, ziarno, warianty QUAST), polecenia asemblera, `simulate` i QUAST, kontrole md5 | - | - | Źródłowany przez zadania ewaluacji, `assembly_timing.sh` i `dnaasm_eval_local.sh` |
| `dnaasm_eval_local.sh` | dnaasm lokalnie przez Docker (obraz przypięty digestem), bez pomiaru czasu i pamięci: odczyty z `simulate` sprawdzone md5 z HPC, usunięcie odwrotnych dopełnień (RC), QUAST z opcjami tablic; domyślnie 10 genomów A farthest | FASTA i `<akcesja>.fasta.md5` skopiowane z HPC, binarka z commita HPC, QUAST | `results/assembly_eval_dnaasm/runs/<akcesja>/dnaasm/main/` | Lokalnie, po tablicy odczytów na HPC |
| `dedup_strands.py` | Usuwa odwrotne dopełnienia (RC) z kontigów dnaasm przed QUAST | `contigs.fasta` | `contigs.dedup.fasta`, `dedup.tsv` | Wywoływany przez `dnaasm_eval_local.sh` |
| `assembly_timing.sh` | Pomiar czasu do pracy: jeden genom A farthest, 3 powtórzenia 6 konfiguracji asemblera, węzeł na wyłączność | odczyty, ONNX | `<ewaluacja>/timing/<job>/timing.tsv`, `node.tsv` | Po odczytach i eksporcie |
| `aggregate_assembly_eval.py` | Wiersz na zadanie, średnie po ziarnach, porównanie z `maxcov` z testem znaków, liczniki logu decyzji, czasy z pomiaru, kontrole md5; z `--dnaasm-dir` także wyniki `dnaasm_eval_local.sh`; kod wyjścia 1 przy niezgodności | `<ewaluacja>/`, opcjonalnie `results/assembly_eval_dnaasm/` | `<ewaluacja>/summary/*.tsv` | Po tablicach, pomiarze czasu i lokalnym dnaasm |

Testy generatora, poleceń zadania (`DRY_RUN=1`), skryptu `dnaasm_eval_local.sh` z zaślepkami `docker` i QUAST, deduplikacji i agregacji: `ml/tests/hpc/test_assembly_eval.py`.

## Weryfikacja i agregacja

| Skrypt | Co robi | Wejście | Wyjście | Kiedy użyć |
|---|---|---|---|---|
| `verify_tuning.py` | Niezależna kontrola przebiegów zestawu z TSV (pliki, liczby, commit, węzeł, flagi) | `--set`, `--root`, opcjonalnie `--commit`, `--smoke` | stdout, kod wyjścia 1 przy błędzie | Po każdym sweepie |
| `aggregate_tuning.py` | Trafność ważona `n_junctions` na konfigurację, średnia i odchylenie standardowe po ziarnach, różnice do bazy, baseline `maxcov%` | `results/tuning`, baza lub `--set --base-of` | tabela na stdout | Tabele raportu strojenia |
| `collect_results.py` | Tabela zero-shot 4 wariantów | `results/eval_*/*.json` | stdout | Po `evaluate_zero_shot.sh` |
| `collect_repeats.py` | Średnia i odchylenie standardowe po 3 ziarnach | `results/eval_repeats/` | stdout | Po `evaluate_repeats.sh` |
| `collect_solo.py` | Średnia solo per genom i grupa | `results/checkpoints_solo/*_best.pt` | stdout | Po solo |
| `compare_reproduction.py` | Porównanie powtórzonej ewaluacji z JSON w `experiments/hpc/results/eval_<wariant>/`, tolerancja 2 pp | `--variant` | stdout, kod wyjścia 1 | Odtworzenie A farthest |

## Statystyka

| Skrypt | Co robi | Wejście | Wyjście | Kiedy użyć |
|---|---|---|---|---|
| `bootstrap_ci.py` | 95% CI trafności i sparowane różnice `--pair A B`, poziom junction i genome | `results/tuning`, `--set` | stdout, `bootstrap_ci_<set>[_s<ziarno>].csv` | Czy różnica konfiguracji wykracza poza niepewność przedziału |
| `distance_vs_accuracy.py` | Trafność per genom testowy A a odległość Mash do treningu, Spearman z testem permutacyjnym | `--run <split>:<config>=<katalog>` | stdout, opcjonalnie `--csv` | Luka farthest-random |

Oba wymagają numpy: `uv run --no-sync --project ../../ml python3 <skrypt>`.

## Analiza

| Skrypt | Co robi | Wejście | Wyjście | Kiedy użyć |
|---|---|---|---|---|
| `baseline_max_coverage.py` | Baseline max-coverage na 40 plikach testowych A/B, filtry jak loader | `data/training/group_*/*_test/` | stdout, `results/baseline_results.json` | Baseline zbiorów testowych |
| `ml/analysis/error_analysis.py` | Trafność modelu i baseline w przedziałach (`repeat_len`, `cov_tie`, ...) | `*_predictions.csv` | `error_analysis.csv`, `*_summary.txt` | Rozbicie błędów przebiegu |
| `analyze_repeat_len.py` | Trafność wg `repeat_len` i `cov_ratio_max`, A farthest | checkpoint, CSV testowe | stdout | [reports/transfer-a-b.md](reports/transfer-a-b.md), sekcja 5 |
| `analyze_repeat_len_all.py` | Jak wyżej dla 4 wariantów | checkpointy 4 wariantów | stdout | jw. |
| `investigate_best_organisms.py` | Cechy genomów testowych A farthest a trafność (Pearson) | CSV testowe, macierz Mash | stdout | [reports/transfer-a-b.md](reports/transfer-a-b.md), sekcja 6 |
| `ml/experiments/05_cerevisiae_model_analysis.ipynb` | Baseline, 5-krotna walidacja krzyżowa, sweep `context_len`, błędy wg długości kontekstu | `cerevisiae_training.csv` | wyjścia notebooka | Wyniki jednego organizmu |
| `ml/experiments/repeat_len_analysis.py` | `repeat_len` wierszy z etykietą a ambiguous | `--data`, domyślnie `data/training/cerevisiae_training.csv` | stdout | jw. |
| `ml/experiments/cov_ratio_analysis.py` | Predykcje out-of-fold, model a heurystyka wg `cov_ratio_max`, router | jw. | stdout, `oof_predictions.csv` | jw. |

Szczegóły notebooka i skryptów cerevisiae: `ml/experiments/README.md`.

## Ewaluacja kontigów

`experiments/eval_contigs.py` (tylko biblioteka standardowa) porównuje resolvery `cut`, `maxcov`, `model` i `oracle` na poziomie kontigów.

- Co robi: dla każdego genomu z listy pobiera referencję z NCBI, symuluje jeden zestaw odczytów, składa go każdym resolverem przez `assemble` (`oracle` z `--reference`, `model` z `--model models/mv1_group_a_farthest.onnx`), kasuje odczyty i uruchamia QUAST z referencją dwa razy: z domyślnym progiem QUAST (`--min-contig 500`) i dla wszystkich kontigów (`--min-contig` równe k).
- Parametry domyślne: lista `experiments/hpc/data/genomes_ecoli/output/test_farthest_10.txt` (10 genomów testowych grupy A farthest), `-k, --kmer-length` 21, `--coverage` 100, `--seed` 42 (ziarno 42, jak przy generowaniu danych grupy A).
- Zasoby: genomy idą równolegle, domyślnie `min(nproc - 1, MemAvailable / 5 GiB)` zadań (jedno składanie to ok. 4 GiB). Skrypt buduje binarkę z `--features ml` i przerywa przed startem, gdy wolnego miejsca jest mniej niż `--min-free-gb` (domyślnie 20 GB).
- Wznawianie: gotowe kroki są pomijane, więc przerwany przebieg można wznowić; katalogi to `runs/<akcesja>/<resolver>` i `quast/<akcesja>/<resolver>/<min500|all>`.
- Pliki wynikowe w `--out-dir` (domyślnie `~/dna-assembler-results/eval-integration`, poza repo):
  - `results.tsv`: genom, resolver, wariant QUAST, liczba kontigów, N50, NG50, NGA50, Total length, Genome fraction, błędy złożenia, długość kontigów z błędami złożenia, mismatche na 100 kbp;
  - `summary.tsv`: średnia i mediana po genomach oraz liczba genomów, w których `model` ma wyższe NGA50 i mniej błędów złożenia niż `cut` i `maxcov`;
  - `model_counters.tsv`: liczniki `--resolver model` z logu.
- Tryb `--min-margins X1 X2 ...`: skrypt składa tylko `--resolver model --min-margin X` dla każdego progu (resolver `model@X`, katalogi `runs/<akcesja>/model@X`), na odczytach symulowanych ponownie z tym samym ziarnem (te same odczyty), bez powtarzania `cut`, `maxcov`, `model` i `oracle`. Wyniki: `results_threshold.tsv` (kolumny jak w `results.tsv` oraz `decisions` i `cut_by_margin` z linii `Model:`), `summary_threshold.tsv` i `model_counters_threshold.tsv`.

QUAST nie jest zależnością projektu. Ewaluacja kontigów z README wydania v0.2.0 używała QUAST 5.2.0 z osobnego venv `<quast-venv>` (dowolny katalog poza repo). Przygotowanie i sprawdzenie na dowolnym genomie `<genom.fna>` jako referencji i jako kontigach:

```
sudo apt install zlib1g-dev                    # QUAST kompiluje minimap2 przy pierwszym uruchomieniu
uv venv --python 3.11 <quast-venv>
uv pip install --python <quast-venv>/bin/python quast==5.2.0 setuptools
<quast-venv>/bin/quast.py <genom.fna> -r <genom.fna> -o <katalog-testu>
python3 experiments/eval_contigs.py --quast <quast-venv>/bin/quast.py
```

`quast.py --test` nie działa z instalacją z pip, bo pakiet nie zawiera danych testowych.

## Kontrole

| Skrypt | Co robi | Wejście | Wyjście | Kiedy użyć |
|---|---|---|---|---|
| `check_sbatch_paths.sh` | Szuka w skryptach z `#SBATCH` `dirname "${BASH_SOURCE...}"` bez `SLURM_SUBMIT_DIR` | `**/*.sh` | stderr, kod wyjścia 1 | Przed commitem nowego skryptu SLURM |
| `check_uv_flags.sh` | `uv run` z `--no-sync`, `uv sync` z `--frozen`, `UV_NO_SYNC=1` w `Dockerfile` | `**/*.sh`, `Dockerfile` | jw. | Przed commitem zmian z `uv` |

Oba można uruchomić lokalnie przed commitem. Testy skryptów z `experiments/hpc/` są w `ml/tests/hpc/`.

### CI

`.github/workflows/ci.yml` działa przy pushu na `main` i przy każdym PR. Joby:

- `rust`: instaluje Rust 1.91.1 i sprawdza zgodność z `rust-toolchain.toml`, potem `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked` i `cargo doc --no-deps --locked` z `RUSTDOCFLAGS=-D warnings`.
- `rust-ml`: te same kroki co `rust` (bez `fmt`) z `--features ml`.
- `python`: w `ml/` `uv sync --frozen --group export` (uv 0.11.2; grupa `export` jest potrzebna testom eksportu ONNX), `ruff format --check` i `ruff check` dla `ml/`, `experiments/hpc/*.py` i `experiments/eval_contigs.py`, `pytest`, potem `doorstop --error-all`, `doorstop publish all public` i artefakt `requirements-html`, a na końcu pdoc i artefakt `ml-api-html` (sekcja [Dokumentacja generowana](#dokumentacja-generowana)).
- `hpc-scripts`: uruchamia każdy `experiments/hpc/check_*.sh`.

### Doorstop

Wymagania są w Doorstopie w `reqs/`: `CAT` (kategorie), `REQ` (wymagania) i `TST` (testy). Polecenia z katalogu głównego repo:

```
uv run --project ml doorstop --error-all          # walidacja
uv run --project ml doorstop review all           # po zatwierdzeniu zmienionej treści
uv run --project ml doorstop clear all            # po zatwierdzeniu zmienionych linków
```

HTML wymagań: sekcja [Dokumentacja generowana](#dokumentacja-generowana).

## Dokumentacja generowana

Dokumentacja API i HTML wymagań powstają z kodu i z `reqs/`; katalogi wyjściowe są w `.gitignore` i nie są commitowane. Polecenia z katalogu głównego repo:

```
cargo doc --no-deps --locked --features ml                    # rustdoc: target/doc/
uv run --project ml --no-sync doorstop publish all public     # wymagania i traceability.csv: public/
cd ml && uv run --frozen --with pdoc==16.0.0 pdoc data models training analysis main -o ../ml-api-html   # API ml/: ml-api-html/
```

CI wykonuje te same polecenia (sekcja [CI](#ci)): `cargo doc` z `RUSTDOCFLAGS=-D warnings` bez zachowania wyniku, a HTML wymagań i pdoc (ten do katalogu tymczasowego) zachowuje jako artefakty `requirements-html` i `ml-api-html`. pdoc nie jest zależnością w `ml/uv.lock`; `--with` instaluje go tylko na czas polecenia. Błąd importu modułu kończy pdoc kodem 1.
