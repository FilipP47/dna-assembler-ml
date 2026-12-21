# Moduł ML (Python)

Opis katalogu `ml/`: uruchamianie z linii poleceń, dane, trening, ewaluacja, analiza błędów, testy i odtwarzalność. Architektura modelu: [model-mv1.md](model-mv1.md).

## Rola modułu

Python wczytuje CSV z asemblera (`data/training/*.csv`), buduje pary (poprawna, błędna gałąź), trenuje model mv1 i ocenia go na osobnych genomach. Z Rustem wymienia dane przez pliki: czyta CSV treningowe, a zapisuje model ONNX (`main.py export`) i wejścia wzorcowe `tests/fixtures/mv1_golden.json` (`training/golden.py`), z których korzysta `--resolver model` i jego testy.

## Układ ml/

| Ścieżka | Odpowiedzialność |
|---|---|
| `main.py` | podkomendy `train`, `evaluate`, `export` |
| `data/loader.py` | `load_training_csv`: odczyt CSV lub katalogu, filtry (REQ005, REQ026) |
| `data/dataset.py` | `JunctionDataset`: pary, augmentacja, one-hot, cechy pokrycia |
| `data/splits.py` | `split_train_val`: podział train/val (`row`, `node_seq`, `genome`) |
| `models/base.py` | `BaseJunctionModel`: interfejs modelu i zapis checkpointu |
| `models/mv1.py` | `Mv1JunctionModel` (syjamska sieć CNN) i jego warianty |
| `training/train.py` | `train_model`: ziarno, dane, model, uruchomienie `Trainer` |
| `training/trainer.py` | `Trainer`: pętla treningu, harmonogram LR, checkpoint, metryki |
| `training/metrics.py` | `MetricsTracker`, `EpochMetrics`, `TrainingHistory` |
| `training/evaluate.py` | `evaluate_model`: ewaluacja checkpointu na CSV |
| `training/predictions.py` | predykcje per junction i baseline do `*_predictions.csv` |
| `training/export.py` | `export_to_onnx`, `BranchScorer`, `strip_debug_metadata`: eksport do ONNX jako ocena pojedynczej gałęzi (REQ051) |
| `training/golden.py` | wejścia wzorcowe: porównanie ONNX Runtime z PyTorch, `tests/fixtures/mv1_golden.json` (REQ051) |
| `training/provenance.py` | commit, `git_dirty` i config przebiegu (REQ031) |
| `training/device.py` | `resolve_device`: cuda, mps lub cpu (REQ013) |
| `analysis/error_analysis.py` | rozbicie trafności modelu i baseline (REQ036) |
| `experiments/` | notebook i skrypty analiz jednego organizmu |
| `tests/` | testy pytest, struktura jak w kodzie |

## Uruchomienie

Dane treningowe tworzy asembler w Rust (binarka z `cargo build --release`, genom z [data.md](data.md), sekcja "Genomy referencyjne"). Poniższe polecenie używa k=21 i pokrycia 100x jak eksperymenty (domyślne wartości asemblera to k=31 i 30x) i zapisuje `data/training/cerevisiae_training.csv`:

```
./target/release/dna-assembler pipeline --reference genomes/cerevisiae.fna \
  --kmer-length 21 --coverage 100 --gen-train-data --results-dir results/cerevisiae_k21
```

Środowisko Pythona i testy (na GPU: `uv sync --no-group cpu --group cu128`):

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

Pliki wynikowe treningu i ewaluacji opisują sekcje "Trening" i "Ewaluacja"; pełna lista flag: `uv run python3 main.py train --help`. Walidacja przy domyślnym `--split_by row` jest zawyżona, bo wiersze z tym samym `node_seq` trafiają do train i val (REQ022); `--split_by node_seq` tego unika.

## Podkomendy main.py

Flagi `main.py` mają podkreślniki (argparse), a flagi asemblera myślniki (clap). Uruchomienie: `cd ml && uv run python3 main.py <podkomenda> ...`. Każda podkomenda ma `--help` z wartościami domyślnymi.

### train

Trenuje mv1 na CSV lub katalogu CSV i zapisuje najlepszy checkpoint.

| Flaga | Domyślnie | Opis |
|---|---|---|
| `--data_path` | `../data/training` | plik CSV lub katalog |
| `--ckpt_dir` | `../results/checkpoints` | katalog wyników przebiegu |
| `--run_name` | brak | sufiks nazw plików |
| `--context_len` | 100 | okno kontekstu (nt): dłuższy kontekst zachowuje ostatnie zasady, krótszy jest dopełniany zerami; błąd z `--joint` |
| `--branch_len` | 100 | okno gałęzi (nt): dłuższa gałąź zachowuje pierwsze zasady, krótsza jest dopełniana zerami; błąd z `--joint` |
| `--min_context_len`, `--min_branch_len` | 10, 5 | filtry wczytywania (REQ005) |
| `--val_split` | 0.15 | udział walidacji |
| `--split_by` | `row` | `row`, `node_seq` lub `genome` (REQ034) |
| `--augment` | wyłączona | warianty par w treningu (REQ007) |
| `--no_rc` | wyłączona | z `--augment` bez wariantów RC ([glossary.md](glossary.md), RC; REQ040) |
| `--no_cov` | wyłączona | bez cech pokrycia (REQ008) |
| `--cov_mode` | `legacy` | `legacy`, `pair` lub `logit` (REQ038) |
| `--cov_dropout` | 0.0 | zerowanie pokrycia wiersza w treningu |
| `--joint` | wyłączona | jeden enkoder dla [kontekst, gałąź] (REQ039) |
| `--joint_ctx_len`, `--joint_branch_len` | 64, 64 | okna przy `--joint` |
| `--embed_dim`, `--hidden_dim`, `--dropout` | 64, 64, 0.3 | rozmiary i dropout |
| `--n_blocks`, `--width_mult` | 3, 1.0 | bloki i szerokość enkodera (REQ033) |
| `--residual`, `--batchnorm` | wyłączone | połączenia resztkowe w blokach; BatchNorm w scorerze |
| `--epochs`, `--early_stop` | 50, 10 | maks. epoki; cierpliwość wczesnego zatrzymania |
| `--lr`, `--weight_decay` | 1e-3, 1e-4 | Adam |
| `--lr_schedule`, `--warmup_epochs` | `plateau`, 0 | harmonogram LR (REQ032) |
| `--batch_size`, `--num_workers` | 64, 0 | DataLoader |
| `--seed` | 42 | ziarno treningu, podziału train/val i losowania pozycji gałęzi A/B (REQ028, REQ006) |
| `--device` | auto | cuda, mps, cpu |
| `--init_checkpoint`, `--freeze_context_encoder` | brak, wyłączona | start z wag, zamrożenie enkodera kontekstu; bez `--init_checkpoint` zamrożenie jest ignorowane |
| `--wandb`, `--wandb_project` | wyłączona, `dna-assembler-ml` | logowanie do W&B |

Konflikty flag kończące się `ValueError` przed zapisem czegokolwiek: `--no_cov` z `--cov_mode pair/logit` lub `--cov_dropout > 0`; `--joint` z jawnym `--context_len` lub `--branch_len`; `--joint` z `--freeze_context_encoder`.

### evaluate

Ocenia checkpoint na całym CSV lub katalogu (bez podziału), np. zero-shot na genomach spoza treningu.

| Flaga | Domyślnie | Opis |
|---|---|---|
| `--model_path` | wymagana | checkpoint `.pt` |
| `--test_csv` | wymagana | CSV lub katalog |
| `--output_json` | brak | JSON z metrykami (REQ010) |
| `--output_predictions` | `<output_json bez .json>_predictions.csv` | predykcje per junction (REQ035) |
| `--context_len`, `--branch_len` | z `config` checkpointu | jawna wartość musi być równa treningowej (REQ039) |
| `--min_context_len`, `--min_branch_len` | 10, 5 | filtry wczytywania |
| `--batch_size`, `--num_workers`, `--device` | 64, 0, auto | |

Architektura pochodzi z `model_hparams` checkpointu. Checkpoint bez zapisanych okien dostaje 100 z ostrzeżeniem.

### export

- Co eksportuje: checkpoint jako ocenę pojedynczej gałęzi, `score = model(context, branch, branch, cov_feat)[0]`, przez `torch.onnx.export` z `dynamo=True`, opset 18. Model jest w trybie eval (BatchNorm ze statystykami z treningu, bez dropoutu). Poza `cov_mode="pair"` scorer traktuje każdą gałąź osobno, więc to ta sama ocena co w `score_branches` (`training/predictions.py`); asembler ocenia wszystkie gałęzie junctionu w jednej partii i bierze argmax.
- Wejścia i wyjście: `context` (B, 4, `context_len`), `branch` (B, 4, `branch_len`) oraz `cov_feat` (B, `cov_feat_dim`) tylko dla modelu z pokryciem; wyjście `score` (B,). Długości są stałe i pochodzą z `config` checkpointu; dynamiczny jest tylko rozmiar partii B. Model `--joint` jest odrzucany przed zapisem pliku (`ValueError`).
- Dopełnianie wejść: global average pooling uśrednia też kolumny dopełnienia, więc wywołujący musi zawsze podać dokładnie te długości.
  - Kontekst: ostatnie `context_len` zasad, wyrównane do lewej, zera po prawej.
  - Gałąź: pierwsze `branch_len` zasad, zera po prawej.
  - Zasada spoza ACGT to kolumna zer.
- Powtarzalność: po eksporcie `strip_debug_metadata` usuwa z pliku metadane debug eksportera (`pkg.torch.onnx.stack_trace` ze ścieżkami lokalnymi, nazwy modułów i węzłów FX). Graf i wagi zostają bez zmian, więc ten sam checkpoint daje ten sam plik na każdej maszynie.
- Zależności: eksport wymaga opcjonalnej grupy `export` (`onnxscript`, `onnxruntime`): `uv sync --group export`. Domyślne `uv sync` jej nie instaluje i wtedy część testów w `tests/training/test_export.py` jest pomijana; CI instaluje ją w jobie `python`.

| Flaga | Domyślnie | Opis |
|---|---|---|
| `--model_path` | wymagana | checkpoint `.pt` |
| `--output_onnx` | `model.onnx` | plik wyjściowy |
| `--context_len`, `--branch_len` | z `config` checkpointu | jawna wartość musi być równa treningowej, jak w `evaluate` |
| `--embed_dim`, `--hidden_dim`, `--cov_feat_dim` | 64, 64, 6 | tylko dla kluczy, których brak w `model_hparams` checkpointu |

`training/golden.py` (`uv run --no-sync python3 -m training.golden ...`) tworzy wejścia wzorcowe:

- Przypadki: pierwsze wiersze CSV według `junction_id` dla out-degree 2, 3 i 4 (20, 6 i 4 wiersze) oraz 7 przypadków syntetycznych: kontekst 21 nt, gałąź 1 nt, kontekst dłuższy niż okno, N w kontekście, out-degree 4, gałąź z pokryciem poniżej 2, jeden kandydat po filtrze.
- Porównanie: koduje przypadki jak `JunctionDataset` i ocenia kandydatów (gałęzie z pokryciem ≥ 2) w PyTorch i ONNX Runtime.
- Błąd: różnica ocen > 1e-4 albo inny argmax kończy skrypt bez zapisu JSON; model z wejściem pokrycia kończy się `ValueError`.
- JSON: w `meta` md5 checkpointu i ONNX, okna, `min_branch_coverage`, tolerancja i reguły kodowania; w `cases` dla każdego przypadku wejścia, oczekiwane kodowanie kolumna po kolumnie, kandydaci, oceny PyTorch i wybór. Z pliku korzystają testy wnioskowania w Ruście.

Model z repozytorium opisuje sekcja [Model w repozytorium](#model-w-repozytorium).

### Skrypt error_analysis

Nie jest podkomendą `main.py`. Uruchomienie:

```
cd ml
uv run python3 analysis/error_analysis.py <pliki lub katalogi *_predictions.csv> \
  [--out_csv <plik>] [--repeat_threshold 21]
```

Opis wyniku: [Analiza błędów](#analiza-błędów).

## Dane i pary

- `load_training_csv` wczytuje plik lub katalog, filtruje długości i przy `only_labeled=True` zostawia tylko junctiony Known (REQ005).
- `JunctionDataset` buduje n-1 par na junction, losuje deterministycznie pozycje A/B (REQ006) i koduje one-hot w `__getitem__`.
- `split_train_val` dzieli wiersze przed budową par (REQ009, REQ034).
- Trening: `pair_seed = --seed`; ewaluacja: `pair_seed = 0`.

Format CSV, etykiety, pary i podziały: [data.md](data.md).

## Trening

- Strata: `CrossEntropyLoss` na parze logitów `(sim_a, sim_b)`.
- Optymalizator: Adam (`--lr`, `--weight_decay`); obcinanie normy gradientu do 1.0 (stała w `Trainer`, bez flagi).
- Harmonogram LR (`scheduled_lr` w `trainer.py`, REQ032):

| `--lr_schedule` | Działanie po rozgrzewce |
|---|---|
| `plateau` | `ReduceLROnPlateau` na val `junction_accuracy`, cierpliwość 5, współczynnik 0,5 |
| `cosine` | `lr * 0.5 * (1 + cos(pi * t / T))`, `T = epochs - warmup_epochs`; pierwsza epoka po rozgrzewce ma pełne `lr` |
| `constant` | stałe `--lr` |

- Rozgrzewka: w epokach 1..`--warmup_epochs` LR = `lr * epoka / warmup_epochs`; `ReduceLROnPlateau` nie jest wtedy krokowany.
- Najlepsza epoka: checkpoint zapisywany, gdy val `junction_accuracy` rośnie (ściśle). Wczesne zatrzymanie po `--early_stop` epokach bez poprawy, także przy `cosine`; przy `--early_stop` ≥ `--epochs` nie działa.
- Pliki w `--ckpt_dir`:

| Plik | Zawartość |
|---|---|
| `mv1_siamese_cnn[_<run_name>]_best.pt` | `model_state`, `epoch`, `val_junction_accuracy`, `val_f1`, `model_hparams`, `git_commit`, `git_dirty`, `config` |
| `<run_name>_metrics.json` | `run_name`, `epochs_run`, `best_epoch` (od 1), `best_val`, `final_train`, `final_val`, metadane pochodzenia przebiegu (REQ037); bez `--run_name` nazwa to `mv1_siamese_cnn_metrics.json` |
| `training_history.csv` | per epoka: loss, pair_acc, junc_acc, f1 dla train i val; nazwa bez `run_name`, więc kolejny przebieg w tym samym katalogu ją nadpisuje |

- `config` to wszystkie argumenty z linii poleceń plus `no_cov` (REQ031); bez `--joint` `context_len` i `branch_len` są zapisane po rozwiązaniu do 100.

## Ewaluacja

- Metryki w JSON (REQ010): `junction_accuracy`, `pair_accuracy`, `f1`, `precision`, `recall`, `loss`, `n_junctions`, `n_pairs`, a także `checkpoint`, `git_commit`, `eval_csv`, `organism`.
- `pair_acc`: odsetek poprawnych par. `junction_acc`: junction poprawny tylko gdy wszystkie jego pary są poprawne (REQ020). Definicje: [glossary.md](glossary.md).
- Baseline max-coverage nie trafia do JSON. Jest w predykcjach (`baseline_branch`, `baseline_correct`) i w `experiments/hpc/baseline_max_coverage.py` (REQ011).
- `*_predictions.csv` (`training/predictions.py`, REQ035, REQ042):
  - jeden wiersz na decyzję w junctionie (wiersz CSV) po filtrach długości, także Ambiguous i NotFound (`label_type`);
  - `predicted_branch`: gałąź o najwyższym wyniku modelu; `score_A`..`score_T`: wynik każdej gałęzi;
  - `correct`: ta sama definicja co `junction_accuracy`; puste bez etykiety;
  - `cov_tie`: dwa najwyższe pokrycia równe; kolumny z CSV: `n_branches`, `out_degree`, `repeat_len`, `k`, `cov_ratio_max`, `total_reads`.

## Analiza błędów

`analysis/error_analysis.py` (REQ036) łączy pliki `*_predictions.csv` wszystkich genomów i liczy trafność modelu, baseline i różnicę w pp w podziale na:

| Wymiar | Przedziały |
|---|---|
| `label_type` | Known, Ambiguous, NotFound (dla dwóch ostatnich tylko liczby) |
| `n_branches` | liczba gałęzi |
| `repeat_len` | `< prog` i `>= prog` (domyślnie 21) |
| `cov_tie` | remis pokrycia lub nie |
| `cov_ratio_max` | 0.00-0.50, 0.50-0.60, 0.60-0.75, 0.75-1.00 |
| `organism` | genom źródłowy |

- `overall` to trafność na puli junctionów z niepustym `correct` (`n_evaluated`), czyli średnia per genom ważona `n_evaluated`.
- Wyjście: tabela w `--out_csv` (domyślnie `error_analysis.csv` obok pierwszej ścieżki) i podsumowanie `<out_csv bez .csv>_summary.txt`.

## Model w repozytorium

`models/mv1_group_a_farthest.onnx` powstał przez `main.py export` z checkpointu `mv1_siamese_cnn_a_farthest_oracle_s7_best.pt`, który nie jest w repozytorium. md5 checkpointu i pliku ONNX: [experiments/hpc/README.md](../experiments/hpc/README.md), sekcja "Model ONNX".

Checkpoint to przebieg `a_farthest_oracle_s7` (zadanie 6 w `experiments/hpc/resolver_data_runs.tsv`, commit `5ba398e`): konfiguracja `h32_no_rc` z `experiments/hpc/tuning_sets.tsv` z `--context_len 100` zamiast 150 i z `--split_by genome`. Trening na danych v0.3.0: CSV 90 genomów treningowych grupy A, podział farthest, wygenerowane resolverem `oracle` (`data/training/oracle/group_a/farthest_train/`, [experiments/hpc/README.md](../experiments/hpc/README.md), sekcja "Generacja CSV"). Ustawienia: ziarno 7, 150 epok, harmonogram cosine z 3 epokami rozgrzewki, 4 bloki z połączeniami resztkowymi, bez pokrycia (`--no_cov`), `context_len` 100, `branch_len` 100, augmentacja bez wariantów RC (`--augment --no_rc`). Najlepsza epoka to 144 z val junction accuracy 76,82% (`best_val` w `a_farthest_oracle_s7_metrics.json`, poza repozytorium); walidacja to 15% genomów treningowych (`--split_by genome`, `--val_split 0.15`). Trening uruchomiono z torch 2.11.0+cu128, a eksport z torch 2.14.0+cpu (grupy `cu128` i `cpu` w `uv.lock`).

`tests/fixtures/mv1_golden.json` zawiera wejścia i oceny PyTorch dla 37 stałych przypadków (88 ocen gałęzi; skład przypadków w sekcji [export](#export)). Oceny tract różnią się od nich najwyżej o 1,3e-5 (test `golden_scores_match_pytorch` w `src/pipeline/model_resolver.rs`, `cargo test --features ml`). Oceny ONNX Runtime dla `models/mv1_group_a_farthest.onnx` różnią się od nich najwyżej o 1,8e-5 (test `test_committed_model_matches_golden_scores_in_onnx_runtime` w `ml/tests/training/test_export.py`, pomijany bez grupy `export`). W obu porównaniach wybór gałęzi jest ten sam we wszystkich przypadkach, a różnice mieszczą się w tolerancji z REQ051 i REQ052.

Odtworzenie modelu i pliku wzorcowego (grupa zależności `export`):

```
cd ml
uv sync --group export
uv run --no-sync python3 main.py export --model_path <checkpoint.pt> --output_onnx ../models/mv1_group_a_farthest.onnx
uv run --no-sync python3 -m training.golden --model_path <checkpoint.pt> \
  --onnx ../models/mv1_group_a_farthest.onnx --csv ../data/training/ecoli_training.csv \
  --output_json ../tests/fixtures/mv1_golden.json
```

Eksport i plik JSON są powtarzalne bit w bit dla tego samego checkpointu i `uv.lock`. `data/training/ecoli_training.csv` nie jest w repozytorium. Wejścia przypadków z CSV nie zmieniły się od v0.2.0: przy wymianie modelu w v0.3.0 wejściem `--csv` był plik `ecoli_training.csv` z 30 wierszami odtworzonymi z pól `name`, `context` i `branches` tych przypadków (kolumny `junction_id`, `out_degree`, `context_seq`, `branch_{A,C,G,T}_seq` i `_cov`).

## Testy

| Katalog | Co |
|---|---|
| `tests/data/` | wczytywanie CSV, zbiór danych, warianty zbioru danych, podziały |
| `tests/models/` | mv1 i warianty, zgodność domyślnego modelu z kopiami bez wariantów (`tests/legacy/`, `_LegacyMv1`) |
| `tests/training/` | trening, flagi, harmonogram LR, metryki, ewaluacja, metadane pochodzenia przebiegu, wybór urządzenia, warianty |
| `tests/analysis/` | `error_analysis.py` |
| `tests/hpc/` | skrypty z `experiments/hpc/` |
| `tests/legacy/` | kopie kodu bez `--cov_mode`, `--joint` i `--no_rc` (wzorzec dla testów bit w bit), nie testy |

`tests/conftest.py` dodaje `ml/` do `sys.path`. Uruchomienie: `cd ml && uv run pytest` (wszystko) lub np. `uv run pytest tests/training`.

## Odtwarzalność

- `train_model` przed wczytaniem danych ustawia `--seed` dla `random`, `numpy`, `torch` i `torch.cuda`, włącza `cudnn.deterministic` i wyłącza `cudnn.benchmark` (REQ028).
- Pozycja poprawnej gałęzi w parze zależy tylko od `pair_seed`, `junction_id` i indeksu błędnej gałęzi, nie od kolejności wierszy ani liczby workerów (REQ006).
- Wynik zależy od modelu GPU: ten sam kod i ziarno dają różne wyniki na różnych węzłach ([reports/transfer-a-b.md](reports/transfer-a-b.md), 7.8). Porównania robi się więc w obrębie jednego węzła.
- `test_defaults_reproduce_pre_variant_code_bit_for_bit` (`tests/training/test_train_variants.py`, REQ041): bez flag wariantów trening i ewaluacja dają bit w bit te same wagi, `*_metrics.json`, `training_history.csv`, JSON i predykcje co kopia kodu z `tests/legacy/`. Sprawdzane na CPU dla domyślnych flag, `--augment`, `--no_cov`, `--residual --batchnorm` i konfiguracji ctrl.
- Każdy przebieg zapisuje commit, `git_dirty` i config w checkpoincie i `*_metrics.json`; bez gita commit pochodzi z `GIT_COMMIT` lub ma wartość `unknown` (REQ031).
- Pliki CSV użyte w raportach do v0.2.0 powstały przed REQ019, REQ046, REQ049 i REQ050 i nie dają się odtworzyć bit w bit kodem z tymi zmianami ([assembler.md](assembler.md), sekcja "Znane ograniczenia"); przejście grafu jest deterministyczne (REQ019), a trening na ustalonych plikach jest odtwarzalny.
