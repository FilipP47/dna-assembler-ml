# Modul ML (Python)

Opis katalogu `ml/`: CLI, dane, trening, ewaluacja, analiza bledow, testy i odtwarzalnosc. Architektura modelu: [model-mv1.md](model-mv1.md).

## Rola modulu

Python wczytuje CSV z asemblera (`data/training/*.csv`), buduje pary (poprawna, bledna galaz), trenuje model mv1 i ocenia go na osobnych genomach. Z Rust wymienia dane przez pliki: czyta CSV treningowe, a zapisuje model ONNX (`main.py export`) i zlote wejscia `tests/fixtures/mv1_golden.json` (`training/golden.py`), z ktorych korzysta `--resolver model` i jego testy.

## Uklad ml/

| Sciezka | Odpowiedzialnosc |
|---|---|
| `main.py` | CLI: `train`, `evaluate`, `export` |
| `data/loader.py` | `load_training_csv`: odczyt CSV lub katalogu, filtry (REQ005, REQ026) |
| `data/dataset.py` | `JunctionDataset`: pary, augmentacja, one-hot, cechy pokrycia |
| `data/splits.py` | `split_train_val`: podzial train/val (`row`, `node_seq`, `genome`) |
| `models/base.py` | `BaseJunctionModel`: interfejs, `predict`, zapis i odczyt checkpointu |
| `models/mv1.py` | `Mv1JunctionModel` (Siamese CNN) i jego warianty |
| `training/train.py` | `train_model`: seed, dane, model, uruchomienie `Trainer` |
| `training/trainer.py` | `Trainer`: petla treningu, harmonogram LR, checkpoint, metryki |
| `training/metrics.py` | `MetricsTracker`, `EpochMetrics`, `TrainingHistory` |
| `training/evaluate.py` | `evaluate_model`: ewaluacja checkpointu na CSV |
| `training/predictions.py` | predykcje per junction i baseline do `*_predictions.csv` |
| `training/export.py` | `export_to_onnx`, `BranchScorer`, `strip_debug_metadata`: eksport do ONNX jako ocena pojedynczej galezi (REQ051) |
| `training/golden.py` | zlote wejscia: porownanie ONNX Runtime z PyTorch, `tests/fixtures/mv1_golden.json` (REQ051) |
| `training/provenance.py` | commit, `git_dirty` i config przebiegu (REQ031) |
| `training/device.py` | `resolve_device`: cuda, mps lub cpu (REQ013) |
| `analysis/error_analysis.py` | rozbicie trafnosci modelu i baseline (REQ036) |
| `experiments/` | notebook i skrypty analiz jednego organizmu |
| `tests/` | testy pytest, struktura jak w kodzie |

## Uruchomienie

Dane treningowe tworzy asembler w Rust (binarka z `cargo build --release`, genom z [data.md](data.md), sekcja "Genomy referencyjne"). Ponizsza komenda uzywa k=21 i pokrycia 100x jak eksperymenty (domyslne wartosci CLI to k=31 i 30x) i zapisuje `data/training/cerevisiae_training.csv`:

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

Pliki wynikowe treningu i ewaluacji opisuja sekcje "Trening" i "Ewaluacja"; pelna lista flag: `uv run python3 main.py train --help`. Walidacja przy domyslnym `--split_by row` jest zawyzona, bo wiersze z tym samym `node_seq` trafiaja do train i val (REQ022); `--split_by node_seq` tego unika.

## CLI main.py

Uruchomienie: `cd ml && uv run python3 main.py <komenda> ...`. Kazda komenda ma `--help` z wartosciami domyslnymi.

### train

Trenuje mv1 na CSV lub katalogu CSV i zapisuje najlepszy checkpoint.

| Flaga | Domyslnie | Opis |
|---|---|---|
| `--data_path` | `../data/training` | plik CSV lub katalog |
| `--ckpt_dir` | `../results/checkpoints` | katalog wynikow przebiegu |
| `--run_name` | brak | sufiks nazw plikow |
| `--context_len` | 100 | okno kontekstu (nt); blad z `--joint` |
| `--branch_len` | 100 | okno galezi (nt); blad z `--joint` |
| `--min_context_len`, `--min_branch_len` | 10, 5 | filtry loadera (REQ005) |
| `--val_split` | 0.15 | udzial walidacji |
| `--split_by` | `row` | `row`, `node_seq` lub `genome` (REQ034) |
| `--augment` | wylaczona | warianty par w treningu (REQ007) |
| `--no_rc` | wylaczona | z `--augment` bez wariantow RC (REQ040) |
| `--no_cov` | wylaczona | bez cech pokrycia (REQ008) |
| `--cov_mode` | `legacy` | `legacy`, `pair` lub `logit` (REQ038) |
| `--cov_dropout` | 0.0 | zerowanie pokrycia wiersza w treningu |
| `--joint` | wylaczona | jeden enkoder dla [kontekst, galaz] (REQ039) |
| `--joint_ctx_len`, `--joint_branch_len` | 64, 64 | okna przy `--joint` |
| `--embed_dim`, `--hidden_dim`, `--dropout` | 64, 64, 0.3 | rozmiary i dropout |
| `--n_blocks`, `--width_mult` | 3, 1.0 | bloki i szerokosc enkodera (REQ033) |
| `--residual`, `--batchnorm` | wylaczone | skip w blokach; BatchNorm w scorerze |
| `--epochs`, `--early_stop` | 50, 10 | maks. epoki; cierpliwosc |
| `--lr`, `--weight_decay` | 1e-3, 1e-4 | Adam |
| `--lr_schedule`, `--warmup_epochs` | `plateau`, 0 | harmonogram LR (REQ032) |
| `--batch_size`, `--num_workers` | 64, 0 | DataLoader |
| `--seed` | 42 | seed treningu i pozycji A/B (REQ028, REQ006) |
| `--device` | auto | cuda, mps, cpu |
| `--init_checkpoint`, `--freeze_context_encoder` | brak, wylaczona | start z wag, zamrozenie enkodera kontekstu |
| `--wandb`, `--wandb_project` | wylaczona, `dna-assembler-ml` | logowanie do W&B |

Konflikty flag konczace sie `ValueError` przed zapisem czegokolwiek: `--no_cov` z `--cov_mode pair/logit` lub `--cov_dropout > 0`; `--joint` z jawnym `--context_len` lub `--branch_len`; `--joint` z `--freeze_context_encoder`.

### evaluate

Ocenia checkpoint na calym CSV lub katalogu (bez podzialu), np. zero-shot na nowych genomach.

| Flaga | Domyslnie | Opis |
|---|---|---|
| `--model_path` | wymagana | checkpoint `.pt` |
| `--test_csv` | wymagana | CSV lub katalog |
| `--output_json` | brak | JSON z metrykami (REQ010) |
| `--output_predictions` | `<output_json bez .json>_predictions.csv` | predykcje per junction (REQ035) |
| `--context_len`, `--branch_len` | z `config` checkpointu | jawna wartosc musi byc rowna treningowej (REQ039) |
| `--min_context_len`, `--min_branch_len` | 10, 5 | filtry loadera |
| `--batch_size`, `--num_workers`, `--device` | 64, 0, auto | |

Architektura pochodzi z `model_hparams` checkpointu. Checkpoint bez zapisanych okien dostaje 100 z ostrzezeniem.

### export

Eksportuje checkpoint do ONNX (`torch.onnx.export` z `dynamo=True`, opset 18) jako ocene pojedynczej galezi: `score = model(context, branch, branch, cov_feat)[0]`. Poza `cov_mode="pair"` scorer traktuje kazda galaz osobno, wiec to ta sama ocena co w `score_branches` (`training/predictions.py`); asembler ocenia wszystkie galezie junctionu w jednym batchu i bierze argmax. Model jest w trybie eval (BatchNorm ze statystykami z treningu, bez dropoutu). Po eksporcie `strip_debug_metadata` usuwa z pliku metadane debug eksportera (`pkg.torch.onnx.stack_trace` ze sciezkami lokalnymi, nazwy modulow i wezlow FX); graf i wagi zostaja bez zmian, wiec ten sam checkpoint daje ten sam plik na kazdej maszynie.

Wejscia: `context` (B, 4, `context_len`), `branch` (B, 4, `branch_len`) oraz `cov_feat` (B, `cov_feat_dim`) tylko dla modelu z pokryciem; wyjscie `score` (B,). Dlugosci sa stale i pochodza z `config` checkpointu (dla `--joint` z `model_hparams`), dynamiczny jest tylko batch. Global average pooling usrednia tez kolumny dopelnienia, wiec wywolujacy musi zawsze podac dokladnie te dlugosci: ostatnie `context_len` zasad kontekstu wyrownane do lewej z zerami po prawej (dla `--joint` do prawej) i pierwsze `branch_len` zasad galezi z zerami po prawej. Zasada spoza ACGT to kolumna zer.

| Flaga | Domyslnie | Opis |
|---|---|---|
| `--model_path` | wymagana | checkpoint `.pt` |
| `--output_onnx` | `model.onnx` | plik wyjsciowy |
| `--context_len`, `--branch_len` | z `config` checkpointu | jawna wartosc musi byc rowna treningowej, jak w `evaluate` |
| `--embed_dim`, `--hidden_dim`, `--cov_feat_dim` | 64, 64, 6 | tylko dla checkpointu bez `model_hparams` |

Eksport wymaga opcjonalnej grupy zaleznosci `export` (`onnxscript`, `onnxruntime`): `uv sync --group export`. Domyslne `uv sync` i CI jej nie instaluja; test eksportu w `tests/training/test_export.py` jest wtedy pomijany.

`training/golden.py` (`uv run --no-sync python3 -m training.golden ...`) bierze pierwsze wiersze CSV dla out-degree 2, 3 i 4 oraz przypadki brzegowe (kontekst 21 nt, kontekst dluzszy niz okno, N w kontekscie, galaz 1 nt, galaz z pokryciem ponizej 2, jeden kandydat po filtrze), koduje je jak `JunctionDataset`, ocenia kandydatow PyTorch i ONNX Runtime i konczy sie bledem przy roznicy > 1e-4 albo innym argmax. Wynik (wejscia, oczekiwane kodowanie kolumna po kolumnie, oceny, wybor) zapisuje do JSON, z ktorego korzystaja testy wnioskowania w Ruscie. Model z repozytorium opisuje sekcja "Model w repozytorium".

### error_analysis (osobny skrypt)

Nie jest komenda `main.py`. Uruchomienie:

```
cd ml
uv run python3 analysis/error_analysis.py <pliki lub katalogi *_predictions.csv> \
  [--out_csv <plik>] [--repeat_threshold 21]
```

Opis wyniku w sekcji o analizie bledow.

## Dane i pary

- `load_training_csv` wczytuje plik lub katalog, filtruje dlugosci i przy `only_labeled=True` zostawia tylko junctiony Known (REQ005).
- `JunctionDataset` buduje n-1 par na junction, losuje deterministycznie pozycje A/B (REQ006) i koduje one-hot w `__getitem__`.
- `split_train_val` dzieli wiersze przed budowa par (REQ009, REQ034).
- Trening: `pair_seed = --seed`; ewaluacja: `pair_seed = 0`.

Format CSV, etykiety, pary i podzialy: [data.md](data.md).

## Trening

- Strata: `CrossEntropyLoss` na parze logitow `(sim_a, sim_b)`.
- Optymalizator: Adam (`--lr`, `--weight_decay`); obcinanie normy gradientu do 1.0 (stala w `Trainer`, bez flagi).
- Harmonogram LR (`scheduled_lr` w `trainer.py`, REQ032):

| `--lr_schedule` | Dzialanie po warm-upie |
|---|---|
| `plateau` | `ReduceLROnPlateau` na val `junction_accuracy`, patience 5, factor 0.5 |
| `cosine` | `lr * 0.5 * (1 + cos(pi * t / T))`, `T = epochs - warmup_epochs`; pierwsza epoka po warm-upie ma pelne `lr` |
| `constant` | stale `--lr` |

- Warm-up: w epokach 1..`--warmup_epochs` LR = `lr * epoka / warmup_epochs`; `ReduceLROnPlateau` nie jest wtedy krokowany.
- Najlepsza epoka: checkpoint zapisywany, gdy val `junction_accuracy` rosnie (scisle). Wczesne zatrzymanie po `--early_stop` epokach bez poprawy, takze przy `cosine`; przy `--early_stop` >= `--epochs` nie dziala.
- Pliki w `--ckpt_dir`:

| Plik | Zawartosc |
|---|---|
| `mv1_siamese_cnn[_<run_name>]_best.pt` | `model_state`, `epoch`, `val_junction_accuracy`, `val_f1`, `model_hparams`, `git_commit`, `git_dirty`, `config` |
| `<run_name>_metrics.json` | `run_name`, `epochs_run`, `best_epoch` (od 1), `best_val`, `final_train`, `final_val`, provenance (REQ037); bez `--run_name` nazwa to `mv1_siamese_cnn_metrics.json` |
| `training_history.csv` | per epoka: loss, pair_acc, junc_acc, f1 dla train i val; nazwa bez `run_name`, wiec kolejny przebieg w tym samym katalogu ja nadpisuje |

- `config` to wszystkie argumenty CLI plus `no_cov` (REQ031); bez `--joint` `context_len` i `branch_len` sa zapisane po rozwiazaniu do 100.

## Ewaluacja

- Metryki w JSON (REQ010): `junction_accuracy`, `pair_accuracy`, `f1`, `precision`, `recall`, `loss`, `n_junctions`, `n_pairs`, a takze `checkpoint`, `git_commit`, `eval_csv`, `organism`.
- `pair_acc`: odsetek poprawnych par. `junction_acc`: junction poprawny tylko gdy wszystkie jego pary sa poprawne (REQ020). Definicje: [glossary.md](glossary.md).
- Baseline max-coverage nie trafia do JSON. Jest w predykcjach (`baseline_branch`, `baseline_correct`) i w `experiments/hpc/baseline_max_coverage.py` (REQ011).
- `*_predictions.csv` (`training/predictions.py`, REQ035, REQ042):
  - jeden wiersz na junction po filtrach dlugosci, takze Ambiguous i NotFound (`label_type`),
  - `predicted_branch`: galaz o najwyzszym wyniku modelu; `score_A`..`score_T`: wynik kazdej galezi,
  - `correct`: ta sama definicja co `junction_accuracy`; puste bez etykiety,
  - `cov_tie`: dwa najwyzsze pokrycia rowne; kolumny z CSV: `n_branches`, `out_degree`, `repeat_len`, `k`, `cov_ratio_max`, `total_reads`.

## Analiza bledow

`analysis/error_analysis.py` (REQ036) laczy pliki `*_predictions.csv` wszystkich genomow i liczy trafnosc modelu, baseline i roznice w pp w podziale na:

| Wymiar | Kubelki |
|---|---|
| `label_type` | Known, Ambiguous, NotFound (dla dwoch ostatnich tylko liczby) |
| `n_branches` | liczba galezi |
| `repeat_len` | `< prog` i `>= prog` (domyslnie 21) |
| `cov_tie` | remis pokrycia lub nie |
| `cov_ratio_max` | 0.00-0.50, 0.50-0.60, 0.60-0.75, 0.75-1.00 |
| `organism` | genom zrodlowy |

- `overall` to trafnosc na puli junctionow, czyli srednia per genom wazona `n_junctions`.
- Wyjscie: tabela w `--out_csv` (domyslnie `error_analysis.csv` obok pierwszej sciezki) i podsumowanie `<out_csv bez .csv>_summary.txt`.

## Model w repozytorium

`models/mv1_group_a_farthest.onnx` powstal przez `main.py export` z checkpointu `mv1_siamese_cnn_h32_no_rc_s42_best.pt`, ktory nie jest w repozytorium. Pliki i md5: [README](../README.md), sekcja "Model w repozytorium".

Checkpoint to przebieg `h32_no_rc_s42` (zestaw `h32_variants` w `experiments/hpc/tuning_sets.tsv`, commit `fbb99b2`): trening na grupie A, podzial farthest, ziarno 42, 150 epok, harmonogram cosine z 3 epokami rozgrzewki, 4 bloki z polaczeniami residual, bez pokrycia (`--no_cov`), `context_len` 150, `branch_len` 100, augmentacja bez wariantow RC (`--augment --no_rc`). Najlepsza epoka to 134 z val junction accuracy 84,2%. Wynik zero-shot podaje README; porownanie wariantow: [reports/model-tuning.md](reports/model-tuning.md), sekcja 9.

`tests/fixtures/mv1_golden.json` zawiera wejscia i oceny PyTorch dla 37 stalych przypadkow (88 ocen galezi; sklad przypadkow w sekcji "export"). Oceny tract roznia sie od nich najwyzej o 2,2e-5 (test `golden_scores_match_pytorch` w `src/pipeline/model_resolver.rs`, `cargo test --features ml`). Oceny ONNX Runtime dla `models/mv1_group_a_farthest.onnx` roznia sie od nich najwyzej o 3,2e-5. Te druga wartosc sprawdza tylko `training/golden.py` przy tworzeniu pliku; zaden test pytest nie porownuje ONNX Runtime z ocenami z fixture (`test_exported_scorer_matches_pytorch` eksportuje maly losowy model). W obu porownaniach wybor galezi jest ten sam we wszystkich przypadkach, a tolerancja to 1e-4.

Odtworzenie modelu i fixture (grupa zaleznosci `export`):

```
cd ml
uv sync --group export
uv run --no-sync python3 main.py export --model_path <checkpoint.pt> --output_onnx ../models/mv1_group_a_farthest.onnx
uv run --no-sync python3 -m training.golden --model_path <checkpoint.pt> \
  --onnx ../models/mv1_group_a_farthest.onnx --csv ../data/training/ecoli_training.csv \
  --output_json ../tests/fixtures/mv1_golden.json
```

Eksport i plik JSON sa powtarzalne bit w bit dla tego samego checkpointu i `uv.lock`.

## Testy

| Katalog | Co |
|---|---|
| `tests/data/` | loader, dataset, warianty datasetu, podzialy |
| `tests/models/` | mv1 i warianty, zgodnosc domyslnego modelu ze starym |
| `tests/training/` | trening, flagi, harmonogram LR, metryki, ewaluacja, provenance, device, warianty |
| `tests/analysis/` | `error_analysis.py` |
| `tests/hpc/` | skrypty z `experiments/hpc/` |
| `tests/legacy/` | kopie kodu sprzed wariantow (wzorzec dla testow bit w bit), nie testy |

`tests/conftest.py` dodaje `ml/` do `sys.path`. Uruchomienie: `cd ml && uv run pytest` (wszystko) lub np. `uv run pytest tests/training`.

## Odtwarzalnosc

- `train_model` przed wczytaniem danych ustawia `--seed` dla `random`, `numpy`, `torch` i `torch.cuda`, wlacza `cudnn.deterministic` i wylacza `cudnn.benchmark` (REQ028).
- Pozycja poprawnej galezi w parze zalezy tylko od `pair_seed`, `junction_id` i indeksu blednej galezi, nie od kolejnosci wierszy ani liczby workerow (REQ006).
- Wynik zalezy od modelu GPU: ten sam kod i seed daja rozne wyniki na roznych wezlach ([reports/transfer-a-b.md](reports/transfer-a-b.md), 7.8). Porownania robi sie wiec w obrebie jednego wezla.
- `test_defaults_reproduce_pre_variant_code_bit_for_bit` (`tests/training/test_train_variants.py`, REQ041): bez flag wariantow trening i ewaluacja daja bit w bit te same wagi, `*_metrics.json`, `training_history.csv`, JSON i predykcje co kopia kodu z `tests/legacy/`. Sprawdzane na CPU dla domyslnych flag, `--augment`, `--no_cov`, `--residual --batchnorm` i konfiguracji ctrl.
- Kazdy przebieg zapisuje commit, `git_dirty` i config w checkpoincie i `*_metrics.json`; bez gita commit pochodzi z `GIT_COMMIT` lub ma wartosc `unknown` (REQ031).
- Obecne pliki CSV powstaly przy niedeterministycznym przejsciu grafu, wiec nie da sie ich odtworzyc bit w bit; nowe przebiegi sa deterministyczne (REQ019). Odtwarzalny jest trening na ustalonych plikach.
