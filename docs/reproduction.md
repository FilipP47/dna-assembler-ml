# Odtworzenie wyników

Skrypty, komendy, surowe wyniki i commity, z których powstały wyniki w raportach i w README wydania v0.2.0. Commit to stan kodu, z którego uruchomiono przebieg. Dokumentacja generowana z kodu i z `reqs/` ([scripts.md](scripts.md), sekcja "Dokumentacja generowana") nie jest częścią wyników.

## Etap 1-2: jeden organizm i transfer

Wyniki z [reports/single-organism.md](reports/single-organism.md) i z „Transferu A/B” ([reports/transfer-a-b.md](reports/transfer-a-b.md); liczba po nazwie to sekcja raportu). Skrypty bez katalogu są w `experiments/hpc/` i uruchamia się je z tego katalogu ([experiments/hpc/README.md](../experiments/hpc/README.md)).

| Wynik | Skrypty | Surowe wyniki | Commit |
|---|---|---|---|
| Jeden organizm, S. cerevisiae: model 57,5% ± 0,9 pp, baseline 57,7% | dane: komenda `pipeline` z [ml.md](ml.md), sekcja "Uruchomienie"; analiza: `ml/experiments/05_cerevisiae_model_analysis.ipynb`, `ml/experiments/repeat_len_analysis.py`, `ml/experiments/cov_ratio_analysis.py` | wyjścia notebooka | stan przed f2483ea (dokładny commit nieznany) |
| Transfer A/B, 4.1 i 4.3 (przed strojeniem, wrzesień 2026) | `submit_all.sh` (generacja, `train_full_array.sh`, `evaluate_zero_shot.sh`, `repeat_variant_array.sh`, `solo_train_array.sh`, `evaluate_repeats.sh`); zestawienie: `collect_results.py`, `collect_repeats.py`, `collect_solo.py`, `baseline_max_coverage.py` | JSON w `experiments/hpc/results/eval_group_*/` i `experiments/hpc/results/eval_repeats/` (w repo); checkpointy solo tylko na HPC | stan repo przy dodaniu raportu (83df68b, 2026-09-07) |
| Transfer A/B, 5 | `analyze_repeat_len.py`, `analyze_repeat_len_all.py` | stdout, niezapisane | nieznany |
| Transfer A/B, 6 | `investigate_best_organisms.py` | stdout, niezapisane | nieznany |
| Transfer A/B, 7.8: odtworzenie A farthest, ziarno 42, i determinizm | `train_full_array.sh`, `evaluate_zero_shot.sh`, `compare_reproduction.py --variant group_a_farthest` | logi `job-*.err` w `results-summary-2026-11.tgz` | fc41b9a (odtworzenia 2-4) |

```
cd experiments/hpc
./submit_all.sh                                   # łańcuch transferu A/B
sbatch --array=1 train_full_array.sh              # odtworzenie A farthest
sbatch --array=1 --dependency=afterok:<JOB_ID> evaluate_zero_shot.sh
python3 compare_reproduction.py --variant group_a_farthest
```

## Strojenie

Wyniki ze „Strojenia” ([reports/model-tuning.md](reports/model-tuning.md); liczba po nazwie to sekcja raportu); zestawy są wierszami `experiments/hpc/tuning_sets.tsv`.

| Wynik | Skrypty | Surowe wyniki | Commit |
|---|---|---|---|
| Strojenie, 4 i 8.2: etapy 1-3 na A farthest | zestaw `glasser`; `tune_array.sh` (`tasks/tune.sh`), `aggregate_tuning.py`, `verify_tuning.py` | `results-summary-2026-11.tgz` | 4e63f03 |
| Strojenie, 5: analiza błędów | checkpoint jobu 108011 (Transfer A/B 7.8); `ml/analysis/error_analysis.py` | wyniku dla 108011 nie ma w archiwach; `error_analysis_*` w `results-summary-2026-11.tgz` dotyczą `base_s42` i `cos150_deep_res_s42` | checkpoint z fc41b9a |
| Strojenie, 8.1: etap 3 | zestaw `glasser`; jw. | `results-etap3-2026-11.tgz` | 4e63f03 |
| Strojenie, 9.1: warianty na A farthest, w tym no_rc 80,39% ± 0,33 pp | zestaw `h32_variants`; `tune_array.sh` (`tasks/tune.sh`), `aggregate_tuning.py`, `verify_tuning.py` | `results-h32-variants-2026-11.tgz` | fbb99b2 |
| Strojenie, 9.2: bootstrap wariantów | zestaw `h32_variants`; `bootstrap_ci.py` | `results-csv-2026-11.tgz` | przebiegi z fbb99b2 |
| Strojenie, 10.1, 10.2 i 10.4: potwierdzenia na A random, B farthest i B random | zestaw `h32_confirm`; `tune_array.sh`, `aggregate_tuning.py --base-of ctrl`, `verify_tuning.py` | `results-h32-confirm-2026-11.tgz` | abc0fab |
| Strojenie, 10.3: bootstrap potwierdzeń | zestaw `h32_confirm`; `bootstrap_ci.py` | `results-csv-2026-11.tgz` | przebiegi z abc0fab |
| Strojenie, 11.2: trafność a odległość Mash | zestawy `h32_variants` i `h32_confirm` (ctrl, no_rc); `distance_vs_accuracy.py` | `results-csv-2026-11.tgz` | przebiegi z fbb99b2 i abc0fab |

```
cd experiments/hpc
sbatch --export=ALL,TUNE_SET=glasser --array=1-27%2 tune_array.sh               # etapy 1-3
sbatch --export=ALL,TUNE_SET=h32_variants --nodelist=h32 --array=1-21 tune_array.sh
sbatch --export=ALL,TUNE_SET=h32_confirm --nodelist=h32 --array=1-27 tune_array.sh
```

Surowe wyniki strojenia leżą na koncie autora na klastrze HPC, a archiwa `results-*.tgz` to ich prywatne kopie autora; archiwa nie są w repozytorium i nie są publikowane.

| Archiwum | Zawartość |
|---|---|
| `results-summary-2026-11.tgz` | Etapy 1-3 (`tuning-2026-11/`): metryki, JSON ewaluacji i `training_history.csv` każdego przebiegu, wyniki `aggregate_tuning.py` i `verify_tuning.py`, `error_analysis_*`, logi `job-*.err`. Bez checkpointów i predykcji. |
| `results-etap3-2026-11.tgz` | Etap 3 (`tuning-etap3-2026-11/`): 4 przebiegi z checkpointami i predykcjami, wyniki `aggregate_tuning.py` i `verify_tuning.py`. |
| `results-h32-variants-2026-11.tgz` | `h32_variants` (`tuning-h32-2026-11/`): 21 przebiegów bez checkpointów i predykcji, logi `tune_*.out`, wyniki `aggregate_tuning.py` i `verify_tuning.py`, `COMMIT`, `sacct.txt`. |
| `results-h32-confirm-2026-11.tgz` | `h32_confirm` (`tuning-confirm-2026-11/`): 27 przebiegów bez checkpointów i predykcji, wyniki `aggregate_tuning.py` i `verify_tuning.py`. |
| `results-csv-2026-11.tgz` | CSV z `bootstrap_ci.py` (`bootstrap_*.csv`, potwierdzenia jako `bootstrap_confirm_*.csv`) i `distance_vs_accuracy.csv`. |

## Wydanie v0.2.0: model i ewaluacja kontigów

Model w repozytorium i ocena kontigów z README wydania v0.2.0 (`git show v0.2.0:README.md`), sekcje "Model w repozytorium" i "Ocena kontigów (QUAST)"; przebieg modelu opisuje „Strojenie”, sekcja 9 ([reports/model-tuning.md](reports/model-tuning.md)).

| Wynik | Skrypty | Surowe wyniki | Commit |
|---|---|---|---|
| Model wdrożony: przebieg `h32_no_rc_s42` (wiersz `h32_no_rc` zestawu `h32_variants`, ziarno 42; zero-shot 80,27%) | `experiments/hpc/tune_array.sh` (zadanie 3) | checkpoint i `h32_no_rc_s42_metrics.json` w kopii zapasowej poza repo | fbb99b2 (`git_commit` w `h32_no_rc_s42_metrics.json`, `git_dirty=False`) |
| Eksport ONNX `models/mv1_group_a_farthest.onnx` (md5 `db6abcc26dd2b53d457916fe8774e438`) i zgodność z PyTorch | `ml/main.py export`, `python3 -m training.golden`; testy `cargo test --features ml` (`golden_scores_match_pytorch`) i `ml/tests/training/test_export.py` | `models/mv1_group_a_farthest.onnx`, `tests/fixtures/mv1_golden.json` (w repo w tagu v0.2.0) | 0f20e45 (ostatnia zmiana pliku ONNX w v0.2.0) |
| Ocena kontigów: `cut`, `maxcov`, `model`, `oracle` | `experiments/eval_contigs.py` | `results.tsv`, `summary.tsv`, `model_counters.tsv` w `--out-dir` poza repo | 22fc005 |
| Analiza progów marginesu `model@0.72`, `model@2.17`, `model@5.63`, `model@11.34`; progi to kwantyle 10, 25, 50 i 75% rozkładu marginesów na GCF_002587005.1 (zob. „Pochodzenie progów marginesu”) | `experiments/eval_contigs.py --min-margins` | `results_threshold.tsv`, `summary_threshold.tsv`, `model_counters_threshold.tsv` w `--out-dir` poza repo | cf33a87 (asembler); skrypt jak w 7ae026b |

Od v0.3.0 `models/mv1_group_a_farthest.onnx` to inny model (sekcja "Wydanie v0.3.0: model"); plik z v0.2.0 odtwarza `git show v0.2.0:models/mv1_group_a_farthest.onnx > mv1_v0.2.0.onnx`, a `eval_contigs.py` dostaje go przez `--model` (domyślnie bierze plik z `models/`). Trening modelu (z `experiments/hpc/`), eksport i zgodność (z `ml/`, grupa zależności `export`; komenda `training.golden`: [ml.md](ml.md), sekcja "Model w repozytorium") oraz ocena kontigów (z korzenia repozytorium; przygotowanie QUAST: [scripts.md](scripts.md), sekcja "Ewaluacja kontigów"):

```
sbatch --export=ALL,TUNE_SET=h32_variants --nodelist=h32 --array=3 tune_array.sh
uv sync --group export && uv run --no-sync python3 main.py export --model_path <checkpoint.pt> --output_onnx ../models/mv1_group_a_farthest.onnx
uv run --no-sync pytest tests/training/test_export.py && (cd .. && cargo test --features ml)
python3 experiments/eval_contigs.py --quast <quast-venv>/bin/quast.py --model mv1_v0.2.0.onnx
python3 experiments/eval_contigs.py --quast <quast-venv>/bin/quast.py --model mv1_v0.2.0.onnx --min-margins 0.72 2.17 5.63 11.34
```

### Ustalenie commita ewaluacji

- Logi ewaluacji nie zapisują commita; ustalono go z reflogu i czasów plików w `~/dna-assembler-results/eval-integration/`.
- Główny przebieg (`run1.log`, `run2.log`, 2026-12-06 22:31-23:05) szedł z klonu wybranego na 22fc005 o 22:20; następny commit, cf33a87, powstał o 23:22.
- Przebieg progów (`run_threshold.log`, 23:23-23:51) zaczął się po cf33a87; tryb `--min-margins` skryptu zatwierdzono w 7ae026b 22 s po jego końcu.
- Główny przebieg używał pliku ONNX sprzed 0f20e45 (md5 `2832e265ae8df506b542af22fe3740e3`); 0f20e45 usuwa tylko metadane debug, a wagi i węzły grafu obu plików są identyczne.
- Commity po 22fc005 zmieniające kod nie zmieniają wyników: `--min-margin` ma domyślnie 0 (bez progu), `--kmer-length` to nowa nazwa `--k`, `-r` i `--joint` w eksporcie zmieniają tylko obsługę flag, a pozostałe zmiany to komentarze, dokumentacja Rust i numer wersji.
- Stanu drzewa roboczego w czasie tych przebiegów logi nie zapisują. Główny przebieg odtworzono na commicie 2afa283 bez zmian w śledzonych plikach: `results.tsv` i `summary.tsv` nie mają różnic, a `model_counters.tsv` ma te same liczniki; nowszy kod dopisuje do linii `Model:` kwantyle marginesu (REQ054), a czas wnioskowania się różni. Przebieg trwał ok. 36 min (2136 s) przy 4 zadaniach równolegle (poprzednio 5; liczba zadań nie wpływa na wynik). Kolejne commity do wydania zmieniają tylko dokumentację.

### Pochodzenie progów marginesu

Progi to kwantyle 10, 25, 50 i 75% rozkładu marginesów na GCF_002587005.1: 0,7174, 2,1671, 5,6330 i 11,3419, zaokrąglone do 0,01. Zapisuje je linia `Model:` (`margin p10/p25/p50/p75/p90 0.7174/2.1671/5.6330/11.3419/15.7369`) w logach `margin-check/` z 2026-12-06 i w ponownym przebiegu obecnym kodem z tymi samymi odczytami (k=21, pokrycie 100x, ziarno 42, 1136 decyzji). Odtworzenie z korzenia repozytorium, z referencją pobraną przez `eval_contigs.py`:

```
cargo build --release --locked --features ml
./target/release/dna-assembler simulate --reference <out-dir>/genomes/GCF_002587005.1.fna --output reads.fasta --coverage 100 --seed 42
git show v0.2.0:models/mv1_group_a_farthest.onnx > mv1_v0.2.0.onnx
./target/release/dna-assembler assemble --input reads.fasta --kmer-length 21 --resolver model --model mv1_v0.2.0.onnx --results-dir mq 2>&1 | grep 'Model:'
```

## Wydanie v0.3.0: model

Model z [README](../README.md), sekcja "Model w repozytorium". Checkpoint, dane i ustawienia opisuje [ml.md](ml.md), sekcja "Model w repozytorium", a skrypty HPC i md5 plików [experiments/hpc/README.md](../experiments/hpc/README.md), sekcje "Generacja CSV", "Trening i ewaluacja" i "Model ONNX".

| Wynik | Skrypty | Surowe wyniki | Commit |
|---|---|---|---|
| Model wdrożony: przebieg `a_farthest_oracle_s7` (zadanie 6 w `resolver_data_runs.tsv`, val junction accuracy 76,82%) | `experiments/hpc/resolver_data_train_array.sh` (zadanie 6) | checkpoint `mv1_siamese_cnn_a_farthest_oracle_s7_best.pt` i `a_farthest_oracle_s7_metrics.json` poza repo | 5ba398e (`git_commit` w `a_farthest_oracle_s7_metrics.json`, `git_dirty=False`) |
| Eksport ONNX `models/mv1_group_a_farthest.onnx` (md5 `9655d7f2ca1316b5578d6afae226e94a`) i zgodność z PyTorch | `experiments/hpc/onnx_export_array.sh` (zadanie 6), `python3 -m training.golden`; testy `cargo test --features ml` (`golden_scores_match_pytorch`) i `ml/tests/training/test_export.py` | `models/mv1_group_a_farthest.onnx`, `tests/fixtures/mv1_golden.json` (w repo) | commit wydania v0.3.0 |

Polecenia `sbatch` z `experiments/hpc/` (po wygenerowaniu CSV `oracle` przez `resolver_data_gen_array.sh`), pozostałe z `ml/` tego samego klonu:

```
sbatch --nodelist=h32 --array=6 resolver_data_train_array.sh
sbatch --array=6 onnx_export_array.sh
cp ../results/resolver_data/onnx/a_farthest_oracle_s7.onnx ../models/mv1_group_a_farthest.onnx
uv sync --group export && uv run --no-sync python3 -m training.golden --model_path <checkpoint.pt> \
  --onnx ../models/mv1_group_a_farthest.onnx --csv <ecoli_training.csv> --output_json ../tests/fixtures/mv1_golden.json
uv run --no-sync pytest tests/training/test_export.py && (cd .. && cargo test --features ml)
```

Wejście `--csv` z 30 wierszami przypadków z v0.2.0 opisuje [ml.md](ml.md), sekcja "Model w repozytorium".
