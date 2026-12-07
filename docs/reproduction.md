# Odtworzenie wyników

Skrypty, komendy, surowe wyniki i commity, z których powstały wyniki w raportach i w README. Skrypty z `experiments/hpc/` uruchamia się z tego katalogu ([experiments/hpc/README.md](../experiments/hpc/README.md)). Commit to stan kodu, z którego uruchomiono przebiegi. „Transfer A/B” to [reports/transfer-a-b.md](reports/transfer-a-b.md), „Strojenie” to [reports/model-tuning.md](reports/model-tuning.md); liczba po nazwie to sekcja raportu. Ścieżki `results/...` w kolumnie „Surowe wyniki” są względem `experiments/hpc/`.

| Wynik | Zestaw w `tuning_sets.tsv` | Skrypty | Surowe wyniki | Commit |
|---|---|---|---|---|
| Jeden organizm, S. cerevisiae: model 57,5% ± 0,9 pp, baseline 57,7% ([single-organism.md](reports/single-organism.md)) | brak | dane: komenda `pipeline` z [ml.md](ml.md), sekcja "Uruchomienie"; analiza: `ml/experiments/05_cerevisiae_model_analysis.ipynb`, `ml/experiments/repeat_len_analysis.py`, `ml/experiments/cov_ratio_analysis.py` | wyjścia notebooka | stan przed f2483ea (dokładny commit nieznany) |
| Transfer A/B, 4.1 i 4.3 (przed strojeniem, wrzesień 2026) | brak (łańcuch `submit_all.sh`) | `submit_all.sh` (generacja, `train_full_array.sh`, `evaluate_zero_shot.sh`, `repeat_variant_array.sh`, `solo_train_array.sh`, `evaluate_repeats.sh`); zestawienie: `collect_results.py`, `collect_repeats.py`, `collect_solo.py`, `baseline_max_coverage.py` | JSON w `results/eval_group_*/` i `results/eval_repeats/` (w repo); checkpointy solo tylko na HPC | stan repo przy dodaniu raportu (83df68b, 2026-09-07) |
| Transfer A/B, 5 | brak | `analyze_repeat_len.py`, `analyze_repeat_len_all.py` | stdout, niezapisane | nieznany |
| Transfer A/B, 6 | brak | `investigate_best_organisms.py` | stdout, niezapisane | nieznany |
| Transfer A/B, 7.8: odtworzenie A farthest, ziarno 42, i determinizm | brak | `train_full_array.sh`, `evaluate_zero_shot.sh`, `compare_reproduction.py --variant group_a_farthest` | logi `job-*.err` w `results-summary-2026-11.tgz` | fc41b9a (odtworzenia 2-4) |
| Strojenie, 4 i 8.2: etapy 1-3 na A farthest | `glasser` | `tune_array.sh` (`tasks/tune.sh`), `aggregate_tuning.py`, `verify_tuning.py` | `results-summary-2026-11.tgz` | 4e63f03 |
| Strojenie, 5: analiza błędów | brak (checkpoint jobu 108011, Transfer A/B 7.8) | `ml/analysis/error_analysis.py` | wyniku dla 108011 nie ma w archiwach; `error_analysis_*` w `results-summary-2026-11.tgz` dotyczą `base_s42` i `cos150_deep_res_s42` | checkpoint z fc41b9a |
| Strojenie, 8.1: etap 3 | `glasser` | jw. | `results-etap3-2026-11.tgz` | 4e63f03 |
| Strojenie, 9.1: warianty na A farthest, w tym no_rc 80,39% ± 0,33 pp | `h32_variants` | `tune_array.sh` (`tasks/tune.sh`), `aggregate_tuning.py`, `verify_tuning.py` | `results-h32-variants-2026-11.tgz` | fbb99b2 |
| Strojenie, 9.2: bootstrap wariantów | `h32_variants` | `bootstrap_ci.py` | `results-csv-2026-11.tgz` | przebiegi z fbb99b2 |
| Strojenie, 10.1, 10.2 i 10.4: potwierdzenia na A random, B farthest i B random | `h32_confirm` | `tune_array.sh`, `aggregate_tuning.py --base-of ctrl`, `verify_tuning.py` | `results-h32-confirm-2026-11.tgz` | abc0fab |
| Strojenie, 10.3: bootstrap potwierdzeń | `h32_confirm` | `bootstrap_ci.py` | `results-csv-2026-11.tgz` | przebiegi z abc0fab |
| Strojenie, 11.2: trafność a odległość Mash | `h32_variants`, `h32_confirm` (ctrl, no_rc) | `distance_vs_accuracy.py` | `results-csv-2026-11.tgz` | przebiegi z fbb99b2 i abc0fab |
| Model wdrożony w asemblerze: przebieg `h32_no_rc_s42` (ziarno 42; zero-shot 80,27%) | `h32_variants`, wiersz `h32_no_rc` | `tune_array.sh` (zadanie 3) | checkpoint i `h32_no_rc_s42_metrics.json` w kopii zapasowej poza repo | fbb99b2 (`git_commit` w `h32_no_rc_s42_metrics.json`, `git_dirty=False`) |
| Eksport ONNX `models/mv1_group_a_farthest.onnx` i zgodność z PyTorch (md5 w [README](../README.md), sekcja "Model w repozytorium") | brak | `ml/main.py export`, `python3 -m training.golden`; testy `cargo test --features ml` (`golden_scores_match_pytorch`) i `ml/tests/training/test_export.py` | `models/mv1_group_a_farthest.onnx`, `tests/fixtures/mv1_golden.json` (w repo) | 0f20e45 (ostatnia zmiana pliku ONNX) |
| Ocena kontigów: `cut`, `maxcov`, `model`, `oracle` ([README](../README.md), sekcja "Ocena kontigów (QUAST)") | brak | `experiments/eval_contigs.py` | `results.tsv`, `summary.tsv`, `model_counters.tsv` w `--out-dir` poza repo | 22fc005 |
| Analiza progów marginesu `model@0.72`, `model@2.17`, `model@5.63`, `model@11.34` (README, ta sama sekcja) | brak | `experiments/eval_contigs.py --min-margins` | `results_threshold.tsv`, `summary_threshold.tsv`, `model_counters_threshold.tsv` w `--out-dir` poza repo | cf33a87 (asembler); skrypt jak w 7ae026b |

Surowe wyniki strojenia leżą na koncie autora na klastrze HPC, a archiwa `results-*.tgz` to ich kopie w prywatnej kopii zapasowej autora; archiwa nie są w repozytorium i nie są publikowane.

| Archiwum | Zawartość |
|---|---|
| `results-summary-2026-11.tgz` | Etapy 1-3 (`tuning-2026-11/`): metryki, JSON ewaluacji i `training_history.csv` każdego przebiegu, wyniki `aggregate_tuning.py` i `verify_tuning.py`, `error_analysis_*`, logi `job-*.err`. Bez checkpointów i predykcji. |
| `results-etap3-2026-11.tgz` | Etap 3 (`tuning-etap3-2026-11/`): 4 przebiegi z checkpointami i predykcjami, wyniki `aggregate_tuning.py` i `verify_tuning.py`. |
| `results-h32-variants-2026-11.tgz` | `h32_variants` (`tuning-h32-2026-11/`): 21 przebiegów bez checkpointów i predykcji, logi `tune_*.out`, wyniki `aggregate_tuning.py` i `verify_tuning.py`, `COMMIT`, `sacct.txt`. |
| `results-h32-confirm-2026-11.tgz` | `h32_confirm` (`tuning-confirm-2026-11/`): 27 przebiegów bez checkpointów i predykcji, wyniki `aggregate_tuning.py` i `verify_tuning.py`. |
| `results-csv-2026-11.tgz` | CSV z `bootstrap_ci.py` (`bootstrap_*.csv`, potwierdzenia jako `bootstrap_confirm_*.csv`) i `distance_vs_accuracy.csv`. |

Ocena kontigów i analiza progów nie zapisują commita; ustalono go z reflogu i czasów plików w `~/dna-assembler-results/eval-integration/`. Główny przebieg (`run1.log`, `run2.log`, 2026-12-06 22:31-23:05) szedł z klonu wybranego na 22fc005 o 22:20, przed następnym commitem cf33a87 o 23:22. Przebieg progów (`run_threshold.log`, 23:23-23:51) zaczął się po cf33a87, a tryb `--min-margins` skryptu zatwierdzono w 7ae026b 22 s po jego końcu. Główny przebieg używał pliku ONNX sprzed 0f20e45 (md5 `2832e265ae8df506b542af22fe3740e3`); 0f20e45 usuwa tylko metadane debug, a wagi i węzły grafu obu plików są identyczne. Commity po 22fc005 zmieniające kod nie zmieniają wyników: `--min-margin` ma domyślnie 0 (bez progu), `--kmer-length` to nowa nazwa `--k`, `-r` i `--joint` w eksporcie zmieniają tylko obsługę flag, a pozostałe zmiany to komentarze, dokumentacja Rust i numer wersji.

Komendy (z `experiments/hpc/`, poza ostatnimi trzema blokami):

```
# Strojenie: etapy 1-3, warianty, potwierdzenia
sbatch --export=ALL,TUNE_SET=glasser --array=1-27%2 tune_array.sh
sbatch --export=ALL,TUNE_SET=h32_variants --nodelist=h32 --array=1-21 tune_array.sh
sbatch --export=ALL,TUNE_SET=h32_confirm --nodelist=h32 --array=1-27 tune_array.sh

# Tylko model wdrożony (h32_no_rc, ziarno 42)
sbatch --export=ALL,TUNE_SET=h32_variants --nodelist=h32 --array=3 tune_array.sh
```

```
# Eksport i zgodność (z ml/, grupa zależności export)
uv sync --group export
uv run --no-sync python3 main.py export --model_path <checkpoint.pt> --output_onnx ../models/mv1_group_a_farthest.onnx
uv run --no-sync python3 -m training.golden --model_path <checkpoint.pt> \
  --onnx ../models/mv1_group_a_farthest.onnx --csv ../data/training/ecoli_training.csv \
  --output_json ../tests/fixtures/mv1_golden.json
uv run --no-sync pytest tests/training/test_export.py
cd .. && cargo test --features ml
```

```
# Ocena kontigów i analiza progów (z korzenia repozytorium)
python3 experiments/eval_contigs.py --quast quast-venv/bin/quast.py
python3 experiments/eval_contigs.py --quast quast-venv/bin/quast.py --min-margins 0.72 2.17 5.63 11.34
```
