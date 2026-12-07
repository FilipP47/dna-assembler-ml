# Odtworzenie wyników

Skrypty, komendy i commity, z których powstały wyniki w raportach i w README. Skrypty z `experiments/hpc/` uruchamia się z tego katalogu ([experiments/hpc/README.md](../experiments/hpc/README.md)); surowe wyniki i archiwa opisuje tam sekcja "Mapa wynikow". Commit to stan kodu, z którego uruchomiono przebiegi.

| Wynik | Skrypty | Commit |
|---|---|---|
| Jeden organizm, S. cerevisiae: model 57,5% ± 0,9 pp, baseline 57,7% ([single-organism.md](reports/single-organism.md)) | dane: komenda `pipeline` z [ml.md](ml.md), sekcja "Uruchomienie"; analiza: `ml/experiments/05_cerevisiae_model_analysis.ipynb`, `ml/experiments/repeat_len_analysis.py`, `ml/experiments/cov_ratio_analysis.py` | stan przed f2483ea (dokładny commit nieznany) |
| Transfer A/B przed strojeniem, wrzesień 2026 ([transfer-a-b.md](reports/transfer-a-b.md), 4.1 i 4.3) | `submit_all.sh` (generacja, `train_full_array.sh`, `evaluate_zero_shot.sh`, `repeat_variant_array.sh`, `evaluate_repeats.sh`); zestawienie: `collect_results.py`, `collect_repeats.py`, `baseline_max_coverage.py` | stan repo przy dodaniu raportu (83df68b, 2026-09-07) |
| Odtworzenie A farthest, ziarno 42, i determinizm (joby 99076 i 108011, ten sam checkpoint; transfer-a-b.md, 7.8) | `train_full_array.sh`, `evaluate_zero_shot.sh`, `compare_reproduction.py --variant group_a_farthest` | fc41b9a |
| Strojenie, etapy 1-3 na A farthest ([model-tuning.md](reports/model-tuning.md), 4 i 8) | `tune_array.sh` (zestaw `glasser`); `aggregate_tuning.py`, `verify_tuning.py` | 4e63f03 |
| Strojenie, warianty na A farthest, w tym no_rc 80,39% ± 0,33 pp (model-tuning.md, 9) | `tune_array.sh` (zestaw `h32_variants`); `aggregate_tuning.py`, `verify_tuning.py`, `bootstrap_ci.py` | fbb99b2 |
| Potwierdzenia na A random, B farthest i B random (model-tuning.md, 10) | `tune_array.sh` (zestaw `h32_confirm`); `aggregate_tuning.py --base-of ctrl`, `verify_tuning.py`, `bootstrap_ci.py` | abc0fab |
| Model wdrożony w asemblerze: przebieg `h32_no_rc_s42` (wiersz `h32_no_rc` zestawu `h32_variants`, ziarno 42; zero-shot 80,27%) | `tune_array.sh` (zestaw `h32_variants`, zadanie 3) | fbb99b2 (`git_commit` w `h32_no_rc_s42_metrics.json`, `git_dirty=False`) |
| Eksport ONNX `models/mv1_group_a_farthest.onnx` i zgodność z PyTorch (md5 w [README](../README.md), sekcja "Model w repozytorium") | `ml/main.py export`, `python3 -m training.golden`; testy `cargo test --features ml` (`golden_scores_match_pytorch`) i `ml/tests/training/test_export.py` | 0f20e45 (ostatnia zmiana pliku ONNX) |
| Ocena kontigów: `cut`, `maxcov`, `model`, `oracle` ([README](../README.md), sekcja "Ocena kontigów (QUAST)") | `experiments/eval_contigs.py` | 22fc005 |
| Analiza progów marginesu `model@0.72`, `model@2.17`, `model@5.63`, `model@11.34` (README, ta sama sekcja) | `experiments/eval_contigs.py --min-margins` | cf33a87 (asembler); skrypt jak w 7ae026b |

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
