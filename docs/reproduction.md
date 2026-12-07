# Odtworzenie wynikow

Skrypty, komendy i commity, z ktorych powstaly wyniki w raportach. Skrypty z `experiments/hpc/` uruchamia sie z tego katalogu ([experiments/hpc/README.md](../experiments/hpc/README.md)); surowe wyniki i archiwa opisuje tam sekcja "Mapa wynikow". Commit to stan kodu, z ktorego uruchomiono przebiegi.

| Wynik | Skrypt / komenda | Commit |
|---|---|---|
| Jeden organizm, S. cerevisiae (ok. 58%, [single-organism.md](reports/single-organism.md)) | dane: komenda `pipeline` z [ml.md](ml.md), sekcja "Uruchomienie"; analiza: `ml/experiments/05_cerevisiae_model_analysis.ipynb`, `repeat_len_analysis.py`, `cov_ratio_analysis.py` | stan przed f2483ea (dokladny commit nieznany) |
| Transfer A/B przed strojeniem, wrzesien 2026 ([transfer-a-b.md](reports/transfer-a-b.md), 4.1 i 4.3) | `submit_all.sh` (generacja, `train_full_array.sh`, `evaluate_zero_shot.sh`, `repeat_variant_array.sh`, `evaluate_repeats.sh`); zestawienie: `collect_results.py`, `collect_repeats.py`, `baseline_max_coverage.py` | stan repo przy dodaniu raportu (83df68b, 2026-09-07) |
| Odtworzenie A farthest, ziarno 42, i determinizm (joby 99076 i 108011, ten sam checkpoint; transfer-a-b.md, 7.8) | `train_full_array.sh`, `evaluate_zero_shot.sh`, `compare_reproduction.py --variant group_a_farthest` | fc41b9a |
| Strojenie, etapy 1-3 na A farthest ([model-tuning.md](reports/model-tuning.md), 4 i 8) | `sbatch --export=ALL,TUNE_SET=glasser --array=1-27%2 tune_array.sh`; `aggregate_tuning.py`, `verify_tuning.py` | 4e63f03 |
| Strojenie, warianty na A farthest, w tym no_rc 80,4% (model-tuning.md, 9) | `sbatch --export=ALL,TUNE_SET=h32_variants --nodelist=h32 --array=1-21 tune_array.sh`; `aggregate_tuning.py`, `verify_tuning.py`, `bootstrap_ci.py` | fbb99b2 |
| Potwierdzenia na A random, B farthest i B random (model-tuning.md, 10) | `sbatch --export=ALL,TUNE_SET=h32_confirm --nodelist=h32 --array=1-27 tune_array.sh`; `aggregate_tuning.py --base-of ctrl`, `verify_tuning.py`, `bootstrap_ci.py` | abc0fab |
