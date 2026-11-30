# Notebooki i skrypty analityczne

## 05_cerevisiae_model_analysis.ipynb

Notebook analizuje model mv1 na *S. cerevisiae* (k=21, pokrycie 100x). Liczy
baseline max-coverage, uruchamia 5-fold CV, porownuje model z cechami pokrycia
i bez nich na foldzie 1, grupuje bledy wedlug rzeczywistej dlugosci
`context_seq` i robi sweep `context_len`. Jest zrodlem tabel w
`docs/reports/single-organism.md` (sekcja 4, "Szczegolowe wyniki:
S. cerevisiae k=21, 5-fold CV", w tym "Analiza bledow").

Notebook wymaga lokalnego pliku `data/training/cerevisiae_training.csv`.
Katalog `data/training/` jest w `.gitignore`, wiec na swiezym klonie trzeba
go najpierw wygenerowac. Genom `genomes/cerevisiae.fna` tez nie jest w
repozytorium; skad go pobrac (NCBI, akcesje RefSeq) opisuje sekcja "Szybki
start" w glownym `README.md`.

```bash
cargo build --release
./target/release/dna-assembler pipeline --reference genomes/cerevisiae.fna \
    --k 21 --coverage 100 --gen-train-data --results-dir results/cerevisiae_k21
```

Uruchomienie (z katalogu `ml/`, sciezki w notebooku sa wzgledne wobec
`ml/experiments/`):

```bash
uv sync --group notebooks
uv run jupyter lab experiments/05_cerevisiae_model_analysis.ipynb
```

Zapisane wyjscia pochodza ze starszego przebiegu na zbiorze n=3939 (baseline
58,4%). Aktualne dane daja n=3965 (57,7%), bo kolejnosc przechodzenia grafu
jest niedeterministyczna. Szczegoly w notatkach przy tabelach 4.2 i 4.3
w `docs/reports/single-organism.md`.

## Skrypty analityczne

Oba skrypty czytaja `data/training/cerevisiae_k21_training.csv` (sciezka
wpisana na sztywno). Generator zapisuje ten sam przebieg jako
`cerevisiae_training.csv`, wiec trzeba go skopiowac pod ta nazwe. Uruchomienie
z katalogu `ml/`: `uv run python3 experiments/<skrypt>.py`.

- `repeat_len_analysis.py` porownuje rozklad `repeat_len` dla skrzyzowan
  labeled i ambiguous. Jest zrodlem tabeli `repeat_len` w sekcji "Natura
  sufitu: trudne skrzyzowania to krotkie powtorzenia" (sekcja 6) w
  `docs/reports/single-organism.md`.
- `cov_ratio_analysis.py` trenuje model w 5-fold CV (ctx=150, bez pokrycia,
  seed=42), zbiera predykcje out-of-fold do `oof_predictions.csv` (w
  `.gitignore`) i porownuje model z heurystyka max-coverage wedlug
  `cov_ratio_max`, liczy gorna granice idealnego routera i testuje router z
  regresji logistycznej. Jest zrodlem sekcji "Kiedy wygrywa heurystyka, a
  kiedy model?" i "Czy niezgodnosci sa przewidywalne? Test routera" w
  `docs/reports/single-organism.md` (sekcja 5).

## Usuniete notebooki

Notebooki 01-04 (`01_training_data_analysis`, `02_pipeline_benchmark`,
`03_pairwise_transfer_matrix`, `04_clustering_and_specialists`) zostaly
usuniete jako brudnopisy. Historia gita je zachowuje, ostatni commit, w ktorym
byly obecne, to `a504f88`:

```bash
git show a504f88:ml/experiments/03_pairwise_transfer_matrix.ipynb > 03.ipynb
```
