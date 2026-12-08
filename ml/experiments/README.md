# Notebooki i skrypty analityczne

## 05_cerevisiae_model_analysis.ipynb

Notebook analizuje model mv1 na *S. cerevisiae* (k=21, pokrycie 100x). Liczy baseline max-coverage, uruchamia 5-krotną walidację krzyżową, porównuje model z cechami pokrycia i bez nich na foldzie 1, grupuje błędy według rzeczywistej długości `context_seq` i robi sweep `context_len`. Jest źródłem tabel w `docs/reports/single-organism.md` (sekcja 4, "Szczegolowe wyniki: S. cerevisiae k=21, 5-fold CV", w tym 4.3 "Analiza bledow: dokladnosc vs rzeczywista dlugosc kontekstu").

Notebook wymaga lokalnego pliku `data/training/cerevisiae_training.csv`. Katalog `data/training/` jest w `.gitignore`, więc na świeżym klonie trzeba go najpierw wygenerować. Genom `genomes/cerevisiae.fna` też nie jest w repozytorium; skąd go pobrać (NCBI, akcesje RefSeq), opisuje sekcja "Szybki start" w głównym `README.md`.

```bash
cargo build --release
./target/release/dna-assembler pipeline --reference genomes/cerevisiae.fna \
    --kmer-length 21 --coverage 100 --gen-train-data --results-dir results/cerevisiae_k21
```

Uruchomienie (z katalogu `ml/`; ścieżki w notebooku są względne wobec `ml/experiments/`):

```bash
uv sync --group notebooks
uv run jupyter lab experiments/05_cerevisiae_model_analysis.ipynb
```

Zapisane wyjścia notebooka powstały na zbiorze n=3939 (baseline 58,4%). Plik `cerevisiae_training.csv`, z którego pochodzą liczby w `docs/data.md` (n=3965, baseline 57,7%), wygenerowano przed REQ046, REQ049 i REQ050, gdy przejście grafu było jeszcze niedeterministyczne, i różnica n wynikła z tej niedeterministyczności (notatka przy tabeli 4.3 w `docs/reports/single-organism.md`). Od REQ019 przejście jest deterministyczne, ale ponowne wygenerowanie obecnym kodem daje inny plik i inną liczbę wierszy z etykietą (`docs/data.md`, sekcja "Ograniczenia danych"). Tabela 4.2 opisuje pojedynczy fold 1, a kod sweepu w notebooku liczy pełną 5-krotną walidację krzyżową, więc ponowne uruchomienie nie odtworzy jej 1:1 (notatka przy tabeli 4.2).

## Skrypty analityczne

Oba skrypty czytają CSV podany w `--data`, domyślnie `data/training/cerevisiae_training.csv` (plik z polecenia w `docs/ml.md`, sekcja "Uruchomienie"). Uruchomienie z katalogu `ml/`: `uv run python3 experiments/<skrypt>.py [--data <plik.csv>]`.

- `repeat_len_analysis.py` porównuje rozkład `repeat_len` dla junctionów z etykietą i ambiguous. Jest źródłem tabeli `repeat_len` w sekcji 6, "Natura sufitu: trudne skrzyzowania to krotkie powtorzenia", w `docs/reports/single-organism.md`.
- `cov_ratio_analysis.py` trenuje model w 5-krotnej walidacji krzyżowej (`context_len` 150, bez pokrycia, ziarno 42) i zbiera predykcje out-of-fold do `oof_predictions.csv` (w `.gitignore`). Na tych predykcjach:
  - porównuje model z heurystyką max-coverage w przedziałach `cov_ratio_max`;
  - liczy, w ilu junctionach poprawne są obie metody, tylko model, tylko heurystyka albo żadna, oraz odsetek junctionów, w których poprawna jest co najmniej jedna metoda (wiersz `ORACLE (idealny router)`);
  - trenuje regresję logistyczną (5-krotna walidacja krzyżowa, cechy `cov_ratio`, `out_degree`, `context_len`, log liczby odczytów, `margin_min`, `margin_mean`): na junctionach, w których metody się różnią, podaje AUC przewidywania, która ma rację, a na wszystkich junctionach dokładność routera wybierającego model albo heurystykę.

  Jest źródłem sekcji 5, "Kiedy wygrywa heurystyka, a kiedy model?", w tym 5.2 "Czy niezgodnosci sa przewidywalne? Test routera", w `docs/reports/single-organism.md`.

## Usunięte notebooki

Notebooki 01-04 (`01_training_data_analysis`, `02_pipeline_benchmark`, `03_pairwise_transfer_matrix`, `04_clustering_and_specialists`) usunięto jako brudnopisy w commicie `c23e269`. Historia gita je zachowuje; ostatni commit, w którym były obecne, to `a504f88`:

```bash
git show a504f88:ml/experiments/03_pairwise_transfer_matrix.ipynb > 03.ipynb
```
