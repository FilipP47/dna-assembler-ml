# Notebooki i skrypty analityczne

## 05_cerevisiae_model_analysis.ipynb

Notebook analizuje model mv1 na *S. cerevisiae* (k=21, pokrycie 100x). Liczy
baseline max-coverage, uruchamia 5-fold CV, porownuje model z cechami pokrycia
i bez nich na foldzie 1, grupuje bledy wedlug rzeczywistej dlugosci
`context_seq` i robi sweep `context_len`. Jest zrodlem tabel w `RAPORT.md`
(sekcja "Szczegolowe wyniki: S. cerevisiae k=21, 5-fold CV", w tym "Analiza
bledow").

Notebook wymaga lokalnego pliku `data/training/cerevisiae_training.csv`.
Katalog `data/training/` jest w `.gitignore`, wiec na swiezym klonie trzeba
go najpierw wygenerowac:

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
jest niedeterministyczna. Szczegoly w notatce przy tabelach w `RAPORT.md`.

## Usuniete notebooki

Notebooki 01-04 (`01_training_data_analysis`, `02_pipeline_benchmark`,
`03_pairwise_transfer_matrix`, `04_clustering_and_specialists`) zostaly
usuniete jako brudnopisy. Historia gita je zachowuje, ostatni commit, w ktorym
byly obecne, to `a504f88`:

```bash
git show a504f88:ml/experiments/03_pairwise_transfer_matrix.ipynb > 03.ipynb
```
