# dna-assembler-ml

Asembler de novo DNA napisany w Rust: buduje graf de Bruijna z odczytów symulowanych z genomu referencyjnego i składa z niego kontigi. W każdym junctionie resolver gałęzi wybiera gałąź albo tnie kontig: `cut` tnie zawsze, `maxcov` wybiera gałąź o największym pokryciu, `oracle` gałąź poprawną według referencji, a `model` gałąź z najwyższą oceną modelu mv1. Model mv1 (syjamska sieć CNN trenowana w `ml/`) jest zapisany w formacie ONNX i uruchamiany przez bibliotekę tract, dołączaną tylko do builda z feature `ml`.

## Budowanie i uruchomienie

Wymagany jest Rust 1.91.1 (`rust-toolchain.toml`), a dla `ml/` Python ≥ 3.11 i uv. Danych przykładowych w repozytorium nie ma; genomy pobiera się z NCBI ([docs/data.md](docs/data.md), sekcja "Genomy referencyjne"). Asemblacja E. coli trwa około minuty.

```
cargo build --release
mkdir -p genomes
curl -s -o genomes/ecoli.fna "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000913.3&rettype=fasta"
./target/release/dna-assembler pipeline -r genomes/ecoli.fna
```

Domyślnie `--resolver cut`, k=31 i pokrycie 30x; kontigi trafiają do `results/contigs.fasta`. Asemblacja z modelem wymaga builda z feature `ml`:

```
cargo build --release --features ml
./target/release/dna-assembler pipeline -r genomes/ecoli.fna --results-dir results/model \
  --resolver model --model models/mv1_group_a_farthest.onnx
```

Opcja `--cut-inside-repeat` jest domyślnie wyłączona i działa tylko z `--resolver model` albo `maxcov`:

```
./target/release/dna-assembler pipeline -r genomes/ecoli.fna --results-dir results/model-repeat \
  --resolver model --cut-inside-repeat
```

`--min-margin X` tnie kontig, gdy różnica dwóch najwyższych ocen modelu jest mniejsza od X, a `--decision-log <plik>` zapisuje TSV z decyzjami resolvera `model` albo `oracle` i etykietą z referencji ([docs/assembler.md](docs/assembler.md), sekcja "Resolvery gałęzi"). Dane treningowe, trening i ewaluacja: [docs/ml.md](docs/ml.md), sekcja "Uruchomienie".

## Status v0.3.0

Działa:

- podkomendy `simulate`, `assemble` i `pipeline` oraz resolvery `cut`, `maxcov`, `oracle` i `model`;
- generowanie CSV treningowego z `--resolver cut` albo `oracle`, z jednym wierszem na każdą decyzję w junctionie;
- próg marginesu `--min-margin`, log decyzji `--decision-log` i cięcie wewnątrz powtórzenia `--cut-inside-repeat`;
- trening, ewaluacja i eksport modelu do ONNX w `ml/`; testy porównują oceny tract i ONNX Runtime z ocenami PyTorch na stałych przypadkach.

Znane ograniczenia:

- Symulator tworzy odczyty o stałej długości, bez błędów i tylko z nici prostej.
- Rekordy wielorekordowego pliku FASTA są łączone w jedną sekwencję z jednym `N` między rekordami, więc żaden k-mer nie przechodzi przez granicę rekordów.
- Asembler nie koryguje grafu i liczy tylko N50; NG50 i NGA50 liczy QUAST.
- k ≤ 64.
- `--resolver model` obsługuje tylko modele bez `--joint`; bez `--min-margin` przy co najmniej 2 kandydatach zawsze wybiera gałąź.
- CSV i wyniki raportów do v0.2.0 powstały starszą wersją asemblera; ponowne wygenerowanie obecnym kodem daje inne pliki ([docs/assembler.md](docs/assembler.md), sekcja "Znane ograniczenia").

## Model w repozytorium

`models/mv1_group_a_farthest.onnx` to model mv1 trenowany na CSV wygenerowanych resolverem `oracle` z 90 genomów E. coli. Plik ocenia pojedynczą gałąź: wejście `context` (B, 4, 100) to one-hot ostatnich 100 nt kontekstu, wejście `branch` (B, 4, 100) to one-hot pierwszych 100 nt gałęzi, a wyjście `score` (B) to ocena gałęzi; B to liczba gałęzi w partii. Asembler ocenia wszystkie gałęzie junctionu w jednej partii i wybiera gałąź z najwyższą oceną. Trening, eksport i zgodność z PyTorch opisuje [docs/ml.md](docs/ml.md), sekcja "Model w repozytorium", a odtworzenie [docs/reproduction.md](docs/reproduction.md), sekcja "Wydanie v0.3.0: model".

## Testy

```
cargo test
cargo test --features ml
cd ml && uv run pytest
```

`cargo test --features ml` dodaje testy resolvera `model` i zgodności ocen tract z PyTorch. Bez `uv sync --group export` pytest pomija część testów eksportu ONNX.

## Dokumentacja

Spis dokumentów jest w [docs/README.md](docs/README.md); asembler opisuje [docs/assembler.md](docs/assembler.md), moduł ML [docs/ml.md](docs/ml.md), dane [docs/data.md](docs/data.md), a odtworzenie przebiegów [docs/reproduction.md](docs/reproduction.md). Wymagania i testy są w Doorstopie w `reqs/` ([docs/scripts.md](docs/scripts.md), sekcja "Doorstop"). Wyniki eksperymentów dla v0.3.0 opisuje praca dyplomowa. Wyniki dla v0.2.0: docs/reports/README.md.

## Cytowanie i licencja

Metadane cytowania są w `CITATION.cff` (wersja 0.3.0); GitHub pokazuje je jako "Cite this repository". Kod i wagi modelu są na licencji MIT ([LICENSE](LICENSE)). Genomy pochodzą z NCBI RefSeq i GenBank i nie są w repozytorium; obowiązują [warunki NCBI](https://www.ncbi.nlm.nih.gov/home/about/policies/). CSV treningowe też nie są w repozytorium (`data/training` jest w `.gitignore`).
