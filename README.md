# dna-assembler-ml

De novo asembler DNA na grafie de Bruijna (Rust), wspomagany modelem uczenia maszynowego (CNN, ONNX), ktory rozstrzyga rozgalezienia grafu.

Dokumentacja: [spis](docs/README.md), [asembler](docs/assembler.md), [ML](docs/ml.md), [dane](docs/data.md), [raporty](docs/reports/README.md).

## Zaleznosci

- Rust 1.91.1 (`rust-toolchain.toml`); rustup uzywa tej wersji w katalogu repozytorium (`rustup toolchain install 1.91.1`, jesli jej brak).
- Tylko dla `ml/`: Python >= 3.11 (`ml/pyproject.toml`; `ml/.python-version`: 3.11.14) i uv (CI i Docker: 0.11.2).

## Szybki start

1. Budowanie; binarka trafia do `target/release/dna-assembler`:

```
cargo build --release
```

2. Genom E. coli K-12 MG1655 (NC_000913.3) w `genomes/ecoli.fna`:

```
mkdir -p genomes
curl -s -o genomes/ecoli.fna "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000913.3&rettype=fasta"
```

3. Asemblacja domyslna (`--resolver cut`, k=31, pokrycie 30x); kontigi trafiaja do `results/contigs.fasta`:

```
./target/release/dna-assembler pipeline -r genomes/ecoli.fna
```

4. Asemblacja z modelem, jako przyklad uzycia, a nie ocena; build z feature `ml`, kontigi trafiaja do `results/model/contigs.fasta`:

```
cargo build --release --features ml
./target/release/dna-assembler pipeline -r genomes/ecoli.fna --results-dir results/model \
  --resolver model --model models/mv1_group_a_farthest.onnx
```

Pozostale genomy: [docs/data.md](docs/data.md). Liczniki modelu w logu i prog `--min-margin`: [docs/assembler.md](docs/assembler.md), sekcja "Resolvery galezi". Dane treningowe, trening i ewaluacja: [docs/ml.md](docs/ml.md), sekcja "Uruchomienie".

## Wyniki

### Junction accuracy zero-shot

Junction accuracy to odsetek oznaczonych junctionow, w ktorych model ocenia galaz zgodna z genomem referencyjnym wyzej niz kazda inna (wszystkie pary poprawne); baseline max-coverage wybiera galaz o najwiekszym pokryciu ([docs/glossary.md](docs/glossary.md)).
Trening na 90 genomach grupy, test na 10 innych genomach tej grupy; srednia z 3 ziaren treningu.

| Zbior | Przed strojeniem | Po strojeniu | Baseline max-coverage |
|---|---|---|---|
| Grupa A (E. coli), farthest | 71,7% | 80,4% | 56,3% |
| Grupa A (E. coli), random | 71,9% | 85,3% | 56,9% |
| Grupa B (Enterobacteriaceae), farthest | 54,9% | 53,9% | 55,4% |
| Grupa B (Enterobacteriaceae), random | 53,6% | 64,5% | 55,0% |

- "Po strojeniu" to konfiguracja no_rc: harmonogram cosine przez 150 epok z 3 epokami rozgrzewki, 4 bloki konwolucyjne z polaczeniami resztkowymi, okno kontekstu 150 nt, dopelniane zerami (generator zapisuje do 100 nt), bez cech pokrycia i z augmentacja bez wariantow RC. "Przed strojeniem" to konfiguracja bazowa z raportu transferu (50 epok, harmonogram plateau, 3 bloki, pelna augmentacja, starszy kod), wiec porownanie nie jest 1:1.
- Grupa B random po strojeniu: ziarna daja 62,41 / 69,23 / 61,96% (odchylenie standardowe no_rc 4,08 pp); z tej sredniej nie wyciagamy wnioskow. W grupie B nie wykryto transferu.
- Dokladnosc modelu to odsetek poprawnych junctionow liczony na wszystkich junctionach 10 genomow razem. Baseline to srednia z 10 wynikow per genom; liczony na wszystkich junctionach razem daje dla B farthest 56,02% ([docs/data.md](docs/data.md), sekcja "Metryki").
- Na jednym genomie (S. cerevisiae, 5-krotna walidacja krzyzowa) model ma 57,5% +/- 0,9 pp wobec 57,7% baseline ([docs/reports/single-organism.md](docs/reports/single-organism.md)). Przebieg badan: [docs/reports/README.md](docs/reports/README.md).

### Ocena kontigow (QUAST)

Grupa A farthest, 10 genomow testowych, k=21, pokrycie 100x, ziarno odczytow 42, QUAST z `--min-contig 500`; srednie po genomach. Skrypt: `experiments/eval_contigs.py` ([docs/scripts.md](docs/scripts.md)).

| Resolver | Kontigi | N50 | NGA50 | GF % | Misasemblacje | Decyzje uciete progiem |
|---|---|---|---|---|---|---|
| `cut` | 686 | 12 768 | 12 114 | 95,26 | 1,8 | - |
| `maxcov` | 485 | 19 031 | 14 470 | 96,40 | 109,4 | - |
| `model` | 417 | 22 188 | 18 093 | 96,53 | 68,0 | 0% |
| `model@0.72` | 479 | 20 494 | 17 477 | 96,31 | 49,6 | 10,9% |
| `model@2.17` | 507 | 18 759 | 16 329 | 95,99 | 38,0 | 27,7% |
| `model@5.63` | 532 | 17 162 | 15 686 | 95,66 | 22,4 | 54,2% |
| `model@11.34` | 580 | 15 510 | 14 507 | 95,48 | 10,0 | 79,5% |
| `oracle` | 472 | 20 691 | 19 630 | 96,33 | 2,3 | - |

Resolvery: `cut` tnie kontig w kazdym junctionie; `maxcov` wybiera galaz o najwiekszym pokryciu; `oracle` wybiera galaz zgodna z referencja (gorna granica); `model` wybiera galaz z najwyzsza ocena modelu mv1; `model@X` to `model` z progiem marginesu X (`--min-margin X`; domyslnie 0, bez progu). "Decyzje uciete progiem" to srednia z odsetkow liczonych per genom. N50, NGA50, GF i misasemblacje definiuje [docs/glossary.md](docs/glossary.md).

NGA50 modelu bez progu jest wyzsze niz `cut` i `maxcov` w 10 z 10 genomow. Misasemblacji model ma mniej niz `maxcov` w 10 z 10 genomow, ale wiecej niz `cut` i `oracle`. Progi X to kwantyle 10, 25, 50 i 75% marginesow decyzji jednego genomu (GCF_002587005.1), te same dla wszystkich genomow; to analiza czulosci, a nie strojenie progu. N50 modelu moze byc zawyzone przez bledne polaczenia, dlatego porownanie opiera sie na NGA50 i misasemblacjach.

## Model w repozytorium

`models/mv1_group_a_farthest.onnx` to model mv1 po strojeniu (konfiguracja no_rc, ziarno 42, trening na grupie A farthest), wyeksportowany jako ocena jednej galezi: wejscia `context` (4x150) i `branch` (4x100), wyjscie `score`. Zero-shot na 10 genomach testowych A farthest ten przebieg ma 80,27%, a srednia konfiguracji no_rc z 3 ziaren to 80,39% +/- 0,33 pp.

| Plik | md5 |
|---|---|
| checkpoint zrodlowy `mv1_siamese_cnn_h32_no_rc_s42_best.pt` (poza repo) | `87fc2b517ca5649a904ee9f65ac9b8ab` |
| `models/mv1_group_a_farthest.onnx` | `db6abcc26dd2b53d457916fe8774e438` |

Hiperparametry, eksport, zgodnosc z PyTorch i odtworzenie: [docs/ml.md](docs/ml.md), sekcja "Model w repozytorium".

## Znane ograniczenia

Dane i trening:
- CSV w `data/training/`, wyniki raportow i model w `models/` powstaly starszym przejsciem po grafie: kolejnosc zalezala od `HashMap`, galaz za junctionem mogla rozpasc sie na kilka kontigow, a czesc kontekstow byla krotsza. Model jest uzywany bez ponownego treningu. Ponowne wygenerowanie CSV obecnym kodem daje inne pliki i inna liczbe oznaczonych wierszy (H. pylori: 319 przed zmiana kolejnosci startow przejscia, 540 po niej; [docs/assembler.md](docs/assembler.md), sekcja "Znane ograniczenia").
- Generator zapisuje kontekst do 100 nt, wiec `--context_len` powyzej 100 w treningu to dopelnienie zerami ([docs/data.md](docs/data.md)).

Ocena:
- Ocena kontigow obejmuje 10 genomow testowych grupy A farthest, jedno ziarno odczytow i jeden model (jedno ziarno treningu); grupy B nie oceniano na poziomie kontigow.
- W ocenie kontigow plazmidy sa czescia referencji, wiec NG50, NGA50 i GF sa liczone wzgledem chromosomu i plazmidow.

Asembler:
- Symulator jest uproszczony: odczyty o stalej dlugosci, bez bledow, tylko z nici prostej ([docs/overview.md](docs/overview.md)).
- Rekordy wielorekordowego FASTA sa sklejane w jedna sekwencje bez separatora, wiec na granicach rekordow powstaja sztuczne k-mery i junctiony.
- Asembler liczy tylko N50; NG50 i NGA50 pochodza z QUAST.

## Dane i licencja

Genomy referencyjne pochodza z publicznych baz NCBI (RefSeq/GenBank) i nie sa w repozytorium; repozytorium zawiera tylko numery akcesji. Obowiazuja warunki NCBI: https://www.ncbi.nlm.nih.gov/home/about/policies/. Kod i wagi modelu sa na licencji MIT ([LICENSE](LICENSE)). CSV treningowe nie sa w repozytorium (`data/training` jest w `.gitignore`): CSV uzyte w raportach leza w archiwum poza repozytorium, a nowe generuje asembler ([docs/ml.md](docs/ml.md), sekcja "Uruchomienie"). Dane treningowe zawieraja cechy wyliczone z genomow NCBI RefSeq.

## Cytowanie

Metadane cytowania sa w `CITATION.cff`; GitHub pokazuje je jako "Cite this repository". Opisana wersja: v0.2.0.

## Odtworzenie wynikow

Skrypty, komendy i commity, z ktorych powstaly wyniki raportow, zestawia [docs/reproduction.md](docs/reproduction.md). Skrypty HPC opisuje [experiments/hpc/README.md](experiments/hpc/README.md).

## Wymagania (Doorstop)

Wymagania (REQ), testy (TST) i kategorie (CAT) sa w Doorstopie w `reqs/`; CI waliduje je i publikuje HTML jako artefakt `requirements-html`. Komendy: [docs/scripts.md](docs/scripts.md), sekcja "Doorstop".
