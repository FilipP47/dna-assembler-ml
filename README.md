# dna-assembler-ml

De novo asembler DNA na grafie de Bruijna, wspomagany modelem uczenia maszynowego, który rozstrzyga rozgałęzienia grafu.

Dokumentacja: [spis](docs/README.md), [asembler](docs/assembler.md), [ML](docs/ml.md), [dane](docs/data.md), [raporty](docs/reports/README.md).

## Zależności

- Rust 1.91.1 (`rust-toolchain.toml`); rustup używa tej wersji w katalogu repozytorium (`rustup toolchain install 1.91.1`, jeśli jej brak).
- Tylko dla `ml/`: Python ≥ 3.11 (`ml/pyproject.toml`; `ml/.python-version`: 3.11.14) i uv (CI i Docker: 0.11.2).

## Szybki start

1. Budowanie; binarka trafia do `target/release/dna-assembler`:

```
cargo build --release
```

2. Pobranie genomu E. coli K-12 MG1655 (NC_000913.3) do `genomes/ecoli.fna`:

```
mkdir -p genomes
curl -s -o genomes/ecoli.fna "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000913.3&rettype=fasta"
```

3. Asemblacja domyślna (`--resolver cut`, k=31, pokrycie 30x); kontigi trafiają do `results/contigs.fasta`:

```
./target/release/dna-assembler pipeline -r genomes/ecoli.fna
```

4. Asemblacja z modelem (przykład użycia, nie ocena jakości); wymaga builda z feature `ml`, kontigi trafiają do `results/model/contigs.fasta`:

```
cargo build --release --features ml
./target/release/dna-assembler pipeline -r genomes/ecoli.fna --results-dir results/model \
  --resolver model --model models/mv1_group_a_farthest.onnx
```

Pozostałe genomy: [docs/data.md](docs/data.md). Liczniki modelu w logu, próg `--min-margin` i log decyzji (`--decision-log`): [docs/assembler.md](docs/assembler.md), sekcja "Resolvery gałęzi". Dane treningowe, trening i ewaluacja: [docs/ml.md](docs/ml.md), sekcja "Uruchomienie".

## Wyniki

### Junction accuracy zero-shot

Junction accuracy to odsetek junctionów z ustaloną poprawną gałęzią, w których model daje tej gałęzi najwyższą ocenę; baseline max-coverage wybiera gałąź o największym pokryciu ([docs/glossary.md](docs/glossary.md)). Zero-shot oznacza ocenę na genomach nieobecnych w treningu: w podziale farthest genomy testowe mają największą minimalną odległość Mash do pozostałych genomów puli 100, w random są wybrane losowo ([docs/data.md](docs/data.md), sekcja "Grupy A i B").

Każdy z 4 zbiorów w tabeli (grupa A i B, podział farthest i random) ma osobny trening na swoich 90 genomach i test na 10 innych genomach tej samej grupy. Wynik to średnia z 3 ziaren treningu. Dokładność modelu jest liczona na wszystkich junctionach 10 genomów testowych razem, a baseline jako średnia z 10 wyników per genom; liczony na wszystkich junctionach razem daje dla B farthest 56,02% ([docs/data.md](docs/data.md), sekcja "Metryki").

| Zbiór | Przed strojeniem | Po strojeniu | Baseline max-coverage |
|---|---|---|---|
| Grupa A (E. coli), farthest | 71,7% | 80,4% | 56,3% |
| Grupa A (E. coli), random | 71,9% | 85,3% | 56,9% |
| Grupa B (Enterobacteriaceae), farthest | 54,9% | 53,9% | 55,4% |
| Grupa B (Enterobacteriaceae), random | 53,6% | 64,5% | 55,0% |

- "Po strojeniu" to konfiguracja no_rc: harmonogram cosine przez 150 epok z 3 epokami rozgrzewki, 4 bloki konwolucyjne z połączeniami resztkowymi, okno kontekstu 150 nt, dopełniane zerami (generator zapisuje do 100 nt), bez cech pokrycia i z augmentacją, ale bez wariantów RC (reverse complement). "Przed strojeniem" to konfiguracja bazowa z raportu transferu (50 epok, harmonogram plateau, 3 bloki, pełna augmentacja, starszy kod), więc porównanie nie jest 1:1.
- Grupa B random po strojeniu: ziarna dają 62,41 / 69,23 / 61,96% (odchylenie standardowe no_rc 4,08 pp); z tej średniej nie wyciągamy wniosków.
- W grupie B nie wykryto transferu.
- Na jednym genomie (S. cerevisiae, 5-krotna walidacja krzyżowa) model ma 57,5% ± 0,9 pp wobec 57,7% baseline ([docs/reports/single-organism.md](docs/reports/single-organism.md)). Przebieg badań: [docs/reports/README.md](docs/reports/README.md).

### Ocena kontigów (QUAST)

Grupa A farthest, 10 genomów testowych, k=21, pokrycie 100x, ziarno odczytów 42, QUAST z `--min-contig 500`; średnie po genomach. Skrypt: `experiments/eval_contigs.py` ([docs/scripts.md](docs/scripts.md)).

| Resolver | Kontigi | N50 | NGA50 | GF % | Misasemblacje | Decyzje ucięte progiem |
|---|---|---|---|---|---|---|
| `cut` | 686 | 12 768 | 12 114 | 95,26 | 1,8 | - |
| `maxcov` | 485 | 19 031 | 14 470 | 96,40 | 109,4 | - |
| `model` | 417 | 22 188 | 18 093 | 96,53 | 68,0 | 0% |
| `model@0.72` | 479 | 20 494 | 17 477 | 96,31 | 49,6 | 10,9% |
| `model@2.17` | 507 | 18 759 | 16 329 | 95,99 | 38,0 | 27,7% |
| `model@5.63` | 532 | 17 162 | 15 686 | 95,66 | 22,4 | 54,2% |
| `model@11.34` | 580 | 15 510 | 14 507 | 95,48 | 10,0 | 79,5% |
| `oracle` | 472 | 20 691 | 19 630 | 96,33 | 2,3 | - |

Resolvery: `cut` tnie kontig w każdym rozgałęzieniu; `maxcov` wybiera gałąź o największym pokryciu; `oracle` wybiera gałąź poprawną według referencji dla tego samego kontekstu, który widzi model (odniesienie dla poprawności połączeń, nie ograniczenie górne dla N50 ani NGA50); `model` wybiera gałąź z najwyższą oceną modelu mv1; `model@X` to `model` z progiem marginesu X (`--min-margin X`; domyślnie 0, bez progu). "Decyzje ucięte progiem" to średnia z odsetków liczonych per genom. N50, NGA50, GF i misasemblacje definiuje [docs/glossary.md](docs/glossary.md).

NGA50 modelu bez progu jest wyższe niż `cut` i `maxcov` w 10 z 10 genomów, a w 2 genomach także wyższe niż `oracle`: GCF_041316455.1 16 009 wobec 15 889 i GCF_001886895.1 19 199 wobec 18 357. Misasemblacji model ma mniej niż `maxcov` w 10 z 10 genomów, ale więcej niż `cut` i `oracle`. N50 modelu może być zawyżone przez błędne połączenia: N50 modelu bez progu jest wyższe niż N50 `oracle` we wszystkich 10 genomach (średnie 22 188 i 20 691), mimo że NGA50 `oracle` jest wyższe w 8 z 10 genomów. Dlatego porównanie opiera się na NGA50 i misasemblacjach.

Margines decyzji to różnica między najwyższą a drugą oceną modelu wśród gałęzi junctionu. Z `--min-margin X` resolver tnie kontig zamiast wybierać gałąź, gdy margines jest mniejszy od X. Wiersze `model@X` pokazują kompromis: im wyższy próg, tym mniej misasemblacji, ale krótsze kontigi (niższe N50 i NGA50); to analiza wrażliwości, a nie strojenie progu. Progi to kwantyle 10, 25, 50 i 75% rozkładu marginesów na GCF_002587005.1 (0,7174, 2,1671, 5,6330 i 11,3419, zaokrąglone do 0,01), te same dla wszystkich genomów; podaje je linia `Model:` w logu `assemble --resolver model` na tym genomie (komenda: [docs/reproduction.md](docs/reproduction.md), sekcja "Wydanie v0.2.0: model i ewaluacja kontigów").

## Model w repozytorium

`models/mv1_group_a_farthest.onnx` to model mv1 po strojeniu (konfiguracja no_rc, ziarno 42, trening na grupie A farthest), wyeksportowany jako ocena jednej gałęzi: wejścia `context` (4x150) i `branch` (4x100), wyjście `score`. Zero-shot na 10 genomach testowych A farthest ten przebieg ma 80,27%, a średnia konfiguracji no_rc z 3 ziaren to 80,39% ± 0,33 pp.

| Plik | md5 |
|---|---|
| checkpoint źródłowy `mv1_siamese_cnn_h32_no_rc_s42_best.pt` (poza repo) | `87fc2b517ca5649a904ee9f65ac9b8ab` |
| `models/mv1_group_a_farthest.onnx` | `db6abcc26dd2b53d457916fe8774e438` |

Hiperparametry, eksport, zgodność z PyTorch i odtworzenie: [docs/ml.md](docs/ml.md), sekcja "Model w repozytorium".

## Znane ograniczenia

Dane i trening:
- CSV w `data/training/`, wyniki raportów i model w `models/` powstały starszym przejściem po grafie: wynik zależał od kolejności w `HashMap`, gałąź za junctionem mogła rozpaść się na kilka kontigów, a część kontekstów była krótsza. Model jest używany bez ponownego treningu.
- Ponowne wygenerowanie CSV obecnym kodem daje inne pliki i inną liczbę wierszy z etykietą: H. pylori (k=21, 100x) daje 539 oznaczonych wierszy wobec 319 przed zmianą kolejności startów przejścia ([docs/assembler.md](docs/assembler.md), sekcja "Znane ograniczenia").
- Generator zapisuje kontekst do 100 nt, więc `--context_len` powyżej 100 w treningu to dopełnienie zerami ([docs/data.md](docs/data.md)).

Ocena:
- Ocena kontigów obejmuje 10 genomów testowych grupy A farthest, jedno ziarno odczytów i jeden model (jedno ziarno treningu); grupy B nie oceniano na poziomie kontigów.
- W ocenie kontigów plazmidy są częścią referencji, więc NG50, NGA50 i GF są liczone względem chromosomu i plazmidów.

Asembler:
- Symulator jest uproszczony: odczyty o stałej długości, bez błędów, tylko z nici prostej ([docs/overview.md](docs/overview.md)).
- Rekordy wielorekordowego pliku FASTA są sklejane w jedną sekwencję bez separatora, więc na granicach rekordów powstają sztuczne k-mery i junctiony.
- Asembler liczy tylko N50; NG50 i NGA50 pochodzą z QUAST.

## Dane i licencja

- Genomy: pochodzą z NCBI RefSeq/GenBank i nie są w repozytorium; repozytorium zawiera tylko numery akcesji. Obowiązują [warunki NCBI](https://www.ncbi.nlm.nih.gov/home/about/policies/).
- Dane treningowe: CSV nie są w repozytorium (`data/training` jest w `.gitignore`). Asembler generuje je z genomów ([docs/ml.md](docs/ml.md), sekcja "Uruchomienie"); pliki użyte w raportach nie są publikowane. CSV zawierają cechy wyliczone z genomów NCBI RefSeq.
- Licencja: kod i wagi modelu są na licencji MIT ([LICENSE](LICENSE)).

## Cytowanie

Metadane cytowania są w `CITATION.cff`; GitHub pokazuje je jako "Cite this repository". Opisana wersja: v0.2.0.

## Odtworzenie wyników

Skrypty, komendy i commity, z których powstały wyniki raportów, zestawia [docs/reproduction.md](docs/reproduction.md). Skrypty HPC opisuje [experiments/hpc/README.md](experiments/hpc/README.md).

## Wymagania (Doorstop)

Wymagania (REQ), testy (TST) i kategorie (CAT) są w Doorstopie w `reqs/`; CI waliduje je i publikuje HTML jako artefakt `requirements-html`. Komendy: [docs/scripts.md](docs/scripts.md), sekcja "Doorstop".
