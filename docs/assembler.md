# Asembler (Rust)

Opis crate `dna-assembler`: CLI, uklad `src/`, algorytmy, decyzje i ograniczenia.

## Rola modulu

Asembler symuluje odczyty z genomu referencyjnego, buduje z nich graf de Bruijna i przechodzi go zachlannie. W kazdym wezle z out-degree >= 2 resolver galezi wybiera galaz albo tnie kontig; domyslny `--resolver cut` zawsze tnie, a `maxcov`, `oracle` i `model` moga przedluzyc kontig (sekcja "Resolvery galezi"). W trybie `cut` asembler moze zapisac przy kazdym junctionie wiersz danych treningowych z etykieta wyznaczona z referencji.

## Uzycie CLI

Binarka: `target/release/dna-assembler` (`cargo build --release`), definicja w `src/main.rs`. `--resolver model` wymaga builda z feature `ml` (`cargo build --release --features ml`), ktory dodaje silnik inferencji ONNX `tract-onnx`; domyslny build go nie zawiera (REQ053).

| Komenda | Co robi | Wyjscie |
|---|---|---|
| `simulate` | Losuje odczyty z referencji. | plik FASTA (`--output`, domyslnie `reads.fasta`) |
| `assemble` | Wczytuje odczyty (`.fa`, `.fasta`, `.fna`), buduje graf, zapisuje kontigi. | `<results-dir>/contigs.fasta`, z `--analyze` takze `junctions.csv` |
| `pipeline` | `simulate` i `assemble` w jednym kroku, opcjonalnie dane treningowe. | `<results-dir>/contigs.fasta`, CSV w `<train-data-dir>/<genom>_training.csv` |

Flagi i wartosci domyslne:

| Flaga | Komendy | Domyslnie | Opis |
|---|---|---|---|
| `-r, --reference` | simulate, pipeline | wymagana | genom referencyjny FASTA |
| `--read-length` | simulate, pipeline | 150 | dlugosc odczytu (bp) |
| `--coverage` | simulate, pipeline | 30 | docelowe pokrycie |
| `--seed` | simulate, pipeline | 42 | seed PRNG (REQ004) |
| `-i, --input` | assemble | wymagana | plik z odczytami |
| `-k, --kmer-length` | assemble, pipeline | 31 | dlugosc k-meru (eksperymenty: 21, REQ001); `--k`: ukryty alias `--kmer-length` |
| `--results-dir` | assemble, pipeline | `results` | katalog wynikow |
| `--analyze` | assemble, pipeline | wylaczona | zbiera cechy junctionow do `junctions.csv` |
| `--save-reads` | pipeline | wylaczona | zapisuje odczyty do `<results-dir>/reads.fasta` |
| `--gen-train-data` | pipeline | wylaczona | generuje CSV treningowy |
| `--train-data-dir` | pipeline | `data/training` | katalog CSV, wymaga `--gen-train-data` |
| `--resolver` | assemble, pipeline | `cut` | co robic w junctionie: `cut`, `maxcov`, `oracle` albo `model` (zob. Resolvery galezi, REQ047, REQ052); `--gen-train-data` tylko z `cut` (REQ048) |
| `--reference` | assemble | brak | genom referencyjny FASTA, uzywany tylko przez `--resolver oracle`; bez niego `oracle` konczy sie bledem (REQ048) |
| `--model` | assemble, pipeline | `models/mv1_group_a_farthest.onnx` | plik ONNX dla `--resolver model`, sciezka wzgledem katalogu roboczego; brak pliku albo build bez `ml` konczy sie bledem (REQ053) |
| `--min-margin` | assemble, pipeline | 0 | prog pewnosci `--resolver model`: przy marginesie miedzy najwyzsza a druga ocena ponizej progu resolver tnie; 0 = bez progu, liczba ujemna jest odrzucana (REQ054) |

Przyklad z eksperymentow:

```
./target/release/dna-assembler pipeline --reference genomes/cerevisiae.fna \
  --kmer-length 21 --coverage 100 --gen-train-data --results-dir results/cerevisiae_k21
```

## Uklad src/

| Sciezka | Odpowiedzialnosc |
|---|---|
| `src/main.rs` | CLI (clap): `simulate`, `assemble`, `pipeline` |
| `src/lib.rs` | eksport publicznego API crate |
| `src/core/kmer/encoding.rs` | `DnaKey`: 2-bitowe kodowanie k-merow i (k-1)-merow |
| `src/core/graph/` | `DeBruijnGraph` (`debruijn.rs`), `DeBruijnNode`, `DeBruijnEdge` |
| `src/core/contig.rs` | `Contig`, `ContigStats` (w tym N50) |
| `src/pipeline/simulator/` | trait `ReadSimulator`, `RandomReadSimulator` |
| `src/pipeline/assembler/` | trait `Assembler`, `SimpleAssembler` |
| `src/pipeline/analysis/` | trait `JunctionAnalyzer`, `JunctionContext`, `MlDataCollector` |
| `src/pipeline/resolver.rs` | trait `BranchResolver`, `CutResolver`, `MaxCoverageResolver`, `OracleResolver` |
| `src/pipeline/model_resolver.rs` | tylko z feature `ml`: `ModelScorer` (wczytanie ONNX przez tract, kodowanie one-hot, ocena batcha galezi), `ModelResolver`, liczniki `ModelStats` |
| `src/pipeline/junction_features.rs` | cechy junctionu wspolne dla generatora i resolverow: filtr pokrycia i sekwencje galezi (`covered_branches`, `extract_branch_sequence`), `total_reads` i `cov_ratio_max` (`CoverageSummary`), `upstream_repeat_len` |
| `src/pipeline/training_data/` | `TrainingDataGenerator` (`generator.rs`), etykiety (`ground_truth.rs`) |
| `src/infra/config/` | `SimulatorConfig`, `AssemblerConfig` (buildery) |
| `src/infra/io/` | `FastaReader`, `FastaWriter`, `reader_for_path` |
| `tests/cli_pipeline.rs` | testy end-to-end komendy `pipeline` |

## Algorytmy

### Kodowanie k-merow

- Kazda zasada to 2 bity: A=00, C=01, G=10, T=11 (`src/core/kmer/encoding.rs`).
- `DnaKey` trzyma do 64 zasad w dwoch `u64` i dlugosc `NonZeroU8`, razem 24 bajty.
- Ten sam typ sluzy jako `KmerKey` (krawedz) i `NodeId` (wezel).
- `prefix_node` i `suffix_node` daja wezly poczatkowy i koncowy krawedzi.
- Limit: k <= 64; dluzsza sekwencja konczy sie panikiem w `DnaKey::encode`.

### Budowa grafu de Bruijna

- `DeBruijnGraph::build` przesuwa okno k po kazdym odczycie (`src/core/graph/debruijn.rs`).
- Wezly to (k-1)-mery, krawedzie to k-mery; oba w `HashMap`.
- Nowy k-mer tworzy krawedz z pokryciem 1, powtorzony zwieksza `coverage` o 1.
- Wezel ma tablice `out_edges[4]` i `in_edges[4]` indeksowane zasada A/C/G/T, wiec stopien wynosi najwyzej 4.
- Odczyty krotsze niz k i okna z zasada spoza ACGT (np. N albo kod IUPAC) sa pomijane; k < 2 to blad.
- (k-1)-mer stojacy w odczycie tuz przed zasada spoza ACGT, jesli jest wezlem grafu, dostaje flage `unknown_successor`: jedna z jego kontynuacji jest nieznana, bo jej k-mer pominieto (REQ050).

### Przejscie grafu i ciecie kontigow

- `DeBruijnGraph::traverse`, wywolywane przez `SimpleAssembler`.
- Przejscie 1 startuje najpierw ze zrodel (in-degree 0), potem oproznia kolejke junctionow (nizej), a dopiero potem startuje z punktow zbiegu (in-degree >= 2), ktorych krawedzi zaden kontig jeszcze nie przeszedl, oprozniajac kolejke po kazdym. Powtorzenie, do ktorego prowadzi jakakolwiek sciezka, jest wiec przechodzone z flanka w kontekscie, a nie zaczynane w punkcie zbiegu (REQ049). Z kazdego startu kontig idzie kazda nieodwiedzona krawedzia wychodzaca.
- Kontig konczy sie, gdy nastepny wezel ma out-degree 0 (martwy koniec), krawedz byla juz odwiedzona (cykl), wezel ma flage `unknown_successor` albo ma out-degree >= 2 (junction) i resolver zdecyduje o cieciu.
- Wezel z `unknown_successor` zawsze tnie kontig, bez wolania analizatora i resolvera; nie jest junctionem w sensie REQ024 i nie daje wiersza CSV. Trafia do kolejki junctionow, wiec jego znane krawedzie startuja od niego. Bez tego kontig w kopii powtorzenia, po ktorej stoi kod IUPAC, przechodzilby w ogon innej kopii (REQ050).
- Na wezle z out-degree >= 2 najpierw wywolywany jest `JunctionAnalyzer::analyze` (z grafem i sekwencja kontigu do tego miejsca), potem `BranchResolver::choose`. Wybrana galaz przedluza kontig; `None` go tnie. Z `CutResolver` (domyslny `--resolver cut`) kazdy junction tnie kontig, jak w klasycznym asemblerze.
- Kazdy junction, do ktorego dotarl kontig, trafia do kolejki FIFO, takze gdy resolver wybral galaz. Po przejsciu 1 kazdy junction z kolejki startuje po jednym kontigu na kazda nieodwiedzona krawedz wychodzaca, w kolejnosci zasad A, C, G, T; galaz wybrana przez resolver jest juz odwiedzona i zostaje pominieta, wiec zadna krawedz nie trafia do dwoch kontigow. Junctiony napotkane przy tym trafiaja na koniec kolejki. Dzieki temu kazda niewybrana galaz jest przechodzona od pierwszej krawedzi i zaczyna sie (k-1)-merem junctionu (REQ046).
- Przejscie 2 bierze krawedzie jeszcze nieodwiedzone, czyli czyste cykle; junctiony uciete w przejsciu 2 obsluguje ta sama kolejka.
- Starty w kazdej grupie (zrodla, punkty zbiegu, krawedzie przejscia 2) sa sortowane wedlug klucza (wezla albo k-meru), nie brane w kolejnosci `HashMap`, wiec te same odczyty daja te same kontigi w tej samej kolejnosci (REQ019).
- Kontigi trafiaja do `contigs.fasta` (linie po 60 znakow, naglowek z `len`, `avg_cov`, `edges`).

### Resolvery galezi

Resolver (`src/pipeline/resolver.rs`) dostaje graf, wezel junctionu i sekwencje kontigu do tego miejsca i zwraca indeks zasady wybranej galezi albo `None`. Wszystkie resolvery biora pod uwage tylko galezie z pokryciem >= `min_branch_coverage` = 2, jak generator danych; gdy po filtrze zostaja mniej niz 2 galezie, tna (REQ024, REQ047).

| `--resolver` | Typ | Decyzja |
|---|---|---|
| `cut` | `CutResolver` | zawsze tnie; baseline i jedyny tryb dla `--gen-train-data` |
| `maxcov` | `MaxCoverageResolver` | galaz o najwyzszym pokryciu; przy remisie na maksimum tnie |
| `oracle` | `OracleResolver` | galaz z etykiety `find_ground_truth` dla ostatnich 100 nt kontigu, jak w danych treningowych; przy `Ambiguous` i `NotFound` tnie. Wymaga referencji. |
| `model` | `ModelResolver` | galaz z najwyzsza ocena modelu mv1 z pliku ONNX (`--model`); przy remisie pierwsza w kolejnosci A, C, G, T. Wymaga builda z `--features ml`. |

`ModelResolver` (REQ052) widzi to samo, co generator zapisuje do CSV dla danego junctionu: ostatnie `context_len` = 100 nt kontigu i galezie po filtrze pokrycia, kazda do `branch_len` = 100 nt (`covered_branches`). Kodowanie jest takie jak w `JunctionDataset`: wiersze A, C, G, T, sekwencja wyrownana do lewej, zera po prawej do dlugosci okna modelu, zasada spoza ACGT to kolumna zer. Dlugosci okien (dla obecnego modelu kontekst 150, galaz 100) resolver czyta z grafu ONNX przy wczytaniu, a model z inna dlugoscia galezi niz `branch_len` jest odrzucany. Kontekst ma wiec zawsze co najmniej 50 kolumn zer, tak jak w treningu. Wszystkie galezie junctionu sa oceniane w jednym batchu. Na koniec przejscia resolver wypisuje liczniki: liczbe decyzji i roznych junctionow (junction z in-degree >= 2 jest osiagany raz na kazda wchodzaca sciezke), srednia liczbe kandydatow, wywolania z mniej niz 2 kandydatami (ciete), decyzje rozne od `maxcov` na tych samych kandydatach, remisy `maxcov` i laczny czas inferencji. Zgodnosc z PyTorch sprawdzaja testy na zlotych wejsciach z `tests/fixtures/mv1_golden.json`: maksymalna roznica ocen tract i PyTorch to 2,2e-5 (test `golden_scores_match_pytorch`), wybor galezi jest ten sam we wszystkich przypadkach. Roznica 3,2e-5 w README dotyczy ONNX Runtime i PyTorch (`ml/training/golden.py`).

Prog pewnosci (`--min-margin X`, REQ054): margines to roznica miedzy najwyzsza a druga ocena modelu wsrod kandydatow (surowe `score`, te same co w argmax). Gdy margines jest mniejszy od X, resolver tnie, jak przy mniej niz 2 kandydatach; remis (margines 0) jest ciety przy kazdym X > 0. X = 0 (domyslnie) nigdy nie tnie i daje wynik identyczny co do bajtu jak bez opcji (sprawdzone md5 `contigs.fasta` na GCF_002587005.1). Linia `Model:` w logu podaje dodatkowo prog i liczbe decyzji ucietych przez prog (`min margin X: cut N`) oraz kwantyle 10/25/50/75/90% marginesow wszystkich decyzji. Licznik `differs from maxcov` porownuje argmax modelu z `maxcov` przed sprawdzeniem progu. Liczba decyzji nie zalezy od progu, bo resolver jest pytany po kazdym przejsciu krawedzi wchodzacej do junctionu, a kazda krawedz trafia do dokladnie jednego kontigu niezaleznie od ciec (REQ047); prog zmienia tylko, ile decyzji konczy sie cieciem. W ocenie kontigow (10 genomow, 4 progi) liczba decyzji w kazdym z 40 przebiegow z progiem jest rowna liczbie przy X = 0.

Wyrocznia to gorna granica dla resolvera, ktory widzi ten sam kontekst co model. Przy `--gen-train-data` dozwolony jest tylko `cut`, bo przy laczeniu konteksty bylyby dluzsze niz w danych treningowych (REQ048).

Na H. pylori (k=21, 100x, seed 42): `cut` 1082 kontigi i N50 7957 bp, `maxcov` 569 i 14 504 bp, `oracle` 561 i 16 322 bp. Kontigi, ktore nie sa podciagiem referencji (przyblizona miara chimer): `cut` 0, `maxcov` 89 (901 840 bp), `oracle` 0. Wyzsze N50 `maxcov` idzie wiec w parze z wieloma blednymi polaczeniami; pelna ocene (NGA50, misasemblacje) daje QUAST.

Na genomie testowym grupy A GCF_002587005.1 (E. coli, 5,08 Mb, k=21, 100x, seed 42): `cut` 1902 kontigi i N50 13 998 bp, `model` 885 kontigow i N50 26 783 bp. Model podjal 1136 decyzji w 925 junctionach (srednio 2,06 kandydata); w 558 decyzjach wybral inna galaz niz `maxcov`, a w 24 `maxcov` mial remis. Inferencja zajela ok. 1,5 s, a caly przebieg ok. 2,5 min w obu trybach (przewaza budowa grafu); pamiec szczytowa ok. 4,1 GB w obu trybach. Poprawnosci polaczen te liczby nie mierza; to zadanie oceny QUAST.

### N50

- `ContigStats::compute` w `src/core/contig.rs`.
- Dlugosci sortowane malejaco, sumowane do osiagniecia polowy sumy dlugosci (dzielenie calkowite).
- N50 to dlugosc kontigu, na ktorym suma przekracza lub osiaga te polowe.
- Wypisywane na stdout razem z liczba, suma, min/max dlugosci i srednim pokryciem.

### Wykrywanie junctionow

- Asembler wywoluje analizator na kazdym wezle z out-degree >= 2.
- Generator pomija galezie z pokryciem krawedzi < `min_branch_coverage` = 2 (sekwencja i pokrycie `NA`) (REQ024).
- Jesli zostaja mniej niz 2 galezie, wiersz nie jest zapisywany (REQ024).
- `DeBruijnGraph::junction_count` liczy wezly z out-degree > 1, bez filtra pokrycia; z niego korzysta blad z REQ027.

### Etykietowanie z referencji

- `find_ground_truth` w `src/pipeline/training_data/ground_truth.rs` (REQ003).
- Szuka kontekstu (do 100 nt) w referencji na nici prostej i jego reverse complement.
- Dla wystapienia na nici prostej bierze zasade po kontekscie; dla RC dopelnienie zasady przed wystapieniem.
- Wystapienia z zasada spoza dostepnych galezi sa pomijane.
- Wynik: Known (jedna galaz), Ambiguous (rozne galezie), NotFound (brak wystapien lub zadne nie wskazuje dostepnej galezi).
- Wyszukiwanie jest liniowym skanem calej referencji (`find_all_occurrences`).

### Generator danych treningowych

- `TrainingDataGenerator` implementuje `JunctionAnalyzer` i zapisuje CSV strumieniowo przez `BufWriter`.
- Jeden wiersz na junction, 21 kolumn (REQ002); opis kolumn w REQ002, szczegoly formatu w [data.md](data.md).
- `context_seq`: ostatnie do 100 nt kontigu, wlacznie z wezlem junctionu (REQ025).
- Galaz: do 100 nt, krocej na martwym koncu lub wezle z out-degree != 1 (REQ025).
- `cov_ratio_max` = max pokrycie / suma pokryc galezi po filtrze; `total_reads` = ta suma.
- `repeat_len`: kroki wstecz do wezla z in-degree >= 2 lub zrodla, limit 300 (`upstream_repeat_len` w `junction_features.rs`).
- `junction_id` to licznik wszystkich wywolan, takze odrzuconych przez filtr, wiec ma luki.

## Decyzje projektowe

| Decyzja | Powod | REQ / plik |
|---|---|---|
| Pokrycie galezi >= 2 | Galezie ponizej progu traktowane jako prawdopodobny szum (komentarz w kodzie). | REQ024, `junction_features.rs` |
| Szukanie kontekstu takze jako RC | Zeby etykietowac junctiony pokryte tylko przez nic komplementarna (komentarz w kodzie). | REQ003, `ground_truth.rs` |
| Sklejanie rekordow FASTA bez separatora | Uproszczenie; wplyw tylko na granicach rekordow w genomach wielorekordowych (np. S. cerevisiae, 17 sekwencji); odczyty przechodzace przez granice sa sztuczne; zmiana wymagalaby nowych danych. | REQ029, `main.rs` (`load_reference`) |
| Uproszczony symulator (bez bledow, jedna nic, stala dlugosc) | Etap 1 bez modelu bledow; reszta odlozona (komentarz w kodzie). | REQ023, `random.rs` |
| Galaz konczy sie na nastepnym junctionie | Zeby wycieta sekwencja byla jednoznaczna (komentarz w kodzie). | REQ025, `junction_features.rs` |
| `DnaKey` zamiast `String` | Brak alokacji na stercie, `Option<DnaKey>` bez narzutu (komentarz w kodzie). | `encoding.rs` |
| Tablica `[Option<KmerKey>; 4]` w wezle | Brak alokacji, dostep O(1) po zasadzie (komentarz w kodzie). | `node.rs` |
| CSV w `data/training/` niezaleznie od `--results-dir` | Zeby CSV z wielu genomow zbieraly sie w jednym miejscu. | `main.rs` (`cmd_pipeline`) |
| Brak korekcji grafu (usuwania slabych krawedzi, scalania krotkich sciezek) | Krotkie kontigi miedzy bliskimi junctionami to miejsca, ktore model ma rozstrzygac; daje to wiecej kontigow niz w asemblerach z korekcja (porownanie z dnaasm w raporcie single-organism). | `debruijn.rs` (`traverse`) |
| k = 21 w eksperymentach | Wybor autora; k = 31 i 30x to domyslne wartosci CLI; wartosci nie byly porownywane. | REQ001 |

## Znane ograniczenia

- CSV w `data/training/` powstaly, zanim przejscie stalo sie deterministyczne (REQ019); wtedy kolejnosc, `contig_id` i zbior zapisanych junctionow zmienialy sie miedzy uruchomieniami.
- CSV w `data/training/` i wyniki w raportach powstaly, zanim galezie za junctionem zaczely startowac od junctionu (REQ046). Wtedy galezie za junctionem z in-degree 1 obslugiwalo przejscie 2, kontig mogl zaczac sie w srodku galezi, a galaz rozpadala sie na kilka kontigow. Na H. pylori (k=21, 100x, seed 42) poprawka zmniejszyla liczbe kontigow z 4473 do 1361 i podniosla N50 z 4905 do 7911 bp; zbior junctionow i etykiet w CSV sie nie zmienil, zmienily sie konteksty i glebokosci czesci wierszy.
- CSV w `data/training/` powstaly tez przed REQ049, gdy punkt zbiegu mogl byc startem przed zrodlem prowadzacym do flanki; kontig zaczynal sie wtedy na powtorzeniu, a jego kontekst byl samym powtorzeniem (wiersze `ambiguous` z `repeat_len == depth`). Na H. pylori (k=21, 100x, seed 42) zmiana kolejnosci startow podniosla liczbe oznaczonych wierszy z 319 do 540 przy tych samych 653 wierszach (ambiguous z 334 do 113, konteksty < 100 nt z 422 do 305); kontigow `cut` jest 1071 zamiast 1361, N50 7957 zamiast 7911 bp.
- Punkt zbiegu, do ktorego nie prowadzi zadna sciezka ze zrodla ani z kolejki junctionow (np. powtorzenie w czystym cyklu), dalej jest startem, a kontekst jego junctionow to samo powtorzenie.
- CSV w `data/training/` powstaly tez przed REQ050: dla genomow z kodami IUPAC (np. H. pylori ma 42: K, M, N, R, S, W, Y) kontig w kopii powtorzenia, po ktorej stoi taki kod, przechodzil bez decyzji w ogon innej kopii. Na H. pylori (k=21, 100x, seed 42) dawalo to 2 chimery `cut` (784 bp) i 3 `oracle` (3 888 bp); po REQ050 nie ma zadnej, a CSV ma te same 653 wiersze (oznaczone 539 zamiast 540, ambiguous 114 zamiast 113, konteksty < 100 nt 306 zamiast 305). Genomy bez takich znakow (np. B. subtilis) daja identyczne pliki.
- Liczone jest tylko N50, bez NG50.
- Odczyty bez bledow sekwencjonowania, stala dlugosc (REQ023).
- Odczyty tylko z nici prostej; graf nie laczy k-meru z jego reverse complement (REQ023).
- Sklejone rekordy FASTA daja sztuczne k-mery na granicach (REQ029).
- k <= 64 (limit `DnaKey`).
- `ModelResolver` bez `--min-margin` przy >= 2 kandydatach zawsze wybiera galaz; prog jest jeden dla calego przebiegu (bez kalibracji ocen). Gdy wybrana galaz jest juz odwiedzona, kontig konczy sie jak przy cieciu.

## Mozliwe ulepszenia

- Poprawic sklejanie rekordow FASTA: osobne sekwencje lub separator (REQ029).

## Testy

| Gdzie | Co |
|---|---|
| `src/core/kmer/encoding.rs` | rozmiar `DnaKey`, kodowanie i dekodowanie, prefix/suffix |
| `src/infra/io/fasta.rs` | parser FASTA |
| `src/pipeline/simulator/random.rs` | symulator, w tym powtarzalnosc dla seeda (REQ004, REQ023) |
| `src/pipeline/training_data/ground_truth.rs` | Known, Ambiguous, NotFound, RC (REQ003) |
| `src/pipeline/training_data/generator.rs` | filtr pokrycia i okna kontekstu/galezi (REQ024, REQ025) |
| `src/pipeline/model_resolver.rs` | tylko z `--features ml`: kodowanie one-hot (dopelnienie, obciecie, zasady spoza ACGT), argmax z pierwszym maksimum, kodowanie zgodne kolumna po kolumnie z `tests/fixtures/mv1_golden.json`, okna modelu zgodne z plikiem, oceny tract zgodne z PyTorch w tolerancji z pliku (1e-4) i ten sam wybor galezi (REQ052), margines i ciecie ponizej `--min-margin` (REQ054) |
| `src/pipeline/resolver.rs` | `cut` nigdy nie laczy, `maxcov` wybiera wyzsze pokrycie, tnie przy remisie i ponizej progu pokrycia, `oracle` laczy powtorzenie z ogonem tej samej kopii (takze gdy punkt zbiegu sortuje sie przed zrodlem, REQ049) i tnie dla kontekstu w samym powtorzeniu (REQ047) |
| `src/core/graph/debruijn.rs` | determinizm przejscia (REQ019), galaz za junctionem jako jeden kontig (REQ046), punkty zbiegu po zrodlach (REQ049), brak przejscia przez zasade spoza ACGT do innej kopii powtorzenia (REQ050), kazda krawedz w dokladnie jednym kontigu i powtarzalnosc dla kazdego resolvera, z `--features ml` takze `model` (REQ047, REQ052) |
| `src/pipeline/junction_features.rs` | sekwencja galezi (dlugosc, martwy koniec, nastepny junction), filtr pokrycia w kolejnosci zasad, `total_reads` i `cov_ratio_max`, `repeat_len` do punktu zbiegu, zrodla i limitu (REQ024, REQ025) |
| `tests/cli_pipeline.rs` | `pipeline` end-to-end: kontigi, schemat CSV, k = 31, blad bez junctionow, identyczny wynik dwoch uruchomien (REQ001, REQ002, REQ019, REQ027); `maxcov` i `oracle` (z `--features ml` takze `model`) powtarzalne, bledy `--gen-train-data` z resolverem innym niz `cut` i `oracle` bez `--reference` (REQ047, REQ048); `--resolver model` bez feature `ml`, z brakujacym plikiem modelu i liczniki w logu (REQ053); `--min-margin` 0 bez ciec, bardzo duzy prog daje wynik `cut`, prog ujemny odrzucany (REQ054) |

Testy jednostkowe sa w modulach `#[cfg(test)]`. Uruchomienie: `cargo test` (wszystkie) lub `cargo test --test cli_pipeline` (tylko end-to-end).
