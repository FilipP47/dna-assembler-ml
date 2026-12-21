# Asembler (Rust)

Opis programu `dna-assembler` (pakiet w Rust): uruchamianie, układ `src/`, algorytmy, decyzje i ograniczenia.

## Rola programu

Asembler symuluje odczyty z genomu referencyjnego, buduje z nich graf de Bruijna i składa kontigi, idąc po grafie. W każdym rozgałęzieniu (węźle z out-degree ≥ 2) resolver gałęzi wybiera gałąź albo tnie kontig. Tylko w junctionie, czyli rozgałęzieniu z co najmniej 2 gałęziami o pokryciu ≥ 2 (REQ024), resolver może przedłużyć kontig. Domyślny `--resolver cut` zawsze tnie, a `maxcov`, `oracle` i `model` mogą przedłużyć kontig ([Resolvery gałęzi](#resolvery-gałęzi)). W trybie `cut` albo `oracle` asembler może zapisać przy każdej decyzji w junctionie wiersz danych treningowych z etykietą wyznaczoną z referencji.

## Uruchamianie z linii poleceń

Program ma trzy podkomendy: `simulate` losuje odczyty, `assemble` składa kontigi z gotowych odczytów, a `pipeline` robi oba kroki naraz; flagi podaje się po nazwie podkomendy. Binarka: `target/release/dna-assembler` (`cargo build --release`), definicja w `src/main.rs`. `--resolver model` wymaga builda z feature `ml` (`cargo build --release --features ml`), który dodaje silnik inferencji ONNX `tract-onnx`; domyślny build go nie zawiera (REQ053).

| Podkomenda | Co robi | Wyjście |
|---|---|---|
| `simulate` | Losuje odczyty z referencji. | plik FASTA (`--output`, domyślnie `reads.fasta`) |
| `assemble` | Wczytuje odczyty (`.fa`, `.fasta`, `.fna`), buduje graf, zapisuje kontigi. | `<results-dir>/contigs.fasta`, z `--analyze` także `junctions.csv` |
| `pipeline` | `simulate` i `assemble` w jednym kroku, opcjonalnie dane treningowe. | `<results-dir>/contigs.fasta`, z `--analyze` także `junctions.csv`, CSV w `<train-data-dir>/<genom>_training.csv` |

Flagi i wartości domyślne:

| Flaga | Komendy | Domyślnie | Opis |
|---|---|---|---|
| `-r, --reference` | simulate, pipeline, assemble | wymagana w simulate i pipeline; w assemble brak | genom referencyjny FASTA; w `assemble` używany tylko przez `--resolver oracle` i `--decision-log`, bez niego oba kończą się błędem (REQ048, REQ055) |
| `--read-length` | simulate, pipeline | 150 | długość odczytu w bp |
| `--coverage` | simulate, pipeline | 30 | docelowe pokrycie jako krotność (30 = 30x) |
| `--seed` | simulate, pipeline | 42 | ziarno generatora liczb pseudolosowych (REQ004) |
| `-o, --output` | simulate | `reads.fasta` | plik FASTA z odczytami |
| `-i, --input` | assemble | wymagana | plik z odczytami |
| `-k, --kmer-length` | assemble, pipeline | 31 | długość k-meru, 2..64 (eksperymenty: 21, REQ001); `--k`: ukryty alias `--kmer-length` |
| `--results-dir` | assemble, pipeline | `results` | katalog wyników |
| `--analyze` | assemble, pipeline | wyłączona | zapisuje cechy każdego rozgałęzienia, w którym wołany jest analizator (także tych, które nie są junctionami w sensie REQ024), do `<results-dir>/junctions.csv`; kolumny: `depth`, `out_degree`, `in_degree`, `cov_A`…`cov_T`, `cov_ratio`, `reads` (suma pokryć gałęzi, nie liczba odczytów); flagi `sequence_context` i `local_graph` w `AnalysisOptions` nie są jeszcze wypełniane |
| `--save-reads` | pipeline | wyłączona | zapisuje odczyty do `<results-dir>/reads.fasta` |
| `--gen-train-data` | pipeline | wyłączona | generuje CSV treningowy, wiersz na każdą decyzję w junctionie; tylko z `--resolver cut` albo `oracle` (REQ048) |
| `--train-data-dir` | pipeline | `data/training` | katalog CSV, wymaga `--gen-train-data` |
| `--resolver` | assemble, pipeline | `cut` | co robić w rozgałęzieniu: `cut`, `maxcov`, `oracle` albo `model` ([Resolvery gałęzi](#resolvery-gałęzi), REQ047, REQ052); `--gen-train-data` tylko z `cut` albo `oracle` (REQ048) |
| `--model` | assemble, pipeline | `models/mv1_group_a_farthest.onnx` | plik ONNX dla `--resolver model`, ścieżka względem katalogu roboczego; brak pliku albo build bez `ml` kończy się błędem (REQ053) |
| `--min-margin` | assemble, pipeline | 0 | próg pewności `--resolver model` ([Próg pewności](#próg-pewności---min-margin)); liczba ujemna jest odrzucana (REQ054) |
| `--cut-inside-repeat` | assemble, pipeline | wyłączona | cięcie, gdy kontekst decyzji leży w całości w powtórzeniu; tylko z `--resolver model` albo `maxcov` ([Cięcie wewnątrz powtórzenia](#cięcie-wewnątrz-powtórzenia---cut-inside-repeat), REQ056) |
| `--decision-log` | assemble, pipeline | wyłączona | TSV decyzji `--resolver model` albo `oracle` z etykietą z referencji ([Log decyzji](#log-decyzji---decision-log), REQ055) |

Przykład z eksperymentów:

```
./target/release/dna-assembler pipeline --reference genomes/cerevisiae.fna \
  --kmer-length 21 --coverage 100 --gen-train-data --results-dir results/cerevisiae_k21
```

## Układ src/

| Ścieżka | Odpowiedzialność |
|---|---|
| `src/main.rs` | CLI (clap): `simulate`, `assemble`, `pipeline` |
| `src/lib.rs` | eksport publicznego API pakietu |
| `src/core/kmer/encoding.rs` | `DnaKey`: 2-bitowe kodowanie k-merów i (k-1)-merów |
| `src/core/graph/` | `DeBruijnGraph` (`debruijn.rs`), `DeBruijnNode`, `DeBruijnEdge` |
| `src/core/contig.rs` | `Contig`, `ContigStats` (w tym N50) |
| `src/pipeline/simulator/` | trait `ReadSimulator`, `RandomReadSimulator` |
| `src/pipeline/assembler/` | trait `Assembler`, `SimpleAssembler` |
| `src/pipeline/analysis/` | trait `JunctionAnalyzer`, `JunctionContext`, `MlDataCollector` |
| `src/pipeline/resolver.rs` | trait `BranchResolver`, `CutResolver`, `MaxCoverageResolver`, `OracleResolver`, liczniki `OracleStats` |
| `src/pipeline/decision_log.rs` | `DecisionLog`: TSV decyzji `model` i `oracle` z etykietą z referencji (`--decision-log`) |
| `src/pipeline/model_resolver.rs` | tylko z feature `ml`: `ModelScorer` (wczytanie ONNX przez tract, kodowanie one-hot, ocena partii gałęzi), `ModelResolver`, liczniki `ModelStats` |
| `src/pipeline/junction_features.rs` | cechy junctionu wspólne dla generatora i resolverów: filtr pokrycia i sekwencje gałęzi (`covered_branches`, `extract_branch_sequence`), `total_reads` i `cov_ratio_max` (`CoverageSummary`), `upstream_repeat_len` |
| `src/pipeline/training_data/` | `TrainingDataGenerator` (`generator.rs`), etykiety (`ground_truth.rs`) |
| `src/infra/config/` | `SimulatorConfig`, `AssemblerConfig` (buildery) |
| `src/infra/io/` | `FastaReader`, `FastaWriter`, `reader_for_path` |
| `tests/cli_pipeline.rs` | testy end-to-end podkomend `pipeline` i `assemble` |

## Algorytmy

### Kodowanie k-merów

- Każda zasada to 2 bity: A=00, C=01, G=10, T=11 (`src/core/kmer/encoding.rs`).
- `DnaKey` trzyma do 64 zasad w dwóch `u64` i długość `NonZeroU8`, razem 24 bajty.
- Ten sam typ służy jako `KmerKey` (krawędź) i `NodeId` (węzeł).
- `prefix_node` i `suffix_node` dają węzły początkowy i końcowy krawędzi.
- Limit: k ≤ 64; dłuższa sekwencja kończy się przerwaniem programu w `DnaKey::encode`.

### Budowa grafu de Bruijna

- `DeBruijnGraph::build` przesuwa okno k po każdym odczycie (`src/core/graph/debruijn.rs`).
- Węzły to (k-1)-mery, krawędzie to k-mery; oba w `HashMap`.
- Nowy k-mer tworzy krawędź z pokryciem 1, powtórzony zwiększa `coverage` o 1.
- Węzeł ma tablice `out_edges[4]` i `in_edges[4]` indeksowane zasadą A/C/G/T, więc stopień wynosi najwyżej 4.
- Odczyty krótsze niż k i okna z zasadą spoza ACGT (np. N albo kod IUPAC) są pomijane; k spoza zakresu 2..64 to błąd (REQ001).
- (k-1)-mer stojący w odczycie tuż przed zasadą spoza ACGT, jeśli jest węzłem grafu, dostaje flagę `unknown_successor`: jedna z jego kontynuacji jest nieznana, bo jej k-mer pominięto (REQ050).

### Przejście grafu i cięcie kontigów

`DeBruijnGraph::traverse`, wywoływane przez `SimpleAssembler`. Punkt zbiegu to węzeł z in-degree ≥ 2. Z każdego startu kontig idzie każdą nieodwiedzoną krawędzią wychodzącą, w kolejności zasad A, C, G, T.

Przejście 1:

1. Starty ze źródeł (węzłów z in-degree 0).
2. Opróżnienie kolejki rozgałęzień (niżej).
3. Starty z punktów zbiegu, w kolejności klucza: z każdego punktu zbiegu startuje kontig z każdej krawędzi wychodzącej, której żaden kontig jeszcze nie przeszedł (`extract_from_node`); po każdym punkcie zbiegu kolejka jest opróżniana. Kontig, który dochodzi do powtórzenia ze źródła albo z rozgałęzienia z kolejki, zaczyna się przed powtórzeniem. Kontekst junctionu na końcu powtórzenia zawiera więc sekwencję poprzedzającą powtórzenie, a nie samo powtórzenie, o ile powtórzenie jest krótsze niż 100 nt kontekstu. Krawędź wychodząca z punktu zbiegu jest startem tylko wtedy, gdy nie przeszedł jej żaden taki kontig (REQ049).

Przejście 2:

1. Starty z krawędzi, których nie przeszedł żaden kontig, czyli z czystych cykli.
2. Po każdym kontigu kolejka rozgałęzień jest opróżniana.

Kolejka rozgałęzień (REQ046):

- Każde rozgałęzienie i każdy węzeł z `unknown_successor`, do którego dotarł kontig, trafia do kolejki FIFO, także gdy resolver wybrał gałąź.
- Węzeł z kolejki startuje po jednym kontigu na każdą nieodwiedzoną krawędź wychodzącą. Gałąź wybrana przez resolver jest już odwiedzona i zostaje pominięta, więc żadna krawędź nie trafia do dwóch kontigów.
- Rozgałęzienia napotkane przy opróżnianiu trafiają na koniec kolejki.
- Każda niewybrana gałąź jest więc przechodzona od pierwszej krawędzi i zaczyna się (k-1)-merem rozgałęzienia.

Starty w każdej grupie (źródła, punkty zbiegu, krawędzie przejścia 2) są sortowane według klucza (węzła albo k-meru), a nie brane w kolejności `HashMap`. Te same odczyty dają więc te same kontigi w tej samej kolejności (REQ019).

Kontigi trafiają do `contigs.fasta` (linie po 60 znaków, nagłówek z `len`, `avg_cov`, `edges`).

#### Kiedy kontig się kończy

Przed każdą krawędzią asembler sprawdza cykl: jeśli krawędź była już odwiedzona, kontig się kończy. Po przejściu krawędzi sprawdza następny węzeł, kolejno:

1. `unknown_successor`: następny węzeł ma tę flagę. Kontig jest zawsze cięty, bez wołania analizatora i resolvera; węzeł nie jest junctionem w sensie REQ024 i nie daje wiersza CSV. Bez tego kontig w kopii powtórzenia, po której stoi kod IUPAC, przechodziłby w ogon innej kopii (REQ050).
2. Martwy koniec: następny węzeł ma out-degree 0.
3. Rozgałęzienie: następny węzeł ma out-degree ≥ 2. Najpierw wywoływany jest `JunctionAnalyzer::analyze` (z grafem i sekwencją kontigu do tego miejsca), potem `BranchResolver::choose`. `None` tnie kontig, a wybrana gałąź go przedłuża. Resolver tnie zawsze, gdy rozgałęzienie nie jest junctionem; `CutResolver` (domyślny `--resolver cut`) tnie w każdym rozgałęzieniu, jak klasyczny asembler.

Gdy wybrana gałąź jest już odwiedzona, kontig kończy się na sprawdzeniu cyklu.

### Resolvery gałęzi

Resolver (`src/pipeline/resolver.rs`) dostaje graf, węzeł rozgałęzienia i sekwencję kontigu do tego miejsca. Zwraca indeks zasady wybranej gałęzi albo `None`. Wszystkie resolvery biorą pod uwagę tylko gałęzie z pokryciem ≥ `min_branch_coverage` = 2, jak generator danych; gdy po filtrze zostają mniej niż 2 gałęzie, tną (REQ024, REQ047).

| `--resolver` | Typ | Decyzja |
|---|---|---|
| `cut` | `CutResolver` | zawsze tnie; baseline |
| `maxcov` | `MaxCoverageResolver` | gałąź o najwyższym pokryciu; przy remisie na maksimum tnie |
| `oracle` | `OracleResolver` | gałąź z etykiety `find_ground_truth` dla ostatnich 100 nt kontigu, jak w danych treningowych; przy `Ambiguous` i `NotFound` tnie. Wymaga referencji. |
| `model` | `ModelResolver` | gałąź z najwyższą oceną modelu mv1 z pliku ONNX (`--model`); przy remisie pierwsza w kolejności A, C, G, T. Wymaga builda z `--features ml`. |

`oracle` wybiera gałąź poprawną według referencji dla tego samego kontekstu, który widzi model. Jest odniesieniem dla poprawności połączeń, ale nie ograniczeniem górnym dla N50 ani NGA50. `--gen-train-data` działa z `cut` i `oracle` (REQ048). `oracle` przedłuża kontig w junctionie z etykietą Known i tnie przy `Ambiguous` i `NotFound`, więc konteksty w CSV są dłuższe niż z `cut`; wiersz CSV to nadal jedna decyzja, bo analizator działa przed resolverem. Z `maxcov` i `model` CSV zależałby od ich błędów, więc ta kombinacja kończy się błędem.

#### ModelResolver

`ModelResolver` (REQ052):

- Wejście: to samo, co generator zapisuje do CSV dla danego junctionu. Kontekst to ostatnie `context_len` = 100 nt kontigu. Gałęzie to te po filtrze pokrycia, każda do `branch_len` = 100 nt (`covered_branches`).
- Kodowanie: jak w `JunctionDataset`. Wiersze A, C, G, T; sekwencja wyrównana do lewej, zera po prawej do długości okna modelu; zasada spoza ACGT to kolumna zer.
- Długości okien: resolver czyta je z grafu ONNX przy wczytaniu (dla obecnego modelu kontekst 100, gałąź 100). Model z inną długością gałęzi niż `branch_len` jest odrzucany.
- Ocena: wszystkie gałęzie junctionu są oceniane w jednej partii.
- Liczniki w logu (linia `Model:` na koniec przejścia):
  - liczba decyzji i różnych junctionów; junction z in-degree ≥ 2 jest osiągany raz na każdą wchodzącą ścieżkę;
  - średnia liczba kandydatów;
  - wywołania z mniej niż 2 kandydatami (cięte);
  - decyzje różne od `maxcov` na tych samych kandydatach i remisy `maxcov`;
  - łączny czas inferencji.
- Zgodność z PyTorch sprawdzają testy na wejściach wzorcowych z `tests/fixtures/mv1_golden.json` ([ml.md](ml.md), sekcja "Model w repozytorium").

#### Próg pewności (`--min-margin`)

`--min-margin X` (REQ054):

- Margines to różnica między najwyższą a drugą oceną modelu wśród kandydatów (surowe `score`, te same co w argmax).
- Gdy margines jest mniejszy od X, resolver tnie, jak przy mniej niż 2 kandydatach.
- Remis (margines 0) jest cięty przy każdym X > 0.
- X = 0 to wartość domyślna, więc przebieg bez opcji to przebieg z X = 0; taki próg nigdy nie tnie (test `tests/cli_pipeline.rs::model_min_margin_cuts_low_margin_decisions`: przy `--min-margin 0` log podaje `min margin 0: cut 0`).
- Linia `Model:` w logu podaje dodatkowo próg, liczbę decyzji uciętych przez próg (`min margin X: cut N`) i kwantyle 10/25/50/75/90% marginesów wszystkich decyzji. Progi użyte w ocenie kontigów wydania v0.2.0 i ich pochodzenie: [reproduction.md](reproduction.md), sekcja "Pochodzenie progów marginesu".
- Licznik `differs from maxcov` porównuje argmax modelu z `maxcov` przed sprawdzeniem progu.
- Liczba decyzji nie zależy od progu. Resolver jest pytany po każdym przejściu krawędzi wchodzącej do junctionu, a każda krawędź trafia do dokładnie jednego kontigu niezależnie od cięć (REQ047). Próg zmienia tylko, ile decyzji kończy się cięciem.

#### Log decyzji (`--decision-log`)

`--decision-log <plik>` (REQ055) zapisuje decyzje `--resolver model` albo `oracle` do pliku TSV, po jednym wierszu na decyzję w junctionie (co najmniej 2 kandydaci po filtrze pokrycia). Junction z in-degree ≥ 2 może mieć kilka wierszy, po jednym na każde dotarcie. Log nie zmienia wyborów ani `contigs.fasta`.

- Wymagania: `--resolver model` albo `oracle`; w `assemble` także `--reference`, z której jest etykieta (w `pipeline` jest nią genom symulacji). Inaczej asembler kończy się błędem przed wczytaniem odczytów.
- Kolumny:
  - `resolver`, `node_seq` ((k-1)-mer rozgałęzienia), `contig_len` (długość kontigu do rozgałęzienia), `ctx_len` i `ctx_seq` (okno kontekstu, najwyżej `context_len` = 100 nt);
  - `n_cand`, `cands` (zasady kandydatów w kolejności A, C, G, T), `scores` (oceny modelu w kolejności `cands`) i `margin` (najwyższa minus druga ocena); dla `oracle` `NA`;
  - `chosen`: zasada wybranej gałęzi, `-` przy cięciu przez resolver (także przez `--min-margin`) albo `repeat` przy cięciu regułą `--cut-inside-repeat`; w wierszu `repeat` `scores` i `margin` to `NA`, bo resolver nie ocenił tej decyzji;
  - `label`: etykieta `find_ground_truth` dla tego samego okna i kandydatów, w zapisie kolumny `ground_truth` z CSV (`A`, `C`, `G`, `T`, `ambiguous`, `NA`).
- Log po przejściu: `Decision log: N rows -> <plik> (label Known a, chosen = label b; Ambiguous c; NotFound d)`, z `--cut-inside-repeat` z dopiskiem `; cut inside repeat r: Known e, Ambiguous f, NotFound g` przed nawiasem zamykającym; liczby `a`, `c`, `d` obejmują wtedy także wiersze `repeat`; dla `oracle` także linia `Oracle:` z licznikami `OracleStats` (decyzje, różne junctiony, Known, Ambiguous, NotFound, wywołania z mniej niż 2 kandydatami).
- Koszt: dla `model` każda decyzja to dodatkowe `find_ground_truth`, czyli liniowy skan referencji ([Etykietowanie z referencji](#etykietowanie-z-referencji)); `oracle` zapisuje etykietę, którą i tak wyznacza.

#### Cięcie wewnątrz powtórzenia (`--cut-inside-repeat`)

`--cut-inside-repeat` (REQ056) tnie kontig w junctionie, gdy okno kontekstu (ostatnie ≤ `context_len` = 100 nt, kończące się węzłem junctionu) leży w całości wewnątrz powtórzenia: żaden węzeł okna poza pierwszym nie jest punktem zbiegu (`context_inside_repeat` w `src/pipeline/resolver.rs`). Okno zaczynające się w źródle nie jest cięte. Reguła korzysta tylko z grafu.

- Powód: w takim oknie nie ma sekwencji sprzed powtórzenia, więc ten sam kontekst występuje w każdej kopii powtórzenia i nie wskazuje, z której kopii przyszedł kontig.
- Resolvery: tylko `model` i `maxcov`; `oracle` i tak tnie przy `Ambiguous`, a `cut` tnie zawsze. Z `--gen-train-data` flaga kończy się błędem.
- `CutInsideRepeat` opakowuje resolver; decyzja cięta regułą do niego nie trafia, więc nie ma jej w liczniku `Model:`.
- Linia `Cut inside repeat: N of M decisions` podaje liczbę cięć regułą i wszystkich decyzji w junctionach; z `--decision-log` dopisuje etykiety ciętych decyzji ` (label Known e, Ambiguous f, NotFound g)`.
- Z `--decision-log` każde cięcie regułą jest wierszem logu z `chosen` = `repeat` ([Log decyzji](#log-decyzji---decision-log)), więc log ma tyle wierszy, ile decyzji w linii `Model:` plus N.

### N50

- `ContigStats::compute` w `src/core/contig.rs`.
- Długości sortowane malejąco, sumowane do osiągnięcia połowy sumy długości (dzielenie całkowite).
- N50 to długość kontigu, na którym suma przekracza lub osiąga tę połowę.
- Wypisywane na stdout razem z liczbą, sumą, min/max długości i średnim pokryciem.

### Wykrywanie junctionów

- Asembler wywołuje analizator w każdym rozgałęzieniu poza węzłami z `unknown_successor`.
- Generator pomija gałęzie z pokryciem krawędzi < `min_branch_coverage` = 2 (sekwencja i pokrycie `NA`) (REQ024).
- Jeśli zostają mniej niż 2 gałęzie, rozgałęzienie nie jest junctionem i wiersz nie jest zapisywany (REQ024).
- `DeBruijnGraph::branching_node_count` liczy rozgałęzienia (węzły z out-degree ≥ 2), bez filtra pokrycia z REQ024; z niego korzysta błąd z REQ027.

### Etykietowanie z referencji

- `find_ground_truth` w `src/pipeline/training_data/ground_truth.rs` (REQ003).
- Szuka kontekstu (do 100 nt) w referencji tylko na nici prostej i bierze zasadę po każdym wystąpieniu.
- Wystąpienia z zasadą spoza dostępnych gałęzi są pomijane.
- Wynik: Known (jedna gałąź), Ambiguous (różne gałęzie), NotFound (brak wystąpień lub żadne nie wskazuje dostępnej gałęzi).
- Wyszukiwanie przegląda całą referencję (`find_all_occurrences`: kolejne `str::find`, także wystąpienia nakładające się).

### Generator danych treningowych

- `TrainingDataGenerator` implementuje `JunctionAnalyzer` i zapisuje CSV strumieniowo przez `BufWriter`.
- Jeden wiersz na decyzję w junctionie, 21 kolumn (REQ002); opis kolumn w REQ002, szczegóły formatu w [data.md](data.md).
- `context_seq`: ostatnie do 100 nt kontigu, włącznie z węzłem junctionu (REQ025).
- Gałąź: do 100 nt, krócej na martwym końcu lub węźle z out-degree ≠ 1 (REQ025).
- `cov_ratio_max` = max pokrycie / suma pokryć gałęzi po filtrze; `total_reads` = ta suma.
- `repeat_len`: kroki wstecz do węzła z in-degree ≥ 2 lub źródła, limit 300 (`upstream_repeat_len` w `junction_features.rs`).
- `junction_id` to licznik wszystkich wywołań, także odrzuconych przez filtr, więc ma luki.

## Decyzje projektowe

| Decyzja | Powód | REQ / plik |
|---|---|---|
| Pokrycie gałęzi ≥ 2 | Odrzuca gałęzie widziane w jednym odczycie; kod opisuje je jako prawdopodobny szum. | REQ024, `generator.rs` |
| Szukanie kontekstu tylko na nici prostej | Odczyty pochodzą tylko z nici prostej (REQ023), więc graf nie ma ścieżek z nici komplementarnej; wystąpienie reverse complement kontekstu nie odpowiada żadnej gałęzi, którą asembler może wybrać. | REQ003, `ground_truth.rs` |
| Gałąź kończy się na następnym węźle z out-degree ≠ 1 | Za takim węzłem nie ma jednej kontynuacji, więc dalsza sekwencja gałęzi nie byłaby jednoznaczna. | REQ025, `junction_features.rs` |
| `DnaKey` zamiast `String` | Do 64 zasad w 24 bajtach bez alokacji na stercie; `Option<DnaKey>` ma ten sam rozmiar dzięki `NonZeroU8`. | `encoding.rs` |
| Tablica `[Option<KmerKey>; 4]` w węźle | Bez alokacji na stercie; dostęp po indeksie zasady w O(1). | `node.rs` |
| CSV w `data/training/` niezależnie od `--results-dir` | CSV z wielu genomów trafiają do jednego katalogu, który czyta `ml/`. | `main.rs` (`TRAINING_DATA_DIR`) |
| Brak korekcji grafu (usuwania słabych krawędzi, scalania krótkich ścieżek) | Krótkie kontigi między bliskimi junctionami to miejsca, które model ma rozstrzygać; daje to więcej kontigów niż w asemblerach z korekcją (porównanie z dnaasm w raporcie single-organism). | `debruijn.rs` (`traverse`) |
| `N` między rekordami FASTA | Graf pomija okna z zasadą spoza ACGT, a kontekst z grafu ma tylko ACGT, więc żaden k-mer, kontekst etykiety ani wybór wyroczni nie przechodzi z jednego chromosomu albo plazmidu do następnego. Jeden plik referencji daje jedną sekwencję dla symulatora. | REQ029, `fasta.rs` (`join_records`) |
| k = 21 w eksperymentach | Przyjęte w eksperymentach, bez porównania z innymi wartościami; k = 31 i 30x to domyślne wartości CLI. | REQ001 |

Rekordy FASTA rozdzielone `N` i uproszczenia symulatora: [Znane ograniczenia](#znane-ograniczenia).

## Znane ograniczenia

CSV użyte w raportach do v0.2.0 i wyniki tych raportów powstały przed czterema zmianami przejścia grafu. Ponowne wygenerowanie CSV kodem z tymi zmianami daje inne pliki. CSV v0.3.0 w `data/training/oracle/` i `data/training/cut/` wygenerował kod ze wszystkimi czterema zmianami.

| Zmiana / REQ | Zachowanie kodu, który wygenerował CSV | Efekt zmiany na H. pylori (k=21, 100x, ziarno 42) |
|---|---|---|
| REQ019: deterministyczne przejście | Kolejność, `contig_id` i zbiór zapisanych junctionów zmieniały się między uruchomieniami. | brak pomiaru |
| REQ046: gałąź startuje od rozgałęzienia | Gałęzie za junctionem z in-degree 1 obsługiwało przejście 2; kontig mógł zacząć się w środku gałęzi, a gałąź rozpadała się na kilka kontigów. | kontigi 4473 → 1361, N50 4905 → 7911 bp; zbiór junctionów i etykiet w CSV bez zmian, zmieniły się konteksty i głębokości części wierszy |
| REQ049: punkty zbiegu po źródłach | Punkt zbiegu mógł być startem przed źródłem, z którego prowadzi ścieżka do powtórzenia; kontig zaczynał się wtedy na powtórzeniu, a kontekst był samym powtórzeniem (wiersze `ambiguous` z `repeat_len == depth`). | ten sam CSV 653 wierszy: oznaczone 319 → 540, ambiguous 334 → 113, konteksty < 100 nt 422 → 305; kontigi `cut` 1361 → 1071, N50 7911 → 7957 bp |
| REQ050: `unknown_successor` | W genomach z kodami IUPAC (H. pylori NC_000915.1 ma 42 pozycje z takim kodem w 40 ciągach: Y 10, N 8, R 7, S 5, W 5, K 4, M 3) kontig w kopii powtórzenia, po której stoi taki kod, przechodził bez decyzji w ogon innej kopii. | chimery: `cut` 2 (784 bp) → 0, `oracle` 3 (3 888 bp) → 0; CSV nadal 653 wiersze: oznaczone 540 → 539, ambiguous 113 → 114, konteksty < 100 nt 305 → 306; genomy bez takich znaków (np. B. subtilis) dają identyczne pliki |

Pozostałe ograniczenia:

- Punkt zbiegu, do którego nie prowadzi żadna ścieżka ze źródła ani z kolejki rozgałęzień (np. powtórzenie w czystym cyklu), dalej jest startem, a kontekst jego junctionów to samo powtórzenie.
- Liczone jest tylko N50, bez NG50.
- k ≤ 64 (limit `DnaKey`).
- `ModelResolver` bez `--min-margin` przy ≥ 2 kandydatach zawsze wybiera gałąź; próg jest jeden dla całego przebiegu (bez kalibracji ocen).
- `ModelResolver` koduje kontekst tylko z wyrównaniem do lewej, więc obsługuje tylko modele bez `--joint`; `main.py export` odrzuca model `--joint` (REQ051).
- CSV użyte w raportach do v0.2.0 i opisane tu przebiegi powstały, gdy rekordy FASTA były sklejane bez separatora, więc w genomach wielorekordowych (np. S. cerevisiae, 17 sekwencji) mają sztuczne k-mery na granicach rekordów. Asembler wstawia `N` między rekordy (REQ029), więc dla takich genomów daje inne odczyty, graf i CSV; tak powstały CSV v0.3.0 w `data/training/oracle/` i `data/training/cut/`.
- Uproszczenia symulatora (bez błędów, jedna nić, stała długość odczytu, REQ023): [overview.md](overview.md), sekcja "Założenia symulacji".

## Testy

- `src/core/kmer/encoding.rs`: rozmiar `DnaKey`, kodowanie i dekodowanie, prefix/suffix.
- `src/infra/io/fasta.rs`: parser FASTA, łączenie rekordów z `N` (REQ029).
- `src/pipeline/simulator/random.rs`: symulator, w tym powtarzalność dla ziarna (REQ004, REQ023).
- `src/pipeline/training_data/ground_truth.rs`: Known, Ambiguous, NotFound, brak szukania na nici komplementarnej (REQ003); `find_all_occurrences` zgodne z przeglądem wszystkich okien na losowych i brzegowych przypadkach.
- `src/pipeline/training_data/generator.rs`: filtr pokrycia i okna kontekstu/gałęzi (REQ024, REQ025).
- `src/pipeline/model_resolver.rs` (tylko z `--features ml`):
  - kodowanie one-hot: dopełnienie, obcięcie, zasady spoza ACGT;
  - argmax z pierwszym maksimum;
  - kodowanie zgodne kolumna po kolumnie z `tests/fixtures/mv1_golden.json`;
  - okna modelu zgodne z plikiem;
  - oceny tract zgodne z PyTorch w tolerancji z pliku i ten sam wybór gałęzi (REQ052);
  - margines i cięcie poniżej `--min-margin` (REQ054).
- `src/pipeline/resolver.rs`: `cut` nigdy nie łączy; `maxcov` wybiera wyższe pokrycie, tnie przy remisie i poniżej progu pokrycia; `oracle` łączy powtórzenie z ogonem tej samej kopii (także gdy punkt zbiegu sortuje się przed źródłem, REQ049) i tnie dla kontekstu w samym powtórzeniu (REQ047); liczniki `OracleStats` z logiem decyzji, log bez wpływu na kontigi (REQ055); reguła `context_inside_repeat` i `CutInsideRepeat` z wierszami `repeat` w logu (REQ056); żaden k-mer, etykieta ani wybór wyroczni nie przekracza granicy rekordów (REQ029).
- `src/pipeline/decision_log.rs`: wiersze TSV z etykietą, oceną, marginesem i wyborem, wiersze `repeat` i ich liczniki; błąd dla nieistniejącego katalogu (REQ055, REQ056).
- `src/core/graph/debruijn.rs`: determinizm przejścia (REQ019), gałąź za junctionem jako jeden kontig (REQ046), punkty zbiegu po źródłach (REQ049), brak przejścia przez zasadę spoza ACGT do innej kopii powtórzenia (REQ050), każda krawędź w dokładnie jednym kontigu i powtarzalność dla każdego resolvera, z `--features ml` także `model` (REQ047, REQ052).
- `src/pipeline/junction_features.rs`: sekwencja gałęzi (długość, martwy koniec, następny junction), filtr pokrycia w kolejności zasad, `total_reads` i `cov_ratio_max`, `repeat_len` do punktu zbiegu, źródła i limitu (REQ024, REQ025).
- `tests/cli_pipeline.rs`:
  - `pipeline`: kontigi, schemat CSV, k = 31, `--kmer-length`, `--k` i `-k` z tym samym wynikiem, błąd bez rozgałęzień, identyczny wynik dwóch uruchomień (REQ001, REQ002, REQ019, REQ027);
  - `maxcov` i `oracle` (z `--features ml` także `model`) powtarzalne; `--gen-train-data` z `oracle` (te same kontigi co bez flagi, tyle wierszy co z `cut`) i błąd z `maxcov` i `model`; `oracle` bez `--reference`; `-r` to `--reference` we wszystkich podkomendach (REQ047, REQ048);
  - `--resolver model` bez feature `ml`, z brakującym plikiem modelu i liczniki w logu (REQ053);
  - `--min-margin` 0 bez cięć, bardzo duży próg daje wynik `cut`, próg ujemny odrzucany (REQ054);
  - `--decision-log`: ten sam `contigs.fasta` z logiem i bez, wiersz na decyzję, błąd z `cut`, `maxcov` i bez `--reference` (REQ055);
  - `--cut-inside-repeat`: błąd z `cut` i `oracle`, linia `Cut inside repeat`, z `--features ml` wiersze `repeat` w logu `model` (REQ056);
  - FASTA z dwoma rekordami: długość z separatorem, liczba odczytów, kontigi w jednym rekordzie (REQ029).

Testy jednostkowe są w modułach `#[cfg(test)]`. Uruchomienie: `cargo test` (wszystkie) lub `cargo test --test cli_pipeline` (tylko end-to-end).
