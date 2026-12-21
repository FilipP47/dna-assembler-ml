# Słownik pojęć

Pojęcia używane w kodzie, REQ i raportach, z odsyłaczem do źródła. Identyfikatory REQ są w `reqs/req/`.

## Asemblacja

| Pojęcie | Znaczenie | Źródło |
|---|---|---|
| odczyt (read) | Fragment referencji o stałej długości (domyślnie 150 bp), bez błędów, z nici prostej. | REQ023, `src/pipeline/simulator/random.rs` |
| pokrycie | Dwa znaczenia. Pokrycie docelowe: średnia liczba odczytów na zasadę referencji, flaga `--coverage` (np. 30x, 100x). Pokrycie krawędzi: liczba wystąpień k-meru w odczytach. | REQ023, `src/core/graph/debruijn.rs` |
| ziarno | Ziarno odczytów: `--seed` asemblera (symulator). Ziarno treningu: `--seed` w `main.py` (trening, podział train/val, pozycje A/B). | REQ004, REQ028 |
| kontig | Ciągła sekwencja z przejścia grafu. Startuje w źródle (in-degree 0), w rozgałęzieniu z kolejki (REQ046), w punkcie zbiegu (REQ049) albo na krawędzi czystego cyklu (przejście 2). Kończy się na martwym końcu, w cyklu, w węźle z `unknown_successor` (REQ050) albo w rozgałęzieniu, w którym resolver tnie, także takim, które nie jest junctionem (REQ047). | `src/core/graph/debruijn.rs`, `src/core/contig.rs` |
| k-mer | Podciąg długości k; każdy k-mer z odczytu to krawędź grafu. Eksperymenty używają k=21. | `src/core/kmer/encoding.rs`, REQ001 |
| graf de Bruijna | Graf, w którym węzły to (k-1)-mery, a krawędzie k-mery z licznikiem pokrycia. | `src/core/graph/debruijn.rs` |
| rozgałęzienie | Węzeł z out-degree ≥ 2. Przejście grafu pyta w nim resolver, chyba że węzeł ma `unknown_successor`. Rozgałęzienie, które nie jest junctionem, zawsze tnie kontig. | REQ047, `src/core/graph/debruijn.rs` |
| junction | Rozgałęzienie z co najmniej 2 gałęziami o pokryciu ≥ 2. Tylko w nim resolver może przedłużyć kontig; z `--gen-train-data` każda decyzja w nim daje jeden wiersz CSV. W raportach także: węzeł rozejścia, skrzyżowanie. | REQ002, REQ024 |
| punkt zbiegu | Węzeł z in-degree ≥ 2. Po źródłach i kolejce rozgałęzień startuje kontig z każdej swojej krawędzi wychodzącej, której żaden kontig jeszcze nie przeszedł. | REQ049, `src/core/graph/debruijn.rs` |
| unknown_successor | Flaga węzła, którego (k-1)-mer stoi w odczycie tuż przed zasadą spoza ACGT (np. N albo kod IUPAC). Taki węzeł zawsze tnie kontig, bez analizatora i resolvera. | REQ050, `src/core/graph/debruijn.rs` |
| gałąź | Krawędź wychodząca z junctionu, nazwana zasadą A/C/G/T; w CSV do 100 nt, do martwego końca lub następnego węzła z out-degree ≠ 1. | REQ025, `src/pipeline/junction_features.rs` |
| kontekst (context_seq) | Ostatnie do 100 nt kontigu przed junctionem, włącznie z węzłem junctionu. | REQ025 |
| repeat_len | Liczba kroków wstecz od junctionu do węzła z in-degree ≥ 2 lub źródła (limit 300), czyli długość wspólnego powtórzenia przed junctionem. Nie jest wejściem modelu. | `junction_features.rs` (`upstream_repeat_len`), REQ008 |
| reverse complement (RC) | Sekwencja drugiej nici DNA: komplementarna i czytana od końca. Graf nie łączy k-meru z jego RC, a etykietowanie nie szuka kontekstu jako RC (REQ003, REQ023). | REQ003, REQ023 |
| N50 | Długość kontigu, przy której kontigi co najmniej tej długości dają połowę sumy długości; próg to `total_length / 2` z dzieleniem całkowitoliczbowym. | `src/core/contig.rs` |
| NG50 | Jak N50, ale względem długości genomu referencyjnego. Kod liczy tylko N50; NG50 liczy QUAST. | [reports/single-organism.md](reports/single-organism.md) |

## Resolvery i ocena kontigów

| Pojęcie | Znaczenie | Źródło |
|---|---|---|
| resolver | Strategia wyboru w rozgałęzieniu: zwraca gałąź, która przedłuża kontig, albo cięcie. Tryby `--resolver`: `cut` (zawsze tnie, domyślny), `maxcov` (gałąź o najwyższym pokryciu; przy remisie tnie), `oracle` (gałąź z etykiety z referencji; odniesienie dla poprawności połączeń, nie górna granica N50 ani NGA50), `model` (gałąź z najwyższą oceną modelu mv1). | REQ047, REQ052, `src/pipeline/resolver.rs`, `src/pipeline/model_resolver.rs` |
| margines, `--min-margin` | Margines to różnica między najwyższą a drugą oceną modelu wśród kandydatów w junctionie. Przy marginesie mniejszym od `--min-margin` resolver `model` tnie; domyślna wartość 0 nie tnie nigdy. | REQ054 |
| log decyzji, `--decision-log` | Plik TSV z wierszem na każdą decyzję `--resolver model` albo `oracle`: kandydaci, oceny i margines modelu, wybór i etykieta z referencji dla tego samego kontekstu. Z `--cut-inside-repeat` także cięcia regułą (`chosen` = `repeat`). | REQ055, `src/pipeline/decision_log.rs` |
| cięcie wewnątrz powtórzenia, `--cut-inside-repeat` | Cięcie w junctionie, gdy w oknie kontekstu żaden węzeł poza pierwszym nie jest punktem zbiegu, a okno nie zaczyna się w źródle; tylko z `--resolver model` albo `maxcov`. | REQ056, `src/pipeline/resolver.rs` |
| ONNX | Format pliku z grafem obliczeń i wagami modelu. `main.py export` zapisuje mv1 jako ONNX z wejściami `context` i `branch` i wyjściem `score`. | REQ051, `ml/training/export.py` |
| tract | Biblioteka Rust `tract-onnx` do inferencji modeli ONNX; opcjonalna zależność włączana feature `ml`. | REQ053, `Cargo.toml` |
| QUAST | Zewnętrzny program do oceny kontigów względem referencji; liczy NGA50, błędy złożenia i GF. Uruchamia go `experiments/eval_contigs.py`. | [scripts.md](scripts.md) |
| NGA50 | NG50 liczone z bloków kontigów dopasowanych do referencji: QUAST dzieli kontig w miejscu błędu złożenia. | QUAST |
| błąd złożenia (misassembly) | Miejsce w kontigu, w którym sąsiednie fragmenty dopasowują się do referencji w odległości ponad 1 kb, na przeciwnych niciach albo na różnych sekwencjach (definicja QUAST). | QUAST |
| GF | Genome fraction: odsetek zasad referencji pokrytych dopasowanymi kontigami. | QUAST |

## Etykiety

| Pojęcie | Znaczenie | Źródło |
|---|---|---|
| ground truth | Poprawna gałąź: zasada po kontekście w referencji, szukanym tylko na nici prostej. | REQ003, `src/pipeline/training_data/ground_truth.rs` |
| Known | Wszystkie wystąpienia kontekstu wskazują tę samą gałąź; `ground_truth` = A/C/G/T. | REQ003 |
| Ambiguous | Wystąpienia wskazują różne gałęzie; `ground_truth = ambiguous`, `gt_ambiguous = true`. | REQ003 |
| NotFound | Kontekstu nie ma w referencji albo żadne wystąpienie nie prowadzi do dostępnej gałęzi; `ground_truth = NA`. | REQ003 |
| labeled / ambiguous | Labeled to junction Known (używany w treningu); ambiguous to Ambiguous. NotFound też jest pomijany przy `only_labeled`. | REQ005, `ml/data/loader.py` |

## Model i dane w Pythonie

| Pojęcie | Znaczenie | Źródło |
|---|---|---|
| para | Próbka (poprawna gałąź, błędna gałąź) z tym samym kontekstem; junction z n gałęziami daje n-1 par. | REQ006, `ml/data/dataset.py` |
| zamiana A/B | Pozycja poprawnej gałęzi w parze (branch_a lub branch_b) zależy od hasha `pair_seed`, `junction_id` i indeksu błędnej gałęzi. | REQ006 |
| RC (augmentacja) | Wariant pary z każdą sekwencją odwróconą komplementarnie osobno; nie jest to widok junctionu z drugiej nici. | REQ007 |
| augmentacja | `--augment`: każda para daje 4 próbki (oryginał, zamiana pozycji, RC, RC z zamianą); tylko w treningu. | REQ007, `ml/data/dataset.py` |
| cov_feat | Wektor 6 cech pokrycia wiersza (`cov_ratio_max`, `log1p(total_reads)/10`, `log1p(branch_X_cov)/10` dla A/C/G/T); pusty przy `--no_cov`. | `ml/data/dataset.py` (`coverage_features`), REQ008 |
| cov_ratio_max | Pokrycie najsilniejszej gałęzi podzielone przez sumę pokryć gałęzi junctionu. | `junction_features.rs` (`CoverageSummary`), REQ002 |
| baseline max-coverage | Wybór gałęzi o najwyższym pokryciu; przy remisie pierwsza w kolejności A, C, G, T. Resolver `maxcov` przy remisie tnie. | REQ011, `experiments/hpc/baseline_max_coverage.py`, `src/pipeline/resolver.rs` |
| pair_acc | Odsetek poprawnie sklasyfikowanych par. | REQ020, `ml/training/metrics.py` |
| junction accuracy (`junction_acc`) | Odsetek junctionów, w których wszystkie pary są poprawne; główna metryka. Gdy model ocenia każdą gałąź niezależnie (każdy tryb poza `--cov_mode pair`) i nie ma remisów ocen, to samo co: poprawna gałąź ma najwyższą ocenę. | REQ020, `ml/training/metrics.py` |
| wejścia wzorcowe (golden) | Stałe przypadki junctionów z kodowaniem wejść modelu i ocenami PyTorch, zapisane przez `training/golden.py` w `tests/fixtures/mv1_golden.json`; testy porównują z nimi oceny tract (Rust) i ONNX Runtime (Python). | REQ051, `ml/training/golden.py` |

## Eksperymenty

| Pojęcie | Znaczenie | Źródło |
|---|---|---|
| zero-shot | Ewaluacja na genomach, których nie było w treningu, bez dostrajania. | `experiments/hpc/tasks/eval_zero_shot.sh` |
| solo | Model trenowany i walidowany na jednym odłożonym genomie (5 ziaren, 20% walidacji wewnętrznej), jako punkt odniesienia. | `experiments/hpc/tasks/train_solo.sh` |
| grupa A | Pula 100 genomów E. coli; w każdym podziale (farthest, random) 90 treningowych i 10 testowych. | REQ012, `experiments/hpc/data/genomes_ecoli/` |
| grupa B | Pula 100 genomów z rodziny Enterobacteriaceae; w każdym podziale (farthest, random) 90 treningowych i 10 testowych. | REQ012, `experiments/hpc/data/genomes_enterobacteriaceae/` |
| farthest / random | Wybór 10 genomów testowych: o największej minimalnej odległości Mash do reszty puli albo losowo. | `experiments/hpc/data/genomes_ecoli/select_split.py` |
| odległość Mash | Szacunek odległości między genomami z MinHash k-merów (narzędzie Mash). | REQ021, REQ045 |
| dedup | Usunięcie z puli genomów o odległości Mash < 0,0005 do już zachowanego, przed losowaniem puli. | REQ021 |
| ctrl / no_rc / noaug | Konfiguracje strojenia: pełna augmentacja; augmentacja bez RC (`--no_rc`); bez `--augment`. | REQ043, `experiments/hpc/tuning_sets.tsv` |
| out-of-fold | Predykcja dla junctionu z modelu, który nie widział go w treningu (k-fold CV); każdy labeled junction dostaje jedną taką predykcję. | `ml/experiments/cov_ratio_analysis.py` |
| oracle / router | Router wybiera per junction model albo heurystykę max-coverage; oracle to router idealny, czyli górna granica takiego łączenia. To pojęcie analizy, inne niż `--resolver oracle`. | `ml/experiments/cov_ratio_analysis.py` |
| read threading | Wykorzystanie całych odczytów przechodzących przez powtórzenie do wyboru kontynuacji; graf de Bruijna tej informacji nie zachowuje. Nie zaimplementowane. | - |
