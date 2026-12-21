# Dane

Droga danych od symulacji odczytów do par dla modelu: CSV, etykiety, pary, podziały, grupy A/B, liczebności i metryki.

## Potok danych

1. Symulator losuje odczyty z referencji (REQ023), asembler buduje graf i przechodzi go (szczegóły: [assembler.md](assembler.md)).
2. Przy każdej decyzji w junctionie generator zapisuje jeden wiersz do `data/training/<genom>_training.csv` (REQ002).
3. `load_training_csv` (`ml/data/loader.py`) wczytuje plik lub katalog CSV i filtruje wiersze (REQ005).
4. `JunctionDataset` (`ml/data/dataset.py`) zamienia każdy junction na pary (poprawna, błędna gałąź) (REQ006).
5. `split_train_val` (`ml/data/splits.py`) dzieli wiersze na train i val; test to osobne genomy.

## CSV

Pliki CSV nie są w repozytorium (`data/training` jest w `.gitignore`); generuje je asembler ([ml.md](ml.md), sekcja "Uruchomienie"). Jeden wiersz na decyzję w junctionie, 21 kolumn (REQ002). Brak wartości to `NA`. Loader dodaje kolumnę `source_file` z nazwą pliku CSV, czyli genomu źródłowego; z niej korzysta podział `--split_by genome`.

| Kolumna | Znaczenie |
|---|---|
| `junction_id` | Licznik wywołań generatora w pliku; ma luki, bo liczy też junctiony odrzucone filtrem. |
| `contig_id` | Kontig, który doszedł do junctionu. |
| `depth_in_contig` | Liczba krawędzi przebytych w kontigu przed junctionem. |
| `out_degree`, `in_degree` | Stopnie węzła junctionu w grafie (przed filtrem pokrycia). |
| `node_seq` | (k-1)-mer węzła junctionu. |
| `context_seq` | Ostatnie do 100 nt kontigu, włącznie z `node_seq` (REQ025). |
| `branch_{A,C,G,T}_seq` | Do 100 nt gałęzi; `NA` gdy brak gałęzi lub pokrycie < 2 (REQ024, REQ025). |
| `branch_{A,C,G,T}_cov` | Pokrycie pierwszej krawędzi gałęzi. |
| `ground_truth` | `A`/`C`/`G`/`T`, `ambiguous` lub `NA` (REQ003). |
| `gt_ambiguous` | `true` tylko dla Ambiguous. |
| `cov_ratio_max` | Max pokrycie / suma pokryć gałęzi po filtrze. |
| `total_reads` | Suma pokryć gałęzi po filtrze. |
| `k` | k użyte w grafie. |
| `repeat_len` | Kroki wstecz do węzła z in-degree ≥ 2 lub źródła, limit 300. |

Stany etykiety (REQ003):

| Stan | `ground_truth` | `gt_ambiguous` | Kiedy |
|---|---|---|---|
| Known | A/C/G/T | false | wszystkie wystąpienia kontekstu wskazują tę samą gałąź |
| Ambiguous | ambiguous | true | wystąpienia wskazują różne gałęzie |
| NotFound | NA | false | brak wystąpień albo żadne nie wskazuje dostępnej gałęzi |

Co trafia do CSV i do treningu:

- Do CSV: junctiony z co najmniej 2 gałęziami o pokryciu ≥ 2 (REQ024), wszystkie trzy stany.
- Do treningu wiersze z etykietą (labeled): tylko Known, po filtrach loadera (REQ005).
- W `cerevisiae_training.csv`: 10 840 wierszy, 3 965 labeled po filtrach. Ten plik i wszystkie liczby z niego w tym dokumencie pochodzą z CSV wygenerowanego przed REQ046, REQ049 i REQ050 ([assembler.md](assembler.md), sekcja "Znane ograniczenia").

## Kontekst: skąd i jak długi

- `context_seq` pochodzi z kontigu zbudowanego przy przejściu grafu: to sekwencja z `extract_contig` (`src/core/graph/debruijn.rs`), od węzła startowego kontigu do junctionu.
- Kontekst pochodzi z grafu, nie z referencji, więc nie ma wycieku etykiety do wejścia.
- Generator obcina ją do ostatnich `context_len` = 100 nt (`record_junction` w `generator.rs`); krótsza zostaje cała.
- Z `--resolver cut` kontig kończy się w każdym rozgałęzieniu; z `oracle` dopiero przy etykiecie `Ambiguous` albo `NotFound`, więc konteksty są dłuższe (REQ048).
- Kontekst nie sięga więc przed start kontigu. Najkrótszy możliwy to k nt ((k-1)-mer startowy i jedna krawędź), dla k=21 to 21 nt.
- Długość kontekstu jest zmienna. Krótszy kontekst ma trzy przyczyny:
  - zamierzona: kontig zaczyna się po wcześniejszym rozgałęzieniu, bo graf nie wie, którędy się tam doszło;
  - artefakt w CSV z `data/training/` (wygenerowanych przed REQ046): kontig zaczynał się w środku gałęzi przez przejście 2; asembler z REQ046 startuje gałąź od rozgałęzienia ([assembler.md](assembler.md), sekcja "Znane ograniczenia");
  - artefakt w CSV z `data/training/` (wygenerowanych przed REQ049): kontig zaczynał się w punkcie zbiegu powtórzenia, zamiast przejść przez powtórzenie od sekwencji poprzedzającej powtórzenie, więc część wierszy ma kontekst z samego powtórzenia i etykietę `ambiguous`.
- Loader odrzuca konteksty krótsze niż `min_context_len` = 10 (REQ005); przy k=21 ten próg nigdy nie działa.
- `JunctionDataset` bierze ostatnie `context_len` zasad; kodowanie one-hot i wyrównanie opisuje [model-mv1.md](model-mv1.md), Kodowanie wejścia.

## Pary

- Junction z n gałęziami (po filtrze pokrycia) daje n-1 par: poprawna gałąź kontra każda błędna (`_build_pairs`).
- W `cerevisiae_training.csv` labeled: 4 284 junctiony z 2 gałęziami, 358 z 3, 64 z 4 (przed filtrem długości).
- Pozycja poprawnej gałęzi (`branch_a` lub `branch_b`) to funkcja sha256 z `pair_seed`, `junction_id` i indeksu błędnej gałęzi (`_position_swapped`, REQ006).
- Trening używa `pair_seed` = `--seed`, ewaluacja `pair_seed` = 0 (REQ006).
- Pomijane są wiersze bez etykiety A/C/G/T, bez sekwencji poprawnej gałęzi albo bez żadnej błędnej.
- `--augment`: każda para daje 4 próbki (oryginał, zamiana pozycji, RC, RC z zamianą; REQ007), tylko w treningu.
- Loader przesuwa `junction_id` o 1 000 000 na plik, żeby ID były unikalne w katalogu wielu genomów.

## Podziały

Train/val (`--split_by`, `ml/data/splits.py`):

| Tryb | Jak dzieli | Uwagi |
|---|---|---|
| `row` (domyślny) | Stratyfikowany po `ground_truth` podział wierszy (`split_dataset`). | Zawyża val (REQ022). |
| `node_seq` | Grupy wierszy z tym samym `node_seq` w całości w train albo val. | |
| `genome` | Grupy po `source_file`, czyli po genomie. | |

- Dlaczego `row` zawyża: ten sam węzeł może być w kilku wierszach, gdy kontigi z różnych ścieżek kończą się na tym samym junctionie. W cerevisiae 2 824 z 3 965 labeled wierszy (71%) dzieli `node_seq` i sekwencje gałęzi z innym wierszem (REQ022).
- Test zero-shot: osobne genomy (katalogi `*_test`), niewidziane w treningu, więc podział wierszy ich nie dotyczy.

## Genomy referencyjne

Pojedyncze genomy (S. cerevisiae i eksperymenty z [assembler.md](assembler.md)) nie są w repozytorium. Trzeba je pobrać z NCBI jako nieskompresowany FASTA do `genomes/`; nazwa pliku wyznacza nazwę CSV (`data/training/<nazwa>_training.csv`). Genomy grup A i B pobierają skrypty z `experiments/hpc/` (sekcja "Grupy A i B").

| Plik | Organizm | Sekwencje RefSeq |
|---|---|---|
| `genomes/cerevisiae.fna` | *S. cerevisiae* S288C | 17: NC_001133.9, NC_001134.8, NC_001135.5, NC_001136.10, NC_001137.3, NC_001138.5, NC_001139.9, NC_001140.6, NC_001141.2, NC_001142.9, NC_001143.9, NC_001144.5, NC_001145.3, NC_001146.8, NC_001147.6, NC_001148.4, NC_001224.1 |
| `genomes/ecoli.fna` | *E. coli* K-12 MG1655 | NC_000913.3 |
| `genomes/bsubtilis.fna` | *B. subtilis* 168 | NC_000964.3 |
| `genomes/hpylori.fna` | *H. pylori* 26695 | NC_000915.1 |
| `genomes/mtuberculosis.fna` | *M. tuberculosis* H37Rv | NC_000962.3 |

Pobranie przez E-utilities, np. E. coli:

```
curl -s -o genomes/ecoli.fna "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000913.3&rettype=fasta"
```

Dla S. cerevisiae w `id` podaje się 17 akcesji z tabeli po przecinku; wynik to jeden plik wielorekordowy.

## Grupy A i B

| | Grupa A | Grupa B |
|---|---|---|
| Źródło | RefSeq E. coli, Complete Genome, 4-6 Mbp | RefSeq bakterie, Complete Genome, 10 rodzajów Enterobacteriaceae, 2-8 Mbp |
| Kandydaci | 200 losowanych (ziarno 42) | do 20 na rodzaj (ziarno `42_<rodzaj>`) |
| Skrypt | `groupA_download_and_mash.sh` | `groupB_filter_and_sample.sh`, `groupB_download_and_mash.sh` |
| Katalog | `experiments/hpc/data/genomes_ecoli/` | `experiments/hpc/data/genomes_enterobacteriaceae/` |

Kroki (`select_split.py`):

1. Mash: szkice `-k 21 -s 10000`, macierz odległości (`distance_matrix_triangle.txt`).
2. Usunięcie prawie identycznych genomów: genom odrzucany, gdy odległość do już zachowanego < 0,0005 (REQ021); lista w `output/dropped_near_duplicates.txt` (A: 17, B: 15).
3. Pula: 100 genomów losowanych z zachowanych (ziarno 42). `select_split.py` jej nie zapisuje; pula z faktycznego przebiegu jest w `full_pool_100.txt` i z niej czytają `tasks/gen_group_{a,b}.sh`.
4. farthest: 10 genomów o największej minimalnej odległości do reszty puli.
5. random: 10 losowych genomów (ziarno `--seed` + 1).
6. Reszta to train: `train_90_for_<wariant>_split.txt`; listy rozłączne i razem dają pulę (REQ012).

- Argumenty faktycznego wywołania `select_split.py` nie zostały zapisane; zakładamy wartości domyślne (`--pool-size 100`, `--dedup-threshold 0.0005`, `--n-test 10`, `--seed 42`), zgodne z raportem, ale tego nie potwierdzono (REQ021).
- `organize_splits.sh` (A) i `organize_splits_B.sh` (B) tworzą z list symlinki w `data/training/group_{a,b}/{farthest,random}_{train,test}/` (REQ017). Podziały nie są losowane od nowa.

## Liczebności testu

| Zbiór | Genomy | Wiersze CSV | Oceniane junctiony |
|---|---|---|---|
| A farthest | 10 | 19 523 | 6 345 |
| A random | 10 | 17 583 | 6 016 |
| B farthest | 10 | 10 875 | 4 709 |
| B random | 10 | 14 698 | 6 725 |

Oceniane junctiony to suma `n_junctions` z `experiments/hpc/results/eval_group_*/*.json`, równa sumie `usable` w `experiments/hpc/results/baseline_results.json` (labeled po filtrach). Wiersze CSV to `total_rows` z tego samego pliku. Oba pliki są w repozytorium. Te same liczby podają [reports/transfer-a-b.md](reports/transfer-a-b.md) i [reports/model-tuning.md](reports/model-tuning.md) (sekcja 10.1).

## Metryki

- `pair_acc`: odsetek poprawnie sklasyfikowanych par (REQ020).
- `junction_acc`: junction poprawny tylko gdy wszystkie jego pary są poprawne, grupowanie po `junction_id` (REQ020). Przy 2 gałęziach obie metryki są równe.
- Ważenie: wynik zero-shot modelu to `junction_acc` ważona `n_junctions`, czyli pula junctionów (`collect_results.py`).
- Średnia po organizmach liczy każdy genom testowy z tą samą wagą; tak podaje baseline tabela 4.1 raportu transferu.
- Baseline max-coverage (`experiments/hpc/baseline_max_coverage.py`, REQ011): gałąź o najwyższym `branch_X_cov`, remis według kolejności A, C, G, T; te same filtry co loader (10 i 5).

| Zbiór | Baseline (średnia po organizmach) | Baseline (pula) |
|---|---|---|
| S. cerevisiae | - | 57,7% |
| A farthest | 56,33% | 56,33% |
| A random | 56,89% | 56,93% |
| B farthest | 55,44% | 56,02% |
| B random | 54,98% | 54,05% |

Źródła: [reports/single-organism.md](reports/single-organism.md), [reports/model-tuning.md](reports/model-tuning.md) (sekcja 10.1); pula A farthest policzona z `baseline_results.json`.

## Ograniczenia danych

- Rozkład długości kontekstu w cerevisiae i wpływ długości okna na wynik są w [reports/single-organism.md](reports/single-organism.md), sekcje 4.2 i 4.3; dłuższe okno nie zmieniało wyraźnie wyniku mv1 w eksperymentach z jednym organizmem, a w konfiguracjach ze strojenia (zawsze `--context_len 150`) tego nie testowano.
- Kontekst ma zmienną długość (zob. sekcja o kontekście). W cerevisiae 2 291 z 3 965 labeled wierszy (58%) ma `context_seq` < 100 nt; liczba łączy wszystkie przyczyny, a udział kontigów startujących w środku gałęzi nie był mierzony. Dla danych A/B udział krótkich kontekstów nie był liczony.
- Przy domyślnym kodowaniu i krótkim kontekście junction nie leży na stałej pozycji tensora, a przy `--context_len 150` (eksperymenty A/B) co najmniej 50 pozycji to dopełnienie zerami ([model-mv1.md](model-mv1.md), Kodowanie wejścia; [reports/transfer-a-b.md](reports/transfer-a-b.md), 7.2).
- Ten sam węzeł w wielu wierszach, często z różnymi etykietami (REQ022).
- CSV użyte w raportach do v0.2.0 powstały przy niedeterministycznym przejściu grafu; przejście jest już deterministyczne (REQ019). Ponowne wygenerowanie obecnym kodem daje inne pliki i inną liczbę oznaczonych wierszy (H. pylori: 319 oznaczonych wierszy przed REQ049, 540 po nim i 539 po REQ050; [assembler.md](assembler.md), Znane ograniczenia), więc CSV traktujemy jako ustalone artefakty.
- CSV użyte w raportach do v0.2.0 powstały, gdy rekordy wielorekordowych FASTA były sklejane bez separatora, więc mają sztuczne junctiony na granicach rekordów. Asembler wstawia `N` między rekordy (REQ029); z separatorem powstały CSV v0.3.0 w `data/training/oracle/` i `data/training/cut/` (`resolver_data_gen_array.sh`, [experiments/hpc/README.md](../experiments/hpc/README.md), sekcja "Generacja CSV").
- Odczyty bez błędów i z jednej nici (REQ023).
- Genomów FASTA grupy A nie da się pobrać na świeżym klonie po akcesjach z `full_pool_100.txt`: żaden skrypt nie pobiera ich z listy, a `groupA_download_and_mash.sh` losuje kandydatów z lokalnego `assembly_summary.txt`, którego nie ma w repo (md5 pliku z faktycznego przebiegu: [experiments/hpc/README.md](../experiments/hpc/README.md)). Grupę B pobiera `groupB_download_and_mash.sh` z `sampled_pool.tsv` w repo.
