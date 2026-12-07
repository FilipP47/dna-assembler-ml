# Dane

Droga danych od symulacji odczytow do par dla modelu: CSV, etykiety, pary, podzialy, grupy A/B, liczebnosci i metryki.

## Potok w skrocie

1. Symulator losuje odczyty z referencji (REQ023), asembler buduje graf i przechodzi go (szczegoly: [assembler.md](assembler.md)).
2. Przy kazdym junctionie generator zapisuje jeden wiersz do `data/training/<genom>_training.csv` (REQ002).
3. `load_training_csv` (`ml/data/loader.py`) wczytuje plik lub katalog CSV i filtruje wiersze (REQ005).
4. `JunctionDataset` (`ml/data/dataset.py`) zamienia kazdy junction na pary (poprawna, bledna galaz) (REQ006).
5. `split_train_val` (`ml/data/splits.py`) dzieli wiersze na train i val; test to osobne genomy.

## CSV

Jeden wiersz na junction, 21 kolumn (REQ002). Brak wartosci to `NA`.

| Kolumna | Znaczenie |
|---|---|
| `junction_id` | Licznik wywolan generatora w pliku; ma luki, bo liczy tez junctiony odrzucone filtrem. |
| `contig_id` | Kontig, ktory doszedl do junctionu. |
| `depth_in_contig` | Liczba krawedzi przebytych w kontigu przed junctionem. |
| `out_degree`, `in_degree` | Stopnie wezla junctionu w grafie (przed filtrem pokrycia). |
| `node_seq` | (k-1)-mer wezla junctionu. |
| `context_seq` | Ostatnie do 100 nt kontigu, wlacznie z `node_seq` (REQ025). |
| `branch_{A,C,G,T}_seq` | Do 100 nt galezi; `NA` gdy brak galezi lub pokrycie < 2 (REQ024, REQ025). |
| `branch_{A,C,G,T}_cov` | Pokrycie pierwszej krawedzi galezi. |
| `ground_truth` | `A`/`C`/`G`/`T`, `ambiguous` lub `NA` (REQ003). |
| `gt_ambiguous` | `true` tylko dla Ambiguous. |
| `cov_ratio_max` | Max pokrycie / suma pokryc galezi po filtrze. |
| `total_reads` | Suma pokryc galezi po filtrze. |
| `k` | k uzyte w grafie. |
| `repeat_len` | Kroki wstecz do wezla z in-degree >= 2 lub zrodla, limit 300. |

Stany etykiety (REQ003):

| Stan | `ground_truth` | `gt_ambiguous` | Kiedy |
|---|---|---|---|
| Known | A/C/G/T | false | wszystkie wystapienia kontekstu wskazuja te sama galaz |
| Ambiguous | ambiguous | true | wystapienia wskazuja rozne galezie |
| NotFound | NA | false | brak wystapien albo zadne nie wskazuje dostepnej galezi |

Co trafia do CSV i do treningu:

- Do CSV: junctiony z co najmniej 2 galeziami o pokryciu >= 2 (REQ024), wszystkie trzy stany.
- Do treningu (labeled): tylko Known, po filtrach loadera (REQ005).
- W `cerevisiae_training.csv`: 10 840 wierszy, 3 965 labeled po filtrach.

## Kontekst: skad i jak dlugi

- `context_seq` pochodzi z kontigu zbudowanego przy przejsciu grafu: to sekwencja z `extract_contig` (`src/core/graph/debruijn.rs`), od wezla startowego kontigu do junctionu.
- Kontekst pochodzi z grafu, nie z referencji, wiec nie ma wycieku etykiety do wejscia.
- Generator obcina ja do ostatnich `context_len` = 100 nt (`record_junction` w `generator.rs`); krotsza zostaje cala.
- Kontekst nie siega wiec przed start kontigu. Najkrotszy mozliwy to k nt ((k-1)-mer startowy i jedna krawedz), dla k=21 to 21 nt.
- Dlugosc kontekstu jest zmienna. Krotszy kontekst ma dwie przyczyny:
  - kontig zaczyna sie po wczesniejszym skrzyzowaniu; to zamierzone, bo graf nie wie, ktoredy sie tam doszlo,
  - w obecnych CSV takze: kontig zaczynal sie w srodku galezi przez przejscie 2; to artefakt kodu sprzed REQ046, nowe przebiegi startuja galaz od junctionu (zob. Znane ograniczenia w [assembler.md](assembler.md)),
  - w obecnych CSV takze: kontig zaczynal sie w punkcie zbiegu powtorzenia zamiast przejsc przez nie z flanki; to artefakt kodu sprzed REQ049, przez ktory czesc wierszy ma kontekst z samego powtorzenia i etykiete `ambiguous`.
- Loader odrzuca konteksty krotsze niz `min_context_len` = 10 (REQ005); przy k=21 ten prog nigdy nie dziala.
- `JunctionDataset` bierze ostatnie `context_len` baz; kodowanie one-hot i wyrownanie opisuje [model-mv1.md](model-mv1.md), Kodowanie wejscia.

## Pary

- Junction z n galeziami (po filtrze pokrycia) daje n-1 par: poprawna galaz kontra kazda bledna (`_build_pairs`).
- W `cerevisiae_training.csv` labeled: 4 284 junctiony z 2 galeziami, 358 z 3, 64 z 4 (przed filtrem dlugosci).
- Pozycja poprawnej galezi (`branch_a` lub `branch_b`) to funkcja sha256 z `pair_seed`, `junction_id` i indeksu blednej galezi (`_position_swapped`, REQ006).
- Trening uzywa `pair_seed` = `--seed`, ewaluacja `pair_seed` = 0 (REQ006).
- Pomijane sa wiersze bez etykiety A/C/G/T, bez sekwencji poprawnej galezi albo bez zadnej blednej.
- `--augment` dodaje do kazdej pary zamiane pozycji i dwa warianty RC (REQ007), tylko w treningu.
- Loader przesuwa `junction_id` o 1 000 000 na plik, zeby ID byly unikalne w katalogu wielu genomow.

## Podzialy

Train/val (`--split_by`, `ml/data/splits.py`):

| Tryb | Jak dzieli | Uwagi |
|---|---|---|
| `row` (domyslny) | Stratyfikowany po `ground_truth` podzial wierszy (`split_dataset`). | Zawyza val (REQ022). |
| `node_seq` | Grupy wierszy z tym samym `node_seq` w calosci w train albo val. | |
| `genome` | Grupy po `source_file`, czyli po genomie. | |

- Dlaczego `row` zawyza: ten sam wezel moze byc w kilku wierszach, gdy kontigi z roznych sciezek koncza sie na tym samym junctionie. W cerevisiae 2 824 z 3 965 labeled wierszy (71%) dzieli `node_seq` i sekwencje galezi z innym wierszem (REQ022).
- Test zero-shot: osobne genomy (katalogi `*_test`), niewidziane w treningu, wiec podzial wierszy ich nie dotyczy.

## Genomy referencyjne

Pojedyncze genomy (S. cerevisiae i eksperymenty z [assembler.md](assembler.md)) nie sa w repozytorium. Trzeba je pobrac z NCBI jako nieskompresowany FASTA do `genomes/`; nazwa pliku wyznacza nazwe CSV (`data/training/<nazwa>_training.csv`). Genomy grup A i B pobieraja skrypty z `experiments/hpc/` (sekcja "Grupy A i B").

| Plik | Organizm | Sekwencje RefSeq |
|---|---|---|
| `genomes/cerevisiae.fna` | *S. cerevisiae* S288C | 17: NC_001133.9, NC_001134.8, NC_001135.5, NC_001136.10, NC_001137.3, NC_001138.5, NC_001139.9, NC_001140.6, NC_001141.2, NC_001142.9, NC_001143.9, NC_001144.5, NC_001145.3, NC_001146.8, NC_001147.6, NC_001148.4, NC_001224.1 |
| `genomes/ecoli.fna` | *E. coli* K-12 MG1655 | NC_000913.3 |
| `genomes/bsubtilis.fna` | *B. subtilis* 168 | NC_000964.3 |
| `genomes/hpylori.fna` | *H. pylori* 26695 | NC_000915.1 |
| `genomes/mtuberculosis.fna` | *M. tuberculosis* H37Rv | NC_000962.3 |

Pobranie przez E-utilities; kilka akcesji po przecinku daje jeden plik wielorekordowy (dla S. cerevisiae 17 akcesji z tabeli):

```
curl -s "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000915.1&rettype=fasta&retmode=text" \
  > genomes/hpylori.fna
```

## Grupy A i B

| | Grupa A | Grupa B |
|---|---|---|
| Zrodlo | RefSeq E. coli, Complete Genome, 4-6 Mbp | RefSeq bakterie, Complete Genome, 10 rodzajow Enterobacteriaceae, 2-8 Mbp |
| Kandydaci | 200 losowanych (seed 42) | do 20 na rodzaj (seed `42_<rodzaj>`) |
| Skrypt | `groupA_download_and_mash.sh` | `groupB_filter_and_sample.sh`, `groupB_download_and_mash.sh` |
| Katalog | `experiments/hpc/data/genomes_ecoli/` | `experiments/hpc/data/genomes_enterobacteriaceae/` |

Kroki (`select_split.py`):

1. Mash: szkice `-k 21 -s 10000`, macierz odleglosci (`distance_matrix_triangle.txt`).
2. Dedup: genom odrzucany, gdy odleglosc do juz zachowanego < 0,0005 (REQ021); lista w `output/dropped_near_duplicates.txt` (A: 17, B: 15).
3. Pula: 100 genomow losowanych z zachowanych (seed 42). `select_split.py` jej nie zapisuje; pula z faktycznego przebiegu jest w repo jako `full_pool_100.txt` i z niej czytaja `tasks/gen_group_{a,b}.sh`.
4. farthest: 10 genomow o najwiekszej minimalnej odleglosci do reszty puli.
5. random: 10 losowych genomow (seed `--seed` + 1).
6. Reszta to train: `train_90_for_<wariant>_split.txt`; listy rozlaczne i razem daja pule (REQ012).

- Faktyczne argumenty wywolania `select_split.py` nie zostaly zapisane (REQ021).
- `organize_splits.sh` (A) i `organize_splits_B.sh` (B) tworza z list symlinki w `data/training/group_{a,b}/{farthest,random}_{train,test}/` (REQ017). Podzialy nie sa losowane od nowa.

## Liczebnosci testu

| Zbior | Genomy | Wiersze CSV | Oceniane junctiony |
|---|---|---|---|
| A farthest | 10 | 19 523 | 6 345 |
| A random | 10 | 17 583 | 6 016 |
| B farthest | 10 | 10 875 | 4 709 |
| B random | 10 | 14 698 | 6 725 |

Oceniane junctiony to suma `n_junctions` z `experiments/hpc/results/eval_group_*/*.json`, rowna sumie `usable` w `baseline_results.json` (labeled po filtrach). Wiersze CSV to `total_rows` z tego samego pliku. Te same liczby podaja [reports/transfer-a-b.md](reports/transfer-a-b.md) i [reports/model-tuning.md](reports/model-tuning.md) (sekcja 10.1).

## Metryki

- `pair_acc`: odsetek poprawnie sklasyfikowanych par (REQ020).
- `junction_acc`: junction poprawny tylko gdy wszystkie jego pary sa poprawne, grupowanie po `junction_id` (REQ020). Przy 2 galeziach obie metryki sa rowne.
- Wazenie: wynik zero-shot modelu to `junction_acc` wazona `n_junctions`, czyli pula junctionow (`collect_results.py`).
- Srednia po organizmach liczy kazdy genom testowy z ta sama waga; tak podaje baseline tabela 4.1 raportu transferu.
- Baseline max-coverage (`experiments/hpc/baseline_max_coverage.py`, REQ011): galaz o najwyzszym `branch_X_cov`, remis wedlug kolejnosci A, C, G, T; te same filtry co loader (10 i 5).

| Zbior | Baseline (srednia po organizmach) | Baseline (pula) |
|---|---|---|
| S. cerevisiae | - | 57,7% |
| A farthest | 56,33% | 56,33% |
| A random | 56,89% | 56,93% |
| B farthest | 55,44% | 56,02% |
| B random | 54,98% | 54,05% |

Zrodla: [reports/single-organism.md](reports/single-organism.md), [reports/model-tuning.md](reports/model-tuning.md) (sekcja 10.1); pula A farthest policzona z `baseline_results.json`.

## Ograniczenia danych

- Rozklad dlugosci kontekstu w cerevisiae i wplyw dlugosci okna na wynik sa w [reports/single-organism.md](reports/single-organism.md), sekcje 4.2 i 4.3; dluzsze okno nie zmienialo wyraznie wyniku mv1 sprzed strojenia, a na modelu po strojeniu (zawsze `--context_len 150`) tego nie testowano.
- Kontekst ma zmienna dlugosc (zob. sekcja o kontekscie). W cerevisiae 2 291 z 3 965 labeled wierszy (58%) ma `context_seq` < 100 nt; liczba laczy obie przyczyny, a udzial kontigow startujacych w srodku galezi nie byl mierzony. Dla danych A/B udzial krotkich kontekstow nie byl liczony.
- Przy domyslnym kodowaniu i krotkim kontekscie junction nie lezy na stalej pozycji tensora, a przy `--context_len 150` (eksperymenty A/B) co najmniej 50 pozycji to padding ([model-mv1.md](model-mv1.md), Kodowanie wejscia; [reports/transfer-a-b.md](reports/transfer-a-b.md), 7.2).
- Ten sam wezel w wielu wierszach, czesto z roznymi etykietami (REQ022).
- Obecne CSV powstaly przy niedeterministycznym przejsciu grafu; przejscie jest juz deterministyczne (REQ019). Ponowne wygenerowanie obecnym kodem daje inne pliki i inna liczbe oznaczonych wierszy (H. pylori: 319 przed REQ049, 540 po nim; [assembler.md](assembler.md), Znane ograniczenia), wiec CSV traktujemy jako ustalone artefakty.
- Wielorekordowe FASTA sa sklejane, na granicach powstaja sztuczne junctiony (REQ029).
- Odczyty bez bledow i z jednej nici (REQ023).
