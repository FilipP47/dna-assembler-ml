# Slownik pojec

Pojecia uzywane w kodzie, REQ i raportach, z odsylaczem do zrodla. Identyfikatory REQ sa w `reqs/req/`.

## Asemblacja

| Pojecie | Znaczenie | Zrodlo |
|---|---|---|
| odczyt (read) | Fragment referencji o stalej dlugosci (domyslnie 150 bp), bez bledow, z nici prostej. | REQ023, `src/pipeline/simulator/random.rs` |
| kontig | Ciagla sekwencja z przejscia grafu. Startuje w zrodle (in-degree 0), w junctionie z kolejki (REQ046), w punkcie zbiegu (in-degree >= 2, REQ049) albo na krawedzi czystego cyklu (przejscie 2). Konczy sie na martwym koncu, w cyklu, w wezle z `unknown_successor` (REQ050) albo w junctionie, w ktorym resolver tnie (REQ047). | `src/core/graph/debruijn.rs`, `src/core/contig.rs` |
| k-mer | Podciag dlugosci k; kazdy k-mer z odczytu to krawedz grafu. Eksperymenty uzywaja k=21. | `src/core/kmer.rs`, REQ001 |
| graf de Bruijna | Graf, w ktorym wezly to (k-1)-mery, a krawedzie k-mery z licznikiem pokrycia. | `src/core/graph/debruijn.rs` |
| junction | Wezel, w ktorym co najmniej 2 galezie maja pokrycie >= 2; kazdy trafia do CSV. Przejscie grafu pyta resolver w kazdym wezle z out-degree >= 2; tylko w trybie `--resolver cut` kontig jest tam zawsze ciety. W raportach takze: wezel rozejscia, skrzyzowanie. | REQ002, REQ024, REQ047 |
| galaz | Krawedz wychodzaca z junctionu, nazwana zasada A/C/G/T; w CSV do 100 nt, do martwego konca lub nastepnego wezla z out-degree != 1. | REQ025, `src/pipeline/junction_features.rs` |
| kontekst (context_seq) | Ostatnie do 100 nt kontigu przed junctionem, wlacznie z wezlem junctionu. | REQ025 |
| repeat_len | Liczba krokow wstecz od junctionu do wezla z in-degree >= 2 lub zrodla (limit 300), czyli dlugosc wspolnego powtorzenia przed junctionem. Nie jest wejsciem modelu. | `junction_features.rs` (`upstream_repeat_len`), REQ008 |
| reverse complement (RC) | Sekwencja drugiej nici DNA: komplementarna i czytana od konca. Graf nie laczy k-meru z jego RC (REQ023); etykietowanie szuka kontekstu takze jako RC. | REQ003, REQ023 |
| N50 | Dlugosc kontigu, przy ktorej kontigi co najmniej tej dlugosci daja polowe sumy dlugosci. | `src/core/contig.rs` |
| NG50 | Jak N50, ale wzgledem dlugosci genomu referencyjnego. Kod liczy tylko N50; NG50 liczy QUAST. | [reports/single-organism.md](reports/single-organism.md) |

## Resolvery i ocena kontigow

| Pojecie | Znaczenie | Zrodlo |
|---|---|---|
| resolver | Strategia wyboru w wezle z out-degree >= 2: zwraca galaz, ktora przedluza kontig, albo ciecie. Tryby `--resolver`: `cut` (zawsze tnie, domyslny), `maxcov` (galaz o najwyzszym pokryciu), `oracle` (galaz z etykiety z referencji), `model` (galaz z najwyzsza ocena modelu mv1). | REQ047, REQ052, `src/pipeline/resolver.rs`, `src/pipeline/model_resolver.rs` |
| margines, `--min-margin` | Margines to roznica miedzy najwyzsza a druga ocena modelu wsrod kandydatow w junctionie. Przy marginesie mniejszym od `--min-margin` resolver `model` tnie; domyslna wartosc 0 nie tnie nigdy. | REQ054 |
| ONNX | Format pliku z grafem obliczen i wagami modelu. `main.py export` zapisuje mv1 jako ONNX z wejsciami `context` i `branch` i wyjsciem `score`. | REQ051, `ml/training/export.py` |
| tract | Biblioteka Rust `tract-onnx` do inferencji modeli ONNX; opcjonalna zaleznosc wlaczana feature `ml`. | REQ053, `Cargo.toml` |
| QUAST | Zewnetrzny program do oceny kontigow wzgledem referencji; liczy NGA50, misasemblacje i GF. Uruchamia go `experiments/eval_contigs.py`. | [scripts.md](scripts.md) |
| NGA50 | NG50 liczone z blokow kontigow dopasowanych do referencji: QUAST dzieli kontig w miejscu misasemblacji. | QUAST |
| misasemblacja | Miejsce w kontigu, w ktorym sasiednie fragmenty dopasowuja sie do referencji w odleglosci ponad 1 kb, na przeciwnych niciach albo na roznych sekwencjach (definicja QUAST). | QUAST |
| GF | Genome fraction: odsetek zasad referencji pokrytych dopasowanymi kontigami. | QUAST |

## Etykiety

| Pojecie | Znaczenie | Zrodlo |
|---|---|---|
| ground truth | Poprawna galaz: zasada po kontekscie w referencji, szukanym na nici prostej i jako reverse complement. | REQ003, `src/pipeline/training_data/ground_truth.rs` |
| Known | Wszystkie wystapienia kontekstu wskazuja te sama galaz; `ground_truth` = A/C/G/T. | REQ003 |
| Ambiguous | Wystapienia wskazuja rozne galezie; `ground_truth = ambiguous`, `gt_ambiguous = true`. | REQ003 |
| NotFound | Kontekstu nie ma w referencji albo zadne wystapienie nie prowadzi do dostepnej galezi; `ground_truth = NA`. | REQ003 |
| labeled / ambiguous | Labeled to junction Known (uzywany w treningu); ambiguous to Ambiguous. NotFound tez jest pomijany przy `only_labeled`. | REQ005, `ml/data/loader.py` |

## Model i dane w Pythonie

| Pojecie | Znaczenie | Zrodlo |
|---|---|---|
| para | Probka (poprawna galaz, bledna galaz) z tym samym kontekstem; junction z n galeziami daje n-1 par. | REQ006, `ml/data/dataset.py` |
| zamiana A/B | Pozycja poprawnej galezi w parze (branch_a lub branch_b) zalezy od hasha `pair_seed`, `junction_id` i indeksu blednej galezi. | REQ006 |
| RC (augmentacja) | Wariant pary z kazda sekwencja odwrocona komplementarnie osobno; nie jest to widok junctionu z drugiej nici. | REQ007 |
| augmentacja | `--augment`: kazda para daje 4 probki (oryginal, zamiana pozycji, RC, RC z zamiana); tylko w treningu. | REQ007, `ml/data/dataset.py` |
| cov_feat | Wektor 6 cech pokrycia wiersza (`cov_ratio_max`, `log1p(total_reads)/10`, `log1p(branch_X_cov)/10` dla A/C/G/T); pusty przy `--no_cov`. | `ml/data/dataset.py` (`coverage_features`), REQ008 |
| cov_ratio_max | Pokrycie najsilniejszej galezi podzielone przez sume pokryc galezi junctionu. | `junction_features.rs` (`CoverageSummary`), REQ002 |
| baseline max-coverage | Wybor galezi o najwyzszym pokryciu, remisy w kolejnosci A, C, G, T. | REQ011, `experiments/hpc/baseline_max_coverage.py` |
| pair_acc | Odsetek poprawnie sklasyfikowanych par. | REQ020, `ml/training/metrics.py` |
| junction_acc | Odsetek junctionow, w ktorych wszystkie pary sa poprawne; glowna metryka. | REQ020, `ml/training/metrics.py` |
| wejścia wzorcowe (golden) | Stałe przypadki junctionów z kodowaniem wejść modelu i ocenami PyTorch, zapisane przez `training/golden.py` w `tests/fixtures/mv1_golden.json`; testy porównują z nimi oceny tract (Rust) i ONNX Runtime (Python). | REQ051, `ml/training/golden.py` |

## Eksperymenty

| Pojecie | Znaczenie | Zrodlo |
|---|---|---|
| zero-shot | Ewaluacja na genomach, ktorych nie bylo w treningu, bez dostrajania. | `experiments/hpc/tasks/eval_zero_shot.sh` |
| solo | Model trenowany i walidowany na jednym odlozonym genomie (5 seedow), jako punkt odniesienia. | `experiments/hpc/tasks/train_solo.sh` |
| grupa A | 100 genomow E. coli: 90 treningowych i 10 testowych. | REQ012, `experiments/hpc/data/genomes_ecoli/` |
| grupa B | 100 genomow z rodziny Enterobacteriaceae, ten sam podzial 90/10. | REQ012, `experiments/hpc/data/genomes_enterobacteriaceae/` |
| farthest / random | Wybor 10 genomow testowych: o najwiekszej minimalnej odleglosci Mash do reszty puli albo losowo. | `experiments/hpc/data/genomes_ecoli/select_split.py` |
| odleglosc Mash | Szacunek odleglosci miedzy genomami z MinHash k-merow (narzedzie Mash). | REQ021, REQ045 |
| dedup | Usuniecie z puli genomow o odleglosci Mash < 0,0005 do juz zachowanego, przed losowaniem puli. | REQ021 |
| ctrl / no_rc / noaug | Konfiguracje strojenia: pelna augmentacja; augmentacja bez RC (`--no_rc`); bez `--augment`. | REQ043, `experiments/hpc/tuning_sets.tsv` |
| out-of-fold | Predykcja dla junctionu z modelu, ktory nie widzial go w treningu (k-fold CV); kazdy labeled junction dostaje jedna taka predykcje. | `ml/experiments/cov_ratio_analysis.py` |
| oracle / router | Router wybiera per junction model albo heurystyke max-coverage; oracle to router idealny, czyli gorna granica takiego laczenia. To pojecie analizy, inne niz `--resolver oracle`. | `ml/experiments/cov_ratio_analysis.py` |
| read threading | Wykorzystanie calych odczytow przechodzacych przez powtorzenie do wyboru kontynuacji; graf de Bruijna tej informacji nie zachowuje. Nie zaimplementowane. | - |
