# Raport: strojenie modelu MV1 (etapy 1-3 i warianty)

Kontynuacja `docs/RAPORT_transfer_A_B.md`. Tamten raport pokazal transfer miedzy genomami w grupie A (E. coli) przy treningu przez 50 epok. Tutaj sprawdzamy, ile da sie zyskac dzieki dluzszemu treningowi, harmonogramowi learning rate i zmianom architektury, bez zmiany danych i cech wejsciowych (etapy 1-3). Sekcja 9 sprawdza warianty augmentacji, cech pokrycia i budowy modelu na wezle h32, a sekcja 10 potwierdza wybrane konfiguracje na pozostalych zbiorach grup A i B. Sekcja 11 analizuje roznice miedzy A farthest i A random, a sekcja 12 zbiera dalsze kroki.

## Spis tresci

1. [Metoda](#1-metoda)
2. [Zmiany w kodzie](#2-zmiany-w-kodzie)
3. [Konfiguracje](#3-konfiguracje)
4. [Wyniki](#4-wyniki)
5. [Analiza bledow](#5-analiza-bledow)
6. [Wnioski](#6-wnioski)
7. [Ograniczenia](#7-ograniczenia)
8. [Etap 3](#8-etap-3)
9. [Warianty modelu i protokolu (h32)](#9-warianty-modelu-i-protokolu-h32)
10. [Potwierdzenie na innych zbiorach](#10-potwierdzenie-na-innych-zbiorach)
11. [Luka farthest-random i odleglosc Mash](#11-luka-farthest-random-i-odleglosc-mash)
12. [Dalsze kroki](#12-dalsze-kroki)

---

## 1. Metoda

- **Dane i metryka:** jak w raporcie transferu. Trening na `group_a/farthest_train` (90 genomow), test zero-shot na `group_a/farthest_test` (10 genomow, 6345 ocenianych junctionow). Metryka to `junction_accuracy` wazona `n_junctions`. Baseline max-coverage: 56,33%.
- **Stale ustawienia (etapy 1-3):** `--context_len 150`, `--no_cov`, `--augment`.
- **Wezel:** etapy 1-3 na glasser (RTX 4090), warianty i potwierdzenia z sekcji 9 i 10 na h32 (RTX PRO 6000, MIG 1g). Wynik zalezy od modelu GPU (sekcja 7.8 raportu transferu), dlatego porownujemy tylko przebiegi z jednego wezla.
- **Seedy:** 42 dla wszystkich konfiguracji (etap 1), 123 i 7 dla trzech wybranych (etap 2). Etap 3 ma tylko seed 42, warianty i potwierdzenia z sekcji 9 i 10 seedy 42, 123 i 7. Trening jest deterministyczny dla danego seeda, wezla i kodu: base z seedem 42 daje 71,57%, tyle samo co odtworzenie 94577 z raportu transferu.
- **Kod:** wszystkie przebiegi etapow 1-3 uruchomiono z commita 4e63f03 (`git_dirty=False`), warianty z sekcji 9 z commita fbb99b2, potwierdzenia z sekcji 10 z commita abc0fab. Wyniki sprawdzono niezaleznym skryptem (`verify_tuning.py`): metryki z plikow JSON zgadzaja sie z predykcjami per junction co do 0,01 pp, kazdy przebieg ma 10 plikow (po jednym na genom testowy) i 6345 junctionow.
- **Skrypty:** `experiments/hpc/tune_array.sh` i `experiments/hpc/tasks/tune.sh` (konfiguracje x seedy w jednej tablicy zadan SLURM), zestawy konfiguracji w `experiments/hpc/tuning_sets.tsv`, agregacja `aggregate_tuning.py`, kontrola `verify_tuning.py`, przedzialy ufnosci `bootstrap_ci.py` (opis w `experiments/hpc/README.md`). Wyniki per przebieg: `results/tuning/<konfiguracja>_s<seed>/`.

## 2. Zmiany w kodzie

Wszystkie nowe flagi maja wartosci domyslne odpowiadajace dotychczasowemu treningowi. Model z domyslnymi argumentami ma te same nazwy parametrow, kolejnosc inicjalizacji i liczbe parametrow co oryginalny MV1 (49 473 przy `--no_cov`), wiec zaseedowany model dostaje te same wagi, a stare checkpointy sie wczytuja. Pilnuja tego testy w `ml/tests/models/test_mv1.py`.

MV1 ma dwa osobne enkodery CNN o tej samej budowie i osobnych wagach: `context_encoder` dla kontekstu i `branch_encoder` dla galezi. Ten sam `branch_encoder` koduje galaz A i galaz B. Blok enkodera to Conv1d -> ReLU -> BatchNorm1d; pierwszy blok ma jadro 5, kolejne jadro 3. Domyslnie sa trzy bloki o szerokosciach 32, 64 i 64 (4 -> 32 z jadrem 5, 32 -> 64 i 64 -> 64 z jadrem 3; ostatni blok zawsze ma `--embed_dim` kanalow), a przy `--n_blocks 4` dochodzi blok 64 -> 64 z jadrem 3. Potem Global Average Pooling po dlugosci i dropout daja 64-wymiarowy embedding.

Scorer to MLP wspolny dla obu galezi: Linear(64 + 64 + liczba cech pokrycia -> 64) -> ReLU -> Dropout -> Linear(64 -> 32) -> ReLU -> Dropout -> Linear(32 -> 1), czyli 128 -> 64 -> 32 -> 1 przy `--no_cov`. Wejscie sciezki X to `[ctx_emb, branch_emb_X, cov_feat]`, a wynik to jeden logit na galaz. Decyzja to argmax z dwoch logitow (A, B), strata to CrossEntropy na tej parze logitow. Junction z wiecej niz dwiema galeziami daje kilka par (poprawna galaz kontra kazda bledna), a `junction_accuracy` liczy junction jako trafiony tylko wtedy, gdy wszystkie jego pary sa poprawne.

Z tej budowy wynikaja trzy wlasnosci istotne dla wariantow z sekcji 9:

- Domyslne cechy pokrycia (`cov_feat`, 6 liczb: `cov_ratio_max`, `log1p(total_reads)/10` i `log1p` pokrycia galezi po literach A, C, G, T) sa identyczne dla obu sciezek. Sa indeksowane litera bazy, a nie galezia na pozycji A lub B, wiec scorer nie dostaje wprost pokrycia ocenianej galezi. Wszystkie przebiegi etapow 1-3 uzywaja `--no_cov`.
- Kontekst i galaz sa kodowane osobno i usredniane po dlugosci, wiec zaden enkoder nie widzi granicy junctionu (miejsca, w ktorym kontekst przechodzi w galaz).
- Augmentacja RC (`--augment`) odwraca i komplementuje kontekst i galaz osobno, zachowujac kolejnosc kontekst, potem galaz (raport transferu, sekcja 7.6). To nie jest prawdziwy widok z nici przeciwnej.

Flagi dodane na potrzeby etapow 1-3:

- `--lr_schedule {constant,cosine,plateau}` (domyslnie `plateau`) i `--warmup_epochs` (domyslnie 0): harmonogram learning rate. Rozgrzewka podnosi LR liniowo, `lr * epoka / warmup_epochs` w epokach 1..`warmup_epochs`. `cosine` zmniejsza potem LR po krzywej cosinusa od `--lr` w pierwszej epoce po rozgrzewce do prawie zera w epoce `--epochs` (dla cos150 ok. 1e-7, zero przypadloby na epoke 151). `plateau` (dotychczasowe zachowanie) to `ReduceLROnPlateau` na walidacyjnej junction accuracy z cierpliwoscia 5 epok i wspolczynnikiem 0,5. `constant` trzyma `--lr` przez caly trening.
- `--n_blocks` (domyslnie 3): liczba blokow konwolucyjnych w kazdym z enkoderow. Dodatkowe bloki maja 64 kanaly i jadro 3.
- `--residual`: polaczenie resztkowe w kazdym bloku obu enkoderow, wynik to `blok(x) + skip(x)`. Skip jest tozsamoscia, gdy liczba kanalow sie nie zmienia, a konwolucja 1x1, gdy sie zmienia. Przy `--n_blocks 4` (kanaly 4 -> 32 -> 64 -> 64 -> 64) konwolucje 1x1 maja dwa pierwsze bloki, a dwa ostatnie maja skip tozsamosciowy.
- `--width_mult` (domyslnie 1,0): mnoznik szerokosci ukrytych blokow konwolucyjnych (32 i 64). Ostatni blok zostaje przy `--embed_dim`, wiec rozmiar embeddingu i scorer sie nie zmieniaja. Przykladowo `--width_mult 4` daje szerokosci 128, 256 i 64.
- `--batchnorm`: BatchNorm1d po kazdej ukrytej warstwie Linear scorera (Linear -> BatchNorm -> ReLU -> Dropout). Enkodery maja BatchNorm zawsze.
- `--split_by {row,node_seq,genome}` (domyslnie `row`): jednostka podzialu train/val.
- `evaluate --output_json <plik>.json` zapisuje obok predykcje per junction (`<plik>_predictions.csv`), a `ml/analysis/error_analysis.py` rozbija na ich podstawie dokladnosc modelu i baseline.

Flagi uzyte w wariantach z sekcji 9 (commit fbb99b2):

- `--augment`: kazda para (poprawna, bledna galaz) dostaje w treningu trzy dodatkowe warianty: zamiane pozycji A i B oraz dwa warianty RC (para i para z zamienionymi pozycjami). Bez `--augment` w treningu jest tylko para bazowa, a jej pozycja (ktora galaz jest A) jest losowana deterministycznie, tak jak w walidacji i tescie.
- `--no_rc`: przy `--augment` pomija oba warianty RC; zostaje para bazowa i jej zamiana pozycji.
- `--cov_mode {legacy,pair,logit}` (domyslnie `legacy`, wymaga wlaczonego pokrycia, czyli braku `--no_cov`): `legacy` to 6 cech opisanych wyzej, wspolnych dla obu sciezek. `pair` daje kazdej sciezce 5 cech jej wlasnej galezi: `log1p(cov_own)/10`, `log1p(cov_other)/10`, `cov_own/(cov_own+cov_other)`, `log1p(total_reads)/10` i `cov_ratio_max`. `logit` nie dodaje pokrycia do wejscia scorera, tylko do wyniku: `logit = scorer(...) + w * log1p(cov_own)`, gdzie `w` to jedna uczona liczba (start od 0).
- `--joint` (z `--joint_ctx_len` i `--joint_branch_len`): jeden enkoder (`joint_encoder`) zamiast dwoch. Wejscie sciezki to sklejone okno [kontekst || galaz] z piatym kanalem segmentu (0 na kontekscie, 1 na galezi), a poczatek galezi lezy na stalej pozycji. Embedding laczy srednia i maksimum po calej dlugosci oraz srednia z okna +/- 8 pozycji wokol junctionu. Ten sam enkoder koduje obie sciezki. `--joint` sam wylacza warianty RC, bo odwrocenie sklejonej sciezki nie jest jej poprawnym widokiem.

## 3. Konfiguracje

Liczbe parametrow policzono, tworzac model z odpowiednimi flagami (bez treningu, `--no_cov`).

| Nazwa | Flagi (ponad stale ustawienia) | Parametry |
|---|---|---|
| base | `--epochs 50 --early_stop 10` (plateau) | 49 473 |
| cos150 | `--epochs 150 --early_stop 150 --lr_schedule cosine --warmup_epochs 3` | 49 473 |
| cos150_w2 | jak cos150 + `--width_mult 2` | 112 769 |
| cos150_w4 | jak cos150 + `--width_mult 4` | 313 089 |
| cos150_deep_res | jak cos150 + `--n_blocks 4 --residual` | 78 977 |

Przy `--early_stop 150` i `--epochs 150` wczesne zatrzymanie nie moze zadzialac, wiec konfiguracje cos150 zawsze ucza sie przez pelne 150 epok. Base uzywa domyslnych `--epochs 50` i `--early_stop 10`.

## 4. Wyniki

Zero-shot, grupa A farthest, glasser.

### 4.1 Etap 1 (seed 42)

| Konfiguracja | Zero-shot | Roznica vs base | Najlepsza epoka |
|---|---|---|---|
| cos150_deep_res | 79,02% | +7,45 pp | 142 |
| cos150 | 76,50% | +4,93 pp | 139 |
| cos150_w2 | 76,36% | +4,79 pp | 150 |
| cos150_w4 | 76,22% | +4,65 pp | 145 |
| base | 71,57% | 0 | 46 |

### 4.2 Etap 2 (seedy 42, 123, 7)

| Konfiguracja | Zero-shot (mean +/- std) | Min-max | Roznica vs base | Najlepsze epoki | Czas treningu |
|---|---|---|---|---|---|
| cos150_deep_res | 79,28% +/- 0,23pp | 79,02-79,46% | +7,95 pp | 142-149 | 3 h 15-17 min |
| cos150 | 76,52% +/- 0,10pp | 76,44-76,63% | +5,20 pp | 139-141 | 3 h 06-11 min |
| base | 71,33% +/- 0,89pp | 70,34-72,07% | 0 | 44-48 | 1 h 02 min |

Czas treningu dotyczy glasser. cos150_w4 (tylko etap 1) trenowal 3 h 23 min. Roznice w tabeli liczono z niezaokraglonych srednich, stad np. +5,20 pp przy srednich 76,52% i 71,33%.

Wzgledem baseline max-coverage (56,33%): cos150_deep_res +22,95 pp, cos150 +20,19 pp, base +15,00 pp.

Zrodlo: `aggregate_tuning.py` na HPC (2026-11-28), surowe pliki w `$HOME/dna-assembler-results/tuning-2026-11/`.

## 5. Analiza bledow

Checkpoint 108011 (h32, zero-shot 73,27%), czyli model sprzed strojenia (konfiguracja bazowa z raportu transferu). Analiza nie dotyczy modeli z sekcji 8-10. Skrot z `error_analysis.py`: 18 769 junctionow, z czego 6345 ocenianych (Known), reszta to Ambiguous bez etykiety.

| Podzial | Model | Baseline |
|---|---|---|
| ogolem | 73,27% | 56,33% |
| 2 galezie (6116) | 73,69% | 56,34% |
| 3 galezie (199) | 64,32% | 57,29% |
| 4 galezie (30) | 46,67% | 46,67% |
| repeat_len < 21 (6206) | 73,36% | 56,20% |
| repeat_len >= 21 (139) | 69,06% | 61,87% |
| cov_ratio_max 0,00-0,50 (100) | 57,00% | 41,00% |
| cov_ratio_max 0,50-0,60 (4356) | 73,26% | 49,82% |
| cov_ratio_max 0,60-0,75 (1136) | 70,16% | 65,58% |
| cov_ratio_max 0,75-1,00 (753) | 80,21% | 82,07% |

Prawie wszystkie oceniane junctiony maja dwie galezie. 69% z nich to niemal remis pokrycia, gdzie baseline jest rzutem moneta, a model korzysta z sekwencji. Jedyny przedzial, w ktorym baseline wygrywa, to `cov_ratio_max >= 0,75` (12% ocenianych).

Przedzialy `cov_ratio_max` roznia sie od przedzialow w `docs/RAPORT_transfer_A_B.md` (sekcje 5.2 i 5.4), wiec tych tabel nie mozna porownywac bin do binu. Cztery przedzialy powyzej obejmuja razem wszystkie 6345 ocenianych junctionow.

Wynik dla `repeat_len >= 21` dotyczy checkpointu 108011 (h32, 73,27%). W raporcie transferu (oryginalny checkpoint z wrzesnia) ten przedzial ma 51,80% przy tym samym n=139. Proba jest mala (blad standardowy ok. 4 pp), a wynik zalezy od genomu, wiec tak duza roznica miedzy checkpointami jest mozliwa.

## 6. Wnioski

1. Najwiekszy zysk daje dluzszy trening z harmonogramem cosine (+5,2 pp). Base dobiega do limitu 50 epok we wszystkich seedach (najlepsze epoki 44-48 z 50), wiec to limit epok, a nie wczesne zatrzymanie, konczy jego trening.
2. Cztery bloki z polaczeniami resztkowymi dokladaja +2,8 pp ponad cos150.
3. Szerszy model (`--width_mult` 2 i 4) nie poprawia wyniku (jeden seed, w granicach szumu).
4. Rozrzut miedzy seedami jest maly dla dluzszych konfiguracji (0,10-0,23 pp) i wiekszy dla base (0,89 pp), wiec roznice 2,8-5,2 pp nie sa szumem.
5. Dla cos150_deep_res 300 epok zamiast 150 nic nie dodaje (+0,22 pp, sekcja 8). Najlepsza epoka blisko konca (139-150 ze 150 w etapach 1-2) wynika z harmonogramu cosine: LR spada do zera dopiero w ostatnich epokach, wiec najlepszy checkpoint pod koniec jest oczekiwany nawet przy zbieznym treningu.
6. Etap 3 (sekcja 8) nie poprawia architektury w sposob wyrazny. Szesc blokow, 300 epok, BatchNorm w scorerze i szerszy model z czterema blokami daja od -1,79 do +0,62 pp wzgledem cos150_deep_res na tym samym seedzie. Najwiekszy zysk (deep6_res, +0,62 pp) ma jeden seed i miesci sie w granicach szumu.
7. Warianty na h32 (sekcja 9): usuniecie wariantow RC z augmentacji daje +1,73 pp, a dla pozostalej augmentacji (zamiana pozycji A i B) nie wykryto roznicy wzgledem no_rc (przedzial ufnosci obejmuje zero). Pokrycie per galaz daje przy RC prawdopodobny, umiarkowany zysk (+1,32 pp wzgledem ctrl), ale nie ma dowodu poprawy ponad no_rc. Model joint nie pomaga i jest niestabilny miedzy seedami.
8. Potwierdzenia (sekcja 10): konfiguracja no_rc poprawia wynik w obrebie gatunku (grupa A) o ok. 9-13 pp wzgledem oryginalnej konfiguracji z raportu transferu (ctrl o ok. 7-11 pp), a efekt usuniecia RC powtarza sie na niezaleznym zbiorze A random. Porownanie z oryginalem nie jest 1:1 (inny kod i harmonogram, a wynik zalezy tez od GPU; patrz 10.2). Konfiguracje wybrano na A farthest, wiec A random jest niezaleznym potwierdzeniem, a wynik na A farthest jest lekko optymistyczny (dobor na tych samych genomach). Transfer miedzy rodzajami (B farthest) nadal nie dziala: wynik jest na poziomie lub nieco ponizej baseline'u (no_rc 53,85%, noaug 53,82% wobec 55,44%), nie wykryto transferu, zgodnie z oryginalnym raportem. B random jest niestabilny miedzy seedami.
9. Po strojeniu A random wypada o 4-5 pp lepiej niz A farthest (sekcja 11), podczas gdy w oryginalnym raporcie oba warianty byly niemal rowne. Dokladnosc na genomie testowym koreluje z odlegloscia Mash do najblizszego genomu treningowego, ale wewnatrz podzialow korelacje nie sa istotne (p = 0,09-0,81), wiec sygnal pochodzi glownie z porownania miedzy podzialami. Ostrozny wniosek: silniejszy model wydaje sie wykorzystywac bliskich krewnych w treningu, co prawdopodobnie tlumaczy luke; sam mechanizm jest hipoteza.

## 7. Ograniczenia

- Konfiguracje wybieralismy na tych samych 10 genomach testowych A farthest, na ktorych je oceniamy, co daje optymistyczne obciazenie (dotyczy etapow 1-3 i wariantow z sekcji 9). Potwierdzenia z sekcji 10 (A random, B farthest, B random) czesciowo to zalatwiaja: efekt usuniecia RC powtarza sie na niezaleznym zbiorze A random. Na nowych zbiorach testowano jednak tylko trzy konfiguracje.
- Wynik zalezy od modelu GPU: ten sam kod daje na glasser i h32 wyniki rozne o ok. 1,7 pp (raport transferu, sekcja 7.8). Porownujemy wiec tylko przebiegi z jednego wezla: etapy 1-3 na glasser, warianty i potwierdzenia z sekcji 9 i 10 na h32. Liczb z sekcji 4 i 8 nie nalezy zestawiac wprost z sekcjami 9 i 10.
- cos150_w2, cos150_w4 i wszystkie konfiguracje etapu 3 maja tylko jeden seed. Pozostale konfiguracje maja trzy seedy, co nadal jest mala proba.
- Wczesniejsza kopia zapasowa checkpointu h32 byla blednie nazwana (zawierala model z glassera); nazwy poprawiono, a zachowane checkpointy opisuje sekcja 7.8 raportu transferu.
- Podzial train/val po wierszach CSV daje zawyzona walidacje (raport transferu, sekcja 7.3), a checkpoint jest wybierany po val. Podzial po genomie jest dostepny (`--split_by genome`), ale nie byl uzywany.
- Przedzialy bootstrap (sekcje 9 i 10) obejmuja tylko dobor junctionow i genomow testowych. Nie obejmuja zmiennosci miedzy seedami treningu ani obciazenia z wyboru konfiguracji.
- Kazdy zbior testowy (A farthest, A random, B farthest, B random) ma 10 genomow.
- Etap 4 (polaczenie no_rc z pokryciem per galaz) nie zostal wykonany: oczekiwane zyski sa male wzgledem kosztu i ryzyka kolejnego doboru konfiguracji na tych samych 10 genomach A farthest. Zasada na dalsza prace: kazdy nowy wariant stroic na A farthest, ale potwierdzac na A random, B farthest i B random (3 seedy) i dopiero te liczby podawac jako wynik.

## 8. Etap 3

Glasser (RTX 4090), commit 4e63f03, seed 42, bez powtorzen seedow. Konfiguracje:

| Nazwa | Flagi | Parametry |
|---|---|---|
| cos300_deep_res | jak cos150_deep_res, 300 epok | 78 977 |
| cos150_deep6_res | jak cos150 + `--n_blocks 6 --residual` | 128 897 |
| cos150_deep_res_w2 | jak cos150_deep_res + `--width_mult 2` | 245 633 |
| cos150_deep_res_bn | jak cos150_deep_res + `--batchnorm` | 79 169 |

### 8.1 Wyniki

Zero-shot, grupa A farthest. Punkt odniesienia to cos150_deep_res z tym samym seedem 42 (79,02%).

| Konfiguracja | Zero-shot | Roznica vs cos150_deep_res s42 | Najlepsza epoka |
|---|---|---|---|
| cos150_deep6_res | 79,64% | +0,62 pp | 148 |
| cos300_deep_res | 79,24% | +0,22 pp | 295 (z 300) |
| cos150_deep_res_bn | 79,20% | +0,18 pp | 135 |
| cos150_deep_res_w2 | 77,23% | -1,79 pp | 148 |
| cos150_deep_res (odniesienie) | 79,02% | 0 | 142 |

cos300_deep_res trenowal 6 h 27 min wobec 3 h 17 min dla cos150_deep_res.

Zaden wariant nie wygrywa wyraznie. Rozrzut seedow samego cos150_deep_res to 79,02 / 79,46 / 79,35% (std 0,23 pp), wiec roznice rzedu kilku dziesiatych punktu na jednym seedzie sa w granicach szumu. deep6_res nie powtarzano na kolejnych seedach; jego zysk wzgledem sredniej cos150_deep_res (79,28%) to +0,36 pp, rowniez w granicach szumu. Architektura osiaga w etapie 3 plateau: cos150_deep_res i cos150_deep6_res daja na A farthest ok. 79-79,6%.

Dwa razy dluzszy trening (cos300_deep_res) daje tylko +0,22 pp, wiec modele trenowane 150 epok nie sa niedotrenowane. Najlepsza epoka blisko konca treningu wynika z harmonogramu cosine: LR spada do zera dopiero w ostatnich epokach, wiec przy 300 epokach najlepszy checkpoint takze wypada pod koniec.

### 8.2 Pelna tabela etapow 1-3

15 przebiegow, wszystkie z commita 4e63f03 (`git_dirty=False`), glasser, kontrola `verify_tuning.py` bez bledow.

| Konfiguracja | Seedy | Zero-shot (mean +/- std) |
|---|---|---|
| base | 3 | 71,33% +/- 0,89pp |
| cos150 | 3 | 76,52% +/- 0,10pp |
| cos150_w2 | 1 | 76,36% |
| cos150_w4 | 1 | 76,22% |
| cos150_deep_res | 3 | 79,28% +/- 0,23pp |
| cos150_deep6_res | 1 | 79,64% |
| cos300_deep_res | 1 | 79,24% |
| cos150_deep_res_bn | 1 | 79,20% |
| cos150_deep_res_w2 | 1 | 77,23% |
| baseline max-coverage | - | 56,33% |

## 9. Warianty modelu i protokolu (h32)

Sweep `h32_variants` (`experiments/hpc/tuning_sets.tsv`): trening na A farthest, test zero-shot na 10 genomach A farthest (6345 junctionow), wezel h32 (RTX PRO 6000, MIG 1g), commit fbb99b2, 21 przebiegow (7 konfiguracji x seedy 42, 123, 7), kontrola `verify_tuning.py` bez bledow.

Baza wszystkich wariantow (ctrl) to konfiguracja cos150_deep_res: cosine 150 epok, rozgrzewka 3 epoki, 4 bloki z polaczeniami resztkowymi, `--context_len 150`, `--no_cov`, `--augment`. Ze wzgledu na zaleznosc od GPU ctrl na h32 nie jest tym samym wynikiem co cos150_deep_res na glasser; warianty porownujemy tylko z ctrl i miedzy soba.

| Wariant | Zmiana wzgledem ctrl | Znaczenie |
|---|---|---|
| ctrl | - | augmentacja: para, zamiana pozycji A/B i dwa warianty RC |
| no_rc | `--no_rc` | augmentacja bez wariantow RC (para i zamiana pozycji) |
| noaug | bez `--augment` | brak augmentacji: tylko para bazowa (bez zamiany pozycji i RC) |
| cov_pair | bez `--no_cov`, `--cov_mode pair` | 5 cech pokrycia wlasnej galezi w wejsciu scorera; RC wlaczone |
| cov_logit | bez `--no_cov`, `--cov_mode logit` | `w * log1p(cov_own)` dodane do logitu; RC wlaczone |
| joint | `--joint --joint_ctx_len 150 --joint_branch_len 100` | jeden enkoder na sklejonej sciezce [kontekst \|\| galaz]; RC wylaczone przez `--joint` |
| joint_cov_logit | jak joint, bez `--no_cov`, `--cov_mode logit` | joint + pokrycie jak w cov_logit |

Dokladne znaczenie flag opisuje sekcja 2. Poniewaz `--joint` wylacza RC, naturalnym punktem odniesienia dla joint jest no_rc, a nie ctrl.

### 9.1 Wyniki

Zero-shot, A farthest, h32, 3 seedy.

| Wariant | Zero-shot (mean +/- std) |
|---|---|
| noaug | 80,74% +/- 0,16pp |
| no_rc | 80,39% +/- 0,33pp |
| cov_logit | 79,99% +/- 0,22pp |
| cov_pair | 79,86% +/- 0,32pp |
| joint_cov_logit | 79,19% +/- 1,03pp |
| joint | 78,98% +/- 1,00pp |
| ctrl | 78,67% +/- 0,33pp |

### 9.2 Przedzialy ufnosci (bootstrap)

`bootstrap_ci.py`, 10000 powtorzen, percentylowy przedzial 95%, poziom genomow: losowane ze zwracaniem sa genomy testowe, a potem junctiony wewnatrz kazdego wylosowanego genomu. Roznica jest sparowana, czyli obie konfiguracje dostaja w kazdym powtorzeniu te same junctiony. Wynik to roznica srednich po seedach; p to dwustronna p-wartosc bootstrapowa.

| Porownanie | Roznica | 95% CI | p | Roznica per seed (42 / 123 / 7) |
|---|---|---|---|---|
| no_rc - ctrl | +1,73 pp | [0,79; 2,73] | 0,0002 | +1,97 / +1,21 / +2,00 |
| noaug - no_rc | +0,35 pp | [-0,46; 1,25] | 0,42 | - |
| cov_logit - ctrl | +1,32 pp | [0,32; 2,37] | 0,010 | - |
| cov_logit - no_rc | -0,40 pp | [-1,47; 0,75] | 0,47 | - |
| cov_pair - no_rc | -0,54 pp | [-1,43; 0,38] | 0,25 | - |
| joint - no_rc | -1,42 pp | [-2,48; -0,46] | 0,003 | -0,27 / -1,21 / -2,77 |

Na pojedynczym seedzie przedzial moze obejmowac zero: no_rc - ctrl na seedzie 123 ma [-0,41; 2,89], a cov_logit - ctrl na seedzie 123 ma [-0,68; 2,77]. Dlatego wnioski opieramy na sredniej po seedach.

### 9.3 Wnioski z wariantow

Odwracanie RC w obecnej postaci (kontekst i galaz osobno) szkodzi: jego usuniecie daje +1,73 pp, z tym samym znakiem na wszystkich trzech seedach. Pozostala augmentacja jest neutralna, bo noaug (bez zamiany pozycji) i no_rc (z zamiana) nie roznia sie (+0,35 pp, przedzial obejmuje zero).

Pokrycie per galaz daje przy wlaczonym RC prawdopodobny, umiarkowany zysk (cov_logit +1,32 pp wzgledem ctrl). Nie ma jednak dowodu poprawy ponad no_rc: cov_logit i cov_pair sa od niego nieco slabsze, a oba przedzialy obejmuja zero. Polaczenie no_rc z pokryciem per galaz nie bylo testowane.

Model joint, ktory widzi miejsce polaczenia kontekstu z galezia, nie pomaga. Jest gorszy od no_rc (-1,42 pp) i niestabilny miedzy seedami (std ok. 1 pp, roznice per seed od -0,27 do -2,77 pp).

## 10. Potwierdzenie na innych zbiorach

Zestaw `h32_confirm` (`experiments/hpc/tuning_sets.tsv`): konfiguracje ctrl, no_rc i noaug z sekcji 9 (te same flagi) trenowane na zbiorze treningowym danego wariantu (90 genomow) i testowane zero-shot na jego 10 genomach testowych. Kazdy zbior ma wlasna kontrole ctrl. Wezel h32, commit abc0fab, 27 przebiegow (3 zbiory x 3 konfiguracje x seedy 42, 123, 7), kontrola `verify_tuning.py` bez bledow.

### 10.1 Baseline i liczebnosc

| Zbior | Junctiony testowe | Baseline max-coverage (srednia po organizmach) | Baseline (pula junctionow) |
|---|---|---|---|
| A random | 6016 | 56,89% | 56,93% |
| B farthest | 4709 | 55,44% | 56,02% |
| B random | 6725 | 54,98% | 54,05% |

Srednia po organizmach to ta sama miara co kolumna baseline w raporcie transferu. Baseline puli liczy wszystkie junctiony razem (wazenie jak w wyniku modelu).

### 10.2 Wyniki

Zero-shot, h32, 3 seedy (mean +/- std). Wiersz A farthest pochodzi z sekcji 9. Kolumna "Oryginal" to konfiguracja bazowa z `docs/RAPORT_transfer_A_B.md` (50 epok, plateau, 3 bloki, pelna augmentacja, starszy kod). Inny jest model, harmonogram i kod, a wynik zalezy tez od GPU, wiec nie jest to porownanie 1:1.

| Zbior | Oryginal | ctrl | no_rc | noaug | Baseline |
|---|---|---|---|---|---|
| A farthest | 71,71% | 78,67% +/- 0,33pp | 80,39% +/- 0,33pp | 80,74% +/- 0,16pp | 56,33% |
| A random | 71,85% | 83,01% +/- 0,52pp | 85,26% +/- 0,68pp | 84,92% +/- 0,34pp | 56,89% |
| B farthest | 54,90% | 55,28% +/- 0,91pp | 53,85% +/- 0,57pp | 53,82% +/- 0,69pp | 55,44% |
| B random | 53,58% | 60,70% +/- 5,73pp | 64,54% +/- 4,08pp | 59,19% +/- 5,71pp | 54,98% |

Wyniki per seed w B random (42 / 123 / 7): ctrl 54,10 / 63,67 / 64,33%, no_rc 62,41 / 69,23 / 61,96%, noaug 54,77 / 65,64 / 57,16%.

### 10.3 Przedzialy ufnosci (bootstrap)

Metoda jak w sekcji 9.2 (10000 powtorzen, percentylowy przedzial 95%, poziom genomow, roznica sparowana, srednia po seedach).

| Zbior | Porownanie | Roznica | 95% CI | p | Roznica per seed (42 / 123 / 7) |
|---|---|---|---|---|---|
| A random | no_rc - ctrl | +2,24 pp | [1,10; 3,29] | 0,0002 | +2,63 / +1,98 / +2,13 |
| A random | noaug - no_rc | -0,34 pp | [-1,05; 0,42] | 0,36 | - |
| B farthest | no_rc - ctrl | -1,43 pp | [-3,03; 0,46] | 0,14 | - |
| B random | no_rc - ctrl | +3,84 pp | [1,55; 6,09] | 0,001 | +8,31 / +5,56 / -2,36 |

Na A random usuniecie RC daje zysk z tym samym znakiem na wszystkich seedach, a noaug nie rozni sie od no_rc, tak jak na A farthest. Na B farthest przedzial obejmuje zero (brak wykrytej roznicy). Na B random przedzial nie obejmuje zera (p = 0,001), ale znaki roznic per seed sa niezgodne (+8,31 / +5,56 / -2,36), wiec z tego porownania nie wyciagamy wnioskow.

### 10.4 Przebiegi z najlepsza epoka 1

Dwa przebiegi wybraly checkpoint z epoki 1: b_farthest_ctrl_s7 (54,53%) i b_random_ctrl_s42 (54,10%). To nie jest awaria. W tych dwoch przebiegach walidacja nie poprawila sie po pierwszej epoce (val_junc_acc ok. 0,54 przez caly trening, a val_loss w b_farthest_ctrl_s7 rosnie z 0,674 do 0,699), wiec wybor najlepszej epoki po walidacji trafil w epoke 1. Nie dotyczy to pozostalych przebiegow B. Pozostale przebiegi ctrl i no_rc w B random osiagnely 62-69%, wiec jakis sygnal w B random da sie wyuczyc, byc moze wewnatrz rodzaju.

### 10.5 Wnioski z potwierdzen

Strojenie poprawia wynik w obrebie gatunku. Konfiguracja no_rc daje w grupie A ok. 9-13 pp wiecej niz oryginalna konfiguracja z raportu transferu (ctrl ok. 7-11 pp), a efekt usuniecia RC potwierdza sie na niezaleznym zbiorze A random (+2,24 pp). Porownanie z oryginalem nie jest 1:1 (inny kod i harmonogram, a wynik zalezy tez od GPU; patrz 10.2). Konfiguracje wybrano na A farthest, wiec A random jest niezaleznym potwierdzeniem, a wynik na A farthest jest lekko optymistyczny (dobor na tych samych genomach).

Transfer miedzy rodzajami (B farthest) nadal nie dziala. Wynik jest na poziomie lub nieco ponizej baseline'u (no_rc 53,85%, noaug 53,82% wobec 55,44%), nie wykryto transferu, zgodnie z oryginalnym raportem. B random ma srednia wyzsza niz w oryginale, ale jest niestabilny miedzy seedami (std 4-6 pp), wiec nie wyciagamy z niego wnioskow o konfiguracjach.

Pytanie otwarte, nierozstrzygniete: czy w grupie B brakuje sygnalu sekwencyjnego, czy model jest za slaby dla tak zroznicowanej grupy (10 rodzajow, po ok. 10 genomow).

## 11. Luka farthest-random i odleglosc Mash

### 11.1 Luka w grupie A

Na h32 kazda z trzech konfiguracji wypada na A random wyraznie lepiej niz na A farthest. Zbiory testowe sa rozne, wiec to porownanie nie jest sparowane.

| Konfiguracja | A farthest | A random | Luka (random - farthest) |
|---|---|---|---|
| ctrl | 78,67% | 83,01% | +4,3 pp |
| no_rc | 80,39% | 85,26% | +4,9 pp |
| noaug | 80,74% | 84,92% | +4,2 pp |
| oryginal (raport transferu) | 71,71% | 71,85% | +0,14 pp |

### 11.2 Dokladnosc a odleglosc od zbioru treningowego

`experiments/hpc/distance_vs_accuracy.py` liczy dla kazdego z 20 genomow testowych grupy A (10 farthest i 10 random) minimalna odleglosc Mash do genomow treningowych tego samego podzialu oraz dokladnosc modelu trenowanego na tym podziale, srednia po 3 seedach (ctrl i no_rc z sekcji 9 i 10). Korelacja to rho Spearmana dokladnosci z odlegloscia, z permutacyjna p-wartoscia.

| Zakres | Genomy | ctrl: rho (p) | no_rc: rho (p) |
|---|---|---|---|
| pooled (oba podzialy) | 20 | -0,60 (0,007) | -0,68 (0,002) |
| wewnatrz farthest | 10 | -0,49 (0,16) | -0,58 (0,09) |
| wewnatrz random | 10 | -0,09 (0,81) | -0,33 (0,35) |

Ilustracja dla no_rc: 4 genomy najblizsze treningowi (odleglosc ok. 0,002) maja ok. 88%, a najdalsze (ok. 0,018) 75-78%. Srednio genomy farthest maja odleglosc ok. 0,0125 i dokladnosc 81,0%, a genomy random ok. 0,0062 i 85,7%. Sa to srednie po genomach bez wazenia liczba junctionow, dlatego roznia sie od wynikow wazonych w tabelach.

Zastrzezenia:

- Wiersz pooled liczy dwa genomy podwojnie: GCF_017639185.1 i GCF_041316455.1 sa w obu listach testowych.
- Modele farthest i random maja rozne zbiory treningowe, wiec pooled miesza odleglosc z roznica miedzy modelami.
- Zakres odleglosci w farthest jest waski (0,010-0,019), co ogranicza korelacje wewnatrz tego podzialu.
- Zaleznosc nie jest deterministyczna: GCF_041005995.1 i GCF_041316455.1 wypadaja dobrze mimo wiekszej odleglosci.
- Korelacja nie dowodzi przyczyny.

Wniosek (ostrozny): silniejszy model wydaje sie wykorzystywac bliskich krewnych obecnych w treningu, co prawdopodobnie tlumaczy luke farthest-random. Wewnatrz podzialow korelacje nie sa istotne (p = 0,09-0,81), wiec sygnal pochodzi glownie z porownania miedzy podzialami, a mechanizm "wykorzystanie bliskich krewnych" jest hipoteza. Slaby model z oryginalnego raportu nie wykazywal luki farthest-random (stara analiza dala r = -0,314 na samym zbiorze farthest), wiec dawny wniosek "farthest ~ random" dotyczy tamtego modelu. Odleglosc Mash to w przyblizeniu 1 - identycznosc sekwencji, wiec nawet genomy farthest maja w treningu sasiada o identycznosci ok. 98,1-99,0%. Transfer w grupie A zachodzi wiec w obrebie jednego gatunku, w ktorym kazdy genom testowy ma w treningu bliskiego krewnego.

## 12. Dalsze kroki

Ponizsze punkty to hipotezy i kierunki dalszej pracy, nie wyniki.

1. Powtorzenie grupy A na innym gatunku z wieloma kompletnymi genomami. Sprawdziloby, czy wynik nie jest specyficzny dla E. coli i czy luka farthest-random jest ogolna. To kolejny etap badan, sluzacy budowaniu zaufania do architektury.
2. Polaczenie no_rc z pokryciem per galaz (`--cov_mode logit` lub `pair`). Hipoteza: wzrost rzedu ok. 1 pp ponad no_rc. Nietestowane.
3. Poprawne odwrocenie komplementarne calego kontekstu wraz z galezia zamiast obecnej augmentacji RC, ktora odwraca obie sekwencje osobno.
4. Podzial walidacji po genomie (`--split_by genome`), zeby wybor najlepszej epoki nie opieral sie na zawyzonej walidacji.
5. Rozstrzygniecie dla grupy B: wiekszy lub inny model, trening na jednym rodzaju, wieksza pula testowa.
6. Wieksza proba genomow testowych i dokladniejsze zbadanie zaleznosci dokladnosci od odleglosci Mash.
7. deep6_res na kolejnych seedach.
