# Raport: pojedynczy organizm (S. cerevisiae, porownanie z dnaasm)

Pierwszy etap projektu: asembler na jednym genomie i model MV1 trenowany oraz walidowany na jednym organizmie. Opis algorytmu asemblacji jest w [../assembler.md](../assembler.md), architektury modelu w [../model-mv1.md](../model-mv1.md), formatu danych i etykiet w [../data.md](../data.md). Kontynuacja: [transfer-a-b.md](transfer-a-b.md).

---

## 1. Porownanie asemblera z dnaasm (wkusmirek/dnaasm)

Eksperyment: te same **928 331 bezbledne odczyty** (dlugosc 150 bp, pokrycie 30x, E. coli K-12 MG1655, 4 641 652 bp), parametr k = 31, tryb single-end.

| Metryka | **Nasz asembler** | **dnaasm** |
|---|---|---|
| Liczba kontigow (>= 500 bp) | 798 | 687 |
| Sumaryczna dlugosc | 4 419 383 bp | 9 010 347 bp |
| Najwiekszy kontig | 138 202 bp | 127 976 bp |
| **N50** | **12 307 bp** | 23 402 bp* |
| **NG50** | 11 089 bp | 41 229 bp* |
| Pokrycie genomu | 94,93% | 97,13%* |
| **Wspolczynnik duplikacji** | **1,003** | **1,999** |
| Bledne zlozenia | **0** | **0** |
| Niezgodnosci / indels | **0** | **0** |

\*Pozornie lepsze wyniki dnaasm wynikaja ze wspolczynnika duplikacji ~2,0: dnaasm przetwarza domyslnie obie nici DNA, produkujac kazdy kontig dwukrotnie. Po uwzglednieniu duplikacji oba asemblery rekonstruuja porownywalna czesc genomu.

**Uwaga:** kod liczy tylko N50 (`ContigStats` w `src/core/contig.rs`). NG50, pokrycie genomu, duplikacja i bledne zlozenia pochodza z zewnetrznej oceny wzgledem referencji (QUAST, zob. 1.1), nie z asemblera.

**Wnioski:** Nasz asembler poprawnie rekonstruuje bezbledne odczyty (brak blednych zlozen, niezgodnosci i duplikacji). Pokrycie genomu 95,0% wynika z nieciaglosci w wezlach rozejscia, celowo pozostawionych jako miejsca, ktore model ma rozstrzygac.

### 1.1 Rozklad dlugosci kontigow

Wyzsza liczba kontigow naszego asemblera (798 vs ~344 unikalne dnaasm) wynika z duzej liczby **bardzo krotkich kontigow** powstajacych miedzy gesto upakowanymi wezlami rozejscia:

| Przedzial dlugosci | Liczba kontigow |
|---|---|
| < 65 bp | 4 395 |
| 65 - 499 bp | 1 005 |
| 500 - 999 bp | 173 |
| 1 000 - 9 999 bp | 509 |
| >= 10 000 bp | 116 |
| **Razem** | **6 198** |

Mediana dlugosci kontiga to zaledwie **39 bp**. Gdy dwa wezly rozejscia leza w genomie blisko siebie (odleglosc < ~65 bp), sciezka miedzy nimi daje miniaturowy kontig. QUAST ignoruje alignmenty krotsze niz 65 bp przy obliczaniu pokrycia genomu - stad brakujace 5%. Sa to obszary gestych powtorzen genomowych, gdzie skrzyzowania nastepuja jedno po drugim.

dnaasm osiaga 97% pokrycia, bo uruchamia korekcje bledow grafu, ktora usuwa slabe krawedzie i scala krotkie sciezki z dluzszymi sasiadami. Nasz asembler swiadomie pomija ten etap, poniewaz krotkie kontigi miedzy wezlami rozejscia to miejsca, ktore model ma rozstrzygac.

## 2. Konfiguracja eksperymentu

W wezlach rozejscia grafu de Bruijna asembler nie wie, ktora krawedz wybrac, wiec tnie kontig. Model MV1 (siec syjamska CNN, [../model-mv1.md](../model-mv1.md)) wybiera poprawna galaz na podstawie kontekstu sekwencji. W tym etapie uzywano pierwotnej konfiguracji MV1: 3 bloki konwolucyjne, embedding 64, scorer MLP z wejsciem 64 + 64 + 6 = 134 (z pokryciem) i dropout 0.3, z cechami pokrycia (`use_cov=True`) albo bez nich (`use_cov=False`).

**Uwaga:** pierwotny opis podawal kolejnosc warstw bloku jako Conv1D + BatchNorm + ReLU. Kod ma `Conv1d -> ReLU -> BatchNorm1d` ([../model-mv1.md](../model-mv1.md), Enkoder).

**Uwaga:** pierwotny opis `cov_feat` brzmial "6 liczb: pokrycie kazdej galezi, stosunek max/suma, laczna liczba odczytow". W kodzie to `cov_ratio_max`, `log1p(total_reads)/10` i `log1p(branch_X_cov)/10` dla X = A, C, G, T, indeksowane zasada, a nie pozycja galezi w parze, wiec scorer nie dostaje wprost pokrycia ocenianej galezi ([../model-mv1.md](../model-mv1.md), Pokrycie).

**Uwaga:** wyniki z sekcji 3-6 powstaly przed poprawka stronniczosci pozycyjnej (commit f2483ea, [transfer-a-b.md](transfer-a-b.md), sekcja 2): walidacja (`augment=False`) miala poprawna galaz zawsze na pozycji A. Liczb nie przeliczano.

### 2.1 Dane treningowe i ground truth

Etykiete wyznacza wyszukanie `context_seq` w genomie referencyjnym ([../assembler.md](../assembler.md), Etykietowanie z referencji; stany Known, Ambiguous i NotFound w [../data.md](../data.md)). Skrzyzowania *ambiguous* sa odrzucane z treningu.

Glownym wyzwaniem jest wysoki odsetek skrzyzowan **ambiguous**: w starszym przebiegu (nizsze pokrycie, kilka organizmow) 78-83% w zaleznosci od organizmu, w aktualnym zbiorze S. cerevisiae 50,5% po filtrze dlugosci (56,6% przed filtrem, tabela 2.2). Wynika to z dwoch przyczyn:

1. **Powtorzenia genomowe** - ten sam fragment sekwencji `context_seq` pojawia sie w wielu miejscach genomu, po ktorych nastepuja rozne nukleotydy. Algorytm ground truth slusznie odrzuca takie przypadki jako niejednoznaczne, bo wlasciwa kontynuacja zalezy od miejsca w genomie, a nie od samej sekwencji kontekstu.

2. **Dobor referencji** - ground truth jest wyznaczany przez wyszukiwanie liniowe `context_seq` w pelnym genomie referencyjnym. Przy krotkim kontekscie (100 nt) wiele fragmentow jest na tyle powtarzalnych, ze metoda nie jest w stanie jednoznacznie wskazac miejsca. Zwiekszenie dlugosci kontekstu (`--context_len`) lub pokrycia odczytow (`--coverage`) pozwala pozyskac wiecej labeled probek, ale kosztem rozmiaru grafu i czasu asemblacji.

**Uwaga:** `--context_len` to flaga treningu w Pythonie i nie zmienia etykiet. Generator ma staly kontekst 100 nt (`context_len` w `generator.rs`), wiec dluzszy kontekst do wyszukiwania wymaga zmiany generatora i nowych danych ([transfer-a-b.md](transfer-a-b.md), 7.2).

### 2.2 Statystyki zbioru treningowego

Aktualny zbior danych to *S. cerevisiae* S288C wygenerowany potokiem Rust z pokryciem 100x (wyzszym niz wczesniejsze eksperymenty):

| Organizm | Rozmiar genomu | Wiersze w CSV | **Labeled** | Ambiguous |
|---|---|---|---|---|
| *S. cerevisiae* S288C | 12,1 Mbp | 10 840 | **3 965 (36,6%)** | 5 470 (50,5%) |

Wiersze nieoznaczone (10 840 - 3 965 - 5 470 = 1 405) to skrzyzowania odfiltrowane przez minimalne wymagania dlugosci sekwencji (context >= 10 bp, branch >= 5 bp). Wyzszy odsetek labeled (36% vs ~17% w starszym przebiegu) wynika z wyzszego pokrycia odczytow: wiecej odczytow na kazda pozycje genomu oznacza ze nawet krotsze konteksty wystarczaja do jednoznacznego wskazania miejsca w genomie referencyjnym.

**Uwaga:** liczby Labeled i Ambiguous sa po filtrze dlugosci loadera. 1 405 odfiltrowanych wierszy to oba rodzaje (741 Known i 664 Ambiguous); przed filtrem CSV ma 4 706 Known, 6 134 Ambiguous i 0 NotFound (sprawdzone na `data/training/cerevisiae_training.csv`).

We wczesniejszym eksperymencie (raport ponizej) uzywano lacznie *E. coli* + *S. cerevisiae* z lacznie 789 labeled skrzyzowaniami.

### 2.3 Augmentacja danych

Opis wariantow: [../model-mv1.md](../model-mv1.md), Augmentacja. Kazda para daje 4 probki (2 pozycje x 2 warianty RC). Po augmentacji laczny zbior treningowy dla probek S. cerevisiae i E. coli wynosil ~**3 156 par** (789 skrzyzowan x 4 warianty).

**Uwaga:** pierwotny opis traktowal wariant RC jako "taka sama informacja biologiczna, tylko czytana od drugiego konca". Kod odwraca i komplementuje kontekst i kazda galaz osobno, zachowujac kolejnosc kontekst, potem galaz, wiec nie jest to widok junctionu z nici przeciwnej ([transfer-a-b.md](transfer-a-b.md), 7.6). Junction z n galeziami daje n-1 par, wiec "4 pary na skrzyzowanie" jest dokladne tylko dla 2 galezi.

## 3. Czy model sie uczy i czy przebija baseline?

Krotka odpowiedz: **model uczy sie, ale nie bije baseline w sposob powtarzalny i statystycznie wiarygodny.**

Dowodem ze model uczy sie czegos jest zachowanie epok: z wlaczonymi cechami pokrycia `best_epoch=1` (model natychmiast kopiuje heurystyke max-coverage rowna baseline), bez pokrycia `best_epoch=6+` (CNN musi szukac sygnalu w sekwencji DNA i potrzebuje wiecej iteracji). Na dlugich kontekstach (>80 bp, 44% danych) model bez pokrycia nieznacznie bije baseline o +2,3 pp, co potwierdza ze CNN wyciaga z sekwencji jakis sygnal. Nie jest to jednak efekt na tyle silny zeby przelozyc sie na ogolny wynik.

Wyniki 5-fold CV przy dwoch wartosciach k (stratyfikowany podzial, seed=42):

| Konfiguracja | Labeled | Baseline | Model 5-fold CV | vs baseline |
|---|---|---|---|---|
| k=21, *S. cerevisiae* | 3 965 | 57,7% | **57,5% +/- 0,9%** | -0,2 pp |
| k=31, *S. cerevisiae* | 590 | 67,6% | **64,9% +/- 2,3%** | -2,7 pp |

k=31 ma wyzszy baseline (67,6%) bo przy dluzszym k-merze skrzyzowania sa rzadsze i bardziej specyficzne - pokrycie jest tam silniejszym sygnalem. k=21 jest lepszy do treningu: 6,7x wiecej probek, nizsza wariancja wynikow miedzy foldami.

Wczesniejszy wynik 71,3% (pojedynczy random split na danych k=31 z E. coli + S. cerevisiae lacznie) nie jest powtarzalny: ten sam zbior z 5-fold CV daje 64,9% przy baseline 67,6%. Roznica wynikala prawdopodobnie z losowego podzialu na val z nizszym baseline, a nie z faktycznej przewagi modelu.

## 4. Szczegolowe wyniki: S. cerevisiae k=21, 5-fold CV

Obecny zbior danych: 3 965 labeled skrzyzowan z jednego organizmu (*S. cerevisiae*, k=21). Ewaluacja opiera sie na stratyfikowanym 5-fold CV (seed=42).

| Metryka | Wartosc |
|---|---|
| Baseline (max-coverage, globalny) | **57,7%** (2 287/3 965) |
| Baseline (max-coverage, val fold) | ~58,9% (srednia po foldach) |
| Val. junction accuracy - 5-fold | **57,5% +/- 0,9%** |
| Val. F1 - 5-fold | 0,744 +/- 0,010 |
| Best epoch (typowy) | 1-3 |

### 4.1 Diagnoza: coverage jako shortcut

Test polegal na trenowaniu modelu na tym samym foldzie z i bez cech pokrycia:

| Konfiguracja | Junc acc | vs baseline (val fold) | Best epoch |
|---|---|---|---|
| Baseline (max-cov, val fold) | 58,9% | - | - |
| Model z pokryciem (use_cov=True) | 57,1% | -1,8 pp | 1 |
| Model bez pokrycia (use_cov=False) | 56,5% | -2,4 pp | 6 |

`best_epoch=1` z wlaczona cecha pokrycia wskazuje ze model w pierwszej epoce uczy sie heurystyki max-coverage (ta sama co baseline) i przestaje poprawiac wynik. Bez coverage model jest zmuszony szukac sygnalu w sekwencji - staje sie wyrazniejszy po epoce 6, ale nadal nie bije baseline.

Roznica miedzy konfiguracjami z i bez pokrycia wynosi tylko 0,6 pp, co oznacza ze CNN sekwencyjny uczy sie czegos z sekwencji DNA, ale sygnal jest slabszy niz prosta heurystyka pokrycia.

### 4.2 Sweep dlugosci kontekstu

Test context_len in {100, 150, 200, 250} przy embed_dim=64, use_cov=False, seed=42 (fold 1 z CV):

| context_len | Junc acc | vs baseline (val fold) | Best epoch |
|---|---|---|---|
| 100 bp | 56,5% | -2,4 pp | 6 |
| **150 bp** | **58,4%** | **-0,5 pp** | **8** |
| 200 bp | 57,2% | -1,6 pp | 3 |
| 250 bp | 58,0% | -0,9 pp | 6 |

Uwaga: kod sweepu w `ml/experiments/05_cerevisiae_model_analysis.ipynb` liczy pelne 5-fold CV, a powyzsza tabela opisuje pojedynczy fold 1. Ponowne uruchomienie notebooka nie odtworzy tej tabeli 1:1.

Srednia dlugosc kontekstu w danych wynosi 44,7 bp, wiec wszystkie testowane wartosci to nadmiarowe okno (padding). Wyniki nie sa monotoniczne: 150 bp daje najlepszy wynik, a 200 bp spada - roznice rzedu 1 pp mieszcza sie czesciowo w szumie statystycznym (788 junctions w val foldzie, 1% ~ 8 junctions).

Kluczowe spostrzezenie: **context_len=150 prawie osiaga baseline (-0,5 pp)**, co oznacza ze CNN sekwencyjny potrafi wyciagnac sygnal z sekwencji DNA przy odpowiedniej dlugosci okna. Architektura nie osiagnela twardego sufitu - potrzebuje odpowiedniego rozmiaru kontekstu.

Dalszy wzrost dokladnosci moze zapewnic lepsza architektura lub trening na wielu organizmach jednoczesnie (transfer learning). Wiarygodny test transferu wymaga jednak osobnego zbioru walidacyjnego z innego organizmu i 5-fold CV - nie zostal przeprowadzony w ramach tego etapu projektu.

Test transferu miedzy genomami zostal przeprowadzony w nastepnym etapie i opisany w [transfer-a-b.md](transfer-a-b.md): trening na ~90 szczepach E. coli bije baseline o ~15 pp na nowych szczepach tego samego gatunku (grupa A), ale efekt nie rozciaga sie na cala rodzine Enterobacteriaceae (grupa B).

### 4.3 Analiza bledow: dokladnosc vs rzeczywista dlugosc kontekstu

Dodatkowy test na foldzie 1 (ctx=150, use_cov=False): model uczony i ewaluowany, a nastepnie junctiony val foldzie pogrupowane po rzeczywistej dlugosci `context_seq`:

| Bin (bp) | n | Model | Baseline | delta |
|---|---|---|---|---|
| 20-30 | 276 | 62,7% | 63,0% | -0,4 pp |
| 30-40 | 54 | 55,6% | 72,2% | -16,7 pp |
| 40-50 | 52 | 57,7% | 63,5% | -5,8 pp |
| 50-60 | 29 | 58,6% | 55,2% | +3,4 pp |
| 60-80 | 28 | 53,6% | 53,6% | +0,0 pp |
| >80 | 349 | 55,9% | 53,6% | +2,3 pp |

Uwaga: zapisane wyjscia notebooka `ml/experiments/05_cerevisiae_model_analysis.ipynb`, z ktorych pochodzi ta tabela, sa ze zbioru n=3939 (baseline 58,4%). Aktualne dane daja n=3965 (baseline 57,7%), bo kolejnosc przechodzenia grafu jest niedeterministyczna.

Srednia dlugosc kontekstu (44,7 bp) jest mylaca, bo rozklad jest **bimodalny**: 35% junctionow ma kontekst 20-30 bp, a 44% ma kontekst powyzej 80 bp. Typowy junction to albo ten tuz po innym skrzyzowaniu (krotki kontekst), albo gleboko w dlugim kontigu (dlugi kontekst). Przedzialy 30-60 bp lacznie maja jedynie ~18% danych.

Na dlugich kontekstach (>80 bp, n=349) model nieznacznie bije baseline (+2,3 pp) - CNN ma wiecej sekwencji do analizy i wyciaga z niej sygnal. Na krotkich kontekstach (20-30 bp, n=276) model prawie wyrownuje baseline (-0,4 pp) - obu metody ogranicza brak informacji w krotkim fragmencie sekwencji. Wynik w przedziale 30-40 bp (-16,7 pp) jest najgorszy, ale przy n=54 jest statystycznie niegodny (1 pp ~ 0,5 junctionow).

## 5. Kiedy wygrywa heurystyka, a kiedy model?

### 5.1 Analiza wg pewnosci pokrycia

Model i heurystyka moga miec podobna srednia, a rozne rozklady bledow. Sprawdzono to predykcja out-of-fold: kazdy z 3 965 labeled junctionow dostal predykcje z modelu, ktory go nie widzial w treningu (5-fold CV, ctx=150, use_cov=False - czysto sekwencyjny, seed=42). Junctiony pogrupowano po `cov_ratio_max` (udzial dominujacej galezi w pokryciu; 0,50 to remis, 1,0 to jedna galaz bierze wszystko).

| cov_ratio_max | n | Model | Heurystyka | delta |
|---|---|---|---|---|
| <0,55 | 2 213 | 50,7% | 49,3% | +1,4 pp |
| 0,55-0,60 | 510 | 51,0% | 51,2% | -0,2 pp |
| 0,60-0,65 | 181 | 63,0% | 64,1% | -1,1 pp |
| 0,65-0,70 | 296 | 67,2% | 71,3% | -4,1 pp |
| 0,70-0,80 | 350 | 69,1% | 73,1% | -4,0 pp |
| >=0,80 | 415 | 83,4% | 84,8% | -1,4 pp |
| **Ogolem** | **3 965** | **57,6%** | **57,7%** | **-0,1 pp** |

Hipoteza brzmiala: w niejednoznacznych przypadkach (pokrycie 51 do 49) heurystyka jest rzutem moneta, ale moze model wyciagnie sygnal z sekwencji. Dane jej nie potwierdzaja. W binie `<0,55` model daje 50,7% - ten sam poziom losowy co heurystyka (49,3%). Pierwsze 100-150 bp kazdej galezi nie rozroznia tych skrzyzowan. We wszystkich pozostalych binach heurystyka jest nieznacznie lepsza. Poniewaz `cov_ratio_max` to udzial dominujacej galezi (max/suma), wartosc ponizej 0,55 oznacza faktyczny remis: 93% skrzyzowan w tym binie ma out-degree 2, a empiryczna dokladnosc heurystyki na poziomie 50% potwierdza ze sa to genuinnie niejednoznaczne przypadki.

Rozklad zgodnosci obu metod na wszystkich 3 965 junctionach:

| Przypadek | n | Udzial |
|---|---|---|
| Oba dobrze | 1 522 | 38,4% |
| Tylko model | 760 | 19,2% |
| Tylko heurystyka | 765 | 19,3% |
| Oba zle | 918 | 23,2% |

Metody nie zgadzaja sie na 38,5% skrzyzowan, ale rozklad jest niemal symetryczny: model ratuje 760 przypadkow, ktore heurystyka myli, a psuje 765, ktore heurystyka trafia. Gdyby dalo sie z gory wskazac ktora metoda ma racje, mozna by wybierac lepsza per skrzyzowanie i osiagnac gorna granice (oracle): 38,4% + 19,2% + 19,3% = **76,8%**.

### 5.2 Czy niezgodnosci sa przewidywalne? Test routera

Kluczowe pytanie: czy te 19% "tylko model" da sie odroznic z gory od przypadkow gdzie model sie myli? Jesli tak, hybryda dochodzi do 77%. Test: na przypadkach spornych (1 525 skrzyzowan, gdzie racje ma dokladnie jedna metoda) wytrenowano klasyfikator (regresja logistyczna, 5-fold CV) przewidujacy ktora metoda wygra, na cechach: `cov_ratio_max`, out-degree, dlugosc kontekstu, liczba odczytow oraz **pewnosc samego modelu** (margines `|score_A - score_B|`).

| Metryka | Wartosc |
|---|---|
| AUC klasyfikatora na przypadkach spornych | **0,497** |
| Wyuczony router (5-fold) | 57,0% |
| Heurystyka (zawsze) | 57,7% |
| Oracle (idealny router) | 76,8% |

AUC 0,497 to praktycznie 0,5 - **niezgodnosci sa nieprzewidywalne**. Przypadki gdzie wygrywa model sa statystycznie nieodroznialne od tych, gdzie model przegrywa. Nawet wlasna pewnosc modelu (margines) nie koreluje z trafnoscia - model "nie wie, kiedy wie". Wyuczony router osiaga 57,0%, czyli **ponizej heurystyki**: skoro sygnalu nie ma, routowanie tylko doklada szum. Dodanie `repeat_len` (dlugosci powtorzenia) jako kolejnej cechy routera tez nie pomaga (57,1%, nadal ponizej heurystyki).

Wniosek: oracle 76,8% pokazuje ze teoretycznie informacja na poprawe istnieje, ale jest niedostepna z obecnych cech i tej architektury. Sufit ~58% nie jest artefaktem zlego laczenia metod - to realna granica tego zbioru danych.

Prawdziwy sufit to sam zbior danych: **56% labeled junctionow ma `cov_ratio_max < 0,55`**, a tam ani pokrycie, ani sekwencja nie niosa sygnalu - obie metody sa na poziomie losowym. Podobne wyniki srednie nie wynikaja z tego, ze metody sa mocne w roznych miejscach, tylko z tego, ze na wiekszosci trudnych skrzyzowan obie zawodza jednakowo, w sposob ktorego nie da sie przewidziec.

Trafnosc modelu jest przewidywalna, ale tylko gruboziarnisto i tylko przez `cov_ratio_max`. Klasyfikator przewidujacy `model_ok` z wszystkich cech osiaga AUC 0,614, a z samej `cov_ratio_max` niemal tyle samo (0,615) - pozostale cechy, wlacznie z pewnoscia modelu, nie wnosza nic. Model dziala jak "kategoria latwosci": na latwych skrzyzowaniach (`cov_ratio_max >= 0,80`) trafia 83%, na trudnych (`< 0,55`) tylko 51%. Ale **wewnatrz** trudnego binu ktore konkretnie skrzyzowania trafi jest juz czysto losowe (AUC 0,497). Model nie ma wlasnej strefy kompetencji niezaleznej od heurystyki - jest dobry dokladnie tam, gdzie latwa jest tez heurystyka.

## 6. Natura sufitu: trudne skrzyzowania to krotkie powtorzenia

Ground truth wyznaczany jest przez wyszukanie `context_seq` (do 100 bp zlozonych przed skrzyzowaniem) w genomie referencyjnym: jesli wszystkie wystapienia kontekstu prowadza do tego samego nastepnego nukleotydu, etykieta jest `Known`, jesli do roznych - `Ambiguous` (odrzucone). Poniewaz odczyty sa bezbledne, galaz istnieje tylko gdy jest realna kontynuacja w genomie - out-degree 2 oznacza, ze **oba warianty naprawde wystepuja** (powtorzenie: 20-mer wezla pojawia sie w dwoch miejscach, raz po nim idzie A, raz B).

To wyjasnia dlaczego trudne skrzyzowania (`cov_ratio_max < 0,55`) sa trudne. Obie galezie sa realne i podobnie pokryte, wiec heurystyka max-coverage jest rzutem moneta. Etykieta `Known` istnieje tylko dlatego, ze 100 bp kontekstu wychodzi poza obszar powtorzenia i staje sie unikalne w referencji - sa to wiec **krotkie powtorzenia** (krotsze niz ~100 bp). Dluzsze powtorzenia daja `Ambiguous` i sa odrzucane z treningu (56,6% wierszy CSV przed filtrem dlugosci, 50,5% po filtrze). To inna liczba niz 56% labeled z remisem pokrycia z sekcji 5.

Teze te potwierdza cecha `repeat_len` dodana do generatora: idac wstecz od skrzyzowania po grafie liczy sie kroki do najblizszego wezla, w ktorym schodza sie dwie drogi (in-degree >= 2), czyli do miejsca gdzie unikalne flanki obu kopii zlaczaja sie we wspolne powtorzenie. Rozklad `repeat_len` jest jednoznacznie rozdzielony:

| repeat_len | labeled | ambiguous |
|---|---|---|
| <10 | 3 849 | 3 492 |
| 10-20 | 46 | 689 |
| 20-40 | 43 | 569 |
| 40-60 | 19 | 301 |
| 60-100 | 8 | 196 |
| >=100 | 0 | 223 |

Labeled to niemal zawsze krotkie powtorzenia (mediana 0, p95=5, maks 75), i **zaden** labeled nie ma `repeat_len >= 100`. Ambiguous maja dlugi ogon (mediana 5, p95=85, az 223 skrzyzowania z powtorzeniem >= 100). To bezposrednio potwierdza mechanizm: skrzyzowanie jest rozwiazywalne tylko gdy powtorzenie jest krotsze niz okno kontekstu.

Wazny wniosek: dla labeled `repeat_len` wynosi zwykle 0, wiec baza rozrozniajaca lezy **tuz przy krawedzi** skrzyzowania i jest lokalnie dostepna dla modelu. Bariera nie jest wiec pozycja sygnalu (i nie usunie jej attention ani wieksza waga dla dalszych pozycji), tylko jego **nieuogolnialnosc**. Informacja rozstrzygajaca to "z ktorej z dwoch kopii genomu pochodzi ten dokladny kontekst" - fakt o ukladzie konkretnego genomu, a nie prawidlowosc sekwencji. Ground truth zna odpowiedz, bo robi dokladny lookup calej referencji (pamiec genomu); model probuje nauczyc sie uogolnialnej reguly, ale mapowanie "te poprzedzajace bazy -> galaz A" jest arbitralne i nie przenosi sie na powtorzenia walidacyjne, inne niz treningowe. Dlatego na krotkich powtorzeniach model zgaduje - potwierdza to AUC 0,497 wewnatrz trudnego binu.

Trafnosc w podziale na `repeat_len` (labeled, out-of-fold) pokazuje ze model nie ma przewagi w zadnym przedziale:

| repeat_len | n | Model | Heurystyka | delta |
|---|---|---|---|---|
| 0 | 3 365 | 57,2% | 56,9% | +0,3 pp |
| 1-2 | 279 | 59,9% | 59,1% | +0,7 pp |
| 3-5 | 129 | 62,0% | 62,0% | +0,0 pp |
| 6-10 | 81 | 59,3% | 65,4% | -6,2 pp |
| 11-20 | 43 | 62,8% | 72,1% | -9,3 pp |
| >=21 | 68 | 52,9% | 63,2% | -10,3 pp |

Przy krotkich powtorzeniach (0-5) model remisuje z heurystyka, a przy dluzszych (>=6) wyraznie przegrywa. (Przy zanizonym pokryciu 30x pojawia sie pozorna przewaga modelu przy `repeat_len` 1-10, ale znika przy prawidlowym pokryciu 100x - byla artefaktem szumu pokrycia, ktory oslabial heurystyke.)

## 7. Wnioski

Prawdziwe rozstrzygniecie tych przypadkow lezy nie w architekturze okna kontekstu, lecz w informacji na poziomie odczytow: odczyt 150 bp przekraczajacy cale powtorzenie (flank + R + kontynuacja) fizycznie swiadczy, ktora kontynuacja jest wlasciwa. To standardowy read threading, ktorego graf de Bruijna nie zachowuje, bo tnie odczyty na k-mery i gubi ich spojnosc. Kierunek poprawy to wiec przywrocenie informacji odczytowej (pary odczytow, read threading, dluzsze odczyty), a nie samo dostrajanie CNN na oknie przy skrzyzowaniu.

## 8. Ograniczenia

- Sweep dlugosci kontekstu (4.2), test z i bez pokrycia (4.1) i analiza wg dlugosci kontekstu (4.3) to pojedynczy fold 1, nie pelne 5-fold CV.
- Zapisane wyjscia notebooka 05 pochodza ze zbioru n=3939, a aktualne dane maja n=3965; przejscie grafu jest niedeterministyczne (REQ019) (stan w chwili generowania danych; od commita fd91671 przejscie jest deterministyczne).
- Walidacja sprzed poprawki stronniczosci pozycyjnej (sekcja 2, [transfer-a-b.md](transfer-a-b.md), sekcja 2).
- Podzial CV jest po wierszach CSV, a 71% labeled wierszy dzieli `node_seq` z innym wierszem, wiec walidacja moze byc zawyzona (REQ022, [../data.md](../data.md), Podzialy).
- Generator ogranicza kontekst do 100 nt, wiec `context_len` powyzej 100 to tylko padding ([transfer-a-b.md](transfer-a-b.md), 7.2).
- Zrodla tabel: notebook `ml/experiments/05_cerevisiae_model_analysis.ipynb` oraz skrypty `repeat_len_analysis.py` i `cov_ratio_analysis.py` ([../../ml/experiments/README.md](../../ml/experiments/README.md)).
