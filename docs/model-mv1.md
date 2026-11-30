# Model MV1

Architektura Siamese CNN z `ml/models/mv1.py`, wejscia, decyzja, augmentacja i warianty. CLI i trening: [ml.md](ml.md).

## Zadanie

Dla pary (galaz A, galaz B) z tym samym kontekstem model daje jeden wynik (logit) na galaz i wskazuje galaz o wyzszym wyniku. Junction z n galeziami daje n-1 par (poprawna kontra kazda bledna), zob. [data.md](data.md).

## Schemat

```
context  (4 x context_len) --> context_encoder --> ctx_emb (64)
branch_a (4 x branch_len)  --> branch_encoder  --> a_emb   (64)
branch_b (4 x branch_len)  --> branch_encoder  --> b_emb   (64)

[ctx_emb, a_emb, cov_feat] --> scorer --> sim_a
[ctx_emb, b_emb, cov_feat] --> scorer --> sim_b

decyzja: argmax(sim_a, sim_b)
```

- `context_encoder` i `branch_encoder` to dwie instancje `DNASequenceEncoder` o tej samej budowie i osobnych wagach. Kontekst i galaz moga miec inny charakter statystyczny, wiec osobne wagi pozwalaja enkoderom sie wyspecjalizowac.
- Ten sam `branch_encoder` koduje galaz A i B; ten sam `scorer` ocenia obie sciezki. Zamiana A i B zamienia wyniki.
- Decyzja jest wzgledna: model nie ocenia, czy galaz jest poprawna, tylko ktora z dwoch lepiej pasuje do kontekstu.

## Enkoder

`DNASequenceEncoder` = bloki konwolucyjne (`conv_stack`) -> Global Average Pooling po dlugosci -> Dropout.

- Blok: `Conv1d -> ReLU -> BatchNorm1d`, padding zachowuje dlugosc.
- Pierwszy blok ma jadro 5, kolejne jadro 3; ostatni zawsze daje `--embed_dim` kanalow (`encoder_channels`).

| Blok | Kanaly | Jadro | Kiedy |
|---|---|---|---|
| 1 | 4 -> 32 | 5 | zawsze |
| 2 | 32 -> 64 | 3 | zawsze |
| 3 | 64 -> 64 | 3 | zawsze |
| 4 | 64 -> 64 | 3 | `--n_blocks 4` |

- `--width_mult` mnozy szerokosci ukryte (32, 64); embedding zostaje 64.
- `--residual` (`ResidualConvBlock`): wynik `body(x) + skip(x)`; skip to tozsamosc przy tej samej liczbie kanalow, inaczej Conv1d 1x1. Przy 4 blokach 1x1 maja bloki 1 i 2.
- GAP usrednia po dlugosci, wiec enkoder przyjmuje dowolna dlugosc wejscia; wynik to wektor 64.
- GAP usrednia wszystkie pozycje, takze dopelnione zerami (bez maski), wiec embedding zalezy od dlugosci kontekstu.

## Scorer

MLP wspolny dla A i B:

```
Linear(128 + cov -> 64) -> ReLU -> Dropout
Linear(64 -> 32)        -> ReLU -> Dropout
Linear(32 -> 1)
```

- Wejscie sciezki X: `[ctx_emb, emb_X, cov]`; `cov` zalezy od `--cov_mode` (nizej). Domyslnie 64 + 64 + 6 = 134 (`legacy`) albo 128 (`--no_cov`).
- `--batchnorm` dodaje `BatchNorm1d` po kazdej ukrytej warstwie Linear.
- Dropout (`--dropout`, 0.3) ten sam w enkoderach i scorerze.

Liczba parametrow (sprawdzona przez `count_parameters`):

| Konfiguracja | Parametry |
|---|---|
| domyslna, `--no_cov` | 49 473 |
| domyslna, z pokryciem (`legacy`) | 49 857 |
| ctrl (`--n_blocks 4 --residual --no_cov`) | 78 977 |

## Pokrycie (cov_feat)

| `--cov_mode` | Wejscie | Gdzie trafia |
|---|---|---|
| `legacy` (domyslny) | 6 liczb wiersza, takie same dla obu sciezek | doklejone do wejscia scorera |
| `pair` | 5 liczb wlasnej galezi sciezki | doklejone do wejscia scorera |
| `logit` | brak w scorerze | `wynik = scorer(...) + w * log1p(cov_own)`, jeden uczony `w`, start 0 |
| (`--no_cov`) | wektor pusty, `cov_feat_dim = 0` | model widzi tylko sekwencje |

Tryb bez pokrycia to flaga `--no_cov`, nie wartosc `--cov_mode`; `--no_cov` z `pair` lub `logit` to blad (REQ038).

`legacy`: 6 liczb z `coverage_features` (`ml/data/dataset.py`), w kolejnosci:

1. `cov_ratio_max`,
2. `log1p(total_reads) / 10`,
3. `log1p(branch_A_cov) / 10`, 4. to samo dla C, 5. dla G, 6. dla T.

Brak wartosci daje 0. Cechy sa indeksowane zasada A/C/G/T, a nie pozycja galezi w parze, wiec scorer nie dostaje wprost pokrycia ocenianej galezi.

`pair`: dataset podaje `[cov_a, cov_b, total_reads, cov_ratio_max]`, a `pair_cov_features` daje sciezce X `[log1p(cov_own)/10, log1p(cov_other)/10, cov_own/(cov_own+cov_other), log1p(total_reads)/10, cov_ratio_max]` (udzial 0.5, gdy oba pokrycia sa 0).

`--cov_dropout p`: tylko w treningu zeruje z prawdopodobienstwem p pokrycie calego wiersza dla obu sciezek (w `logit` czlon `w * ...`).

## Decyzja i strata

- Model zwraca `(sim_a, sim_b)`; logity to `stack([sim_a, sim_b])`.
- Strata: `CrossEntropyLoss` z etykieta 0 (poprawna na A) lub 1 (na B).
- Decyzja: `argmax` z dwoch logitow (`BaseJunctionModel.predict`: remis daje A).
- `junction_acc`: junction poprawny tylko gdy wszystkie jego pary sa poprawne (REQ020).
- W predykcjach (`*_predictions.csv`) kazda galaz dostaje osobny wynik `model(context, galaz, galaz, cov)[0]`, a `predicted_branch` to galaz o najwyzszym wyniku.

## Kodowanie wejscia

- One-hot 4 kanaly (A, C, G, T); inne znaki daja kolumne zer.
- Kontekst: dataset bierze ostatnie `context_len` baz (najblizsze junctionowi), przed RC.
- `one_hot` (domyslnie): wyrownanie do lewej, zera z prawej do `context_len` (wybor autora, brak udokumentowanego powodu). Przy kontekscie krotszym niz okno pozycja junctionu w tensorze nie jest stala.
- `one_hot_right`: wyrownanie do prawej, zera z lewej; ostatnia zasada zawsze na indeksie `length - 1`. Uzywane tylko przy `--joint`.
- Galaz: pierwsze `branch_len` baz, zera z prawej.
- Przy `--context_len 150` i kontekscie z CSV do 100 nt co najmniej 50 pozycji to zera ([data.md](data.md)).

## Augmentacja

Tylko w treningu, przy `--augment` (REQ007). Walidacja i test maja tylko pare bazowa.

| Wariant | Kontekst | Galaz A | Galaz B | Etykieta |
|---|---|---|---|---|
| bazowa | ctx | a | b | y |
| zamiana pozycji | ctx | b | a | 1 - y |
| RC | rc(ctx) | rc(a) | rc(b) | y |
| RC z zamiana | rc(ctx) | rc(b) | rc(a) | 1 - y |

- RC odwraca kontekst i kazda galaz osobno, kolejnosc kontekst, potem galaz zostaje. To nie jest widok junctionu z nici przeciwnej ([reports/transfer-a-b.md](reports/transfer-a-b.md), 7.6).
- W `pair`/`logit` zamiana pozycji zamienia tez pokrycia A i B.
- `--no_rc`: bez dwoch wariantow RC; zostaje para i jej zamiana (REQ040). Bez `--augment` nic nie zmienia.
- `--joint`: warianty RC sa pomijane automatycznie; zamiana pozycji zostaje (REQ039).
- Pozycja A/B pary bazowej jest deterministyczna (REQ006), wiec takze bez `--augment` etykiety sa zbalansowane w oczekiwaniu.

## Wariant --joint

- Jeden `JointPathEncoder` (`joint_encoder`) zamiast `context_encoder` i `branch_encoder`, wspolny dla obu sciezek (REQ039).
- Wejscie sciezki: ostatnie `--joint_ctx_len` nt kontekstu (do prawej) + pierwsze `--joint_branch_len` nt galezi, 4 kanaly one-hot i 5. kanal segmentu (0 kontekst, 1 galaz). Pierwsza zasada galezi zawsze na indeksie `joint_ctx_len`.
- Embedding: `[GAP, global max, srednia z okna [styk-8, styk+8)]`, czyli 3 x 64.
- Komentarz w kodzie: RC sklejonej sciezki nie jest jej poprawnym widokiem, stad brak wariantow RC.

## Konfiguracja ctrl

Baza wariantow w [reports/model-tuning.md](reports/model-tuning.md) (sekcja 9), wiersz `h32_ctrl` w `experiments/hpc/tuning_sets.tsv` (REQ043):

```
--epochs 150 --early_stop 150 --lr_schedule cosine --warmup_epochs 3
--n_blocks 4 --residual --context_len 150 --no_cov --augment
```

| Ustawienie | Wartosc |
|---|---|
| harmonogram | cosine, 150 epok, warm-up 3 epoki |
| wczesne zatrzymanie | nieaktywne (`--early_stop 150` = `--epochs`) |
| enkoder | 4 bloki z polaczeniami resztkowymi |
| kontekst | `--context_len 150`, ewaluacja z tym samym oknem |
| pokrycie | brak (`--no_cov`) |
| augmentacja | pelna (para, zamiana, dwa RC) |
| pozostale | wartosci domyslne CLI |

Warianty no_rc i noaug to ctrl z `--no_rc` albo bez `--augment`. Wyniki: [reports/model-tuning.md](reports/model-tuning.md), sekcje 9-10.

## Flagi wariantow

| Flaga | Domyslnie | Zmiana | REQ |
|---|---|---|---|
| `--n_blocks` | 3 | liczba blokow enkodera | REQ033 |
| `--width_mult` | 1.0 | szerokosc ukrytych blokow | REQ033 |
| `--residual` | wylaczona | skip w kazdym bloku | REQ033 |
| `--batchnorm` | wylaczona | BatchNorm1d w scorerze | REQ033 |
| `--context_len` | 100 | okno kontekstu | REQ039 |
| `--no_cov` | wylaczona | bez pokrycia | REQ008 |
| `--cov_mode` | `legacy` | `legacy`, `pair`, `logit` | REQ038 |
| `--cov_dropout` | 0.0 | dropout pokrycia wiersza | REQ038 |
| `--augment` | wylaczona | 4 warianty pary w treningu | REQ007 |
| `--no_rc` | wylaczona | augmentacja bez RC | REQ040 |
| `--joint` | wylaczona | jeden enkoder [kontekst, galaz] | REQ039 |
| `--joint_ctx_len`, `--joint_branch_len` | 64, 64 | okna `--joint` (>= 8) | REQ039 |
| `--split_by` | `row` | jednostka podzialu train/val | REQ034 |

Ustawienia trafiaja do `model_hparams` checkpointu; `evaluate` i `export` odtwarzaja z nich architekture, a brakujace klucze oznaczaja oryginalne MV1 (REQ033, REQ041). Domyslne wartosci daja te same nazwy parametrow, inicjalizacje i wyniki co MV1 sprzed wariantow (REQ041).
