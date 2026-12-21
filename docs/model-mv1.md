# Model MV1

Architektura syjamskiej sieci CNN z `ml/models/mv1.py`: wejścia, decyzja, augmentacja i warianty. Uruchamianie i trening: [ml.md](ml.md).

## Zadanie

Dla pary (gałąź A, gałąź B) z tym samym kontekstem model daje jeden wynik (logit) na gałąź i wskazuje gałąź o wyższym wyniku. Junction z n gałęziami daje n-1 par (poprawna kontra każda błędna), zob. [data.md](data.md).

## Schemat

```
context  (4 x context_len) --> context_encoder --> ctx_emb (64)
branch_a (4 x branch_len)  --> branch_encoder  --> a_emb   (64)
branch_b (4 x branch_len)  --> branch_encoder  --> b_emb   (64)

[ctx_emb, a_emb, cov_feat] --> scorer --> sim_a
[ctx_emb, b_emb, cov_feat] --> scorer --> sim_b

decyzja: argmax(sim_a, sim_b)
```

- `context_encoder` i `branch_encoder` to dwie instancje `DNASequenceEncoder` o tej samej budowie i osobnych wagach.
- Ten sam `branch_encoder` koduje gałąź A i B; ten sam `scorer` ocenia obie ścieżki. Zamiana A i B zamienia wyniki.
- Decyzja jest względna: model nie ocenia, czy gałąź jest poprawna, tylko która z dwóch lepiej pasuje do kontekstu.

## Enkoder

`DNASequenceEncoder` = bloki konwolucyjne (`conv_stack`) -> uśrednianie globalne (GAP) po długości -> Dropout.

- Blok: `Conv1d -> ReLU -> BatchNorm1d`, padding zachowuje długość.
- Pierwszy blok ma jądro 5, kolejne jądro 3; ostatni zawsze daje `--embed_dim` kanałów (`encoder_channels`).

| Blok | Kanały | Jądro | Kiedy |
|---|---|---|---|
| 1 | 4 -> 32 | 5 | zawsze |
| 2 | 32 -> 64 | 3 | zawsze |
| 3 | 64 -> 64 | 3 | zawsze |
| 4 | 64 -> 64 | 3 | `--n_blocks 4` |

- `--width_mult` mnoży szerokości ukryte (32, 64); osadzenie zostaje 64.
- `--residual` (`ResidualConvBlock`): wynik `body(x) + skip(x)`; skip to tożsamość przy tej samej liczbie kanałów, inaczej Conv1d 1x1. Przy 4 blokach 1x1 mają bloki 1 i 2.
- GAP uśrednia po długości, więc enkoder przyjmuje dowolną długość wejścia; wynik to wektor 64.
- GAP uśrednia wszystkie pozycje, także dopełnione zerami (bez maski), więc osadzenie zależy od długości kontekstu. Asembler koduje wejścia tak samo jak Python (wyrównanie do lewej, zera po prawej, okna z pliku ONNX: kontekst 100, gałąź 100); zgodność kolumna po kolumnie, także dla kontekstu krótszego niż okno, sprawdza test `golden_encoding_matches_the_dataset` (REQ052, TST052).

## Scorer

MLP wspólny dla A i B:

```
Linear(128 + cov -> 64) -> ReLU -> Dropout
Linear(64 -> 32)        -> ReLU -> Dropout
Linear(32 -> 1)
```

- Wejście ścieżki X: `[ctx_emb, emb_X, cov]`; `cov` zależy od `--cov_mode` (niżej). Domyślnie 64 + 64 + 6 = 134 (`legacy`) albo 128 (`--no_cov`).
- `--batchnorm` dodaje `BatchNorm1d` po każdej ukrytej warstwie Linear.
- Dropout (`--dropout`, 0.3) ten sam w enkoderach i scorerze.

Liczba parametrów (sprawdzona przez `count_parameters`):

| Konfiguracja | Parametry |
|---|---|
| domyślna, `--no_cov` | 49 473 |
| domyślna, z pokryciem (`legacy`) | 49 857 |
| ctrl (`--n_blocks 4 --residual --no_cov`) | 78 977 |

## Pokrycie (cov_feat)

| `--cov_mode` | Wejście | Gdzie trafia |
|---|---|---|
| `legacy` (domyślny) | 6 liczb wiersza, takie same dla obu ścieżek | doklejone do wejścia scorera |
| `pair` | 5 liczb własnej gałęzi ścieżki | doklejone do wejścia scorera |
| `logit` | brak w scorerze | `wynik = scorer(...) + w * log1p(cov_own)`, jeden uczony `w`, start 0 |
| (`--no_cov`) | wektor pusty, `cov_feat_dim = 0` | model widzi tylko sekwencje |

Tryb bez pokrycia to flaga `--no_cov`, nie wartość `--cov_mode`; `--no_cov` z `pair` lub `logit` to błąd (REQ038).

`legacy`: 6 liczb z `coverage_features` (`ml/data/dataset.py`), w kolejności:

1. `cov_ratio_max`,
2. `log1p(total_reads) / 10`,
3. `log1p(branch_A_cov) / 10`, 4. to samo dla C, 5. dla G, 6. dla T.

Brak wartości daje 0. Cechy są indeksowane zasadą A/C/G/T, a nie pozycją gałęzi w parze, więc scorer nie dostaje wprost pokrycia ocenianej gałęzi.

`pair`: zbiór danych podaje `[cov_a, cov_b, total_reads, cov_ratio_max]`, a `pair_cov_features` daje ścieżce X `[log1p(cov_own)/10, log1p(cov_other)/10, cov_own/(cov_own+cov_other), log1p(total_reads)/10, cov_ratio_max]` (udział 0.5, gdy oba pokrycia są 0).

`--cov_dropout p`: tylko w treningu zeruje z prawdopodobieństwem p pokrycie całego wiersza dla obu ścieżek (w `logit` człon `w * ...`).

## Decyzja i strata

- Model zwraca `(sim_a, sim_b)`; logity to `stack([sim_a, sim_b])`.
- Strata: `CrossEntropyLoss` z etykietą 0 (poprawna na A) lub 1 (na B).
- Decyzja: `argmax` z dwóch logitów.
- Remis: `argmax` w metrykach wybiera A; w predykcjach i w asemblerze (`--resolver model`) wygrywa pierwsza gałąź w kolejności A, C, G, T, a asembler z `--min-margin` > 0 remis (margines 0) tnie (REQ054).
- `junction_acc`: junction poprawny tylko gdy wszystkie jego pary są poprawne (REQ020).
- W predykcjach (`*_predictions.csv`) każda gałąź dostaje osobny wynik `model(context, gałąź, gałąź, cov)[0]`, a `predicted_branch` to gałąź o najwyższym wyniku.

## Kodowanie wejścia

- One-hot 4 kanały (A, C, G, T); inne znaki dają kolumnę zer.
- Kontekst: zbiór danych bierze ostatnie `context_len` zasad (najbliższe junctionowi), przed augmentacją.
- `one_hot` (domyślnie): wyrównanie do lewej, zera z prawej do `context_len` (wybór implementacyjny; wpływu nie badano). Przy kontekście krótszym niż okno pozycja junctionu w tensorze nie jest stała.
- `one_hot_right`: wyrównanie do prawej, zera z lewej; ostatnia zasada zawsze na indeksie `length - 1`. Używane tylko przy `--joint`.
- Gałąź: pierwsze `branch_len` zasad, zera z prawej.
- Przy `--context_len 150` i kontekście z CSV do 100 nt co najmniej 50 pozycji to zera ([data.md](data.md)).

## Augmentacja

Tylko w treningu, przy `--augment` (REQ007). Walidacja i test mają tylko parę bazową.

| Wariant | Kontekst | Gałąź A | Gałąź B | Etykieta |
|---|---|---|---|---|
| bazowa | ctx | a | b | y |
| zamiana pozycji | ctx | b | a | 1 - y |
| RC | rc(ctx) | rc(a) | rc(b) | y |
| RC z zamianą | rc(ctx) | rc(b) | rc(a) | 1 - y |

- RC działa osobno na kontekst i na każdą gałąź, a kolejność kontekst, potem gałąź zostaje. To nie jest RC sklejonej ścieżki kontekst + gałąź, czyli nie jest widok junctionu z nici przeciwnej ([reports/transfer-a-b.md](reports/transfer-a-b.md), 7.6).
- W `pair`/`logit` zamiana pozycji zamienia też pokrycia A i B.
- `--no_rc`: bez dwóch wariantów RC; zostaje para i jej zamiana (REQ040). Bez `--augment` nic nie zmienia.
- `--joint`: warianty RC są pomijane automatycznie; zamiana pozycji zostaje (REQ039).
- Pozycja A/B pary bazowej jest deterministyczna (REQ006), więc także bez `--augment` etykiety są średnio zbalansowane.

## Wariant --joint

- Jeden `JointPathEncoder` (`joint_encoder`) zamiast `context_encoder` i `branch_encoder`, wspólny dla obu ścieżek (REQ039).
- Wejście ścieżki: ostatnie `--joint_ctx_len` nt kontekstu (do prawej) + pierwsze `--joint_branch_len` nt gałęzi, 4 kanały one-hot i 5. kanał segmentu (0 kontekst, 1 gałąź). Pierwsza zasada gałęzi zawsze na indeksie `joint_ctx_len`.
- Osadzenie: `[GAP, global max, średnia z okna [granica-8, granica+8)]`, gdzie granica to granica kontekst-gałąź, czyli 3 x 64.
- RC sklejonej ścieżki nie jest jej poprawnym widokiem, stąd brak wariantów RC.
- Eksport ONNX i asembler obsługują tylko modele bez `--joint`: asembler koduje kontekst tylko z wyrównaniem do lewej, więc `main.py export` odrzuca model `--joint` (REQ051).

## Konfiguracja ctrl

ctrl to konfiguracja kontrolna: baza wariantów w [reports/model-tuning.md](reports/model-tuning.md) (sekcja 9), wiersz `h32_ctrl` w `experiments/hpc/tuning_sets.tsv` (REQ043):

```
--epochs 150 --early_stop 150 --lr_schedule cosine --warmup_epochs 3
--n_blocks 4 --residual --context_len 150 --no_cov --augment
```

| Ustawienie | Wartość |
|---|---|
| harmonogram | cosine, 150 epok, rozgrzewka 3 epoki |
| wczesne zatrzymanie | nieaktywne (`--early_stop 150` = `--epochs`) |
| enkoder | 4 bloki z połączeniami resztkowymi |
| kontekst | `--context_len 150`, ewaluacja z tym samym oknem |
| pokrycie | brak (`--no_cov`) |
| augmentacja | pełna (para, zamiana, dwa RC) |
| pozostałe | wartości domyślne `main.py train` |

Warianty no_rc i noaug to ctrl z `--no_rc` albo bez `--augment`. Wyniki: [reports/model-tuning.md](reports/model-tuning.md), sekcje 9-10.

## Model w repozytorium

`models/mv1_group_a_farthest.onnx` pochodzi z przebiegu `a_farthest_oracle_s7`: flagi wiersza `h32_no_rc` w `experiments/hpc/tuning_sets.tsv` (ctrl z `--no_rc`, więc też `--no_cov`) z `--context_len 100` zamiast 150 i z `--split_by genome`, ziarno 7, trening na danych v0.3.0 z resolverem `oracle`. md5 plików: [experiments/hpc/README.md](../experiments/hpc/README.md), sekcja "Model ONNX"; trening, eksport i zgodność z PyTorch: [ml.md](ml.md), sekcja "Model w repozytorium".

## Flagi wariantów

| Flaga | Domyślnie | Zmiana | REQ |
|---|---|---|---|
| `--n_blocks` | 3 | liczba bloków enkodera | REQ033 |
| `--width_mult` | 1.0 | szerokość ukrytych bloków | REQ033 |
| `--residual` | wyłączona | połączenie resztkowe w każdym bloku | REQ033 |
| `--batchnorm` | wyłączona | BatchNorm1d w scorerze | REQ033 |
| `--context_len` | 100 | okno kontekstu | REQ039 |
| `--no_cov` | wyłączona | bez pokrycia | REQ008 |
| `--cov_mode` | `legacy` | `legacy`, `pair`, `logit` | REQ038 |
| `--cov_dropout` | 0.0 | dropout pokrycia wiersza | REQ038 |
| `--augment` | wyłączona | 4 warianty pary w treningu | REQ007 |
| `--no_rc` | wyłączona | augmentacja bez RC | REQ040 |
| `--joint` | wyłączona | jeden enkoder [kontekst, gałąź] | REQ039 |
| `--joint_ctx_len`, `--joint_branch_len` | 64, 64 | okna `--joint` (≥ 8) | REQ039 |
| `--split_by` | `row` | jednostka podziału train/val | REQ034 |

Ustawienia trafiają do `model_hparams` checkpointu; `evaluate` i `export` odtwarzają z nich architekturę, a brakujący klucz przyjmuje wartość domyślną, więc checkpoint bez kluczy wariantów daje domyślne MV1 (REQ033, REQ041). Domyślne wartości dają te same nazwy parametrów, inicjalizację i wyniki co zamrożona kopia kodu bez wariantów w `ml/tests/legacy/` (REQ041).
