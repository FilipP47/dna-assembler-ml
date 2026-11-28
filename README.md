# Projekt

De novo asembler DNA na grafie de Bruijn z niewielkim modelem PyTorch,
ktory rozstrzyga wezly rozejscia. Klasyczny asembler przechodzi graf zachlannie
i tnie kontig na kazdym skrzyzowaniu (wezel gdzie out-degree >= 2), bo nie wie ktora
galaz kontynuuje genom. Zadaniem modelu jest wskazac wlasciwa galaz na podstawie
lokalnego kontekstu sekwencji, dzieki czemu takie kontigi mozna laczyc, a nie
przecinac.

Podzial odpowiedzialnosci miedzy jezykami:

- Rust (`src/`) buduje graf, symuluje odczyty, przechodzi graf i zapisuje po
  jednym wierszu treningowym na skrzyzowanie do `data/training/*.csv`.
- Python (`ml/`) czyta te CSV i odpowiada za architekture modelu, trening i
  analize.

## Dokumentacja

- `RAPORT.md` - metody i wyniki dla pojedynczego organizmu (cerevisiae). Wniosek:
  model nie bije baseline max-coverage, sufit ok. 58%.
- `docs/RAPORT_transfer_A_B.md` - transfer miedzy genomami. Trening na wielu szczepach
  E. coli bije baseline o ok. 15 pp na nowych szczepach tego samego gatunku
  (grupa A); efekt nie rozciaga sie na cala rodzine Enterobacteriaceae (grupa B).
- `docs/RAPORT_tuning_modelu.md` - strojenie MV1 na grupie A (harmonogram LR,
  glebokosc, szerokosc). Dluzszy trening z cosine i 4 bloki resztkowe daja
  ok. 79% zero-shot wobec ok. 71% przed strojeniem.
- `experiments/hpc/README.md` - jak odtworzyc eksperymenty grup A i B (wybor
  genomow, generacja danych, trening, ewaluacja).

Glowny wynik pracy, transfer miedzy genomami w grupach A i B, opisuje
`docs/RAPORT_transfer_A_B.md`. Sekcja 7 raportu zbiera ograniczenia techniczne
znalezione przy audycie kodu oraz wynik odtworzenia na czystym klonie. Skrypty,
ktore wygenerowaly te wyniki (SLURM i Docker), sa w `experiments/hpc/`; jego
README opisuje uruchomienie i odtwarzalnosc srodowiska.

## Szybki start

Budowanie: `cargo build --release` (binarka w `target/release/dna-assembler`).

Genomy referencyjne `genomes/*.fna` nie sa w repozytorium (`*.fna` jest w
`.gitignore`), trzeba je pobrac z NCBI (https://www.ncbi.nlm.nih.gov/nuccore/)
i zapisac jako nieskompresowany FASTA w `genomes/<nazwa>.fna`. Nazwa pliku
bez rozszerzenia wyznacza nazwe CSV (`data/training/<nazwa>_training.csv`).
Numery assembly nie zostaly zapisane; lokalne kopie uzywane w projekcie maja
w naglowkach nastepujace sekwencje RefSeq:

| Plik | Organizm | Sekwencje |
|---|---|---|
| `genomes/cerevisiae.fna` | *S. cerevisiae* S288C | 17: NC_001133.9, NC_001134.8, NC_001135.5, NC_001136.10, NC_001137.3, NC_001138.5, NC_001139.9, NC_001140.6, NC_001141.2, NC_001142.9, NC_001143.9, NC_001144.5, NC_001145.3, NC_001146.8, NC_001147.6, NC_001148.4, NC_001224.1 |
| `genomes/ecoli.fna` | *E. coli* K-12 MG1655 | NC_000913.3 |
| `genomes/bsubtilis.fna` | *B. subtilis* 168 | NC_000964.3 |
| `genomes/hpylori.fna` | *H. pylori* 26695 | NC_000915.1 |
| `genomes/mtuberculosis.fna` | *M. tuberculosis* H37Rv | NC_000962.3 |

Pobranie przez E-utilities NCBI (kilka akcesji po przecinku daje jeden plik
wielorekordowy, jak dla cerevisiae):

```
curl -s "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000915.1&rettype=fasta&retmode=text" \
  > genomes/hpylori.fna
```

Dla `hpylori.fna` sprawdzono, ze sekwencja jest identyczna z lokalna kopia;
rozni sie tylko zawijanie linii. Genomy grup A i B pobieraja skrypty w
`experiments/hpc/` (patrz jego README).

Generowanie danych treningowych (cerevisiae, k=21, pokrycie 100x):

```
./target/release/dna-assembler pipeline --reference genomes/cerevisiae.fna \
  --k 21 --coverage 100 --gen-train-data --results-dir results/cerevisiae_k21
```

Srodowisko Pythona (`ml/`): `cd ml && uv sync`. Na maszynie z GPU:
`cd ml && uv sync --no-group cpu --group cu128`.

Uruchomienie skryptu Pythona: `cd ml && uv run python3 <sciezka>`.
Testy: `cd ml && uv run pytest`.

## Trening i ewaluacja modelu

Trening uruchamia `cd ml && uv run python3 main.py train ...`; pelna lista flag
jest w `uv run python3 main.py train --help`. Flagi strojenia (`--lr_schedule`,
`--warmup_epochs`, `--width_mult`, `--n_blocks`, `--residual`, `--batchnorm`,
`--split_by`) maja wartosci domyslne odpowiadajace dotychczasowemu treningowi,
wiec bez nich wyniki sa takie same jak wczesniej. Pelna konfiguracja przebiegu
(wszystkie flagi), commit i najlepsza epoka trafiaja do
`<ckpt_dir>/<run_name>_metrics.json`.

Warianty modelu sa domyslnie wylaczone; bez nich wagi, metryki i predykcje sa
bit w bit takie same jak przed ich dodaniem (test z kopia starego kodu w
`ml/tests/legacy/`):

- `--cov_mode {legacy,pair,logit}` (domyslnie `legacy`): sposob podania
  pokrycia. `legacy` to dotychczasowe 6 cech wiersza doklejonych do obu
  sciezek. W `pair` i `logit` pokrycie jest dopasowane do galezi: dla pary
  (poprawna, bledna) `cov_own` to `branch_<zasada>_cov` zasady, od ktorej
  zaczyna sie dana galaz, a `cov_other` to pokrycie drugiej galezi pary.
  `pair` daje sciezce wektor `[log1p(cov_own)/10, log1p(cov_other)/10,
  cov_own/(cov_own+cov_other), log1p(total_reads)/10, cov_ratio_max]` (udzial
  0,5 gdy oba pokrycia sa zerowe). `logit` nie podaje pokrycia do scorera,
  tylko dodaje do wyniku sciezki `w * log1p(cov_own)` z jednym uczonym
  skalarem `w` (start 0). `--no_cov` nadal wylacza pokrycie; `--no_cov` razem
  z `--cov_mode pair`/`logit` konczy sie bledem (ValueError).
- `--cov_dropout p` (float, domyslnie 0): tylko w treningu, z
  prawdopodobienstwem `p` zeruje cechy pokrycia calego wiersza (w `logit`
  czlon `w * log1p(cov_own)`), jednym losowaniem dla obu sciezek. `--no_cov`
  razem z `--cov_dropout` > 0 konczy sie bledem.
- `--joint`: zamiast dwoch osobnych enkoderow CNN (`context_encoder` dla
  kontekstu i `branch_encoder`, jednego dla galezi A i B) jeden enkoder
  `joint_encoder` na [kontekst || galaz] z kanalem znacznika, ten sam dla
  sciezek A i B. Scorer MLP w obu trybach jest jeden dla A i B. Wejscie
  sciezki ma `--joint_ctx_len` (domyslnie 64)
  ostatnich nt kontekstu wyrownanych do prawej (padding z lewej) i
  `--joint_branch_len` (domyslnie 64) pierwszych nt galezi (padding z prawej),
  plus piaty kanal (0 dla kontekstu, 1 dla galezi), wiec pierwsza zasada
  galezi jest zawsze na indeksie `--joint_ctx_len`. Embedding to [GAP, global
  max, srednia w oknie +-8 wokol styku]. Warianty RC z `--augment` sa
  pomijane. Okna ustawiaja tylko `--joint_ctx_len`/`--joint_branch_len`:
  jawnie podane `--context_len` lub `--branch_len` razem z `--joint` konczy sie
  bledem (bez `--joint` obie flagi maja jak dotad wartosc 100, gdy ich nie
  podano).
- `--no_rc`: przy `--augment` pomija warianty reverse-complement (zostaje
  oryginal i zamiana pozycji).

Predykcje z `evaluate` maja na koncu kolumny `score_A` .. `score_T` z wynikiem
kazdej galezi, wiec wyniki kilku seedow mozna usredniac per galaz. W `pair`
`cov_other` przy liczeniu tych wynikow to najwyzsze pokrycie sposrod
pozostalych galezi (dla skrzyzowan z dwiema galeziami to ta sama para co w
ewaluacji).

Dlugosci okien w `evaluate`: checkpoint `--joint` bierze je wylacznie z
`model_hparams` (`joint_ctx_len`, `joint_branch_len`), a jawne `--context_len`
lub `--branch_len` jest bledem. Dla pozostalych checkpointow bez tych flag
`evaluate` bierze `context_len` i `branch_len` z `config` checkpointu, czyli
wartosci z treningu. Jesli checkpoint ich nie zapisuje (stare checkpointy bez
provenance), uzywa 100 i wypisuje ostrzezenie na stderr. Jawnie podana wartosc
rozna od zapisanej w `config` konczy sie bledem, a rowna dziala jak bez flagi.

**Walidacja przy `--split_by row` (domyslnie) jest zawyzona.** Podzial idzie po
wierszach CSV, a w `cerevisiae_training.csv` 71% oznaczonych wierszy dzieli
`node_seq` z innym wierszem (REQ022), wiec prawie identyczne przyklady trafiaja
jednoczesnie do train i val. Val accuracy, early stopping i wybor najlepszego
checkpointu sa przez to optymistyczne. `--split_by node_seq` trzyma wszystkie
wiersze z tym samym `node_seq` po jednej stronie, a `--split_by genome` (dla
katalogu z wieloma CSV) caly genom. Wyniki zero-shot na osobnych genomach
testowych nie sa tym dotkniete.

`main.py evaluate --output_json <plik>.json` zapisuje obok predykcje per
skrzyzowanie w `<plik>_predictions.csv` (wszystkie skrzyzowania, takze
Ambiguous i NotFound; format JSON bez zmian). Rozbicie dokladnosci modelu i
baseline max-coverage wedlug liczby galezi, `repeat_len`, pokrycia, typu
etykiety i organizmu daje
`uv run python3 analysis/error_analysis.py <katalog_z_predykcjami> --out_csv <plik>.csv`
(tabela CSV i podsumowanie `<plik>_summary.txt`).

## Wymagania i sledzenie

Wymagania sa w Doorstopie, w trzech dokumentach w `reqs/`: `CAT` (kategorie),
`REQ` (wymagania, kazde podlinkowane do kategorii) i `TST` (testy, kazdy
podlinkowany do wymagania, z `references` do pliku testu). Test, ktorego
jeszcze nie ma, ma tekst `TODO` i nie ma referencji. Wpisy nienormatywne
(`normative: false`) to znane ograniczenia i zalozenia; nie maja linkow, bo
Doorstop na to nie pozwala.

Doorstop jest zaleznoscia dev w `ml/`, wiec komendy uruchamia sie przez `uv` z
katalogu glownego repo:

```
uv run --project ml doorstop --error-all          # walidacja, ostrzezenia lamia wynik
uv run --project ml doorstop review all           # po zatwierdzeniu zmienionej tresci
uv run --project ml doorstop clear all            # po zatwierdzeniu zmienionych linkow
uv run --project ml doorstop publish all ./public # HTML i traceability.csv
```

`public/` jest w `.gitignore`.
