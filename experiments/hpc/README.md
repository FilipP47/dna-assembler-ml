# experiments/hpc/

Skrypty, ktore wygenerowaly wyniki transferu miedzy genomami (grupa A/B,
patrz `docs/reports/transfer-a-b.md`), teraz przenosne miedzy klastrem SLURM i
Dockerem. Logika kazdego zadania zyje w `tasks/*.sh` (brak `#SBATCH`, brak
`module load`); `*_array.sh` wola ja pod SLURM-em, `run_local.sh` wola ja
bez SLURM-a, rownolegle przez `xargs -P`. Wszystkie sciezki i parametry
(seed, liczba rdzeni, DEVICE=cpu/cuda) sa w `config.sh`.

## Konfiguracja HPC

Login na klastrze nie jest przechowywany w repozytorium. Skrypty czytaja go
ze zmiennej `HPC_USER`, a nazwe hosta ssh ze zmiennej `HPC_HOST` (domyslnie
alias `hpc`). Obie ustawia sie na jeden z dwoch sposobow:

1. W powloce, np. w `~/.bashrc`: `export HPC_USER=<login>` i opcjonalnie
   `export HPC_HOST=<host>`.
2. W pliku `experiments/hpc/config.local.sh`, skopiowanym z szablonu
   `cp experiments/hpc/config.example.sh experiments/hpc/config.local.sh`.
   Login wpisuje sie po `:-`, np. `HPC_USER="${HPC_USER:-<login>}"`. Plik
   jest w `.gitignore` i `.dockerignore`; `config.sh` wczytuje go przed
   swoimi wartosciami domyslnymi. Zmienna wyeksportowana w powloce ma
   pierwszenstwo przed wartoscia z pliku.

Alias ssh `hpc` definiuje wpis w `~/.ssh/config` na komputerze lokalnym:

```
Host hpc
    HostName <adres klastra>
    User <login>
```

Pusta wartosc `HPC_HOST` oznacza alias `hpc`. Skrypt, ktory potrzebuje
loginu, wywoluje `require_hpc_user` z `config.sh` i przy braku `HPC_USER`
konczy sie komunikatem z instrukcja ustawienia zmiennej. Skrypty z tego
katalogu uruchamiane na samym klastrze loginu nie potrzebuja; sciezke na
scratchu podaje sie przez `ROOT=/scratch/$HPC_USER/dna-assembler`.

## Kolejnosc uruchamiania

### SLURM (HPC)

**Wazne: kazdy `sbatch` trzeba wywolywac z katalogu `experiments/hpc/`**
(np. `cd experiments/hpc && sbatch train_full_array.sh`), nie z innego
miejsca i nie przez pelna sciezke z gdzie indziej. SLURM kopiuje skrypt do
`/var/spool/slurmd/job<ID>/...` przed wykonaniem, wiec `BASH_SOURCE` wewnatrz
skryptu wskazuje na ten katalog spool, nie na repo - kazdy `*_array.sh` i
inny skrypt z `#SBATCH` ustala wiec swoj katalog jako
`${SLURM_SUBMIT_DIR:-...}`, czyli katalog, z ktorego wywolano `sbatch`. Jesli
submit nie bedzie z `experiments/hpc/`, skrypt zakonczy sie czytelnym
"config.sh nie istnieje" zamiast cichym bledem (zobacz job 91700 -
`smoke_test_train.sh` kiedys to zalamalo, zanim `SLURM_SUBMIT_DIR` tu bylo).
`submit_all.sh` robi to poprawnie automatycznie (ma `cd "$HPC_DIR"` przed
kazdym `sbatch`). `experiments/hpc/check_sbatch_paths.sh` jest statycznym
testem, ktory wykrywa ten blad z powrotem, zanim trafi na klaster - uzyj go
przed commitem kazdego nowego `*_array.sh`.

**Kazde `uv run` w tym katalogu ma `--no-sync`.** Srodowisko jest budowane
raz przez `uv sync ... $UV_SYNC_EXTRA_ARGS` (grupa `cu128` dla
`DEVICE=cuda`), a domyslny `uv run` przed startem synchronizuje je od nowa
do grup domyslnych (`dev` + `cpu`) i podmienia torcha na wersje CPU (job
94575: "Torch not compiled with CUDA enabled", w logu "Uninstalled 1
package / Installed 1 package"). Nowe wywolania `uv run` w skryptach tez
musza miec `--no-sync`. Obraz Docker ustawia to samo przez `UV_NO_SYNC=1`.
Jesli mimo to `--device cuda` trafi na torch bez CUDA, `ml/main.py` konczy
sie od razu bledem z podpowiedzia o grupie `cu128`.

`./submit_all.sh` wysyla caly lancuch przez `sbatch --dependency=afterok`:
pobranie+Mash -> podzial (login node) -> build+generacja CSV -> trening ->
ewaluacja zero-shot -> powtorzenia (3 seedy) -> solo baseline -> ewaluacja
powtorzen. Zobacz komentarze w `submit_all.sh` co dziala na login-node a co
przez `sbatch`, oraz flage `SKIP_DOWNLOAD=1` do wznowienia po pobraniu.

Repo juz ma gotowa pule genomow i podzialy (`data/genomes_*/full_pool_100.txt`,
`output/*.txt`, `solo_organisms.txt`) z faktycznego przebiegu - domyslnie
`submit_all.sh` z nich korzysta, zamiast losowac pule od zera z
`assembly_summary.txt`. Losowanie od zera to osobna, opcjonalna sciezka:
`data/genomes_ecoli/groupA_download_and_mash.sh` i
`data/genomes_enterobacteriaceae/groupB_filter_and_sample.sh` +
`groupB_download_and_mash.sh` (oba deterministyczne, seed=42).

Pliki `assembly_summary*.txt` (w `.gitignore`) uzyte w faktycznym przebiegu:

- Grupa A: `data/genomes_ecoli/assembly_summary.txt`, 52404 wiersze, md5
  `3514063239b7b0ac2105d582afe22f3e`, data modyfikacji pliku 2026-09-04
  (moze to byc data serwera NCBI, nie dzien pobrania), standardowy naglowek
  NCBI (README_assembly_summary.txt). `groupA_download_and_mash.sh` czyta ten
  plik z katalogu i go nie pobiera, a adres zrodlowy nie zostal zapisany.
  Wczesniejszy, usuniety skrypt lokalny uzywal
  `https://ftp.ncbi.nlm.nih.gov/genomes/refseq/bacteria/Escherichia_coli/assembly_summary.txt`,
  ale nie jest potwierdzone, ze to ten sam plik.
- Grupa B: `data/genomes_enterobacteriaceae/assembly_summary_bacteria.txt`
  (wszystkie bakterie RefSeq, pobierany przez `groupB_filter_and_sample.sh`),
  526292 wiersze, md5 `7a21133f9d7c9fb18b8bacfef9935120`, data modyfikacji
  pliku 2026-09-04.

NCBI aktualizuje `assembly_summary` na biezaco, wiec losowanie od zera z
nowego pliku da inna pule. Do odtworzenia wynikow uzyj zapisanych list
(`filtered_accessions.txt`, `full_pool_100.txt`, `output/*.txt`, a dla
grupy B takze `sampled_pool.tsv`).

Podzial robi `data/genomes_ecoli/select_split.py` (wymagany argument
`--triangle` z macierza Mash). Jego argumenty domyslne odpowiadaja raportowi:
`--pool-size 100`, `--dedup-threshold 0.0005`, `--n-test 10`, `--seed 42`.
Dla grupy B dochodzi `--genus-map accession_to_genus.tsv`.

### Docker (bez SLURM, bez konta na HPC)

```
docker build -t dna-assembler-ml .                              # CPU (domyslne)
docker build --build-arg DEVICE=cuda -t dna-assembler-ml:cuda .  # GPU

docker run --rm -v "$PWD/work:/work" dna-assembler-ml \
    experiments/hpc/smoke_test_docker.sh                         # test dymny

docker run --rm -v "$PWD/work:/work" dna-assembler-ml \
    experiments/hpc/run_local.sh gen_group_a 100                 # dowolne zadanie
```

`run_local.sh <task> <n>` odpala te sama logike co `*_array.sh` pod SLURM-em
(patrz `tasks/*.sh`), tyle ze lokalnie, rownolegle na `$CORES` procesach.
Kolejnosc dla pelnego pipelinu jest ta sama jak dla SLURM-a powyzej, tylko
kazdy krok wywolujesz recznie (login-node skrypty tak samo recznie, bez
`sbatch`):

```
bash experiments/hpc/build.sh
bash experiments/hpc/run_local.sh gen_group_a 100
bash experiments/hpc/run_local.sh gen_group_b 100
bash experiments/hpc/organize_splits.sh && bash experiments/hpc/organize_splits_B.sh
bash experiments/hpc/prepare_solo_org_list.sh && bash experiments/hpc/generate_task_lists.sh
bash experiments/hpc/run_local.sh train_full 4
bash experiments/hpc/run_local.sh eval_zero_shot 4
bash experiments/hpc/run_local.sh train_repeat 12
bash experiments/hpc/run_local.sh train_solo 190
bash experiments/hpc/run_local.sh eval_repeats 12
```

## Wymagane zasoby

- **Generacja CSV (Rust, CPU):** ok. 4 rdzenie, 8 GB RAM per genom (bakteria
  4-6 Mbp, k=21, coverage=100x). Pelna pula 100+100 genomow: liczy sie
  rownolegle, ale dysk rosnie - kazdy genom to kilka MB fasta + kilkaset KB
  CSV, plus kontigi/odczyty w `results/` jesli `--save-reads`.
- **Trening (GPU, main variants):** 1 GPU, 8 rdzeni, 32 GB RAM (`gpu-m` w
  SLURM-skryptach). Dziala i na CPU (`DEVICE=cpu`), wolniej.
- **Solo baseline:** CPU, 4 rdzenie, 8 GB RAM - male joby, 190 ich naraz w
  oryginalnym przebiegu (`--array=1-190%20`, 20 rownolegle).
- **Obraz Docker:** ok. 1-1.5 GB (torch CPU + reszta zaleznosci).

## Orientacyjne czasy

Zmierzone w tescie dymnym (patrz nizej) na CPU, k=21, coverage=100x -
skaluje sie z dlugoscia genomu i liczba junctionow, nie liniowo z samym
rozmiarem:

| Genom | Dlugosc | Czas generacji CSV |
|---|---|---|
| H. pylori | 1.7 Mbp | ~50 s |
| B. subtilis | 4.2 Mbp | ~2 min 15 s |
| M. tuberculosis | 4.4 Mbp (3376 junctions, duzo wiecej niz u innych) | ~4 min 40 s |

Trening: 2 epoki na ~5900 wierszach (3 male genomy) - ok. 30 s na CPU.
Pelny trening (50 epok, early_stop=10, ~90 genomow E. coli) na GPU: budzet
w SLURM-skryptach to 6h dla glownych 4 wariantow, 3h dla wariantow z
powtorzeniami, 30 min dla solo/ewaluacji - to gorne limity czasu w kolejce
(`#SBATCH --time`), nie zmierzony rzeczywisty czas; rzeczywisty przebieg byl
krotszy, ale nie mamy dokladnych liczb zapisanych z tamtego przebiegu.

## Determinizm

Seed (`--seed`) ustawia `ml/training/train.py`. Trening jest deterministyczny
w obrebie jednego modelu GPU: dwa niezalezne treningi na h32 (joby 99076 i
108011) daly bit w bit ten sam checkpoint (md5
`69eb2ffbeef73492d575f70e874f3594`). Miedzy glasser a h32 wynik rozni sie o
ok. 1,7 pp, a ewaluacja na CPU i GPU daje identyczne metryki
(`docs/reports/transfer-a-b.md`, sekcja 7.8).

## Odtwarzalnosc: ml/ przed i po migracji na uv

Grupa A/B (`docs/reports/transfer-a-b.md`) byla trenowana na klastrze gdy `ml/`
jeszcze uzywalo `requirements.txt` z nieprzypietymi zakresami wersji
(`torch>=2.0`, `polars>=0.20`, `numpy>=1.24`, `scikit-learn>=1.3`, ...) i
bez pliku lock - `uv pip install -r requirements.txt` resolvowal co popadlo
w dniu uruchomienia. Nie ma zapisu, jakie wersje faktycznie trafily do
treningu; nie da sie ich odtworzyc.

Commit `b3e2d48` (po grupie A/B) zmigrowal `ml/` na projekt `uv`
(`pyproject.toml` + `uv.lock`), co od tej pory przypina dokladne wersje.
Kazde wywolanie `uv sync` w tym katalogu (`*_array.sh`, `evaluate_*.sh`,
`smoke_test_train.sh`, `run_local.sh`) i w `Dockerfile` ma `--frozen`, wiec
instaluje dokladnie to, co jest w `uv.lock`, zamiast po cichu go
przeresolvowac. Sam `uv` tez jest przypiety do 0.11.2: na klastrze przez
`module load uv/0.11.2`, w obrazie Docker przez `pip install uv==0.11.2`.
Dla grup `cpu`/`cu128` daje to m.in.:

| Pakiet | Wersja (cpu) | Wersja (cu128) |
|---|---|---|
| torch | 2.14.0+cpu | 2.11.0+cu128 |
| polars | 1.44.1 | 1.44.1 |
| numpy | 2.4.6 | 2.5.3 |
| scikit-learn | 1.9.0 | 1.9.0 |
| wandb | 0.29.0 | 0.29.0 |

Wynik: kazdy trening od `b3e2d48` wzwyz jest odtwarzalny co do wersji
pakietow; treningi grupy A/B nie sa, i to jest ograniczenie tamtego
raportu, nie tylko formalnosc - torch miedzy wersjami czasem zmienia
domyslne zachowanie niektorych operacji.

Po stronie Rusta `Cargo.lock` jest w repo, a `Dockerfile` kopiuje go i buduje
z `cargo build --release --locked`, wiec wersje crate'ow (`clap`, `rand`,
`serde`, ...) sa przypiete. Wczesniej `Dockerfile` kopiowal tylko `Cargo.toml`,
wiec obraz resolvowal crate'y od nowa przy kazdym buildzie (`Cargo.toml` ma
tylko dolne ograniczenia), mimo ze `Cargo.lock` byl w repo.

## Odtworzenie wyniku A farthest (seed 42)

Wynik referencyjny to commitowane JSON-y w `results/eval_group_a_farthest/`
(10 organizmow testowych). Liczba podawana w raporcie, 71,98%, to srednia
`junction_accuracy` wazona `n_junctions` (suma poprawnie rozwiazanych
junctionow przez sume junctionow). Zwykla srednia po organizmach dla tych
samych plikow to 72,59%. Wymaganie o odtwarzalnosci i ponizsze porownanie
dotycza sredniej wazonej.

Procedura (na klastrze, z katalogu `experiments/hpc/`, z gotowymi
`data/training/group_a/farthest_{train,test}/` po `organize_splits.sh`):

```bash
cd experiments/hpc
sbatch --array=1 train_full_array.sh        # tylko zadanie 1 = group_a_farthest
sbatch --array=1 --dependency=afterok:<JOB_ID_TRENINGU> evaluate_zero_shot.sh
cd ../..
python3 experiments/hpc/compare_reproduction.py --variant group_a_farthest
```

`tasks/train_full.sh` nie podaje `--seed`, wiec trening idzie z domyslnym
seedem 42 z `ml/main.py`. Trening nadpisuje
`results/checkpoints/mv1_siamese_cnn_group_a_farthest_best.pt`, a ewaluacja
zapisuje `results/eval_group_a_farthest/`. Oba katalogi sa poza gitem, wiec
referencja w `experiments/hpc/results/` zostaje nietknieta.
`compare_reproduction.py` wypisuje obie srednie i roznice per organizm, a
konczy sie kodem 1, gdy srednia wazona odbiega od referencji o wiecej niz
2 pp (`--tolerance`, dawniej `--tolerance_pp`).

Oryginalny trening (job 81587) szedl na h32 (RTX PRO 6000), a ewaluacja
zero-shot (job 81607) na glasser (RTX 4090). Odtworzenia uzywaly torch
2.11.0+cu128 z `uv.lock`; joby 99133, 99076 i 108011 szly z commita fc41b9a
(`git_dirty=False`).

| Joby | Trening / ewaluacja | Zero-shot wazona | Zero-shot prosta | Roznica |
|---|---|---|---|---|
| 81587 / 81607 (oryginal) | h32 / glasser | 71,98% | 72,59% | - |
| 94577 / 94594 | glasser / glasser | 71,57% | 72,24% | -0,41 pp |
| 99133 / 107989 | glasser / CPU | 71,58% | 72,25% | -0,39 pp |
| 99076 | h32 / h32 | 73,27% | 73,76% | +1,29 pp |
| 108011 / 108290 | h32 / CPU | 73,27% | 73,76% | +1,29 pp |

Trening jest deterministyczny w obrebie wezla: dwa przebiegi na h32 (99076,
108011) i dwa na glasser (94577, 99133) daja te same wyniki, a ewaluacja na CPU
i GPU rozni sie tylko polem `loss` w szostej cyfrze. Oba przebiegi na h32
osiagaja najlepsza walidacyjna junction accuracy 74,21% w epoce 50 (z 50).
Model GPU wplywa na wynik, bo ten sam kod daje na glasser 71,58%, a na h32 73,27% (+1,69 pp). Roznica
+1,29 pp miedzy oryginalem z wrzesnia a dzisiejszym przebiegiem na h32 nie
wynika z GPU (oba treningi na h32). Jej zrodlo jest nieustalone, bo nie ma
przebiegu na starym srodowisku; hipotezy to zmiany kodu lub zaleznosci przed
migracja na `uv`. Tolerancja 2 pp obejmuje obserwowane odchylenia (+1,29 pp na
h32, -0,4 pp na glasser) i rozrzut miedzy GPU (1,69 pp), ale przy n=4
odtworzeniach z 2 unikalnymi wynikami nie jest przedzialem ufnosci. Szczegoly
w `docs/reports/transfer-a-b.md`, sekcja 7.8. Dla porownania, powtorzenia z seedami 123 i 7 (`results/eval_repeats/`) daja 71,16% i 71,99%.

## Test dymny

`smoke_test_docker.sh` generuje CSV dla 3 malych lokalnych genomow
(`genomes/hpylori.fna`, `bsubtilis.fna`, `mtuberculosis.fna` - H. pylori,
B. subtilis, M. tuberculosis), trenuje 2 epoki, ewaluuje. Dziala w pelni bez
sieci (zweryfikowane z `docker run --network none`) - nie pobiera nic z
NCBI, bo uzywa genomow skopiowanych do obrazu z kontekstu budowania. Pliki
`genomes/*.fna` nie sa w gicie (`.gitignore`), trzeba je najpierw pobrac
wedlug sekcji "Szybki start" w glownym `README.md`. To jest zamierzone: test dymny ma
sprawdzic, ze obraz sam w sobie dziala od poczatku do konca, nie ze NCBI
jest dostepne.

## Strojenie (sweep konfiguracji)

Konfiguracje sweepu sa w jednym pliku, `tuning_sets.tsv` (kolumny `set`,
`name`, `train_flags`, `eval_flags`, `train_data`, `test_data`, separator TAB,
flagi rozwiniete). Czyta go zarowno `tasks/tune.sh`, jak i `verify_tuning.py`.
`train_data` i `test_data` to katalogi wzgledem `data/training` (np.
`group_b/random_train`), te same, ktore tworza `organize_splits.sh` i
`organize_splits_B.sh` i ktorych uzywaja `tasks/train_full.sh` oraz
`tasks/eval_zero_shot.sh`. Pusta lub pominieta kolumna oznacza
`group_a/farthest_train` i `group_a/farthest_test`, wiec wiersze bez tych
kolumn dzialaja jak wczesniej. Zestaw `glasser` to 9 konfiguracji pierwszego
sweepu, a `h32_variants` to 7 wariantow modelu (kontrola, bez augmentacji,
`--no_rc`, `--cov_mode pair/logit`, `--joint`), oba na grupie A farthest.
`h32_confirm` to 9 przebiegow potwierdzajacych na pozostalych podzialach
(A random, B farthest, B random), w kolejnosci `a_random_ctrl`,
`a_random_no_rc`, `b_farthest_ctrl`, `b_farthest_no_rc`, `b_random_ctrl`,
`b_random_no_rc`, `a_random_noaug`, `b_farthest_noaug`, `b_random_noaug`, z
flagami takimi jak `h32_ctrl`, `h32_no_rc` i `h32_noaug`. Przed treningiem
`tune.sh` sprawdza, ze oba katalogi wiersza istnieja i ze katalog testowy ma
co najmniej jeden CSV (przy `DRY_RUN=1` tylko ostrzega).
Wiersze `--joint` nie maja flag ewaluacji, bo `evaluate` bierze okna z
`model_hparams` checkpointu i odrzuca jawne `--context_len`/`--branch_len`.
Wiersze bez `--joint` maja jawne `--context_len 150`. `evaluate` wzialby te
sama wartosc z `config` checkpointu, ale jawna flaga jest sprawdzana z tym
configiem, a polecenia zostaja takie same jak w `eval_zero_shot.sh`.

Indeks zadania tablicy mapuje sie na konfiguracje i seed tak:
`cfg = (idx-1) % N`, `seed = SEEDS[(idx-1) / N]`, `SEEDS=(42 123 7)`. Dla
`glasser` (N=9) to 1-27, dla `h32_variants` (N=7) seed 42 to 1-7, 123 to 8-14,
a 7 to 15-21, a dla `h32_confirm` (N=9) seed 42 to 1-9, 123 to 10-18, a 7 to
19-27. Wyniki trafiaja do `results/tuning/<cfg>_s<seed>/{checkpoints,eval}`,
a log zadania do `experiments/hpc/logs/tune_<job>_<task>.out`. Katalog `logs/`
trzeba utworzyc przed `sbatch`, bo SLURM go nie zaklada. Katalog repo `tune.sh`
ustala przez `git rev-parse --show-toplevel` (z `SLURM_SUBMIT_DIR`), wiec
nie ma w nim sztywnej sciezki.

```
cd experiments/hpc && mkdir -p logs
# podglad polecen bez uruchamiania (dziala tez poza SLURM-em)
DRY_RUN=1 TUNE_SET=h32_variants SLURM_ARRAY_TASK_ID=6 bash tasks/tune.sh
# test dymny: 2 epoki, ewaluacja tylko na pierwszym CSV, wyniki w results/tuning_smoke/
sbatch --export=ALL,TUNE_SET=h32_variants,SMOKE=1 --nodelist=h32 --time=00:30:00 --array=1-7 tune_array.sh
# pelny sweep
sbatch --export=ALL,TUNE_SET=h32_variants --nodelist=h32 --array=1-21 tune_array.sh
sbatch --export=ALL,TUNE_SET=glasser --array=1-27%2 tune_array.sh
sbatch --export=ALL,TUNE_SET=h32_confirm --nodelist=h32 --array=1-27 tune_array.sh
```

`TUNE_SET` jest wymagany; brak lub nieznana wartosc konczy zadanie bledem
przed treningiem, podobnie jak indeks spoza zakresu. `--nodelist`, `--time` i
`--array` podane w `sbatch` nadpisuja wartosci z `#SBATCH`. Zadanie korzysta z
gotowego venv `$SCRATCH/venv-tune` (albo `TUNE_VENV`) i na starcie wypisuje do
logu linie `klucz=wartosc`: `hostname`, `gpu`, `git_head`,
`git_status_lines`, `tune_set`, `smoke`, wersje torcha i CUDA, nazwe i
compute capability GPU, a z `tune.sh` takze `run_name`. Z tych linii
`verify_tuning.py` sprawdza wezel i GPU.

Podsumowanie i weryfikacja:

```
python3 aggregate_tuning.py ../../results/tuning h32_ctrl
python3 verify_tuning.py --set h32_variants --root ../../results/tuning --commit <hash>
python3 verify_tuning.py --set h32_variants --root ../../results/tuning_smoke --smoke
python3 aggregate_tuning.py ../../results/tuning --set h32_confirm --base-of ctrl
python3 verify_tuning.py --set h32_confirm --root ../../results/tuning --commit <hash>
```

`aggregate_tuning.py` liczy dla kazdej konfiguracji trafnosc wazona liczba
skrzyzowan po CSV testowych i podaje liczbe seedow, srednia, odchylenie (`-`
dla jednego seeda), roznice wzgledem sredniej bazowej konfiguracji i roznice
wzgledem bazowej na tym samym seedzie 42. Niepelne seedy sa normalne, bo
czesc przebiegow jest warunkowa.

Z `--set <zestaw> --base-of <sufiks>` tabela obejmuje tylko wiersze zestawu,
pogrupowane po `test_data`. Odniesieniem w grupie jest wiersz konczacy sie na
`_<sufiks>` (dla `ctrl` np. `b_random_ctrl`), takze na seedzie 42. Kolumna
`maxcov%` to baseline max-coverage tego zbioru testowego, liczony funkcja
`evaluate_file` z `baseline_max_coverage.py` (ten sam skrypt i to samo
filtrowanie co kolumna baseline w `docs/reports/transfer-a-b.md`) na CSV z
`data/training/<test_data>` (`--data-root` zmienia katalog). `maxcov%` jest
wazony liczba skrzyzowan, tak jak `mean%` modelu. Pod tabela jest tez srednia
per organizm, czyli wartosc z tabeli raportu (dla A farthest obie to 56,33%,
dla B farthest 56,02% wazone i 55,44% per organizm). Gdy katalogu testowego
nie ma, baseline jest czytany z kolumny `baseline_correct` plikow
`*_predictions.csv` przebiegow grupy, po skrzyzowaniach z niepusta kolumna
`correct` (te same, ktore licza sie do `n_junctions`).

`verify_tuning.py` sprawdza kazdy istniejacy przebieg zestawu: tyle plikow
ewaluacji, ile CSV jest w katalogu testowym wiersza (`--data-root`, domyslnie
`data/training`), te sama liczbe skrzyzowan we wszystkich przebiegach z tym
samym `test_data` (dla `group_a/farthest_test` dodatkowo 6345), zgodnosc
trafnosci z JSON i z predykcji co do 0,01 pp, wlasciwy checkpoint, zbior
treningowy i testowy, commit (`--commit` jako
prefiks, bez niego zgodnosc commitu treningu i ewaluacji), `git_dirty=False`,
najlepsza epoke (w zakresie 1..liczba epok, a przy `early_stop >= epochs`
pelna liczbe epok), wezel i GPU z logu (`glasser` dla `glasser`, `h32` z
RTX PRO 6000 dla `h32_variants` i `h32_confirm`) oraz flagi treningu zapisane w checkpoincie
wzgledem TSV. Brakujace przebiegi wypisuje jako INFO, a na koncu podaje
`n_junctions` dla kazdego `test_data`. Brak logu
`tune_*.out` z `run_name` przebiegu ("wezel/GPU niesprawdzone") jest bledem
dla `h32_variants` i `h32_confirm`, a dla `glasser` tylko INFO, bo wczesniejsze przebiegi
glasser nie maja takich logow. `--smoke` wymaga przebiegu z seedem 42 dla
kazdej konfiguracji i sprawdza to samo co tryb pelny (flagi z nadpisaniami
smoke, commit, `git_dirty`, najlepsza epoke, wezel i GPU), poza liczba plikow
ewaluacji i skrzyzowan. Kod wyjscia jest rozny od 0, gdy
ktorykolwiek przebieg ma problem.

### Przedzialy ufnosci (bootstrap)

`bootstrap_ci.py` liczy 95% przedzialy ufnosci trafnosci przebiegow sweepu
i sparowane roznice miedzy dwiema konfiguracjami. Czyta `eval/*_predictions.csv`
kazdego przebiegu `<cfg>_s<seed>` i bierze skrzyzowania z niepusta kolumna
`correct`, te same, ktore `verify_tuning.py` porownuje z JSON. Trafnosc
przebiegu to odsetek poprawnych skrzyzowan po wszystkich plikach testowych,
czyli trafnosc JSON wazona `n_junctions`. Gdy obie roznia sie o wiecej niz
0,01 pp, skrypt konczy sie bledem.

Przedzialy sa percentylowe, z 10000 powtorzen bootstrapu (`--n-boot`) na
dwoch poziomach. Na poziomie `junction` losowane ze zwracaniem sa skrzyzowania
zbioru testowego. Na poziomie `genome` losowane ze zwracaniem sa najpierw
pliki testowe (genomy), potem skrzyzowania w kazdym wylosowanym genomie;
genom wylosowany dwa razy dostaje dwa niezalezne losowania skrzyzowan.
Przedzial genomowy jest zwykle szerszy, bo uwzglednia rozrzut trafnosci
miedzy genomami, i to on lepiej odpowiada pytaniu, czy wynik przeniesie sie
na inne genomy.

Z `--pair A B` skrypt podaje roznice `A - B` w pp dla kazdego wspolnego seeda
i srednia po seedach. W kazdym powtorzeniu to samo losowanie skrzyzowan (albo
genomow) dotyczy wszystkich przebiegow, wiec roznica jest sparowana na tym
samym zbiorze testowym; przebiegi musza miec dokladnie te same skrzyzowania.
p-wartosc jest dwustronna: `min(1, 2 * min(#(d <= 0) + 1, #(d >= 0) + 1) / (B + 1))`
po roznicach `d` z `B` powtorzen, wiec najmniejsza mozliwa wartosc to
`2 / (B + 1)` (0,0002 przy 10000). Srednia po seedach jest liczona w kazdym
powtorzeniu, wiec jej przedzial obejmuje tylko losowosc zbioru testowego, a
nie rozrzut miedzy seedami treningu (przy 3 seedach tego drugiego nie da sie
rzetelnie oszacowac bootstrapem). Kazda analiza startuje z tego samego
`--rng-seed` (domyslnie 0), wiec wynik nie zalezy od tego, jakie inne
konfiguracje sa w katalogu.

Skrypt potrzebuje numpy, wiec uruchamia sie go w srodowisku `ml/`:

```
uv run --no-sync --project ../../ml python3 bootstrap_ci.py ../../results/tuning --set h32_variants --pair h32_no_rc h32_ctrl
uv run --no-sync --project ../../ml python3 bootstrap_ci.py ../../results/tuning --set h32_variants --pair h32_no_rc h32_ctrl --seed 42
```

Tabela na stdout ma jeden wiersz na konfiguracje i seed (oraz `mean` przy
kilku seedach) z trafnoscia i oboma przedzialami, a pod nia roznice pary z
przedzialami i p-wartosciami. Pelne wyniki ida do CSV
`<root>/bootstrap_ci_<set>[_s<seed>].csv` (`--csv` zmienia sciezke), jeden
wiersz na (konfiguracja lub para, seed lub `mean`, poziom), z kolumnami:

- `kind`: `config` albo `pair`;
- `name`: nazwa konfiguracji albo `A - B`;
- `seed`: seed albo `mean`;
- `level`: `junction` albo `genome`;
- `n_seeds`, `n_genomes`, `n_junctions`: liczba seedow (1 poza `mean`),
  genomow i skrzyzowan;
- `estimate_pp`: trafnosc w % albo roznica w pp na pelnych danych;
- `ci_low_pp`, `ci_high_pp`: granice 95% przedzialu;
- `p_value`: p-wartosc roznicy (puste dla `config`);
- `n_boot`: liczba powtorzen.

Na danych syntetycznych wielkosci A farthest (10 genomow po 634 skrzyzowania,
trafnosci genomow 62-80%, 3 seedy, bez systematycznej roznicy miedzy
konfiguracjami) wyglada to tak:

```
pair h32_no_rc - h32_ctrl (pp, paired on the same junctions/genomes)
 seed    diff    junction 95% CI       p      genome 95% CI       p
   42   -0.13   [ -0.63,   0.38]  0.6319   [ -0.99,   0.76]  0.7831
  123   -0.62   [ -1.10,  -0.11]  0.0186   [ -1.44,   0.16]  0.1268
    7   +0.03   [ -0.49,   0.55]  0.9413   [ -0.65,   0.76]  0.9811
 mean   -0.24   [ -0.53,   0.05]  0.1084   [ -0.76,   0.27]  0.3812
```

Pojedynczy seed moze dac "istotna" roznice na poziomie skrzyzowan (tu 123),
ktora znika na poziomie genomow i po usrednieniu seedow. Dlatego wnioski
warto opierac na wierszu `mean` i przedziale genomowym. Trzy seedy i oba
poziomy dla dwoch konfiguracji licza sie lokalnie okolo 10 s.

### Trafnosc a odleglosc od zbioru treningowego

`distance_vs_accuracy.py` sprawdza dla grupy A, czy trafnosc na genomie
testowym zalezy od odleglosci Mash do najblizszego genomu treningowego. Dla
kazdego genomu z `test_farthest_10.txt` i `test_random_10.txt` liczy
minimalna odleglosc (z `data/genomes_ecoli/distance_matrix_triangle.txt`) do
genomow z `train_90_for_<split>_split.txt` tego samego podzialu oraz trafnosc
z `<accession>_predictions.csv` (skrzyzowania z niepusta kolumna `correct`,
jak w `bootstrap_ci.py`), srednia po seedach. Kazdy argument `--run` to jeden
katalog wynikow (`eval/` w srodku albo same pliki predykcji), a argumenty z
tym samym `<split>:<config>` to seedy jednej konfiguracji:

```
uv run --no-sync --project ../../ml python3 distance_vs_accuracy.py \
    --run farthest:ctrl=../../results/tuning/h32_ctrl_s{42,123,7} \
    --run random:ctrl=../../results/tuning/a_random_ctrl_s{42,123,7} \
    --csv ../../results/tuning/distance_vs_accuracy.csv
```

Na stdout jest tabela per genom (accession, split, `min_dist`, trafnosc kazdej
konfiguracji), a pod nia korelacja Spearmana trafnosci z `min_dist` dla
kazdej konfiguracji: osobno dla `farthest`, `random` i lacznie (`pooled`), z
dwustronna p-wartoscia permutacyjna (`--n-perm`, domyslnie 10000). CSV ma
wiersze `kind=genome` (kolumny `accession`, `split`, `min_dist`,
`nearest_train`, `acc_<config>`, `n_junctions_<config>`) i `kind=spearman`
(`config`, `split`, `n`, `spearman_rho`, `p_value`, `n_perm`); kolumny
nienalezace do danego rodzaju wiersza sa puste.

Ujemne `rho` oznacza, ze genomy dalsze od zbioru treningowego sa rozwiazywane
gorzej. W `farthest` odleglosci sa waskie (0,010-0,019), wiec korelacja w
samym tym podziale ma malo zmiennosci do wykorzystania. W `random` wiekszosc
genomow ma bliskiego sasiada (0,002-0,010). Wiersz `pooled` laczy oba zakresy,
ale miesza tez roznice miedzy modelami obu podzialow. Dwa genomy
(GCF_017639185.1, GCF_041316455.1) sa w obu listach testowych i maja w obu
te sama odleglosc, wiec `pooled` liczy je dwa razy. Przy n=10 na podzial
tylko silna zaleznosc (|rho| okolo 0,65 i wiecej) daje p < 0,05; brak
istotnosci nie oznacza braku zaleznosci.

## Mapa wynikow

Skad pochodza liczby w raportach. "Transfer A/B" to raport "Raport: transfer
miedzy genomami (grupa A: E. coli, grupa B: Enterobacteriaceae)", a
"Strojenie MV1" to "Raport: strojenie modelu MV1 (etapy 1-3 i warianty)".
Surowe wyniki strojenia nie sa w repo: leza w `$HOME/dna-assembler-results/`
na HPC i w archiwach `results-*.tgz` (kopie poza repo).

| Raport, sekcja | Zestaw w `tuning_sets.tsv` | Skrypty | Surowe wyniki |
|---|---|---|---|
| Transfer A/B, 4.1 i 4.3 | brak (lancuch `submit_all.sh`) | `collect_results.py`, `collect_repeats.py`, `collect_solo.py`, `baseline_max_coverage.py` | JSON w `results/eval_group_*/` i `results/eval_repeats/` (w repo); checkpointy solo tylko na HPC |
| Transfer A/B, 5 | brak | `analyze_repeat_len.py`, `analyze_repeat_len_all.py` | stdout, niezapisane |
| Transfer A/B, 6 | brak | `investigate_best_organisms.py` | stdout, niezapisane |
| Transfer A/B, 7.8 | brak | `compare_reproduction.py` | logi `job-*.err` w `results-summary-2026-11.tgz` |
| Strojenie MV1, 4 i 8.2 | `glasser` | `tasks/tune.sh`, `aggregate_tuning.py`, `verify_tuning.py` | `results-summary-2026-11.tgz` |
| Strojenie MV1, 5 | brak (checkpoint jobu 108011, Transfer A/B 7.8) | `ml/analysis/error_analysis.py` | wyniku dla 108011 nie ma w archiwach; `error_analysis_*` w `results-summary-2026-11.tgz` dotycza `base_s42` i `cos150_deep_res_s42` |
| Strojenie MV1, 8.1 | `glasser` | jw. | `results-etap3-2026-11.tgz` |
| Strojenie MV1, 9.1 | `h32_variants` | `tasks/tune.sh`, `aggregate_tuning.py`, `verify_tuning.py` | `results-h32-variants-2026-11.tgz` |
| Strojenie MV1, 9.2 | `h32_variants` | `bootstrap_ci.py` | `results-csv-2026-11.tgz` |
| Strojenie MV1, 10.1, 10.2, 10.4 | `h32_confirm` | `aggregate_tuning.py --base-of ctrl`, `verify_tuning.py` | `results-h32-confirm-2026-11.tgz` |
| Strojenie MV1, 10.3 | `h32_confirm` | `bootstrap_ci.py` | `results-csv-2026-11.tgz` |
| Strojenie MV1, 11.2 | `h32_variants`, `h32_confirm` (ctrl, no_rc) | `distance_vs_accuracy.py` | `results-csv-2026-11.tgz` |

Archiwa:

| Archiwum | Zawartosc |
|---|---|
| `results-summary-2026-11.tgz` | Etapy 1-3 (`tuning-2026-11/`): metryki, JSON ewaluacji i `training_history.csv` kazdego przebiegu, wyniki `aggregate_tuning.py` i `verify_tuning.py`, `error_analysis_*`, logi `job-*.err`. Bez checkpointow i predykcji. |
| `results-etap3-2026-11.tgz` | Etap 3 (`tuning-etap3-2026-11/`): 4 przebiegi z checkpointami i predykcjami, aggregate i verify. |
| `results-h32-variants-2026-11.tgz` | `h32_variants` (`tuning-h32-2026-11/`): 21 przebiegow bez checkpointow i predykcji, logi `tune_*.out`, aggregate, verify, `COMMIT`, `sacct.txt`. |
| `results-h32-confirm-2026-11.tgz` | `h32_confirm` (`tuning-confirm-2026-11/`): 27 przebiegow bez checkpointow i predykcji, aggregate, verify. |
| `results-csv-2026-11.tgz` | CSV z `bootstrap_ci.py` (`bootstrap_*.csv`, potwierdzenia jako `bootstrap_confirm_*.csv`) i `distance_vs_accuracy.csv`. |
