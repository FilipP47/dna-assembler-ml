# Eksperymenty na HPC i w Dockerze

Skrypty, które wygenerowały wyniki transferu między genomami (grupy A i B, [docs/reports/transfer-a-b.md](../../docs/reports/transfer-a-b.md)) i strojenia modelu ([docs/reports/model-tuning.md](../../docs/reports/model-tuning.md)). Działają na klastrze SLURM i w Dockerze. Logika każdego zadania jest w `tasks/*.sh` (bez `#SBATCH` i `module load`); `*_array.sh` uruchamia ją pod SLURM-em, a `run_local.sh` bez SLURM-a, równolegle przez `xargs -P`. Ścieżki i parametry (`ROOT`, `SEEDS`, `CORES`, `DEVICE=cpu|cuda`) są w `config.sh`. Opis każdego skryptu: [docs/scripts.md](../../docs/scripts.md). Skąd pochodzą liczby w raportach (skrypty, surowe wyniki, archiwa, commity): [docs/reproduction.md](../../docs/reproduction.md).

## Konfiguracja HPC

Login na klastrze nie jest przechowywany w repozytorium. Skrypty czytają go ze zmiennej `HPC_USER`, a nazwę hosta ssh ze zmiennej `HPC_HOST` (domyślnie alias `hpc`). Obie ustawia się na jeden z dwóch sposobów:

1. W powłoce, np. w `~/.bashrc`: `export HPC_USER=<login>` i opcjonalnie `export HPC_HOST=<host>`.
2. W pliku `experiments/hpc/config.local.sh`, skopiowanym z szablonu: `cp experiments/hpc/config.example.sh experiments/hpc/config.local.sh`. Login wpisuje się po `:-`, np. `HPC_USER="${HPC_USER:-<login>}"`. Plik jest w `.gitignore` i `.dockerignore`; `config.sh` wczytuje go przed swoimi wartościami domyślnymi. Zmienna wyeksportowana w powłoce ma pierwszeństwo przed wartością z pliku.

Alias ssh `hpc` definiuje wpis w `~/.ssh/config` na komputerze lokalnym:

```
Host hpc
    HostName <adres klastra>
    User <login>
```

Pusta wartość `HPC_HOST` oznacza alias `hpc`. Skrypt, który potrzebuje loginu, wywołuje `require_hpc_user` z `config.sh` i przy braku `HPC_USER` kończy się komunikatem z instrukcją ustawienia zmiennej. Skrypty z tego katalogu uruchamiane na samym klastrze loginu nie potrzebują; ścieżkę na scratchu podaje się przez `ROOT=/scratch/$HPC_USER/dna-assembler`.

## Kolejność uruchamiania

### SLURM

Każdy `sbatch` wywołuje się z katalogu `experiments/hpc/` (np. `cd experiments/hpc && sbatch train_full_array.sh`). SLURM kopiuje skrypt do `/var/spool/slurmd/job<ID>/` przed wykonaniem, więc `BASH_SOURCE` wewnątrz skryptu wskazuje na katalog spool, a nie na repo. Dlatego każdy skrypt z `#SBATCH` ustala swój katalog jako `${SLURM_SUBMIT_DIR:-...}`, czyli katalog, z którego wywołano `sbatch`. Wywołany z innego katalogu kończy się komunikatem, że `config.sh` nie istnieje. `submit_all.sh` robi `cd "$HPC_DIR"` przed każdym `sbatch`. `check_sbatch_paths.sh` statycznie wykrywa skrypt z `#SBATCH`, który ustala katalog z `BASH_SOURCE` bez `SLURM_SUBMIT_DIR`; uruchamia się go przed commitem nowego `*_array.sh`.

Każde `uv run` w tym katalogu ma `--no-sync`. Środowisko buduje raz `uv sync --frozen ... $UV_SYNC_EXTRA_ARGS` (grupa `cu128` dla `DEVICE=cuda`, `config.sh`). `uv run` bez `--no-sync` przed startem synchronizuje środowisko do grup domyślnych (`dev` i `cpu`) i podmienia torcha na wersję CPU, po czym trening na GPU kończy się błędem „Torch not compiled with CUDA enabled”. Obraz Docker ustawia to samo przez `UV_NO_SYNC=1`. Jeśli `--device cuda` trafi na torch bez CUDA, `ml/training/device.py` kończy program błędem z poleceniem `uv sync --no-group cpu --group cu128`. `check_uv_flags.sh` sprawdza `--no-sync`, `--frozen` i `UV_NO_SYNC=1`.

`./submit_all.sh` wysyła cały łańcuch przez `sbatch --dependency=afterok`: pobranie i Mash, podział (na węźle logowania, bez `sbatch`), build i generacja CSV, trening, ewaluacja zero-shot, powtórzenia (3 ziarna), trening solo, ewaluacja powtórzeń. Komentarze w `submit_all.sh` mówią, które kroki działają na węźle logowania, a które przez `sbatch`; `SKIP_DOWNLOAD=1` wznawia łańcuch po pobraniu.

Repo ma gotową pulę genomów i podziały z faktycznego przebiegu (`data/genomes_*/full_pool_100.txt`, `data/genomes_*/output/*.txt`, `data/genomes_*/solo_organisms.txt`); `submit_all.sh` z `SKIP_DOWNLOAD=1` z nich korzysta zamiast losować pulę od zera. Losowanie od zera to osobna, opcjonalna ścieżka: `data/genomes_ecoli/groupA_download_and_mash.sh` (losowanie 200 kandydatów z ziarnem 42 i pobranie) oraz `data/genomes_enterobacteriaceae/groupB_filter_and_sample.sh` (losowanie z ziarnem 42) i `groupB_download_and_mash.sh` (pobranie).

Na świeżym klonie najpierw trzeba pobrać pliki FASTA (`data/genomes_*/fasta/<akcesja>.fna`, w `.gitignore`): `tasks/gen_group_a.sh` i `tasks/gen_group_b.sh` czytają je z dysku i ich nie pobierają, a `submit_all.sh` z `SKIP_DOWNLOAD=1` zakłada, że są. Dla grupy B `groupB_download_and_mash.sh` pobiera je bez losowania, po akcesjach i adresach z `sampled_pool.tsv` w repo (200 genomów; pula 100 jest ich podzbiorem). Potem liczy Mash (potrzebny `MASH_BIN`) i nadpisuje śledzone pliki `accession_to_genus.tsv`, `download_manifest.tsv`, `filtered_accessions.txt`, `genome_sizes.tsv`, `sketch_list.txt` i `distance_matrix_triangle.txt`, więc po jobie przywraca się je z gita:

```
cd experiments/hpc
sbatch data/genomes_enterobacteriaceae/groupB_download_and_mash.sh
git restore data/genomes_enterobacteriaceae/   # po zakończeniu jobu
```

Dla grupy A takiej ścieżki nie ma ([docs/data.md](../../docs/data.md), sekcja "Ograniczenia danych").

Pliki `assembly_summary*.txt` (w `.gitignore`) użyte w faktycznym przebiegu:

- Grupa A: `data/genomes_ecoli/assembly_summary.txt`, 52404 wiersze, md5 `3514063239b7b0ac2105d582afe22f3e`, data modyfikacji pliku 2026-09-04 (może to być data serwera NCBI, a nie dzień pobrania), standardowy nagłówek NCBI (README_assembly_summary.txt). `groupA_download_and_mash.sh` czyta ten plik z katalogu i go nie pobiera, a adres źródłowy nie został zapisany. Wcześniejszy, usunięty skrypt lokalny używał `https://ftp.ncbi.nlm.nih.gov/genomes/refseq/bacteria/Escherichia_coli/assembly_summary.txt`, ale nie jest potwierdzone, że to ten sam plik.
- Grupa B: `data/genomes_enterobacteriaceae/assembly_summary_bacteria.txt` (wszystkie bakterie RefSeq, pobierany przez `groupB_filter_and_sample.sh`), 526292 wiersze, md5 `7a21133f9d7c9fb18b8bacfef9935120`, data modyfikacji pliku 2026-09-04.

NCBI aktualizuje `assembly_summary` na bieżąco, więc losowanie od zera z nowego pliku da inną pulę. Do odtworzenia wyników służą zapisane listy (`filtered_accessions.txt`, `full_pool_100.txt`, `output/*.txt`, a dla grupy B także `sampled_pool.tsv`).

Podział robi `data/genomes_ecoli/select_split.py` (wymagany argument `--triangle` z macierzą Mash). Argumenty faktycznego wywołania `select_split.py` nie zostały zapisane; zakładamy wartości domyślne (`--pool-size 100`, `--dedup-threshold 0.0005`, `--n-test 10`, `--seed 42`), zgodne z raportem, ale tego nie potwierdzono. Dla grupy B dochodzi `--genus-map accession_to_genus.tsv`.

### Docker (bez SLURM i bez konta na HPC)

```
docker build -t dna-assembler-ml .                              # CPU (domyślnie)
docker build --build-arg DEVICE=cuda -t dna-assembler-ml:cuda .  # GPU

docker run --rm -v "$PWD/work:/work" dna-assembler-ml \
    experiments/hpc/smoke_test_docker.sh                         # test dymny

docker run --rm -v "$PWD/work:/work" dna-assembler-ml \
    experiments/hpc/run_local.sh gen_group_a 100                 # dowolne zadanie
```

`run_local.sh <zadanie> <n>` uruchamia tę samą logikę co `*_array.sh` pod SLURM-em (`tasks/*.sh`), lokalnie i równolegle na `$CORES` procesach. Kolejność kroków pełnego łańcucha jest taka sama jak w SLURM-ie; każdy krok, także skrypty z węzła logowania, wywołuje się ręcznie:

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

Zasoby żądane w nagłówkach `#SBATCH` skryptów:

| Krok | Skrypt | Partycja | Rdzenie | RAM | GPU | Limit czasu | Tablica |
|---|---|---|---|---|---|---|---|
| Pobranie i Mash (A, B) | `data/genomes_ecoli/groupA_download_and_mash.sh`, `data/genomes_enterobacteriaceae/groupB_download_and_mash.sh` | cpu | 8 | 16 GB | - | 3 h | - |
| Filtr i losowanie B | `data/genomes_enterobacteriaceae/groupB_filter_and_sample.sh` | cpu | 4 | 8 GB | - | 1 h | - |
| Build | `build.sh` | cpu | 8 | 8 GB | - | 30 min | - |
| Generacja CSV | `groupA_full_gen_array.sh`, `groupB_full_gen_array.sh` | cpu | 4 | 8 GB | - | 20 min | `1-100%10` |
| Trening 4 wariantów | `train_full_array.sh` | gpu-m | 8 | 32 GB | 1 | 6 h | `1-4` |
| Ewaluacja zero-shot | `evaluate_zero_shot.sh` | gpu-m | 4 | 16 GB | 1 | 30 min | `1-4` |
| Powtórzenia | `repeat_variant_array.sh` | gpu-m | 8 | 32 GB | 1 | 3 h | `1-12%6` |
| Ewaluacja powtórzeń | `evaluate_repeats.sh` | gpu-m | 4 | 16 GB | 1 | 30 min | `1-12` |
| Solo | `solo_train_array.sh` | cpu | 4 | 8 GB | - | 30 min | `1-190%20` |
| Test środowiska | `smoke_test_train.sh` | cpu | 4 | 8 GB | - | 20 min | - |
| Strojenie | `tune_array.sh` | gpu-m (`--nodelist=glasser`) | 8 | 32 GB | 1 | 10 h | podawana w `sbatch` |
| Test dymny asemblacji | `smoke_test_assembly.sh` | cpu | 3 | 8 GB | - | 1 h 30 min | - |
| Generacja CSV oracle i cut | `resolver_data_gen_array.sh` | cpu | 3 | 8 GB | - | 40 min | podawana w `sbatch` |
| Trening na CSV oracle i cut | `resolver_data_train_array.sh` | gpu-m | 8 | 32 GB | 1 | 10 h | `1-15` (w sekcji "Kolejność poleceń" `1-15%4`) |
| Ewaluacja na CSV oracle i cut | `resolver_data_eval_array.sh` | gpu-m | 4 | 16 GB | 1 | 30 min | podawana w `sbatch` |

Limit czasu to górna granica w kolejce, a nie zmierzony czas. Solo to 190 zadań (`solo_organisms.txt` A i B, 5 ziaren na genom, `generate_task_lists.sh`), z których SLURM uruchamia najwyżej 20 równocześnie. Trening działa też na CPU (`DEVICE=cpu`).

Limity skryptów danych z resolverów oracle i cut to szacunki, nie pomiary na HPC: build 30 min (z `--features ml`, czyli z kompilacją `tract-onnx`; czasu builda na HPC nie mierzono), trening 10 h jak w `tune_array.sh` dla tej samej liczby epok, ewaluacja 30 min jak w `evaluate_zero_shot.sh`, test dymny asemblacji 1 h 30 min (pięć przebiegów jednego genomu; czasu wariantów `model` nie mierzono). Uzasadnienie limitu generacji CSV: sekcja "Generacja CSV".

## Determinizm i odtworzenie wyniku A farthest

Ziarno (`--seed`, domyślnie 42 w `ml/main.py`) ustawia `ml/training/train.py`. Trening jest deterministyczny w obrębie jednego modelu GPU: dwa niezależne treningi na h32 (joby 99076 i 108011) dały ten sam checkpoint (md5 `69eb2ffbeef73492d575f70e874f3594`), a dwa na glasser (94577 i 99133) ten sam wynik. Między glasser a h32 wynik różni się o 1,69 pp, a ewaluacja tego samego checkpointu na CPU i GPU daje identyczne metryki ([transfer-a-b.md](../../docs/reports/transfer-a-b.md), sekcja 7.8).

Wynik referencyjny to JSON w `results/eval_group_a_farthest/` (10 genomów testowych): 71,98% to średnia `junction_accuracy` ważona `n_junctions`, a zwykła średnia po genomach to 72,59%. Wymaganie o odtwarzalności (REQ018) i `compare_reproduction.py` dotyczą średniej ważonej. Procedura na klastrze, z gotowymi `data/training/group_a/farthest_{train,test}/` po `organize_splits.sh`:

```bash
cd experiments/hpc
sbatch --array=1 train_full_array.sh        # tylko zadanie 1 = group_a_farthest
sbatch --array=1 --dependency=afterok:<JOB_ID_TRENINGU> evaluate_zero_shot.sh
cd ../..
python3 experiments/hpc/compare_reproduction.py --variant group_a_farthest
```

`tasks/train_full.sh` nie podaje `--seed`, więc trening idzie z domyślnym ziarnem 42. Trening nadpisuje `results/checkpoints/mv1_siamese_cnn_group_a_farthest_best.pt` w `$ROOT`, a ewaluacja zapisuje `results/eval_group_a_farthest/` w `$ROOT`; oba katalogi są poza gitem, więc referencja w `experiments/hpc/results/` zostaje bez zmian. `compare_reproduction.py` wypisuje obie średnie i różnice per genom, a kończy się kodem 1, gdy średnia ważona odbiega od referencji o więcej niż 2 pp (`--tolerance`, alias `--tolerance_pp`). Joby, węzły i wyniki odtworzeń: [transfer-a-b.md](../../docs/reports/transfer-a-b.md), sekcja 7.8.

## Wersje zależności

Grupy A i B ([transfer-a-b.md](../../docs/reports/transfer-a-b.md)) trenowano, gdy `ml/` używało `requirements.txt` z nieprzypiętymi zakresami wersji (`torch>=2.0`, `polars>=0.20`, `numpy>=1.24`, `scikit-learn>=1.3`, ...) i bez pliku lock. Wersji, które trafiły do tamtych treningów, nie zapisano i nie da się ich odtworzyć.

Commit `b3e2d48` (2026-09-07, po treningach grup A i B) przeniósł `ml/` na projekt `uv` (`pyproject.toml` i `uv.lock`), który przypina dokładne wersje. Każde `uv sync` w skryptach tego katalogu (`train_full_array.sh`, `repeat_variant_array.sh`, `solo_train_array.sh`, `evaluate_zero_shot.sh`, `evaluate_repeats.sh`, `smoke_test_train.sh`, `run_local.sh`) i w `Dockerfile` ma `--frozen`, więc instaluje dokładnie wersje z `uv.lock` bez ponownego rozwiązywania zależności. `tune_array.sh` nie robi `uv sync`, tylko używa gotowego venv. `uv` jest przypięty do 0.11.2: na klastrze przez `module load uv/0.11.2`, w obrazie Docker przez `pip install uv==0.11.2`. Python to 3.11.14 (`ml/.python-version`, obraz `python:3.11.14-slim-bookworm`). Wersje z `ml/uv.lock` dla Pythona 3.11 na Linuksie:

| Pakiet | Grupa `cpu` | Grupa `cu128` |
|---|---|---|
| torch | 2.14.0+cpu | 2.11.0+cu128 |
| polars | 1.44.1 | 1.44.1 |
| numpy | 2.4.6 | 2.4.6 |
| scikit-learn | 1.9.0 | 1.9.0 |
| wandb | 0.29.0 | 0.29.0 |

Numpy zależy od wersji Pythona, a nie od grupy: 2.4.6 dla Pythona < 3.12, 2.5.3 dla 3.12 i nowszych. Na macOS grupa `cpu` instaluje torch 2.14.0. Treningi od `b3e2d48` są odtwarzalne co do wersji pakietów; treningi grup A i B nie są, a torch między wersjami zmienia czasem domyślne zachowanie niektórych operacji.

Po stronie Rusta `Cargo.lock` jest w repo, a `Dockerfile` i `build.sh` budują z `cargo build --release --locked`, więc wersje crate'ów są przypięte. Wersję kompilatora przypina `rust-toolchain.toml` (1.91.1); budowanie na HPC opisuje sekcja "Dane z resolverów oracle i cut".

## Dane z resolverów oracle i cut

Skrypty tej sekcji porównują trening na CSV wygenerowanych z `--resolver oracle` i z `--resolver cut` (opis resolverów: [docs/assembler.md](../../docs/assembler.md), sekcja "Resolvery gałęzi"). Każdy przebieg ma walidację po genomach (`--split_by genome`); wartość domyślna `--split_by` w `ml/main.py` pozostaje `row`.

### Build na HPC

Kompilator jest przypięty w `rust-toolchain.toml` (kanał 1.91.1, komponenty `rustfmt` i `clippy`). Węzły obliczeniowe nie mają dostępu do sieci, więc toolchain i zależności pobiera się raz na węźle logowania:

```
rustup toolchain install 1.91.1 --profile minimal --component rustfmt,clippy
cd "$ROOT" && cargo fetch --locked
```

`build.sh` buduje `cargo build --release --locked --features ml`. Pod `sbatch` dodaje `--offline` i przed budowaniem sprawdza, czy toolchain z `rust-toolchain.toml` jest zainstalowany; uruchomiony bezpośrednio buduje z dostępem do sieci. `OFFLINE=0|1` zmienia to zachowanie, a `CARGO_FEATURES` zmienia listę features (pusta wartość daje build bez `ml`, czyli bez `--resolver model`). Do logu trafiają wersja `rustc` i hash commitu.

### Test dymny asemblacji

`smoke_test_assembly.sh` uruchamia zbudowaną binarkę na jednym genomie (`--k 21 --coverage 100`, jak przy generacji CSV) w pięciu wariantach: `cut` z `--gen-train-data`, `oracle` z `--decision-log` i `--gen-train-data`, `maxcov` z `--cut-inside-repeat`, `model` z `--decision-log` oraz `model` z `--decision-log` i `--cut-inside-repeat`. Domyślny genom to pierwszy genom z listy puli A, a po niej puli B, którego FASTA ma co najmniej 2 rekordy, więc sprawdzany jest separator `N` między rekordami. Gdy takiego genomu nie ma, test kończy się błędem; `REFERENCE=<plik>` wskazuje genom jawnie. Warianty `model` są oznaczane jako `skipped`, gdy binarka nie ma feature `ml`.

Wyniki trafiają do `results/smoke_assembly/` w `$ROOT`: katalog na wariant (`contigs.fasta`, `stdout.log`, CSV, log decyzji) i `summary.tsv` z kolumnami `run`, `status`, `contigs`, `total_length`, `n50`, `branching`, `n_in_contigs`, `csv_rows`, `decision_log_rows`. Linie `Oracle:`, `Decision log:` i `Cut inside repeat:` z wyjścia asemblera są przepisywane do logu zadania. Test kończy się błędem, gdy któryś wariant zakończy się błędem albo gdy kontig zawiera zasadę `N`. Gdy CSV z `cut` i `oracle` mają różną liczbę wierszy, test wypisuje obie liczby i ostrzeżenie, ale się nie przerywa: równość zmierzono tylko na jednym genomie.

### Pliki FASTA i pula genomów

Skrypty generacji i test dymny czytają genom `<akcesja>` z pliku `$ROOT/experiments/hpc/data/genomes_ecoli/fasta/<akcesja>.fna` (grupa A) albo `$ROOT/experiments/hpc/data/genomes_enterobacteriaceae/fasta/<akcesja>.fna` (grupa B). Katalogi `fasta/` tworzą skrypty pobierania i nie są w gicie.

Katalog `fasta/` może zawierać więcej genomów niż pula: `groupA_download_and_mash.sh` pobiera do 200 kandydatów, a `groupB_download_and_mash.sh` 200 genomów z `sampled_pool.tsv`. Pulę 100 genomów grupy wylosował `select_split.py` po usunięciu prawie identycznych genomów (argumentów faktycznego wywołania nie zapisano, zob. sekcja "Kolejność uruchamiania"), ale jej nie zapisuje; pula z faktycznego przebiegu jest w śledzonym pliku `data/genomes_<grupa>/full_pool_100.txt`, po jednej akcesji w wierszu. Skrypty biorą wyłącznie akcesje z tej listy, a pozostałe pliki FASTA w katalogu pomijają. Numer zadania tablicy `resolver_data_gen_array.sh` wskazuje akcesję tak (puste wiersze listy są pomijane):

- `DATA_VARIANT=oracle`: zadanie i ≤ 100 to wiersz i pliku `data/genomes_ecoli/full_pool_100.txt`, a zadanie 101-200 to wiersz i − 100 pliku `data/genomes_enterobacteriaceae/full_pool_100.txt`;
- `DATA_VARIANT=cut`: zadanie i to wiersz i pliku `data/genomes_ecoli/full_pool_100.txt`.

Akcesję zadania sprawdza się np. przez `sed -n '37p' data/genomes_ecoli/full_pool_100.txt`; zadanie wypisuje ją też w logu (`=== Task <i>/<n>: <wariant>, group <a|b>, <akcesja> ===`). Podziały (`output/*.txt`) to podzbiory tej samej puli.

Pliki FASTA pobrane w innym klonie na scratchu podłącza się do nowego klona symlinkami, bez zmiany `ROOT` i bez zmian w plikach śledzonych przez git. `FASTA_SRC` to katalog `data` starego klona. Z korzenia nowego klona najpierw sprawdza się, czy pliki `.fna` leżą bezpośrednio w katalogach źródłowych:

```
FASTA_SRC=/net/obelix/homes/SCRATCH/$HPC_USER/dna-assembler/data
ls "$FASTA_SRC/genomes_ecoli" | head -3
ls "$FASTA_SRC/genomes_enterobacteriaceae" | head -3
```

Jeśli tak, symlinki tworzą polecenia:

```
ln -s "$FASTA_SRC/genomes_ecoli" experiments/hpc/data/genomes_ecoli/fasta
ln -s "$FASTA_SRC/genomes_enterobacteriaceae" experiments/hpc/data/genomes_enterobacteriaceae/fasta
echo 'experiments/hpc/data/genomes_*/fasta' >> .git/info/exclude
```

Jeśli pliki `.fna` są w podkatalogu `fasta/` katalogów źródłowych, w poleceniach `ln -s` ścieżką źródłową jest `"$FASTA_SRC/genomes_ecoli/fasta"` i `"$FASTA_SRC/genomes_enterobacteriaceae/fasta"`. Wpis w `.git/info/exclude` (lokalny, nieśledzony) ukrywa symlinki przed `git status`, więc nie zwiększają one `git_status_lines` w logach zadań. Kontrola, że każda akcesja puli ma plik:

```
for g in genomes_ecoli genomes_enterobacteriaceae; do
    while read -r acc; do [ -s "experiments/hpc/data/$g/fasta/$acc.fna" ] || echo "brak: $g/$acc"; done < "experiments/hpc/data/$g/full_pool_100.txt"
done
```

### Generacja CSV

`resolver_data_gen_array.sh` (logika w `tasks/gen_resolver_data.sh`) generuje CSV jednego genomu na zadanie tablicy z `--resolver $DATA_VARIANT --gen-train-data`:

- `DATA_VARIANT=oracle`: indeksy 1-100 to `data/genomes_ecoli/full_pool_100.txt`, 101-200 to `data/genomes_enterobacteriaceae/full_pool_100.txt`. Każdy z czterech podziałów (A farthest, A random, B farthest, B random) to 90 genomów treningowych i 10 testowych z puli 100 swojej grupy, więc te 200 genomów obejmuje trening, walidację i test wszystkich podziałów.
- `DATA_VARIANT=cut`: indeksy 1-100 to pula grupy A, czyli trening, walidacja i test podziału A farthest.

CSV trafiają do `data/training/<wariant>/<akcesja>_training.csv`, a kontigi do `results/gen_<wariant>/group_<a|b>/<akcesja>/`. Walidacji nie generuje się osobno: `--split_by genome` wydziela ją z genomów treningowych podczas treningu.

Limit czasu zadania to 40 min. We wcześniejszych przebiegach generacji grupy A (`groupA_full_gen_array.sh`, 10 zadań naraz) czas na genom sięgał około 12 min (pomiar z logów zadań, które nie są w repozytorium). Generacja z `oracle` trwała 1,11 raza dłużej niż z `cut` (pomiar na jednym genomie), czyli szacunkowo do około 13,3 min na genom; limit 15 min byłby na granicy, a 40 min daje około 3-krotny zapas. Ten sam pomiar dał około 190 s na genom z `cut`, czyli szacunkowo około 211 s z `oracle`. Dla grupy B nie ma pomiaru; największy genom puli B ma 5 871 488 pz, 1,19 raza więcej niż średnia puli (`genome_sizes.tsv`), a rozmiarów genomów puli A repozytorium nie zawiera. Szacunki sum czasu (limit ich nie zmienia; dolna granica z czasu pojedynczego genomu, górna z 12 min na genom, dla `oracle` z 13,3 min): `oracle` to 200 zadań, od około 11,7 h do około 44,4 h czasu zadań, a przy `%10` od około 70 min do około 4,4 h; `cut` to 100 zadań, od około 5,3 h do około 20 h czasu zadań, a przy `%10` od około 32 min do około 2 h. Asembler działa w jednym wątku, a 3 rdzenie to zapas dla systemu plików i powłoki.

Po generacji `organize_resolver_data.sh [oracle|cut]` (bez argumentów oba warianty) tworzy na węźle logowania symlinki według list podziału: `data/training/oracle/group_{a,b}/{farthest,random}_{train,test}/` i `data/training/cut/group_a/farthest_{train,test}/`. Przed utworzeniem katalogów sprawdza, czy każdy genom puli wariantu (`oracle`: pule A i B, `cut`: pula A) ma niepusty plik `data/training/<wariant>/<akcesja>_training.csv`; jeśli nie, wypisuje listę brakujących lub pustych plików i kończy się kodem 1 bez tworzenia symlinków.

### Trening i ewaluacja

Przebiegi definiuje `resolver_data_runs.tsv` (separator TAB, kolumny `run_name`, `split`, `data`, `seed`, `train_flags`, `eval_flags`). Wiersz danych o numerze n to zadanie n tablicy, a kolejność wierszy to kolejność priorytetów:

| Zadania | Podział | Dane | Ziarna |
|---|---|---|---|
| 1-6 | A farthest | `cut` i `oracle` na przemian | 42, 123, 7 |
| 7-9 | A random | `oracle` | 42, 123, 7 |
| 10-12 | B farthest | `oracle` | 42, 123, 7 |
| 13-15 | B random | `oracle` | 42, 123, 7 |

Nazwa przebiegu to `<podział>_<dane>_s<ziarno>`, np. `a_farthest_oracle_s123`. Ziarna są te same co `SEEDS` w `config.sh`. Flagi treningu to flagi wiersza `h32_no_rc` z `tuning_sets.tsv` (konfiguracja modelu `models/mv1_group_a_farthest.onnx`) z dodanym `--split_by genome`; ewaluacja ma `--context_len 150`.

`resolver_data_train_array.sh` (logika w `tasks/train_resolver_data.sh`) trenuje na `data/training/<dane>/<podział>_train/` i zapisuje checkpoint do `results/resolver_data/<run_name>/checkpoints/`. Korzysta z venv `tune_array.sh` (`$SCRATCH/venv-tune` albo `TUNE_VENV`) i wypisuje do logu `logs/resolver_train_<job>_<task>.out` linie `hostname`, `cpu_model`, `gpu`, `git_head`, `git_status_lines`, wersje torcha i CUDA, `run_name`, `split`, `data` i `seed`. Trening jest deterministyczny w obrębie jednego modelu GPU, a między modelami wyniki się różnią (sekcja "Determinizm i odtworzenie wyniku A farthest"), dlatego przebiegi porównywane ze sobą uruchamia się z tym samym `--nodelist`.

`resolver_data_eval_array.sh` (logika w `tasks/eval_resolver_data.sh`) ocenia trafność checkpointu na CSV testowych jego podziału, wygenerowanych resolverem `TEST_VARIANT`: `oracle` dla wszystkich 15 przebiegów, `cut` tylko dla przebiegów A farthest (zadania 1-6; dla pozostałych zadanie kończy się błędem). Wyniki trafiają do `results/resolver_data/<run_name>/eval_<TEST_VARIANT>/<akcesja>.json` i `<akcesja>_predictions.csv`.

`DRY_RUN=1` w `tasks/train_resolver_data.sh` i `tasks/eval_resolver_data.sh` wypisuje polecenia bez uruchamiania; działa poza SLURM-em, np. `DRY_RUN=1 ROOT=$(git rev-parse --show-toplevel) SLURM_ARRAY_TASK_ID=1 bash tasks/train_resolver_data.sh`.

### Kolejność poleceń

Na węźle logowania, z katalogu `experiments/hpc/`, po podłączeniu plików FASTA obu pul (sekcja "Pliki FASTA i pula genomów") i przygotowaniu venv `$SCRATCH/venv-tune` (sekcja "Strojenie"):

```
mkdir -p logs
rustup toolchain install 1.91.1 --profile minimal --component rustfmt,clippy
(cd ../.. && cargo fetch --locked)
sbatch build.sh
sbatch --dependency=afterok:<JOB_BUILD> smoke_test_assembly.sh
sbatch --dependency=afterok:<JOB_BUILD> --export=ALL,DATA_VARIANT=oracle --array=1-200%10 resolver_data_gen_array.sh
sbatch --dependency=afterok:<JOB_BUILD> --export=ALL,DATA_VARIANT=cut --array=1-100%10 resolver_data_gen_array.sh
# po zakończeniu obu generacji
bash organize_resolver_data.sh
sbatch --nodelist=h32 --array=1-15%4 resolver_data_train_array.sh
sbatch --dependency=afterok:<JOB_TRAIN> --export=ALL,TEST_VARIANT=oracle --array=1-15 resolver_data_eval_array.sh
sbatch --dependency=afterok:<JOB_TRAIN> --export=ALL,TEST_VARIANT=cut --array=1-6 resolver_data_eval_array.sh
```

Bez SLURM-a te same zadania uruchamia `run_local.sh`, np. `DATA_VARIANT=cut bash run_local.sh gen_resolver_data 100`, `bash run_local.sh train_resolver_data 15`, `TEST_VARIANT=oracle bash run_local.sh eval_resolver_data 15`.

## Test dymny

`smoke_test_docker.sh` generuje CSV dla 3 małych lokalnych genomów (`genomes/hpylori.fna`, `bsubtilis.fna`, `mtuberculosis.fna`: H. pylori, B. subtilis, M. tuberculosis), trenuje 2 epoki i ewaluuje. Nie pobiera niczego z NCBI, bo używa genomów skopiowanych do obrazu z kontekstu budowania; działa z `docker run --network none`. Pliki `genomes/*.fna` nie są w gicie (`.gitignore`); pobiera się je według sekcji "Szybki start" w głównym [README](../../README.md). Test sprawdza, że obraz działa od początku do końca, niezależnie od dostępności NCBI.

## Strojenie

Konfiguracje sweepu są w jednym pliku, `tuning_sets.tsv` (kolumny `set`, `name`, `train_flags`, `eval_flags`, `train_data`, `test_data`, separator TAB, flagi rozwinięte). Czytają go `tasks/tune.sh` i `verify_tuning.py`. `train_data` i `test_data` to katalogi względem `data/training` (np. `group_b/random_train`), te same, które tworzą `organize_splits.sh` i `organize_splits_B.sh` i których używają `tasks/train_full.sh` oraz `tasks/eval_zero_shot.sh`. Pusta lub pominięta kolumna oznacza `group_a/farthest_train` i `group_a/farthest_test`.

Zestawy:

- `glasser`: 9 konfiguracji etapów 1-3 (`base`, `cos150`, `cos150_w2`, `cos150_w4`, `cos150_deep_res`, `cos300_deep_res`, `cos150_deep6_res`, `cos150_deep_res_w2`, `cos150_deep_res_bn`), grupa A farthest.
- `h32_variants`: 7 konfiguracji na grupie A farthest: `h32_ctrl` (kontrola), `h32_noaug` (bez augmentacji), `h32_no_rc` (`--no_rc`), `h32_cov_pair` i `h32_cov_logit` (`--cov_mode pair` i `logit`), `h32_joint` i `h32_joint_cov_logit` (`--joint`).
- `h32_confirm`: 9 konfiguracji na pozostałych podziałach (A random, B farthest, B random), w kolejności `a_random_ctrl`, `a_random_no_rc`, `b_farthest_ctrl`, `b_farthest_no_rc`, `b_random_ctrl`, `b_random_no_rc`, `a_random_noaug`, `b_farthest_noaug`, `b_random_noaug`, z flagami takimi jak `h32_ctrl`, `h32_no_rc` i `h32_noaug`.

Przed treningiem `tune.sh` sprawdza, że oba katalogi wiersza istnieją i że katalog testowy ma co najmniej jeden CSV (przy `DRY_RUN=1` tylko ostrzega). Wiersze `--joint` nie mają flag ewaluacji, bo `evaluate` bierze okna z `model_hparams` checkpointu i odrzuca jawne `--context_len`/`--branch_len`. Wiersze bez `--joint` mają jawne `--context_len 150`; `evaluate` wziąłby tę samą wartość z `config` checkpointu, ale jawną flagę sprawdza z tym configiem, a polecenia są takie same jak w `eval_zero_shot.sh`.

Indeks zadania tablicy mapuje się na konfigurację i ziarno tak: `cfg = (idx-1) % N`, `seed = SEEDS[(idx-1) / N]`, `SEEDS=(42 123 7)`. Dla `glasser` (N=9) to 1-27, dla `h32_variants` (N=7) ziarno 42 to 1-7, 123 to 8-14, a 7 to 15-21, a dla `h32_confirm` (N=9) ziarno 42 to 1-9, 123 to 10-18, a 7 to 19-27. Wyniki trafiają do `results/tuning/<cfg>_s<ziarno>/{checkpoints,eval}` w `$ROOT`, a log zadania do `experiments/hpc/logs/tune_<job>_<task>.out`. Katalog `logs/` trzeba utworzyć przed `sbatch`, bo SLURM go nie zakłada. Katalog repo `tune.sh` ustala przez `git rev-parse --show-toplevel` (z `SLURM_SUBMIT_DIR`), więc nie ma w nim sztywnej ścieżki.

```
cd experiments/hpc && mkdir -p logs
# podgląd poleceń bez uruchamiania (działa też poza SLURM-em)
DRY_RUN=1 TUNE_SET=h32_variants SLURM_ARRAY_TASK_ID=6 bash tasks/tune.sh
# test dymny: 2 epoki, ewaluacja tylko na pierwszym CSV, wyniki w results/tuning_smoke/
sbatch --export=ALL,TUNE_SET=h32_variants,SMOKE=1 --nodelist=h32 --time=00:30:00 --array=1-7 tune_array.sh
# pełny sweep
sbatch --export=ALL,TUNE_SET=h32_variants --nodelist=h32 --array=1-21 tune_array.sh
sbatch --export=ALL,TUNE_SET=glasser --array=1-27%2 tune_array.sh
sbatch --export=ALL,TUNE_SET=h32_confirm --nodelist=h32 --array=1-27 tune_array.sh
```

`TUNE_SET` jest wymagany; brak lub nieznana wartość kończy zadanie błędem przed treningiem, podobnie jak indeks spoza zakresu. `--nodelist`, `--time` i `--array` podane w `sbatch` nadpisują wartości z `#SBATCH`. Zadanie korzysta z gotowego venv `$SCRATCH/venv-tune` (albo `TUNE_VENV`) i na starcie wypisuje do logu linie `klucz=wartość`: `hostname`, `gpu`, `git_head`, `git_status_lines`, `tune_set`, `smoke`, wersje torcha i CUDA, nazwę i compute capability GPU, a z `tune.sh` także `run_name`. Z tych linii `verify_tuning.py` sprawdza węzeł i GPU.

Podsumowanie i weryfikacja:

```
python3 aggregate_tuning.py ../../results/tuning h32_ctrl
python3 verify_tuning.py --set h32_variants --root ../../results/tuning --commit <hash>
python3 verify_tuning.py --set h32_variants --root ../../results/tuning_smoke --smoke
python3 aggregate_tuning.py ../../results/tuning --set h32_confirm --base-of ctrl
python3 verify_tuning.py --set h32_confirm --root ../../results/tuning --commit <hash>
```

`aggregate_tuning.py` liczy dla każdej konfiguracji trafność ważoną liczbą junctionów po CSV testowych i podaje liczbę ziaren, średnią, odchylenie standardowe (`-` dla jednego ziarna), różnicę względem średniej konfiguracji bazowej i różnicę względem bazowej na tym samym ziarnie 42. Niepełne ziarna są normalne, bo część przebiegów jest warunkowa.

Z `--set <zestaw> --base-of <sufiks>` tabela obejmuje tylko wiersze zestawu, pogrupowane po `test_data`. Odniesieniem w grupie jest wiersz kończący się na `_<sufiks>` (dla `ctrl` np. `b_random_ctrl`), także na ziarnie 42. Kolumna `maxcov%` to baseline max-coverage tego zbioru testowego, liczony funkcją `evaluate_file` z `baseline_max_coverage.py` (ten sam skrypt i to samo filtrowanie co kolumna baseline w `docs/reports/transfer-a-b.md`) na CSV z `data/training/<test_data>` (`--data-root` zmienia katalog). `maxcov%` jest ważony liczbą junctionów, tak jak `mean%` modelu. Pod tabelą jest też średnia per genom, czyli wartość z tabeli raportu (dla A farthest obie to 56,33%, dla B farthest 56,02% ważone i 55,44% per genom). Gdy katalogu testowego nie ma, baseline jest czytany z kolumny `baseline_correct` plików `*_predictions.csv` przebiegów grupy, po junctionach z niepustą kolumną `correct` (tych samych, które liczą się do `n_junctions`).

`verify_tuning.py` sprawdza każdy istniejący przebieg zestawu:

- tyle plików ewaluacji, ile CSV jest w katalogu testowym wiersza (`--data-root`, domyślnie `data/training`);
- tę samą liczbę junctionów we wszystkich przebiegach z tym samym `test_data` (dla `group_a/farthest_test` dodatkowo 6345);
- zgodność trafności z JSON i z predykcji co do 0,01 pp;
- właściwy checkpoint, zbiór treningowy i testowy;
- commit (`--commit` jako prefiks, bez niego zgodność commitu treningu i ewaluacji) i `git_dirty=False`;
- najlepszą epokę (w zakresie 1..liczba epok, a przy `early_stop >= epochs` pełną liczbę epok);
- węzeł i GPU z logu (`glasser` dla `glasser`, `h32` z RTX PRO 6000 dla `h32_variants` i `h32_confirm`);
- flagi treningu zapisane w checkpoincie względem TSV.

Brakujące przebiegi wypisuje jako INFO, a na końcu podaje `n_junctions` dla każdego `test_data`. Brak logu `tune_*.out` z `run_name` przebiegu („węzeł/GPU niesprawdzone”) jest błędem dla `h32_variants` i `h32_confirm`, a dla `glasser` tylko INFO, bo wcześniejsze przebiegi glasser nie mają takich logów. `--smoke` wymaga przebiegu z ziarnem 42 dla każdej konfiguracji i sprawdza to samo co tryb pełny (flagi z nadpisaniami smoke, commit, `git_dirty`, najlepszą epokę, węzeł i GPU), poza liczbą plików ewaluacji i junctionów. Kod wyjścia jest różny od 0, gdy którykolwiek przebieg ma problem.

### Przedziały ufności (bootstrap)

`bootstrap_ci.py` liczy 95% przedziały ufności trafności przebiegów sweepu i sparowane różnice między dwiema konfiguracjami. Czyta `eval/*_predictions.csv` każdego przebiegu `<cfg>_s<ziarno>` i bierze junctiony z niepustą kolumną `correct`, te same, które `verify_tuning.py` porównuje z JSON. Trafność przebiegu to odsetek poprawnych junctionów po wszystkich plikach testowych, czyli trafność JSON ważona `n_junctions`. Gdy obie różnią się o więcej niż 0,01 pp, skrypt kończy się błędem.

Przedziały są percentylowe, z 10000 powtórzeń bootstrapu (`--n-boot`) na dwóch poziomach. Na poziomie `junction` losowane ze zwracaniem są junctiony zbioru testowego. Na poziomie `genome` losowane ze zwracaniem są najpierw pliki testowe (genomy), potem junctiony w każdym wylosowanym genomie; genom wylosowany dwa razy dostaje dwa niezależne losowania junctionów. Przedział genomowy jest zwykle szerszy, bo uwzględnia rozrzut trafności między genomami, i to on odpowiada na pytanie, czy wynik przeniesie się na inne genomy.

Z `--pair A B` skrypt podaje różnicę `A - B` w pp dla każdego wspólnego ziarna i średnią po ziarnach. W każdym powtórzeniu to samo losowanie junctionów (albo genomów) dotyczy wszystkich przebiegów, więc różnica jest sparowana na tym samym zbiorze testowym; przebiegi muszą mieć dokładnie te same junctiony. p-wartość jest dwustronna: `min(1, 2 * min(#(d <= 0) + 1, #(d >= 0) + 1) / (B + 1))` po różnicach `d` z `B` powtórzeń, więc najmniejsza możliwa wartość to `2 / (B + 1)` (0,0002 przy 10000). Średnia po ziarnach jest liczona w każdym powtórzeniu, więc jej przedział obejmuje tylko losowość zbioru testowego, a nie rozrzut między ziarnami treningu (przy 3 ziarnach tego drugiego nie da się oszacować bootstrapem). Każda analiza startuje z tego samego `--rng-seed` (domyślnie 0), więc wynik nie zależy od tego, jakie inne konfiguracje są w katalogu.

Skrypt potrzebuje numpy, więc uruchamia się go w środowisku `ml/`:

```
uv run --no-sync --project ../../ml python3 bootstrap_ci.py ../../results/tuning --set h32_variants --pair h32_no_rc h32_ctrl
uv run --no-sync --project ../../ml python3 bootstrap_ci.py ../../results/tuning --set h32_variants --pair h32_no_rc h32_ctrl --seed 42
```

Tabela na stdout ma jeden wiersz na konfigurację i ziarno (oraz `mean` przy kilku ziarnach) z trafnością i oboma przedziałami, a pod nią różnice pary z przedziałami i p-wartościami. Pełne wyniki idą do CSV `<root>/bootstrap_ci_<set>[_s<ziarno>].csv` (`--csv` zmienia ścieżkę), jeden wiersz na (konfiguracja lub para, ziarno lub `mean`, poziom), z kolumnami:

- `kind`: `config` albo `pair`;
- `name`: nazwa konfiguracji albo `A - B`;
- `seed`: ziarno albo `mean`;
- `level`: `junction` albo `genome`;
- `n_seeds`, `n_genomes`, `n_junctions`: liczba ziaren (1 poza `mean`), genomów i junctionów;
- `estimate_pp`: trafność w % albo różnica w pp na pełnych danych;
- `ci_low_pp`, `ci_high_pp`: granice 95% przedziału;
- `p_value`: p-wartość różnicy (puste dla `config`);
- `n_boot`: liczba powtórzeń.

Wynik pary `h32_no_rc` - `h32_ctrl` na poziomie genomów ([model-tuning.md](../../docs/reports/model-tuning.md), sekcja 9.2): różnica średnich po ziarnach +1,73 pp, 95% CI [0,79; 2,73], p = 0,0002; per ziarno (42 / 123 / 7) +1,97 / +1,21 / +2,00 pp. Na samym ziarnie 123 przedział to [-0,41; 2,89] i obejmuje zero, dlatego wnioski opiera się na średniej po ziarnach.

### Trafność a odległość od zbioru treningowego

`distance_vs_accuracy.py` sprawdza dla grupy A, czy trafność na genomie testowym zależy od odległości Mash do najbliższego genomu treningowego. Dla każdego genomu z `test_farthest_10.txt` i `test_random_10.txt` liczy minimalną odległość (z `data/genomes_ecoli/distance_matrix_triangle.txt`) do genomów z `train_90_for_<split>_split.txt` tego samego podziału oraz trafność z `<akcesja>_predictions.csv` (junctiony z niepustą kolumną `correct`, jak w `bootstrap_ci.py`), średnią po ziarnach. Każdy argument `--run` to jeden katalog wyników (`eval/` w środku albo same pliki predykcji), a argumenty z tym samym `<split>:<config>` to ziarna jednej konfiguracji:

```
uv run --no-sync --project ../../ml python3 distance_vs_accuracy.py \
    --run farthest:ctrl=../../results/tuning/h32_ctrl_s{42,123,7} \
    --run random:ctrl=../../results/tuning/a_random_ctrl_s{42,123,7} \
    --csv ../../results/tuning/distance_vs_accuracy.csv
```

Na stdout jest tabela per genom (akcesja, podział, `min_dist`, trafność każdej konfiguracji), a pod nią korelacja Spearmana trafności z `min_dist` dla każdej konfiguracji: osobno dla `farthest`, `random` i łącznie (`pooled`), z dwustronną p-wartością permutacyjną (`--n-perm`, domyślnie 10000). CSV ma wiersze `kind=genome` (kolumny `accession`, `split`, `min_dist`, `nearest_train`, `acc_<config>`, `n_junctions_<config>`) i `kind=spearman` (`config`, `split`, `n`, `spearman_rho`, `p_value`, `n_perm`); kolumny nienależące do danego rodzaju wiersza są puste.

Ujemne `rho` oznacza, że genomy dalsze od zbioru treningowego są rozwiązywane gorzej. W `farthest` odległości są wąskie (0,010-0,019), więc korelacja w samym tym podziale ma mało zmienności do wykorzystania. W `random` większość genomów ma bliskiego sąsiada (0,002-0,010). Wiersz `pooled` łączy oba zakresy, ale miesza też różnice między modelami obu podziałów. Dwa genomy (GCF_017639185.1, GCF_041316455.1) są w obu listach testowych i mają w obu tę samą odległość, więc `pooled` liczy je dwa razy. Przy n=10 na podział tylko silna zależność (|rho| około 0,65 i więcej) daje p < 0,05; brak istotności nie oznacza braku zależności.
