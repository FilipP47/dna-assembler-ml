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
| Eksport ONNX przebiegów oracle i cut | `onnx_export_array.sh` | cpu | 2 | 8 GB | - | 20 min | `1-15` |
| Odczyty genomów testowych | `assembly_eval_reads_array.sh` | cpu | 2 | 8 GB | - | 30 min | podawana w `sbatch` |
| Asemblacje i QUAST genomów testowych | `assembly_eval_array.sh` | cpu | 3 | 8 GB | - | 1 h | podawana w `sbatch` |
| Pomiar czasu asemblacji | `assembly_timing.sh` | cpu (`--exclusive`) | 4 | 16 GB | - | 3 h | - |

Limit czasu to górna granica w kolejce, a nie zmierzony czas. Solo to 190 zadań (`solo_organisms.txt` A i B, 5 ziaren na genom, `generate_task_lists.sh`), z których SLURM uruchamia najwyżej 20 równocześnie. Trening działa też na CPU (`DEVICE=cpu`).

Zasoby ewaluacji asemblacji uzasadnia sekcja "Ewaluacja asemblacji na genomach testowych", podsekcja "Zasoby i limity".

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
| 16-18 | A farthest | `oracle`, bez `--no_rc` | 42, 123, 7 |

Nazwa przebiegu to `<podział>_<dane>_s<ziarno>`, np. `a_farthest_oracle_s123`. Ziarna są te same co `SEEDS` w `config.sh`. Flagi treningu to flagi wiersza `h32_no_rc` z `tuning_sets.tsv` (konfiguracja modelu z wydania v0.2.0) z dodanym `--split_by genome` i z `--context_len 100` zamiast 150; ewaluacja ma `--context_len 100`. Okno 100 nt to tyle, ile kontekstu zapisuje generator CSV i podaje modelowi asembler ([docs/data.md](../../docs/data.md), [docs/assembler.md](../../docs/assembler.md)). Zadania 16-18 (`a_farthest_oracle_rc_s<ziarno>`) różnią się od zadań 2, 4 i 6 tylko brakiem `--no_rc`: przy `--augment` trening dodaje warianty z odwrotnym komplementem (`rc_augment` w `ml/training/train.py`). Nie są w ocenie asemblacji (`assembly_eval_tasks.py` pomija nazwy z `_rc_`); eksport ONNX jest dla nich osobnym zadaniem (sekcja "Model ONNX").

`resolver_data_train_array.sh` (logika w `tasks/train_resolver_data.sh`) trenuje na `data/training/<dane>/<podział>_train/` i zapisuje checkpoint do `results/resolver_data/<run_name>/checkpoints/`. Korzysta z venv `tune_array.sh` (`$SCRATCH/venv-tune` albo `TUNE_VENV`) i wypisuje do logu `logs/resolver_train_<job>_<task>.out` linie `hostname`, `cpu_model`, `gpu`, `git_head`, `git_status_lines`, wersje torcha i CUDA, `run_name`, `split`, `data` i `seed`. Trening jest deterministyczny w obrębie jednego modelu GPU, a między modelami wyniki się różnią (sekcja "Determinizm i odtworzenie wyniku A farthest"), dlatego przebiegi porównywane ze sobą uruchamia się z tym samym `--nodelist`.

`resolver_data_eval_array.sh` (logika w `tasks/eval_resolver_data.sh`) ocenia trafność checkpointu na CSV testowych jego podziału, wygenerowanych resolverem `TEST_VARIANT`: `oracle` dla wszystkich 18 przebiegów, `cut` tylko dla przebiegów A farthest (zadania 1-6; dla pozostałych zadanie kończy się błędem). Wyniki trafiają do `results/resolver_data/<run_name>/eval_<TEST_VARIANT>/<akcesja>.json` i `<akcesja>_predictions.csv`.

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
# augmentacja RC (zadania 16-18), na tym samym węźle co zadania 2, 4 i 6
sbatch --nodelist=h32 --array=16-18%3 resolver_data_train_array.sh
sbatch --dependency=afterok:<JOB_TRAIN_RC> --export=ALL,TEST_VARIANT=oracle --array=16-18 resolver_data_eval_array.sh
```

Bez SLURM-a te same zadania uruchamia `run_local.sh`, np. `DATA_VARIANT=cut bash run_local.sh gen_resolver_data 100`, `bash run_local.sh train_resolver_data 15`, `TEST_VARIANT=oracle bash run_local.sh eval_resolver_data 15`.

## Ewaluacja asemblacji na genomach testowych

Skrypty tej sekcji składają genomy testowe czterech podziałów (A farthest, A random, B farthest, B random; listy `data/genomes_*/output/test_{farthest,random}_10.txt`) konfiguracjami bez modelu i modelami z treningów z sekcji "Dane z resolverów oracle i cut", a kontigi ocenia QUAST. Asembler dnaasm, z którym porównuje się kontigi, liczy się lokalnie (podsekcja "dnaasm"). Metryki i opcje QUAST są takie same jak w `experiments/eval_contigs.py` ([docs/scripts.md](../../docs/scripts.md), sekcja "Ewaluacja kontigów").

### Konfiguracje i przebiegi

| Konfiguracja | Polecenie | Przebieg analityczny |
|---|---|---|
| `cut` | `assemble --resolver cut` | - |
| `maxcov` | `assemble --resolver maxcov` | - |
| `maxcov_repeat` | `assemble --resolver maxcov --cut-inside-repeat` | - |
| `oracle` | `assemble --resolver oracle --reference <FASTA>` | tak |
| `model` | `assemble --resolver model --model <przebieg>.onnx` | tak |
| `model_repeat` | `assemble --resolver model --model <przebieg>.onnx --cut-inside-repeat` | tak |

Wszystkie polecenia `assemble` mają `--kmer-length 21`. Konfiguracje `cut`, `maxcov`, `maxcov_repeat` i `oracle` nie zależą od modelu i liczy się je raz na genom; dwa genomy grupy A (GCF_017639185.1 i GCF_041316455.1) są w obu podziałach A, więc unikalnych genomów testowych jest 38 (18 w grupie A, 20 w grupie B). `model` i `model_repeat` liczy się dla każdego przebiegu z `resolver_data_runs.tsv` na 10 genomach testowych podziału tego przebiegu: dla każdego podziału 3 ziarna modelu trenowanego na CSV z `oracle`, a dla A farthest także 3 ziarna modelu trenowanego na CSV z `cut`. Genom z obu podziałów A dostaje więc modele obu podziałów.

Przebieg główny (`main`) nie ma `--decision-log`; z niego pochodzą metryki QUAST i czasy. Przebieg analityczny (`analysis`) konfiguracji `oracle`, `model` i `model_repeat` dodaje `--decision-log` (z `--reference`, z której log bierze etykiety) i nie uruchamia QUAST. Log nie zmienia wyborów (REQ055), więc kontigi obu przebiegów muszą mieć to samo md5; sprawdza to `aggregate_assembly_eval.py`.

### Lista zadań

`assembly_eval_tasks.py --out <katalog ewaluacji>` czyta listy testowe i `resolver_data_runs.tsv` i zapisuje trzy pliki TSV; wiersz danych n każdego z nich to zadanie n tablicy:

- `genomes.tsv`: 38 wierszy (akcesja, grupa, plik FASTA, podziały genomu), tablica odczytów;
- `tasks_baseline.tsv`: 190 wierszy, czyli 38 genomów razy 4 przebiegi główne (`oracle`, `maxcov`, `maxcov_repeat`, `cut`) i 1 analityczny (`oracle`);
- `tasks_model.tsv`: 600 wierszy, czyli 15 przebiegów treningu razy 10 genomów testowych podziału razy 2 konfiguracje (`model`, `model_repeat`) razy 2 przebiegi (główny i analityczny); 480 z nich to modele trenowane na `oracle`, a 120 na `cut`.

Kolumny plików zadań: `accession`, `group`, `config`, `model_run` (nazwa przebiegu z `resolver_data_runs.tsv` albo `-`), `run_kind` (`main` albo `analysis`) i `splits`. Przebiegi główne są przed analitycznymi, a w tablicy bez modeli `oracle` jest pierwszy, bo trwa najdłużej (211 s wobec 190 s, sekcja "Generacja CSV"). Liczby wierszy skrypt wypisuje na końcu; z nich bierze się zakres `--array`.

### Odczyty

Każdy genom ma jeden zestaw odczytów, wspólny dla wszystkich konfiguracji. `assembly_eval_reads_array.sh` (logika w `tasks/assembly_eval_reads.sh`) wywołuje `simulate --reference <FASTA> --coverage 100 --seed 42` (długość odczytu 150, wartość domyślna) i zapisuje `<katalog ewaluacji>/reads/<akcesja>.fasta` oraz jego md5 w `<akcesja>.fasta.md5`. To ta sama para `simulate` i `assemble` co w `eval_contigs.py`, tylko odczyty nie są kasowane, więc zmiana kodu Rust nie jest potrzebna. Każde zadanie asemblacji przed startem liczy md5 pliku odczytów, porównuje je z `<akcesja>.fasta.md5`, kończy się błędem przy niezgodności i zapisuje je jako `reads_md5`. Agregacja sprawdza, że wszystkie zadania genomu, także lokalny dnaasm, mają md5 z pliku `.md5`.

Rozmiar plików odczytów to szacunek: na genomie syntetycznym o długości ok. 62 kpz plik odczytów przy pokryciu 100x miał ok. 130 bajtów na zasadę referencji (nagłówek z pozycją odczytu, 150 zasad, znaki nowej linii), a w genomie bakterii nagłówki są o kilka znaków dłuższe. Genom 5 Mpz daje więc ok. 0,65-0,7 GB, a 38 genomów ok. 25 GB (przy średniej puli B 4,93 Mpz z `genome_sizes.tsv`; rozmiarów puli A repozytorium nie zawiera).

### Model ONNX

`onnx_export_array.sh` (logika w `tasks/export_onnx.sh`) eksportuje najlepszy checkpoint zadań 1-15, czyli przebiegów ocenianych w asemblacji (`results/resolver_data/<run_name>/checkpoints/*best.pt`, dokładnie jeden plik) przez `ml/main.py export`, czyli tą samą ścieżką co `models/mv1_group_a_farthest.onnx` ([docs/ml.md](../../docs/ml.md), sekcja "Model w repozytorium"). Wynik to `results/resolver_data/onnx/<run_name>.onnx` i `<run_name>.md5` z sumami md5 checkpointu i pliku ONNX. Zadanie `model` sprawdza md5 pliku ONNX z tym plikiem i zapisuje je jako `onnx_md5`. Przebiegi 16-18 eksportuje `sbatch --array=16-18 onnx_export_array.sh`; zadania asemblacji ich nie używają. Eksport działa na CPU (partycja `cpu`) w osobnym venv z grupą `export`, budowanym raz na węźle logowania:

```
module load uv/0.11.2
cd "$ROOT/ml" && UV_PROJECT_ENVIRONMENT=$SCRATCH/venv-export uv sync --frozen --group export
```

Grupa `cpu` jest domyślna, więc venv ma torch 2.14.0+cpu z `uv.lock`. Lokalnie, w środowisku z tego samego `uv.lock`, eksport tym skryptem checkpointu `mv1_siamese_cnn_h32_no_rc_s42_best.pt` (md5 `87fc2b517ca5649a904ee9f65ac9b8ab`) dał plik o md5 `db6abcc26dd2b53d457916fe8774e438`, równy `models/mv1_group_a_farthest.onnx` z wydania v0.2.0. Obecny `models/mv1_group_a_farthest.onnx` to wynik tego zadania dla `a_farthest_oracle_s7` (md5 checkpointu `1a913d75c0815e5527b7cf9693dacc9b`, pliku ONNX `9655d7f2ca1316b5578d6afae226e94a` w `a_farthest_oracle_s7.md5`); lokalny `main.py export` tego checkpointu w środowisku z tego samego `uv.lock` daje ten sam md5.

### QUAST

QUAST 5.2.0, jak w ewaluacji kontigów ([docs/scripts.md](../../docs/scripts.md), sekcja "Ewaluacja kontigów"), instaluje się w venv na scratchu na węźle logowania (pip potrzebuje sieci):

```
module load uv/0.11.2
uv venv --python 3.11 --seed $SCRATCH/venv-quast
$SCRATCH/venv-quast/bin/pip install quast==5.2.0 setuptools
$SCRATCH/venv-quast/bin/quast.py <genom.fna> -r <genom.fna> -o $SCRATCH/quast-test
```

Ostatnie polecenie jest jednorazowym testem: przy pierwszym uruchomieniu QUAST kompiluje minimap2 (potrzebne kompilator C i nagłówki zlib), a zadania tablicy nie powinny kompilować go równocześnie. Skrypty biorą `quast.py` z `$SCRATCH/venv-quast/bin/` albo ze zmiennej `QUAST`. Każdy przebieg główny uruchamia QUAST dwa razy, z opcjami `eval_contigs.py`: `-r <FASTA> --min-contig 500 --threads 1` (wariant `min500`) i `--min-contig 21` (wariant `all`, wszystkie kontigi, próg równy k), z `--labels <konfiguracja>`. Względem `eval_contigs.py` agregacja zapisuje dodatkowo `Duplication ratio` z `report.tsv`, który pokazuje, czy z kontigów dnaasm usunięto drugą nić.

### dnaasm

Na węzłach partycji `cpu` nie ma Singularity, więc dnaasm nie jest częścią tablic, a jego czasu się nie raportuje. Liczy się go raz, na komputerze lokalnym przez Docker, skryptem `dnaasm_eval_local.sh`, wyłącznie dla jakości kontigów: skrypt nie mierzy i nie zapisuje czasu ani pamięci dnaasm. Domyślnie obejmuje 10 genomów A farthest (`data/genomes_ecoli/output/test_farthest_10.txt`); inne akcesje podaje się jako argumenty.

Dla każdego genomu skrypt:

1. generuje odczyty tym samym poleceniem `simulate` co tablica odczytów (funkcja `simulate_cmd` w `tasks/assembly_eval_lib.sh`: pokrycie 100x, ziarno 42) i porównuje ich md5 z plikiem `<akcesja>.fasta.md5` skopiowanym z HPC; przy niezgodności usuwa wygenerowany plik i kończy się błędem z obiema sumami; odczyty już obecne z tym md5 bierze bez generowania;
2. uruchamia dnaasm z obrazu `wkusmirek/dnaasm@sha256:771f7163b9cd4ec2d55b2d168eadd8114467a1ff0a99ee067f1a297b25795cd0` (zmienna `DNAASM_IMAGE`) z parametrami poprzedniego porównania z dnaasm (skrypt `run_dnaasm.sh` poza repozytorium): `dnaasm -assembly -k 21 -genome_length <suma długości rekordów FASTA> -correct 1 -paired_reads_algorithm 0 -i1_1 /reads/<akcesja>.fasta`;
3. usuwa odwrotne dopełnienia (reverse complement, RC; [docs/glossary.md](../../docs/glossary.md)) skryptem `dedup_strands.py` i uruchamia QUAST z opcjami tablic (polecenie buduje ta sama funkcja `quast_cmd`) i z `--labels dnaasm`.

dnaasm zapisuje każdy kontig także jako odwrotne dopełnienie (duplikacja ok. 2,0 według [docs/reports/single-organism.md](../../docs/reports/single-organism.md)), więc QUAST dostaje kontigi po `dedup_strands.py`: z pary kontig i jego odwrotne dopełnienie zostaje wariant mniejszy leksykograficznie, kontigi bez pary zostają bez zmian. To ta sama metoda co w poprzednim porównaniu; liczby par zapisuje `dedup.tsv`.

Wyniki trafiają do `results/assembly_eval_dnaasm/runs/<akcesja>/dnaasm/main/` (katalog zmienia `EVAL_DIR`) w układzie zadań tablic: `task.tsv` (`git_head`, `hostname`, `cpu_model`, md5 FASTA, binarki, odczytów, kontigów i kontigów po usunięciu odwrotnych dopełnień, obraz i jego identyfikator, polecenie, kod wyjścia, wersja QUAST, `status`), `dnaasm.log`, `contigs.fasta`, `contigs.dedup.fasta`, `dedup.tsv` i `quast/<min500|all>/report.tsv`, bez `time.txt`. Jak w tablicach katalog powstaje jako `<...>.tmp`, ukończony genom jest pomijany (`FORCE=1` liczy go od nowa), a `DRY_RUN=1` wypisuje polecenia. Pliki FASTA skrypt bierze z `data/genomes_ecoli/fasta/` albo `data/genomes_enterobacteriaceae/fasta/` (katalog `data` zmienia `GENOMES_DIR`), binarkę z `BIN`, a `quast.py` z `PATH` albo ze zmiennej `QUAST`. QUAST 5.2.0 instaluje się lokalnie tak jak na HPC (podsekcja "QUAST").

Odczyty muszą pochodzić z binarki z tego samego commita co na HPC. Commit na HPC to `git_head` w `task.tsv` zadań tablic albo wynik `ssh "$HPC_USER@${HPC_HOST:-hpc}" git -C "$HPC_ROOT" rev-parse HEAD`; lokalnie porównuje się go z `git rev-parse HEAD` i buduje binarkę tak jak `build.sh`: `cargo build --release --locked --features ml`.

Przygotowanie i uruchomienie, na komputerze lokalnym w katalogu `experiments/hpc/`, po zakończeniu tablicy odczytów na HPC. `HPC_USER` i `HPC_HOST` ustawia się jak w sekcji "Konfiguracja HPC", a `HPC_ROOT` to katalog repozytorium na klastrze (ten sam co `ROOT` zadań):

```
HPC_ROOT=<katalog repozytorium na HPC>
REMOTE="$HPC_USER@${HPC_HOST:-hpc}:$HPC_ROOT"
LIST=data/genomes_ecoli/output/test_farthest_10.txt
mkdir -p data/genomes_ecoli/fasta ../../results/assembly_eval_dnaasm/reads
for acc in $(cat "$LIST"); do
    scp "$REMOTE/experiments/hpc/data/genomes_ecoli/fasta/$acc.fna" data/genomes_ecoli/fasta/
    scp "$REMOTE/results/assembly_eval/reads/$acc.fasta.md5" ../../results/assembly_eval_dnaasm/reads/
done
QUAST=<ścieżka do quast.py> bash dnaasm_eval_local.sh
```

Na HPC `fasta/` jest symlinkiem do katalogu z plikami FASTA (sekcja "Pliki FASTA i pula genomów"); `scp` kopiuje plik, na który wskazuje. Lokalny katalog `data/genomes_ecoli/fasta/` nie jest w gicie; wpis `experiments/hpc/data/genomes_*/fasta` w `.git/info/exclude` (jak w tamtej sekcji) ukrywa go przed `git status`.

Gdy md5 lokalnych odczytów różni się od md5 z HPC (skrypt kończy się wtedy błędem `reads of <akcesja> simulated here have md5 ...`), a binarki z commita HPC nie da się zbudować, odczyty kopiuje się z HPC; skrypt sprawdza wtedy ich md5 i nie uruchamia `simulate`. Szacunek rozmiaru to ok. 0,65-0,7 GB na genom (podsekcja "Odczyty"):

```
for acc in $(cat "$LIST"); do
    scp "$REMOTE/results/assembly_eval/reads/$acc.fasta" ../../results/assembly_eval_dnaasm/reads/
done
QUAST=<ścieżka do quast.py> bash dnaasm_eval_local.sh
```

Agregacja dołącza wyniki przez `--dnaasm-dir` (podsekcja "Agregacja"). Katalog `runs/` zawiera tylko kontigi, raporty QUAST i logi, więc kopiuje się go na HPC i agreguje tam razem z wynikami tablic:

```
ssh "$HPC_USER@${HPC_HOST:-hpc}" mkdir -p "$HPC_ROOT/results/assembly_eval_dnaasm"
scp -r ../../results/assembly_eval_dnaasm/runs "$REMOTE/results/assembly_eval_dnaasm/"
```

### Zadanie asemblacji i wyniki

`assembly_eval_array.sh` (logika w `tasks/assembly_eval.sh`) wykonuje jeden wiersz pliku zadań wskazanego przez `EVAL_TASKS=baseline` albo `EVAL_TASKS=model`. Wyniki trafiają do `<katalog ewaluacji>/runs/<akcesja>/<konfiguracja>[@<przebieg treningu>]/<main|analysis>/`: `task.tsv` (pary klucz i wartość: `git_head`, `git_status_lines`, `hostname`, `cpu_model`, `n_cpus`, numer zadania SLURM, md5 binarki, odczytów, modelu i kontigów, polecenie, kod wyjścia, `status`), `stdout.log`, `time.txt` (`/usr/bin/time -v`), `contigs.fasta`, `quast/<min500|all>/report.tsv` i w przebiegu analitycznym `decisions.tsv`. Zadanie pisze do katalogu `<...>.tmp` i zmienia jego nazwę dopiero po sukcesie: ukończone zadanie jest przy ponownym uruchomieniu pomijane (`FORCE=1` liczy je od nowa), a nieudane zostawia katalog `.tmp` do wglądu. `DRY_RUN=1` wypisuje polecenia bez uruchamiania, np. `DRY_RUN=1 ROOT=$(git rev-parse --show-toplevel) EVAL_TASKS=model SLURM_ARRAY_TASK_ID=1 bash tasks/assembly_eval.sh`.

Czasy z tablic nie są pomiarem do pracy: zadania dzielą węzły z innymi zadaniami, więc ich czasy zależą od obciążenia. Do tego służy `assembly_timing.sh`.

### Pomiar czasu

`assembly_timing.sh` mierzy czasy na jednym genomie A farthest (domyślnie GCF_002587005.1, ten sam co w pochodzeniu progów marginesu w [docs/reproduction.md](../../docs/reproduction.md); zmienna `ACC`): 3 powtórzenia (`REPS`) konfiguracji `cut`, `maxcov`, `maxcov_repeat`, `oracle`, `model` i `model_repeat` modelu `a_farthest_oracle_s42` (`MODEL_RUN`), po kolei, bez logu decyzji i bez QUAST. Zadanie żąda węzła na wyłączność (`#SBATCH --exclusive`), a odczyty, referencję i model kopiuje na dysk lokalny węzła (`$TMPDIR`, albo `LOCAL_DIR`) i sprawdza ich md5. Wyniki w `<katalog ewaluacji>/timing/<job>/`: `timing.tsv` (powtórzenie, konfiguracja, `wall_s`, `user_s`, `sys_s`, `max_rss_kb`, kod wyjścia, md5 kontigów), `node.tsv` (węzeł, model procesora, liczba procesorów logicznych, gniazd, rdzeni na gniazdo i wątków na rdzeń, pamięć, `OverSubscribe` z `scontrol`, liczba innych zadań na węźle według `squeue`) i pliki `time -v` każdego przebiegu. Agregacja porównuje md5 kontigów z pomiaru z przebiegami głównymi tablic.

Nie sprawdzono, czy partycja `cpu` dopuszcza `--exclusive`. Jeśli nie, alternatywą jest zajęcie wszystkich rdzeni i pamięci wybranego węzła (`--nodelist=<węzeł> --cpus-per-task=<liczba rdzeni węzła> --mem=0`) albo prośba do administratorów o rezerwację; `oversubscribe` i `other_jobs_on_node` w `node.tsv` pokazują, czy węzeł był wyłączny.

### Agregacja

`aggregate_assembly_eval.py --eval-dir <katalog ewaluacji>` (tylko biblioteka standardowa, Python 3.8 lub nowszy) zapisuje do `<katalog ewaluacji>/summary/`:

- `runs.tsv`: wiersz na zadanie, czyli na (genom, konfiguracja, ziarno, przebieg), ze statusem (`ok`, `failed`, `missing`), czasem i RSS z `time -v`, md5, `git_head`, węzłem i modelem procesora, metrykami QUAST obu wariantów (`<metryka>_min500`, `<metryka>_all`: liczba kontigów, N50, NG50, NGA50, łączna długość, GF, duplikacja, misasemblacje, długość kontigów z misasemblacjami, niezgodności zasad na 100 kbp) i licznikami logu decyzji;
- `summary.tsv`: dla podziału, konfiguracji (z danymi treningu), wariantu QUAST i metryki średnia po genomach testowych podziału dla każdego ziarna, a z tych średnich średnia, odchylenie standardowe, minimum i maksimum między ziarnami; genom z dwóch podziałów liczy się w obu;
- `pairwise.tsv`: dla podziału, konfiguracji modelu i ziarna (oraz `mean`, średniej po ziarnach dla genomu) liczba genomów, w których model jest lepszy, gorszy i równy `maxcov` (`model_repeat` względem `maxcov_repeat`) w NGA50, liczbie misasemblacji, GF i liczbie kontigów, z dwustronnym dokładnym testem znaków (remisy pominięte);
- `decision_log.tsv`: liczniki logów decyzji zsumowane po genomach dla podziału, konfiguracji i ziarna: wiersze, decyzje resolvera, Known, Ambiguous, NotFound, cięcia (`chosen` = `-`), `chosen` = etykieta i jej udział wśród Known, cięcia regułą (`chosen` = `repeat`) z etykietami Known, Ambiguous i NotFound;
- `timing.tsv`: mediana, minimum i maksimum czasu oraz największy RSS z każdego zadania `assembly_timing.sh`, z opisem węzła;
- `checks.tsv`: md5 kontigów przebiegu głównego i analitycznego, md5 odczytów każdego zadania, zgodność liczników `decisions.tsv` z linią `Decision log:` w `stdout.log`, md5 kontigów z pomiaru czasu i obecność genomów lokalnego dnaasm w `genomes.tsv`.

Gdy któraś kontrola się nie zgadza, skrypt wypisuje ją i kończy się kodem 1.

Z `--dnaasm-dir <katalog>` (`EVAL_DIR` skryptu `dnaasm_eval_local.sh`) agregacja dołącza lokalne przebiegi dnaasm jako konfigurację `dnaasm` (plik zadań `dnaasm_local` w `runs.tsv`), bez czasów. Grupę i podziały genomu bierze z `genomes.tsv` ewaluacji, a md5 odczytów porównuje z plikiem `.md5` z HPC jak w zadaniach tablic. Bez tej opcji tabele nie mają wierszy dnaasm i brak dnaasm nie jest błędem. Dwa z domyślnych 10 genomów A farthest (GCF_017639185.1 i GCF_041316455.1) są też w A random, więc `summary.tsv` ma dla dnaasm także wiersze A random, liczone z 2 genomów (kolumna `n_genomes`).

### Zasoby i limity

- Asemblacja: 3 rdzenie i 8 GB, jak przy generacji CSV. Asembler działa w jednym wątku, a QUAST ma `--threads 1`; jedno składanie to ok. 4 GiB ([docs/scripts.md](../../docs/scripts.md), sekcja "Ewaluacja kontigów").
- Limit czasu zadania asemblacji: 1 h. Szacunek najdłuższego zadania to ok. 17 min. Składanie przy 10 zadaniach na raz trwało do ok. 12 min na genom, a z `oracle` szacunkowo do 13,3 min (sekcja "Generacja CSV"). Log decyzji wydłużył lokalny pomiar `model` na jednym genomie ze 120 s do 155 s, czyli 1,29 raza (pomiar poza repozytorium), co daje dla przebiegu analitycznego (bez QUAST) szacunkowo do ok. 17 min. Przebieg główny dodaje do składania dwa uruchomienia QUAST: w przebiegu `eval_contigs.py` z [docs/reproduction.md](../../docs/reproduction.md) asemblacja z dwoma uruchomieniami QUAST zajmowała średnio ok. 214 s czasu zadania (2136 s razy 4 zadania przez 40 par genom-resolver; czasów kroków nie zapisano osobno). Limit 40 min dawałby zapas ok. 2,4 raza, a 1 h ok. 3,5 raza; przy generacji CSV zapas wynosi ok. 3 razy.
- Równoległość: `%20`, jak w tablicy solo; tablica z modelami startuje po tablicy bez modeli (kolejność poleceń niżej), więc naraz działa najwyżej 20 zadań tablic ewaluacji; pomiar czasu działa obok, na osobnym węźle.
- Odczyty: 2 rdzenie, 8 GB, 30 min; symulacja jest częścią 190 s pomiaru `pipeline` z sekcji "Generacja CSV", osobno jej czasu nie mierzono.
- Eksport ONNX: 2 rdzenie, 8 GB, 20 min; lokalnie 15 eksportów zajęło łącznie 88 s czasu procesora, ok. 6 s na eksport (pomiar poza repozytorium).
- Pomiar czasu: `--exclusive`, limit 3 h. Szacunek jednego powtórzenia to ok. 19 min (190 s na każdą z 5 konfiguracji asemblera poza `oracle` i 211 s dla `oracle`), czyli ok. 58 min dla 3 powtórzeń; limit daje zapas ok. 3 razy.
- Szacunki sum czasu (dolna granica ze 214 s na zadanie, górna z 17 min): tablica bez modeli (190 zadań) to od ok. 11,3 h do ok. 54 h czasu zadań, a przy `%20` od ok. 34 min do ok. 2,7 h; tablica z modelami (600 zadań) od ok. 35,7 h do ok. 170 h, a przy `%20` od ok. 1,8 h do ok. 8,5 h.

### Kolejność poleceń

Na węźle logowania, z katalogu `experiments/hpc/`, po zbudowaniu binarki (`build.sh`, sekcja "Kolejność poleceń" wyżej), zakończeniu 15 treningów i podłączeniu plików FASTA obu pul:

```
mkdir -p logs
# jednorazowo: QUAST i venv eksportu (podsekcje wyżej)
python3 assembly_eval_tasks.py --out ../../results/assembly_eval
sbatch onnx_export_array.sh                                                # JOB_EXPORT
sbatch --array=1-38%20 assembly_eval_reads_array.sh                        # JOB_READS
sbatch --dependency=afterok:<JOB_READS> --export=ALL,EVAL_TASKS=baseline \
    --array=1-190%20 assembly_eval_array.sh                                # JOB_BASELINE
sbatch --dependency=afterany:<JOB_BASELINE>,afterok:<JOB_EXPORT> --export=ALL,EVAL_TASKS=model \
    --array=1-600%20 assembly_eval_array.sh
sbatch --dependency=afterok:<JOB_READS>:<JOB_EXPORT> assembly_timing.sh
# po zakończeniu tablicy odczytów: dnaasm lokalnie (podsekcja "dnaasm"), potem kopia runs/ na HPC
# po zakończeniu wszystkich zadań
python3 aggregate_assembly_eval.py --eval-dir ../../results/assembly_eval \
    --dnaasm-dir ../../results/assembly_eval_dnaasm
```

`--export=ALL,EVAL_TASKS=...` przekazuje zadaniom środowisko powłoki i wybór pliku zadań. `afterany` sprawia, że tablica z modelami rusza także wtedy, gdy któreś zadanie bez modelu się nie powiedzie; nieudane zadania powtarza się tym samym `sbatch` z `--array` ograniczonym do ich numerów, bo ukończone są pomijane. Katalog ewaluacji, katalog modeli, binarkę i QUAST zmieniają `EVAL_DIR`, `ONNX_DIR`, `BIN` i `QUAST` (`tasks/assembly_eval_lib.sh`); `EVAL_DIR` musi wskazywać ten sam katalog co `--out` generatora. Bez SLURM-a te same zadania uruchamia `run_local.sh`, np. `bash run_local.sh assembly_eval_reads 38` i `EVAL_TASKS=baseline bash run_local.sh assembly_eval 190`.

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
