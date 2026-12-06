# Przeglad projektu

Krotki opis problemu, potoku, modulow i zalozen symulacji.

## Problem

Asembler na grafie de Bruijna przechodzi graf zachlannie i konczy kontig w kazdym wezle z out-degree >= 2, bo nie wie, ktora galaz kontynuuje genom. Projekt sprawdza, czy maly model CNN potrafi wskazac poprawna galaz na podstawie lokalnej sekwencji. Junction to wezel, w ktorym co najmniej 2 galezie maja pokrycie >= 2 (REQ024). Etykiety pochodza z genomu referencyjnego, wiec problem jest uczeniem nadzorowanym.

## Potok

1. Symulator losuje odczyty z genomu referencyjnego (`src/pipeline/simulator/`).
2. Z odczytow powstaje graf de Bruijna; wezly to (k-1)-mery, krawedzie to k-mery (`src/core/graph/`).
3. Przejscie grafu w wezlach z out-degree >= 2 pyta resolver galezi: domyslny `--resolver cut` tnie tam kontig, `maxcov` i `oracle` moga go przedluzyc (REQ047); kontigi trafiaja do `contigs.fasta` (REQ001).
4. Dla kazdego junctionu generator wyznacza poprawna galaz przez wyszukanie kontekstu w referencji (REQ003) i zapisuje wiersz do `data/training/<genom>_training.csv` (REQ002).
5. Python wczytuje CSV, buduje pary (poprawna, bledna galaz) i trenuje model mv1 (`ml/`).
6. Ewaluacja liczy junction accuracy i porownuje z baseline max-coverage, takze zero-shot na genomach spoza treningu.

## Moduly

| Modul | Jezyk | Rola |
|---|---|---|
| `src/core/` | Rust | k-mery, graf de Bruijna, kontigi, N50 |
| `src/pipeline/` | Rust | symulator, asembler, analiza junctionow, generator danych treningowych |
| `src/infra/` | Rust | konfiguracja, odczyt i zapis FASTA |
| `src/main.rs` | Rust | CLI: `simulate`, `assemble`, `pipeline` |
| `ml/data/` | Python | loader CSV, dataset par, augmentacja, podzialy train/val |
| `ml/models/` | Python | model mv1 (Siamese CNN) |
| `ml/training/` | Python | trening, metryki, ewaluacja, predykcje, provenance |
| `ml/analysis/` | Python | rozbicie bledow modelu i baseline |
| `experiments/hpc/` | Bash, Python | SLURM/Docker, podzialy genomow A/B, agregacja wynikow |

Assembler w Rust jest glownym komponentem: produkuje kontigi i dane. Czesc ML w `ml/` ma wiecej kodu (ok. 9900 linii Pythona wobec ok. 3000 linii Rust, z testami; bez testow ok. 4200 wobec 2500). Jezyki wymieniaja dane tylko przez pliki CSV.

## Zalozenia symulacji

Symulator jest uproszczony (REQ023, `src/pipeline/simulator/random.rs`):

- odczyty bez bledow sekwencjonowania, dokladne podciagi referencji,
- odczyty tylko z jednej nici (forward), bez reverse complement,
- stala dlugosc odczytu, domyslnie 150 bp,
- start odczytu z rozkladu jednostajnego, liczba odczytow `ceil(dlugosc_genomu * coverage / read_length)`,
- pokrycie 100x i k=21 w eksperymentach; domyslne wartosci CLI to 30x i k=31,
- rekordy FASTA sklejane w jedna sekwencje bez separatora (REQ029).

Przejscie grafu jest deterministyczne: te same odczyty daja te same kontigi i ten sam CSV (REQ019). Dane w `data/training/` i wyniki w raportach powstaly wczesniej, gdy kolejnosc zalezala od HashMap i liczba oznaczonych junctionow wahala sie o ok. 1% miedzy uruchomieniami.

## Wyniki

Na jednym organizmie (S. cerevisiae) model nie bije baseline max-coverage, baseline ok. 58% ([reports/single-organism.md](reports/single-organism.md)). Trening na 90 szczepach E. coli daje zero-shot na nowych szczepach ok. 72% wobec ok. 56% baseline (grupa A), a na poziomie rodziny Enterobacteriaceae transferu nie ma (grupa B) ([reports/transfer-a-b.md](reports/transfer-a-b.md)). Strojenie mv1 podnosi wynik grupy A do 80-85%, w grupie B nie wykryto transferu ([reports/model-tuning.md](reports/model-tuning.md)). Pojecia wyjasnia [glossary.md](glossary.md).
