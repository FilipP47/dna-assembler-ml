# Dokumentacja

Spis dokumentów i kolejność czytania według celu.

## Dokumenty

| Plik | Opis |
|---|---|
| [overview.md](overview.md) | Problem, potok, moduły, założenia symulacji i wyniki. |
| [glossary.md](glossary.md) | Pojęcia z kodu i REQ, z odsyłaczami. |
| [data.md](data.md) | Potok danych, format CSV, kontekst, pary, podziały, genomy referencyjne, grupy A i B, metryki i ograniczenia danych. |
| [assembler.md](assembler.md) | Asembler w Rust: CLI, układ `src/`, algorytmy (graf, przejście, resolvery gałęzi, generator danych), decyzje projektowe, ograniczenia i testy. |
| [ml.md](ml.md) | Moduł ML: uruchomienie, podkomendy `main.py`, dane i pary, trening, ewaluacja, analiza błędów, model w repozytorium, testy. |
| [model-mv1.md](model-mv1.md) | Architektura mv1, kodowanie wejścia, augmentacja, wariant `--joint` i flagi wariantów. |
| [scripts.md](scripts.md) | Skrypty danych, HPC, statystyki i analizy, ewaluacja kontigów, kontrole, CI, komendy Doorstop i dokumentacja generowana. |
| [reproduction.md](reproduction.md) | Skrypty, komendy i commity, z których powstały wyniki raportów. |
| [reports/README.md](reports/README.md) | Wejście do raportów: etapy badań i ich główne liczby. |
| [reports/single-organism.md](reports/single-organism.md) | Jeden organizm (S. cerevisiae) i porównanie asemblera z dnaasm. |
| [reports/transfer-a-b.md](reports/transfer-a-b.md) | Transfer między genomami, grupy A i B. |
| [reports/model-tuning.md](reports/model-tuning.md) | Strojenie mv1 i warianty. |

Dane i licencja: [README](../README.md), sekcja "Dane i licencja". Model ONNX i jego pochodzenie: [ml.md](ml.md), sekcja "Model w repozytorium". Wymagania są w katalogu `reqs/` (Doorstop): [README](../README.md), sekcja "Wymagania (Doorstop)", i [scripts.md](scripts.md), podsekcja "Doorstop". Dokumentację API generowaną z kodu (rustdoc, pdoc) i HTML wymagań opisuje [scripts.md](scripts.md), sekcja "Dokumentacja generowana".

## Kolejność czytania

| Cel | Kolejność |
|---|---|
| Zrozumieć projekt | overview.md, glossary.md, assembler.md, data.md |
| Zrozumieć model | glossary.md, data.md, ml.md, model-mv1.md |
| Odtworzyć eksperymenty | overview.md, reproduction.md, scripts.md, [experiments/hpc/README.md](../experiments/hpc/README.md) |
| Zobaczyć wyniki | [README](../README.md) (sekcja "Wyniki"), overview.md, [reports/README.md](reports/README.md) |
| Użyć modelu w asemblerze | [README](../README.md) (sekcja "Szybki start"), ml.md (sekcje "Model w repozytorium" i "export"), assembler.md (sekcja "Resolvery gałęzi"), scripts.md (sekcja "Ewaluacja kontigów") |
| Sprawdzić wymagania | `reqs/`, [scripts.md](scripts.md) (podsekcja "Doorstop") |
