# Dokumentacja

Spis dokumentow i kolejnosc czytania wedlug celu.

## Dokumenty

| Plik | Opis |
|---|---|
| [overview.md](overview.md) | Problem, potok, moduly i zalozenia symulacji. |
| [glossary.md](glossary.md) | Pojecia z kodu i REQ, z odsylaczami. |
| [data.md](data.md) | Genomy referencyjne, format CSV, etykiety i filtry danych. |
| [assembler.md](assembler.md) | Asembler w Rust: graf, przejscie, generator danych. |
| [ml.md](ml.md) | Czesc ML: uruchomienie, loader, dataset, trening, ewaluacja, model w repozytorium. |
| [model-mv1.md](model-mv1.md) | Architektura mv1 i jej warianty. |
| [scripts.md](scripts.md) | Skrypty HPC, Docker i analizy, kontrole CI i komendy Doorstop. |
| [reproduction.md](reproduction.md) | Skrypty, komendy i commity, z ktorych powstaly wyniki raportow. |
| [reports/README.md](reports/README.md) | Wejscie do raportow: przebieg badan i stan wynikow. |
| [reports/single-organism.md](reports/single-organism.md) | Jeden organizm (S. cerevisiae) i porownanie asemblera z dnaasm. |
| [reports/transfer-a-b.md](reports/transfer-a-b.md) | Transfer miedzy genomami, grupy A i B. |
| [reports/model-tuning.md](reports/model-tuning.md) | Strojenie mv1 i warianty. |

Dane i licencja: [README](../README.md), sekcja "Dane i licencja". Model ONNX i jego pochodzenie: [ml.md](ml.md), sekcja "Model w repozytorium".

## Kolejnosc czytania

| Cel | Kolejnosc |
|---|---|
| Zrozumiec projekt | overview.md, glossary.md, assembler.md, data.md |
| Zrozumiec model | glossary.md, data.md, ml.md, model-mv1.md |
| Odtworzyc eksperymenty | overview.md, reproduction.md, scripts.md, [experiments/hpc/README.md](../experiments/hpc/README.md) |
| Zobaczyc wyniki | overview.md, [reports/README.md](reports/README.md) |
| Uzyc modelu w asemblerze | [README](../README.md) (sekcja "Szybki start"), ml.md (sekcje "Model w repozytorium" i "export"), assembler.md (sekcja "Resolvery gałęzi"), scripts.md (sekcja "Ewaluacja kontigów") |
