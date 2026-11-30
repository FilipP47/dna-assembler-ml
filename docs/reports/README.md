# Raporty

Raporty wynikow w kolejnosci powstawania. Architekture modelu opisuje [../model-mv1.md](../model-mv1.md), pojecia [../glossary.md](../glossary.md).

## 1. Pojedyncze organizmy

Pierwsze eksperymenty trenowaly i walidowaly model na jednym genomie (S. cerevisiae, k=21, pokrycie 100x). Model nie bije baseline max-coverage, ktory daje ok. 58%. Trudne junctiony to krotkie powtorzenia z podobnie pokrytymi galeziami, na ktorych max-coverage jest rzutem moneta.

Raport: [single-organism.md](single-organism.md).

## 2. Dobor danych i transfer

Drugi etap sprawdza transfer na genomy spoza treningu. Pule po 100 genomow zbudowano po usunieciu prawie identycznych genomow (dedup Mash): grupa A to szczepy E. coli, grupa B to 10 rodzajow Enterobacteriaceae. Kazda pula ma dwa podzialy 90/10, farthest i random. W grupie A model daje zero-shot ok. 72% wobec ok. 56% baseline, a w grupie B transferu miedzy rodzajami nie ma.

Raport: [transfer-a-b.md](transfer-a-b.md).

## 3. Strojenie modelu

Trzeci etap stroi mv1 na A farthest: harmonogram cosine, 4 bloki konwolucyjne z polaczeniami resztkowymi i usuniecie wariantow RC z augmentacji. Wybrane konfiguracje potwierdzono na A random, B farthest i B random. Grupa A rosnie do 80-85%, w grupie B nadal nie wykryto transferu.

Raport: [model-tuning.md](model-tuning.md).

## Stan wynikow

Junction accuracy zero-shot na 10 genomach testowych, srednia z 3 seedow. "Po strojeniu" to konfiguracja no_rc.

| Zbior | Przed strojeniem | Po strojeniu | Baseline max-coverage |
|---|---|---|---|
| Grupa A (E. coli), farthest | 71,7% | 80,4% | 56,3% |
| Grupa A (E. coli), random | 71,9% | 85,3% | 56,9% |
| Grupa B (Enterobacteriaceae), farthest | 54,9% | 53,9% | 55,4% |
| Grupa B (Enterobacteriaceae), random | 53,6% | 64,5% (niestabilne miedzy seedami, std 4-6 pp, brak wniosku) | 55,0% |

Baseline: srednia po organizmach (baseline puli dla B farthest to 56,02%, patrz [../data.md](../data.md)); wynik modelu jest wazony pula junctionow.

"Przed strojeniem" to konfiguracja bazowa z raportu transferu (inny kod, harmonogram i starsza wersja modelu), wiec nie jest to porownanie 1:1.
