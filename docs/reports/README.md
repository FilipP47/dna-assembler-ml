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

## 4. Ocena kontigow

Czwarty etap uzywa modelu po strojeniu w asemblerze (`--resolver model`) i ocenia kontigi programem QUAST na 10 genomach testowych grupy A farthest. Model ma wyzsze NGA50 niz `cut` i `maxcov` w 10 z 10 genomow i mniej misasemblacji niz `maxcov`, ale wiecej niz `cut` i `oracle`.

Wyniki: [README](../../README.md), sekcja "Ocena kontigow (QUAST)". Skrypt: [../scripts.md](../scripts.md), sekcja "Ewaluacja kontigow".

## Stan wynikow

Tabela junction accuracy zero-shot po wszystkich etapach jest w [README](../../README.md), sekcja "Wyniki".
