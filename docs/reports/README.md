# Raporty

Raporty wyników w kolejności powstawania. Tabela junction accuracy zero-shot po wszystkich etapach jest w README wydania v0.2.0 (`git show v0.2.0:README.md`), sekcja "Junction accuracy zero-shot". Architekturę modelu opisuje [../model-mv1.md](../model-mv1.md).

## 1. Jeden organizm

Pierwsze eksperymenty trenowały i walidowały model na jednym genomie (S. cerevisiae, k=21, pokrycie 100x, 5-krotna walidacja krzyżowa). Junction accuracy (`junction_acc`, [../glossary.md](../glossary.md)) modelu wynosi 57,5% ± 0,9 pp, a baseline max-coverage 57,7%, więc model nie przewyższa baseline. 56% junctionów z etykietą ma `cov_ratio_max < 0,55`; w tym przedziale model ma 50,7%, a baseline 49,3%. Te junctiony to krótkie powtórzenia z podobnie pokrytymi gałęziami.

Raport: [single-organism.md](single-organism.md).

## 2. Dobór danych i transfer

Drugi etap sprawdza transfer na genomy spoza treningu. Pule po 100 genomów zbudowano po usunięciu prawie identycznych genomów (odległość Mash): grupa A to szczepy E. coli, grupa B to 10 rodzajów Enterobacteriaceae. Każda pula ma dwa podziały 90/10, farthest i random. W grupie A model daje zero-shot ([../glossary.md](../glossary.md)) 71,71% wobec 56,33% baseline (farthest). W grupie B model nie przewyższa baseline: 54,90% wobec 55,44% (farthest) i 53,58% wobec 54,98% (random).

Raport: [transfer-a-b.md](transfer-a-b.md).

## 3. Strojenie modelu

Trzeci etap stroi mv1 na A farthest: harmonogram cosine, 4 bloki konwolucyjne z połączeniami resztkowymi i usunięcie wariantów RC z augmentacji (konfiguracja no_rc). Wybrane konfiguracje potwierdzono na A random, B farthest i B random. Na zbiorze testowym no_rc daje 80,39% ± 0,33 pp na A farthest i 85,26% ± 0,68 pp na A random (3 ziarna). W grupie B nadal nie wykryto transferu.

Raport: [model-tuning.md](model-tuning.md).

## 4. Ocena kontigów

Czwarty etap używa modelu po strojeniu w asemblerze (`--resolver model`) i ocenia kontigi programem QUAST na 10 genomach testowych grupy A farthest. NGA50 modelu jest wyższe niż `cut` i `maxcov` w 10 z 10 genomów. Misasemblacji model ma mniej niż `maxcov` w 10 z 10 genomów (średnio 68,0 wobec 109,4), ale więcej niż `cut` i `oracle` w 10 z 10 genomów.

Wyniki: README wydania v0.2.0, sekcja "Ocena kontigów (QUAST)". Skrypt: [../scripts.md](../scripts.md), sekcja "Ewaluacja kontigów".
