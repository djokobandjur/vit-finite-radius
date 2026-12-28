# DECOUPLING: zaključan plan za E4-known11

Zaključano 24. 12. 2026. u 11:30 (Beograd), dok se proračun još izvršava. Autor potvrđuje da ishodi nisu poznati. Po uzoru na zaključani plan za E3.

## Šta je
Isti eksperiment kao E4-new6: iste 1.024 slike iz E4, ista merenja, sirova i centrirana kalibracija. Razlika je u modelima: 11 modela koji su ranije korišćeni na E2 i E3. Ukupno 22.528 poređenja. U protokolu od 21. 12. ovo je sekundarna grupa E4 (Known11).

## Šta može i šta ne može da pokaže
- Provera iz odeljka 7.3 izabrana je na E4-new6, E3 i proširenju. Ovih 11 modela je u tom izboru učestvovalo preko E3, a E4 slike preko šest drugih modela. Nov je samo spoj ovih modela i ovih slika.
- Test zato govori o prenosu na druge slike za poznate modele. O novim modelima ne govori ništa i ne zamenjuje glavni deo A plana E5 (16 modela).
- Zamenjuje jednu dopunsku stavku dela A: BEiT-B i Swin V2-T na novim slikama.
- Između E2 i E3 rezultati po modelu gotovo su isti (rang-korelacija 0,95 do 0,98). Potvrda se očekuje, a neuspeh bi bio ozbiljan nalaz.

## Oznake
Sve razlike su Full − S1, ℓ(t) je razlika nagiba. m₁ = ℓ(1/2), m₂ = [ℓ(1/4) + ℓ(3/4)]/2, c = 4/3 (m₂ − m₁). Pravilo nagiba: znak m₁. Provera zadržava odgovor ako je |c| < |m₁|.

## Potvrdni testovi, ovim redom
Test se računa kao potvrđen samo ako su potvrđeni svi pre njega.
1. **Provera.** Jednostrana gornja granica 95% za grešku među zadržanima je ispod 2%, a zadržano je bar dve trećine svih poređenja.
2. **Provera prema margini.** Greška među zadržanima je manja nego među istim brojem poređenja sa najvećim |m₁| (ceo 95% interval razlike ispod nule).
3. **Dva nagiba.** m₂ greši ređe od m₁ (ceo 95% interval ispod nule).
4. **Jedan nagib.** m₁ greši ređe od lokalnog GGN-a (ceo 95% interval ispod nule). Ovo ponavlja zaključan test na E3.

## Očekivani obrasci (svaki se prijavljuje kao ispunjen ili ne)
- BEiT-B je jedini model kome provera zadržava manje od polovine poređenja, i više od 10% zadržanih mu je pogrešno.
- Kod Swin V2-T je pogrešno manje od 2% zadržanih.
- Jedan nagib je bolji od lokalnog GGN-a na svim modelima osim na Swin V2-T.
- Kad se BEiT-B odbije ceo, obe gornje granice greške (zbirna i prosek po modelu) su ispod 2%, uz bar dve trećine zadržanih.

## Prognoze iz E2 i E3 (isti modeli, 1.024 slike; 95% interval za 1.024 nove slike)
| Veličina | E2 i E3 | Prognoza za E4 |
|---|---|---|
| Greška lokalnog GGN-a | 14,72% | 13,93 do 15,51% |
| Greška jednog nagiba (m₁) | 8,86% | 8,32 do 9,39% |
| Greška dva nagiba (m₂) | 5,14% | 4,73 do 5,55% |
| Provera zadržava | 79,89% | 79,12 do 80,65% |
| Pogrešno među zadržanima | 1,03% | 0,82 do 1,23% |
| Provera zadržava na BEiT-B | 30,3% | 27,6 do 33,1% |

## Pravila
- Analiza se pokreće jednom, tek kad stignu svih 22.528 slučajeva. Nema međurezultata.
- Ulaze svi slučajevi, bez obzira na status referentnih integrala. Samo integrisani GGN koristi PASS slučajeve.
- Intervali: 10.000 ponovnih uzoraka po slikama, seme 20261225. Važe za ovih 11 modela.
- Sve ostalo u izlazu je opisno: ostala pravila iz Tabele 3, metoda Zhanga i Wanga, selektori na zamrznutim pragovima, rezultati po modelu i po kalibraciji.
- Tri nagiba (m₃) nisu u planu, jer se nagib na 7/8 ne čuva za sva poređenja.

## Kod
- `extract_e4_cases.py`, SHA-256 7e7820cd2280819e5f21d0810c8de0eafd073eadd6efeb973835cfd7a3b9fcf8
- `e4_known11_frozen_analysis.py`, SHA-256 bf093214998a6bbb5ea09384b3c6c8bf01d19752127f7447443c33826ca13361

Izdvajanje proverava heševe svakog slučaja, spisak slika i heševe sva četiri zraka po modelu, i ne prikazuje nijedan ishod. Proba na E4-new6 daje poznate brojeve (12.288 poređenja; 1.644, 492 i 252 greške; 40 pogrešnih od 10.902 zadržanih). Put za 11 modela isproban je na spojenim zapisima E2 i E3.

## Kako rezultat ulazi u rad
- Ako važe testovi 1 i 2: provera u odeljcima 4.4, 7.3 i 8.3 više nije samo istraživačka, nego i potvrđena na novim poređenjima poznatih modela. Ograničenje da nije isprobana na novim modelima ostaje do dela A. Tabele 3 i 6 dobijaju peti panel.
- Ako test 1 ili 2 ne važi: to se piše u radu, a provera izlazi iz apstrakta i zaključka.

## Šta poslati kad se proračun završi
- Arhivu kao za E4-new6: svi folderi slučajeva i `frozen.json`.
- Jedanaest fajlova `identity.json` (`DECOUPLING_P4_NIGHT_v2/results/<model>/` i `P4R_Continuation/results/<model>/`). E4 zapisi sadrže njihove heševe, pa se tako mogu potvrditi težine i za preostalih pet modela.
