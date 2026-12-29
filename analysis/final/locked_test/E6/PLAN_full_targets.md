# DECOUPLING E5-B: produžetak na pune ciljeve

Plan od 27. 12. 2026, zaključan u 08:56. Merenje je pokrenuto nešto pre toga (javljeno u 08:51), a nijedan ishod na punim ciljevima do zaključavanja nije pročitan. Rezultat na četvrtini ciljeva je poznat.

| Kod | SHA-256 |
|---|---|
| `e5b_analysis.py`, bez izmene iz glavnog testa | `6daea320293544ec393c8aa41ecad0252e373ad2e38b4309f7e40e65363d55d6` |
| `e5b_full_targets.py`, dopunski | `c83d8c9e21f4d00dfdf3a55ee39fc7a5d14ebe26862a34eee65cd27b1ed30cd9` |

## 1. Pitanje
Glavni test je rađen na četvrtini ciljeva. Tamo lokalni GGN greši u samo 1,40% (QKV) i 0,92% (MLP) poređenja, pa je i dobitak pravila mali. Kako je kod četiri puta većih promena:
- koliko često lokalni GGN pogreši poredak
- da li ga nagib na sredini i tada popravlja
- da li provera ostaje ispod granice od 2%

## 2. Šta je isto, a šta novo
**Isto:** 12 modela, QKV i MLP, vektori S1 i Full (isti heševi), 1.024 E6 slike, obe kalibracije, položaji na zraku, dvostruka preciznost, pravilo, provera, kriterijumi i kod analize.

**Novo je samo dužina.** S1 i Full se na skupu C skaliraju do 0,03 (izlazi perturbovanih slojeva) i do 0,05 (centrirani logiti klasa), uz odstupanje do 2·10⁻⁵. U `rays.csv` je `factor` = 1, a srednji gubitak na A i dostignuti pomeraj na C mere se ponovo.

## 3. Šta ovo nije
- **Nije nov nezavisan test.** Slike, modeli i pravci su isti, a ishod na četvrtini dužine je poznat. U radu se zove produžetak četvrtog testa i ne broji se kao peti.
- **Full ovde nije najjači zrak.** Tražen je u manjoj lopti, pa je na punoj dužini to isti pravac, samo produžen. Poređenje dva zadata zraka od toga ne zavisi.
- **Uslov veličine iz prve faze (0,08 CE) ovde ne važi.** Zbog njega su ciljevi smanjeni, a sada ispitujemo baš veće promene. Porast gubitka se navodi za svaki model.

## 4. Kriterijumi
Isti su kao u odeljku 7 glavnog plana i računa ih isti kod, posebno za QKV i MLP.
- **Primarni:** m₁ greši ređe od lokalnog GGN-a. Tačan test promene znaka po modelima sa Holmovom korekcijom, p < 0,05, isti smer u obe kalibracije.
- **Sporedni 1:** provera zadržava bar dve trećine, a gornja granica 95% za pogrešne među zadržanima je ispod 2%.
- **Sporedni 2 do 4:** m₂ prema m₁, provera prema margini, m₃ prema m₂.
- **Četiri očekivana obrasca,** svaki na bar 10 od 12 modela.

Dopunski kod dodaje poređenje sa kratkim zracima: krivu greške od 1/16 do pune dužine, stepene rasta, integrisani GGN, greške po veličini razlike i po porastu gubitka. On ništa ne odlučuje, osim jedne formulacije u odeljku 5.

## 5. Šta ishod znači za rad
| Ishod | U radu |
|---|---|
| Primarni ispunjen u obe grupe | Pravilo važi na težinama i na punim ciljevima |
| Primarni nije ispunjen u nekoj grupi | U apstraktu i odeljku 8 prednost za tu grupu važi samo za male promene |
| Greška lokalnog GGN-a: ceo interval 95% iznad 5%, bar u jednoj grupi | Za tu grupu sme da piše da lokalna geometrija i na težinama primetno greši |
| Inače | Ostaje da je lokalna geometrija na težinama dobar vodič i da je dobitak u apsolutnom smislu mali |
| Sporedni 1 nije ispunjen | To stoji u istoj rečenici u kojoj i pravilo |

Brojevi za obe dužine idu u rad kakav god bio ishod. Granica od 5% je dogovorna i određuje samo formulaciju.

## 6. Prognoza, zapisana pre rezultata
| | QKV | MLP |
|---|---|---|
| Lokalni GGN greši | 3 do 9% | 2 do 5% |
| Nagib na sredini greši | 1 do 3% | 0,3 do 2% |

Prognoza spaja dve procene. Prva je rast greške od četvrtine do pune dužine kod pozicionih zraka, 2,2 do 3 puta za lokalni GGN i 4 do 7 puta za nagib. Druga je polinomsko produžavanje izmerenih nagiba. Na pozicionim zracima ono precenjuje grešku lokalnog GGN-a 1,3 do 1,6 puta, pa je ta procena ovde za toliko smanjena.

## 7. Pravila
- Analiza se pokreće jednom, na kompletnim tabelama: prvo `check`, pa `test`, pa dopunski kod.
- Model na kome zrak ne dostigne cilj izostavlja se iz te grupe i navodi. Ako ih nedostaje više od dva, grupa se ne tumači.
- Ako za neki model padne više od 10% kontrola nagiba, njegovo merenje se ponavlja pre analize, kao u glavnom testu.
- Nijedno poređenje se ne izbacuje zbog vrednosti rezultata.
- Ako se nađe greška u kodu, navode se rezultat pre i posle ispravke.

## 8. Naredbe
```
python e5b_analysis.py check cases_full.csv.gz rays_full.csv
python e5b_analysis.py test  cases_full.csv.gz rays_full.csv result_full.json
python e5b_full_targets.py cases_quarter.csv.gz rays_quarter.csv cases_full.csv.gz rays_full.csv extension.json
```
Tabele imaju isti oblik kao u glavnom testu (odeljak 11 glavnog plana). Oba programa su isprobana na izmišljenim podacima u tom obliku.
