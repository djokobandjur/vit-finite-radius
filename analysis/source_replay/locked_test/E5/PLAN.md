# DECOUPLING: zaključan plan analize za E5-A (18 novih modela)

Zapisano 25. 12. 2026. u 12:22 (Beograd), pre nego što je pročitan ijedan ishod. Arhiva je stigla u 12:17. Do ovog trenutka provereni su samo sastav, heševi, spisak slika i kod.

## Šta je E5-A
18 modela na kojima pravilo nagiba i provera nisu ranije računati, 1.024 nove slike (E5-v1, bez preklapanja sa ranijim skupovima), raw i centered. Ukupno 36.864 poređenja. Pravci S1 i Full su sačuvani iz ranijih eksperimenata.
- javni (6): DeiT-L, DeiT-L RoPE-Axial, DeiT-L RoPE-Axial+APE, DeiT-L RoPE-Mixed, DeiT-B RoPE-Mixed+APE, Swin-B RoPE-Mixed
- sopstveni (12): DeiT-B P1 do P6 i Swin-B P1 do P6

## Dva nivoa zaključavanja
1. **Primarna analiza** je `analyze.py` iz paketa E5A Production v1.0. Zaključana je zajedno sa kodom merenja pre prve slike (fajlovi od 09:37 UTC, prva slika 09:45 UTC). SHA-256 c52854a4e18563e3061b1a032d2d4c7bc8198bc150fbde0e9ef69b926aa27059, a spisak heševa u paketu 38ca78cf.
   - Primarni kriterijum: tačan test znaka na 18 modela, nagib prema lokalnom GGN-u, dvostrano p < 0,05 i više boljih nego lošijih.
   - Sekundarni kriterijum: provera zadržava bar dve trećine poređenja, a jednostrana gornja granica 95% greške među zadržanima je ispod 2%.
2. **Dopunska analiza** je napisana posle računanja, ali pre čitanja ishoda. Dodaje ono što traži nacrt E5 od 24. 12. i kriterijume iz testa na 11 poznatih modela. Ne može da zameni primarni kriterijum ako on nije ispunjen.

## Dopunski kriterijumi (na svih 18 i na glavnih 16 iz nacrta od 24. 12.)
- **A. Provera sa ogradom.** Model kome provera zadržava manje od polovine poređenja odbija se ceo. Gornje granice zbirne greške i proseka po modelu su ispod 2%, a zadržano je bar dve trećine svih poređenja.
- **B. Jedan nagib prema lokalnom GGN-u.** Prosek razlike po modelu je ispod nule, tačan test promene znaka daje p < 0,05, isti smer kod javnih i sopstvenih modela.
- **C. Dva nagiba prema jednom.** Isti test.
- **D. Provera prema margini.** Greška među zadržanima je manja nego među istim brojem poređenja sa najvećim |m₁| (ceo 95% interval ispod nule).

Glavnih 16 je bez Swin-B P6 i javnog Swin-B RoPE-Mixed, kojima Full nije ispunio raniji kriterijum konvergencije. Isto važi za javni DeiT-L, pa se prikazuje i 15 modela.

## Očekivani obrasci (svaki se prijavljuje kao ispunjen ili ne)
1. Nagib je bolji od lokalnog GGN-a na bar 16 od 18 modela.
2. m₂ ne greši češće od m₁ na bar 16 od 18.
3. Provera zadržava više od 70% na bar 16 od 18.
4. Gde god provera zadržava bar polovinu poređenja, pogrešno je manje od 2% zadržanih.

## Pravila
- Oba koda se pokreću jednom, bez izmena, prvo primarni.
- Glavni brojevi za rad su oni za svih 18 modela, a 16 i 15 idu u suplement, bez obzira na to šta je povoljnije.
- Intervali: 10.000 uzoraka po slikama, seme 20261225. Uz njih idu i intervali u kojima se uzorkuju i modeli. Sopstveni modeli dele recept za obuku, pa ni to nije tvrdnja o svim modelima.
- Tri nagiba (m₃), Hesijan, integrisani GGN i selektori nisu mereni u E5-A, pa u tim redovima nema novog panela.

## Kako rezultat ulazi u rad
- Ako su ispunjena oba kriterijuma primarne analize: rečenice da pravilo i provera nisu isprobani na naknadno izabranim modelima zamenjuju se ovim rezultatom, a panel ulazi u apstrakt.
- Ako važi samo prvi: tvrdnja o proveri ostaje ograničena na poznate modele, a neuspeh se navodi u apstraktu i zaključku.
- Ako ne važi prvi: to piše u apstraktu, a tvrdnja o pravilu ostaje ograničena na 23 modela.

## Kod dopunske analize
- `extract_e5a_cases.py`, SHA-256 f5a13d646707e9839eba90531b30184f154c603f7f3a8aa22ce2a8bbed82c01a
- `e5a_supplementary_analysis.py`, SHA-256 c3da787256897ae6b7fb513a2c0c0b49545c971d61702de9b1cab039191df59a

Proba na 17 poznatih modela sa E4 slikama daje poznate brojeve (4.947, 2.445 i 1.390 grešaka, 227 pogrešnih od 28.962 zadržana). Arhiva: SHA-256 počinje sa 909c0ea1.
