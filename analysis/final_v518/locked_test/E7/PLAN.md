# DECOUPLING E7: koji blokovi nose rast gubitka

Verzija 1.0, 28. 12. 2026. Nijedna E7 slika još nije izmerena.

| Fajl | SHA-256 |
|---|---|
| `e7_analysis.py`, kod analize | `ea1db2bb02c23c37f75bf07bf6dc2b628953b03851954d4c4802662585456833` |
| `E7_zraci.csv`, 24 reda: heševi težina i vektora i faktori skaliranja | `5048886bb74e5302188e8474f5f6cb03463aa861e408ffa16f9bd41e7e84129b` |
| `E7_ranije_koriscene.txt`, 14.096 slika iz skupova A, C, E i E2 do E6 | `887ca37b8f0e863123e07ed812a7940a30f012733ece115bffe6be3f65da73d5` |

## 1. Pitanje
Koja je od dve zadate promene gora, tačno pokazuju njihovi krajnji gubici. Ako promena ima mnogo delova, krajnji gubitak daje samo zbir. Rad u 9.1 kaže da jedan gradijent na sredini zraka ocenjuje sve delove odjednom, a za to zasad postoji samo račun u Supplementu A. E7 to meri: koliko tačno jedan gradijent kaže koliko je svaki od 12 blokova doprineo rastu gubitka, i da li je bolji od računa na čistom modelu.

## 2. Šta je isto, a šta novo
- **Isto kao u E6 na punim ciljevima:** 12 modela, QKV i MLP, vektori S1 i Full, obe kalibracije (`layer` i `output`). Ništa se ponovo ne traži i ne kalibriše. Vektori su `S1.pt` i `Full.pt`, a zrak je v = α · vektor, sa α iz `E7_zraci.csv`.
- **Novo:** 512 slika (E7) i doprinos po blokovima.
- **Poznato pre testa:** na E6 je izmerena ukupna promena gubitka na istim zracima. Doprinosi blokova na njima nisu izmereni ni na jednoj slici.

## 3. Slike
Isti postupak kao za E6, sa oznakom `E7-v1`: slike ImageNet validacije koje pretraga ranijih zapisa projekta nije našla, bez tačnih kopija korišćenih slika, poređane po SHA-256 od teksta `E7-v1|ILSVRC2012_val_XXXXXXXX`. Uzima se prvih 512. U korišćene sada spada i E6. Kod analize odbija svaku sliku iz `E7_ranije_koriscene.txt`.

Za isprobavanje koda koristiti slike iz E3, nikako iz E7.

## 4. Šta se meri
Svih 12 modela ima po 12 blokova. Deo promene u bloku i, v_i, kod QKV-a je matrica `attn.qkv` tog bloka, a kod MLP-a matrice `mlp.fc1` i `mlp.fc2` zajedno. Za sliku i zrak v, na položaju t:

**f_i(t) = ⟨v_i, ∇_i CE(θ + t·v)⟩**

Doprinos bloka je c_i = ∫₀¹ f_i(t) dt. Zbir svih c_i je tačno CE(θ + v) − CE(θ).

**Položaji, ovim redom (23):** t = k/16 za k = 0 do 16, zatim 0,2, 0,4, 0,6 i 0,8, zatim −1/1024 i 1/1024. Poslednja dva daju f_i′(0).

**Na t = 0 još i GGN po blokovima:** ⟨v_i, (G v)_i⟩, gde je G GGN matrica čistog modela.

Sve je u dvostrukoj preciznosti.

### Kako izračunati
**Slika po slika, funkcijama koje već postoje u `runtime.py` iz E6.** Kad je u paketu jedna slika:
- `ce(op, t*v, paket, gradient=True)` vraća gubitak i gradijent g po svim težinama grupe. f_i(t) je zbir proizvoda g · v po težinama bloka i.
- `ggn(op, v, paket)` vraća Gv. GGN deo bloka je zbir proizvoda (Gv) · v po istim težinama.

Opsege težina po slojevima daje `op.sizes`, istim redom kao `op.layers`. Kod MLP-a se sabiraju fc1 i fc2 istog bloka. Svih 12 vrednosti dolazi iz jednog prolaza unazad.

**Više slika odjednom, brže.** Gradijent po težinama tada sabira slike, pa se računa preko ulaza i izlaza slojeva:
1. Postaviti težine W + t·V u svim slojevima grupe.
2. U svakom od tih slojeva sačuvati ulaz x i izlaz z. Na izlazu uključiti `requires_grad`, a dalje proslediti kopiju `z.clone()`. Kopija je potrebna jer `timm` kod BEiT-a, BEiT v2 i Swin V2 posle toga dodaje bias u istom tenzoru. Za njih ostaje i `qkv_bias_separate=True`, kao u E6.
3. g = ∂(zbir CE po slikama)/∂z, za sve slojeve odjednom.
4. Za svaki sloj i sliku: zbir svih elemenata g ⊙ (x·Vᵀ). Kod Swin modela prozori jedne slike stoje jedan do drugog, pa je dovoljno `reshape(broj_slika, -1).sum(1)`.
5. Za GGN: ż je izvod logita duž v na t = 0 (postojeći JVP), a u = π ⊙ (ż − Σ π ż). Koraci su isti, samo se unazad pušta u od logita umesto gradijenta gubitka.

## 5. Kontrola
Za svaku 32. sliku (redni brojevi 0, 32, …, 480) i sva četiri zraka izračunati i postojećim JVP kodom iz E6 L(0), L(1/2), L(1) i G(0). Položaj t = 1 treba dodati, jer ga E6 nije imao za L. Zbir f_i mora da da L, a zbir GGN delova G(0), uz odstupanje do 10⁻⁹ + 10⁻⁶ relativno. Ako za neki fajl padne više od 10% kontrola, taj fajl se meri ponovo. Fajl bez kontrola na tim slikama kod analize odbija.

## 6. Referenca i dopuna mreže
c_i se računa Simpsonovim pravilom na 16 intervala. Slučaj (slika i zrak) je razrešen ako važi oboje:
- prelaz sa 8 na 16 intervala menja doprinose ukupno za najviše 1% od Σ|c_i|
- zbir c_i daje izmerenu promenu gubitka, uz odstupanje do 10⁻⁹ + 10⁻³ · Σ|c_i|

Naredba `check` upisuje ostale slučajeve u `refine.json`. Za njih se f_i meri na još 48 položaja (k/64) i proverava na isti način, sa 32 na 64 intervala. Slučajevi koji ni tada nisu razrešeni izostavljaju se i broje. Ovaj korak ne prikazuje nijedan ishod.

## 7. Pravila koja se porede

| Oznaka | Procena doprinosa bloka i | Cena po zraku |
|---|---|---|
| start | f_i(0) | 1 gradijent |
| GGN | f_i(0) + ½⟨v_i, (Gv)_i⟩ | 1 gradijent, 1 JVP i 1 prolaz unazad |
| Hessian | f_i(0) + ½ f_i′(0) | 1 gradijent i 1 HVP |
| IG5 | prosek f_i(k/5), k = 1 do 5 | 5 gradijenata (tako rade Hanna i saradnici) |
| **m₁** | **f_i(1/2)** | **1 gradijent** |
| m₂ | [f_i(1/4) + f_i(3/4)]/2 | 2 gradijenta |

**Greška** pravila za jednu sliku i jedan zrak je 100 · Σ|procena_i − c_i| / Σ|c_i|, u procentima.

## 8. Kriterijumi
**Primarni, po jedan test za QKV i MLP.** Za svaki model uzima se medijana greške preko svih slika, kalibracija i zraka. Poredi se m₁ sa lokalnim GGN-om, po logaritmu odnosa medijana. Tačan dvostrani test promene znaka za prosek po 12 modela, sa Holmovom korekcijom za dve grupe. Potvrđeno je ako je korigovano p < 0,05, prosek ispod nule i isti smer u obe kalibracije.

**Sporedni, posebno za svaku grupu.** Navode se svi ishodi, a tvrdnja se izvodi samo ako je primarni test te grupe potvrđen.
1. m₁ prema lokalnom Hesijanu, isti test.
2. m₁ prema integrisanim gradijentima sa pet koraka, isti test.
3. m₂ prema m₁, isti test.
4. **Najveći blok.** Udeo slučajeva u kojima pravilo pogodi blok sa najvećim doprinosom veći je za m₁ nego za GGN (test promene znaka po modelima, p < 0,05, isti smer u obe kalibracije).
5. **Dve promene u istom bloku.** Pravilo i provera iz rada, bez ikakve izmene, porede Full i S1 po doprinosu istog bloka.
   - (a) m₁ greši ređe od lokalnog GGN-a, isti test po modelima.
   - (b) Provera |c| < |m₁| zadržava bar dve trećine poređenja, a jednostrana gornja granica 95% za udeo pogrešnih među njima je ispod 2%.

**Intervali:** 10.000 uzoraka po slikama, isti uzorci za sve modele, seme 20261228.

**Obavezno uz glavni rezultat:** rezultat po modelu, bez BEiT-B i Swin V2-T, bez po jednog modela i bez modela kojima je nerazrešeno više od 5% slučajeva.

**Izuzeci.** Nijedan slučaj se ne izbacuje zbog vrednosti rezultata. Analiza se pokreće jednom, na kompletnim fajlovima. Ako se kasnije nađe greška u kodu analize, navode se rezultat pre i posle ispravke.

## 9. Prognoza, zapisana pre rezultata
Prognoza se oslanja na dva izvora.

**E6, isti zraci.** Medijana greške za ukupnu promenu gubitka, dakle za zbir svih blokova, bila je 6,7% (QKV) i 8,5% (MLP) za lokalni GGN, a 0,65% i 0,95% za m₁. Odnos medijana po modelima bio je u proseku 0,10 i 0,11.

**Proba na Swin-T, QKV.** Javne težine, 16 slika iz jednog javnog skupa na GitHub-u i zraci napravljeni samo za probu:
- zbir doprinosa slaže se sa izmerenom promenom gubitka na 0,001%
- prelaz sa 8 na 16 intervala menja doprinose za najviše 0,6%
- medijana greške po blokovima: GGN 5,0%, Hessian 1,2%, IG5 2,1%, m₁ 0,38%, m₂ 0,09%
- najveći blok pogađa GGN u 94%, a m₁ u 98% od 64 slučaja

Oba načina računanja iz odeljka 4 daju isti rezultat na Swin-T i Swin V2-T, za QKV i MLP. Proba ne ulazi u rad.

| Veličina | QKV | MLP |
|---|---|---|
| Medijana greške, GGN | 6–14% | 8–17% |
| Medijana greške, m₁ | 0,5–1,5% | 0,8–2% |
| m₁ prema GGN, prosečan odnos medijana | 0,05–0,15 | 0,05–0,15 |
| m₁ prema Hesijanu | 0,2–0,5 | 0,2–0,5 |
| m₁ prema IG5 | 0,1–0,4 | 0,1–0,4 |
| m₂ prema m₁ | 0,2–0,4 | 0,2–0,4 |
| Najveći blok, GGN | 85–95% | 85–95% |
| Najveći blok, m₁ | 96–99% | 96–99% |
| Full prema S1 u istom bloku, greši m₁ | 0,5–2,5% | 0,3–2% |

Očekujem da primarni test bude potvrđen u obe grupe. Najneizvesniji je sporedni kriterijum 4: ako i lokalni GGN gotovo uvek pogađa najveći blok, razlika može da izostane. Najveću grešku očekujem kod BEiT-B i BEiT v2-B na QKV-u, gde je na E6 za m₁ bila 8% i 6%.

## 10. Šta ishod znači za rad

| Ishod | U radu |
|---|---|
| Primarni potvrđen u obe grupe | Pravilo o delovima u 9.1 dobija merenje: jedna tabela, dve do tri rečenice i jedna rečenica u apstraktu |
| Potvrđen u jednoj grupi | Tvrdnja važi za tu grupu, a druga se navodi u istoj rečenici |
| Nije potvrđen | Rečenica o delovima ostaje samo kao račun za male promene, a ishod se navodi |
| Sporedni 1 nije ispunjen | Uz pravilo stoji da na ovoj veličini nije bolje od lokalnog Hesijana, samo jeftinije |
| Sporedni 2 nije ispunjen | Navodi se koliko gradijenata treba za istu tačnost |
| Sporedni 5b nije ispunjen | Provera se ne preporučuje za pojedinačne blokove |

Brojevi idu u rad kakav god bio ishod. Prvo se navode apsolutne greške, pa tek onda razlike.

**Šta E7 ne tvrdi.** Doprinos duž zajedničkog zraka nije isto što i efekat kada se jedan blok menja sam. Za pruning i dalje ne tvrdimo uštedu.

## 11. Ulazni fajlovi
Jedan `.npz` po modelu i grupi, ukupno 24, sa imenom `MODEL_GRUPA.npz` (na primer `swinv2_tiny_qkv.npz`). Imena modela su kao u E6. Primer je u folderu `primer/` (vrednosti su izmišljene, a slika je 24 umesto 512).

| Ključ | Oblik | Sadržaj |
|---|---|---|
| `model`, `group` | tekst | `group` je `qkv` ili `mlp` |
| `image_id` | [512] tekst | `ILSVRC2012_val_XXXXXXXX`, isti redosled u svim fajlovima |
| `started_utc` | tekst | vreme prve izmerene slike u tom fajlu, na primer `2027-01-05T09:30:00Z` |
| `weights_sha256`, `S1_sha256`, `Full_sha256` | tekst | kao u `E7_zraci.csv` |
| `alpha` | [2, 2] | po kalibraciji (`layer`, `output`) i zraku (S1, Full) |
| `blocks` | [12] tekst | imena blokova, redom kroz mrežu |
| `f` | [512, 2, 2, 23, 12] float64 | f_i(t): slika, kalibracija, zrak, položaj, blok |
| `ce` | [512, 2, 2, 23] float64 | gubitak slike na istim položajima |
| `ggn` | [512, 2, 2, 12] float64 | GGN po blokovima na t = 0 |
| `jvp` | [512, 2, 2, 4] float64 | L(0), L(1/2), L(1), G(0) za kontrolne slike, inače NaN |
| `fine_case` | [k, 3] ceo broj | dopunjeni slučajevi: slika, kalibracija, zrak (u prvom prolazu prazno, oblik [0, 3]) |
| `fine_f` | [k, 48, 12] float64 | f_i na dodatnih 48 položaja, redom kao u `refine.json` (u prvom prolazu oblik [0, 48, 12]) |

## 12. Redosled
1. Napisati kod i isprobati ga na nekoliko E3 slika: `python e7_analysis.py check FOLDER --rehearsal`.
2. **Zaključati pre prve E7 slike:** SHA-256 koda za merenje i spiska E7 slika (`E7_slike.json`, u obliku kao `E6_candidate_v1.json`), sa vremenom.
3. Izmeriti svih 24 fajla. U isti folder staviti `E7_zraci.csv` i `E7_ranije_koriscene.txt`.
4. `python e7_analysis.py check FOLDER`. Ako u `refine.json` ima slučajeva, izmeriti ih na dodatnih 48 položaja, upisati u `fine_case` i `fine_f` i ponoviti `check`.
5. Poslati ceo folder (oko 125 MB) i heševe iz koraka 2. Naredbu `test` pokrećem ja, jednom.

Potrebni su numpy i pandas. `check` ne prikazuje nijedan ishod, pa sme da se pokreće koliko god treba.

## 13. Cena
Po zraku i slici treba oko 26 prolaza, za 96 zrakova i 512 slika ukupno oko 1,3 miliona. E6 na punim ciljevima imao je oko 0,7 miliona i trajao 78 minuta. Procena je zato oko dva i po sata na istim GPU-ovima, a manje ako se slike obrađuju u paketima. Dopuna mreže dolazi povrh toga.

Uzeo sam 512 slika umesto ranije pomenutih 1.024, jer primarni test odlučuju modeli, a ne broj slika. Na E6 je 40 nasumičnih izbora po 512 slika dalo gotovo isti odnos m₁ i GGN-a kao svih 1.024 (za QKV 0,101 do 0,106 prema 0,104).
