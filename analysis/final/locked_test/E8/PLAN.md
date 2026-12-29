# DECOUPLING E8: dve stvarne promene težina

Verzija 1.0, 28. 12. 2026. Na ovim promenama još nije izmerena nijedna slika.

| Fajl | SHA-256 |
|---|---|
| `e8_analysis.py`, kod analize | `5a1eaa5b16872925cc5783d857fa375cf90afa5e6048574cf2b5da31a2f89d09` |
| `E7_zraci.csv`, heševi težina (isti fajl kao u E7) | `5048886bb74e5302188e8474f5f6cb03463aa861e408ffa16f9bd41e7e84129b` |

## 1. Pitanje
E7 koristi S1 i Full, pravce izabrane da naškode. E8 istu ocenu proverava na dve promene koje se zaista koriste: kvantizaciji težina na 4 bita i uklanjanju 20% najmanjih težina.
1. Koliko tačno jedan gradijent na sredini raspodeljuje promenu gubitka po blokovima, glavama pažnje i neuronima, u poređenju sa računom na čistom modelu?
2. Da li ta ocena govori i koliko se gubitak stvarno smanji kad se jednom bloku vrate stare težine?

E7 se ne prekida i ne ponavlja. E8 je posebno merenje.

## 2. Promene
Dvanaest modela iz E6 i E7, posebno QKV i posebno MLP, svih 12 blokova odjednom. Zrak je v = nove − stare težine. Nema pretrage ni kalibracije. Bias se ne menja.

| Oznaka | Šta se radi sa svakom matricom W (izlaz × ulaz) |
|---|---|
| `q4` | svaki red se zaokružuje na umnoške koraka s = (najveća apsolutna vrednost u redu) / 7 |
| `p20` | 20% članova sa najmanjom apsolutnom vrednošću postaje nula |

```
q4:   s = W.abs().amax(1, keepdim=True) / 7;                        v = (W / s).round() * s - W
p20:  t = W.abs().flatten().kthvalue(int(0.2 * W.numel())).values;  v = -W * (W.abs() <= t)
```

W je u dvostrukoj preciznosti. Za proveru koda, ‖v‖/‖W‖ cele grupe na tri javna modela treba da bude:

| Model | QKV, `q4` | QKV, `p20` | MLP, `q4` | MLP, `p20` |
|---|---|---|---|---|
| `swin_tiny` | 0,142336 | 0,061216 | 0,162509 | 0,061195 |
| `swinv2_tiny` | 0,148280 | 0,061177 | 0,168202 | 0,060892 |
| `relpos_small` | 0,151015 | 0,059732 | 0,172225 | 0,059886 |

## 3. Slike
Prvih 256 slika sa spiska E7, istim redom. Za isprobavanje koda koristiti slike iz E3.

## 4. Šta se meri
Za svaku sliku i svaku promenu:

**Blokovi, kao u E7.** f_i(t) = ⟨v_i, ∇_i CE(θ + t·v)⟩ za 12 blokova, i gubitak, na 39 položaja: t = k/32 za k = 0 do 32, zatim 0,2, 0,4, 0,6 i 0,8, zatim −1/1024 i 1/1024. Na t = 0 još i GGN po blokovima.

**Glave i neuroni, iz istih prolaza.** Deo je jedna glava pažnje (QKV) ili jedan skriveni neuron (MLP). Ako je q = g · v član po član, gde je g gradijent po težinama jedne slike:

| Grupa | Vrednost po delu, za jedan blok |
|---|---|
| QKV, H glava | `q.sum(1).reshape(3, H, -1).sum((0, 2))` |
| MLP | `q_fc1.sum(1) + q_fc2.sum(0)` |

Kad se računa više slika odjednom, preko ulaza x i izlaza sloja (g je tada gradijent po izlazu, B broj slika, U broj neurona):

| Grupa | Vrednost po delu, za jedan blok |
|---|---|
| QKV | `(g * (x @ V.T)).reshape(B, -1, 3, H, d).sum((1, 2, 4))`, gde je d širina glave |
| MLP, fc1 | `(g * (x @ V.T)).reshape(B, -1, U).sum(1)` |
| MLP, fc2 | `((g @ V) * x).reshape(B, -1, U).sum(1)`, sabrati sa fc1 |

Isto važi za GGN, sa Gv umesto g. Vrednosti po glavama i neuronima se ne čuvaju. Za svaku sliku i promenu predaju se funkciji iz koda analize, koja vraća 21 broj:

`from e8_analysis import POSITIONS, DENSE, unit_summary` i zatim `unit_summary(F, G)`, gde je F oblika [39, broj delova], a G [broj delova].

**Vraćanje bloka.** Gubitak na θ + v kad jedan blok zadrži stare težine, za svaki od 12 blokova. To su samo prolazi unapred.

Sve je u dvostrukoj preciznosti. Ceo postupak, od promene težina do naredbe `check`, isproban je na ViT-S sa dve slike. Oba načina računanja delova daju isti rezultat.

## 5. Kontrola
- Za svaku 32. sliku (redni brojevi 0, 32, …, 224) i obe promene izračunati postojećim JVP kodom L(0), L(1/2), L(1) i G(0). Zbirovi po blokovima moraju da se slože, uz odstupanje do 10⁻⁹ + 10⁻⁶ relativno. Ako za neki fajl padne više od 10% kontrola, fajl se meri ponovo.
- Za prvu sliku i `q4` sačuvati i vrednosti svih glava ili neurona. Kod analize iz njih ponovo računa zbir po blokovima i 21 broj.

## 6. Referenca i dopuna mreže
Doprinos dela je c_i = ∫₀¹ f_i(t) dt, Simpsonovim pravilom na 32 intervala. Slučaj (slika i promena) je razrešen ako važi oboje:
- prelaz sa 16 na 32 intervala menja doprinose ukupno za najviše 2% od Σ|c_i|, i po blokovima i po glavama ili neuronima
- zbir c_i daje izmerenu promenu gubitka, uz odstupanje do 10⁻⁹ + 0,5% od Σ|c_i|

Naredba `check` upisuje ostale slučajeve u `refine.json`. Oni se mere ponovo na 135 položaja (`DENSE`: k/128, pa ostalih šest) i proveravaju na isti način, sa 64 na 128 intervala. Slučajevi koji ni tada nisu razrešeni izostavljaju se i broje. Ovaj korak ne prikazuje nijedan ishod.

Mreža je gušća nego u E7, jer je gubitak duž ovih promena manje gladak. U jednom od najtežih slučajeva iz probe 32 intervala su dovoljna za sedam od osam slika.

## 7. Pravila koja se porede

| Oznaka | Procena doprinosa dela i | Gradijenata |
|---|---|---|
| start | f_i(0) | 1 |
| GGN | f_i(0) + ½⟨v_i, (Gv)_i⟩ | 1, uz JVP i još jedan prolaz unazad |
| Hessian | f_i(0) + ½ f_i′(0) | 1, uz HVP |
| **m₁**, m₂, m₄ | prosek f_i na sredinama 1, 2 ili 4 jednaka dela zraka | 1, 2, 4 |
| k2, k4, k5 | prosek f_i(k/m), k = 1 do m, kao kod integrisanih gradijenata | 2, 4, 5 |

**Greška** pravila za jednu sliku i promenu je 100 · Σ|procena_i − c_i| / Σ|c_i|, u procentima.

## 8. Kriterijumi
**Primarni, četiri testa** (QKV i MLP, `q4` i `p20`). Za svaki model uzima se medijana greške po blokovima preko svih slika. Poredi se m₁ sa lokalnim GGN-om, po logaritmu odnosa medijana. Tačan dvostrani test promene znaka za prosek po 12 modela, sa Holmovom korekcijom za četiri testa. Potvrđeno je ako je korigovano p < 0,05 i prosek ispod nule.

**Sporedni, za svaku grupu i promenu.** Navode se svi ishodi, a tvrdnja se izvodi samo ako je odgovarajući primarni test potvrđen. Svuda isti test po modelima, p < 0,05.
1. m₁ prema gradijentu na početku.
2. m₁ prema lokalnom Hesijanu.
3. Sredine prema uobičajenim koracima: (a) m₂ prema k2, (b) m₄ prema k4, (c) m₂ prema k5, dakle dva gradijenta prema pet.
4. Glave ili neuroni: m₁ prema GGN-u.
5. **Vraćanje bloka, direktno merenje bez integrala.** Za svaku sliku korelacija ranga, preko 12 blokova, između procene i izmerenog pada gubitka kad se tom bloku vrate stare težine. Prosek po svim slikama modela veći je za m₁ nego za GGN.

**Intervali:** 10.000 uzoraka po slikama, isti uzorci za sve modele, seme 20261229.

**Obavezno uz glavni rezultat:** rezultat po modelu, bez BEiT-B i Swin V2-T, bez po jednog modela i bez modela kojima je nerazrešeno više od 5% slučajeva. Opisno se navode i koji blok pravilo bira za ceo model, prema padu prosečnog gubitka, i koliki deo od 5% glava ili neurona sa najvećim doprinosom pravilo nalazi.

**Izuzeci.** Nijedan slučaj se ne izbacuje zbog vrednosti rezultata. Analiza se pokreće jednom, na kompletnim fajlovima. Ako se kasnije nađe greška u kodu analize, navode se rezultat pre i posle ispravke.

## 9. Prognoza, zapisana pre rezultata
Oslanja se na probu sa tri javna modela (Swin-T, Swin V2-T i ViT-S sa relativnim pozicijama) i po 16 slika iz istog javnog skupa kao u probi za E7. Proba ne ulazi u rad. Medijana greške po blokovima, raspon preko tri modela, u procentima:

| | start | GGN | Hessian | m₁ | m₂ | k5 |
|---|---|---|---|---|---|---|
| `q4`, QKV | 24–31 | 20–32 | 19–58 | 6–12 | 3–5 | 5–7 |
| `q4`, MLP | 47–95 | 39–60 | 50–193 | 12–18 | 6–11 | 13–18 |
| `p20`, QKV | 15–24 | 12–27 | 6–32 | 2–7 | 0,4–1,6 | 3–4 |
| `p20`, MLP | 18–30 | 15–31 | 8–63 | 2–9 | 0,5–4,6 | 4–7 |

Greške po glavama i neuronima su slične. Vraćanje bloka isprobano je na dva modela (Swin-T i ViT-S). Prosečna korelacija ranga po slici je 0,81 za start i GGN, 0,73 za Hessian, 0,90 za m₁, 0,91 za m₂ i 0,93 za tačne doprinose.

Očekujem:
- primarni test potvrđen u sva četiri slučaja, sa prosečnim odnosom medijana m₁ prema GGN-u 0,2 do 0,5 za `q4` i 0,1 do 0,4 za `p20`
- sporedne kriterijume 1 do 4 potvrđene
- m₁ približno jednak proseku pet uobičajenih koraka, a m₂ bolji od njega
- sporedni 5: razlika korelacija m₁ i GGN-a između 0,03 i 0,15
- **malu razliku za izbor jednog bloka za ceo model.** Greške po slikama se u proseku potiru, pa je u probi i gradijent na početku dao dobar redosled blokova (korelacija 0,91 prema 0,96 za m₁).

## 10. Šta ishod znači za rad

| Ishod | U radu |
|---|---|
| Primarni potvrđen za obe promene | Pravilo o delovima u 9.1 dobija merenje na stvarnim promenama: jedna tabela za E7 i E8, dve do tri rečenice i deo rečenice u apstraktu |
| Potvrđen samo za neke | Tvrdnja važi za njih, a ostale se navode u istoj rečenici |
| Nije potvrđen | Tvrdnja o delovima ostaje na S1 i Full (E7), a ishod se navodi |
| Sporedni 2 potvrđen | Kod ovih promena jedan gradijent na sredini tačniji je od lokalnog Hesijana |
| Sporedni 5 nije ispunjen | Pravilo tačnije deli promenu gubitka, ali ne bira bolje blok koji treba vratiti |

Brojevi idu u rad kakav god bio ishod. Prvo se navode apsolutne greške, pa tek onda razlike.

**Šta E8 ne tvrdi.** Da su kvantizacija ili pruning po ovom pravilu bolji od postojećih metoda, i da se time nešto štedi. To nije mereno.

## 11. Ulazni fajlovi
Jedan `.npz` po modelu i grupi, ukupno 24, sa imenom `MODEL_GRUPA.npz`. N je 256, a druga osa je promena (`q4`, `p20`). Primer je u folderu `primer/` (vrednosti su izmišljene, a slika je 24).

| Ključ | Oblik | Sadržaj |
|---|---|---|
| `model`, `group`, `started_utc` | tekst | kao u E7 |
| `image_id` | [N] tekst | isti redosled u svim fajlovima |
| `weights_sha256` | tekst | kao u `E7_zraci.csv` |
| `relative_size` | [2] | ‖v‖/‖W‖ za obe promene |
| `blocks` | [12] tekst | imena blokova, redom kroz mrežu |
| `f` | [N, 2, 39, 12] float64 | f_i(t) po blokovima |
| `ce` | [N, 2, 39] float64 | gubitak na istim položajima |
| `ggn` | [N, 2, 12] float64 | GGN po blokovima na t = 0 |
| `jvp` | [N, 2, 4] float64 | L(0), L(1/2), L(1), G(0) za kontrolne slike, inače NaN |
| `back` | [N, 2, 12] float64 | gubitak kad blok b zadrži stare težine |
| `unit` | [N, 2, 21] float64 | rezultat funkcije `unit_summary` |
| `unit_block` | [broj delova] ceo broj | redni broj bloka (0 do 11) za svaku glavu ili neuron |
| `unit_f`, `unit_ggn` | [39, broj delova], [broj delova] float64 | svi delovi za prvu sliku i `q4` |
| `fine_case` | [k, 2] ceo broj | dopunjeni slučajevi: slika, promena (u prvom prolazu [0, 2]) |
| `fine_f` | [k, 135, 12] float64 | f_i na položajima `DENSE` (u prvom prolazu [0, 135, 12]) |
| `fine_unit` | [k, 21] float64 | `unit_summary` na položajima `DENSE` (u prvom prolazu [0, 21]) |

## 12. Redosled
1. Napisati kod i isprobati ga na nekoliko E3 slika: `python e8_analysis.py check FOLDER --rehearsal`.
2. **Zaključati pre prve slike:** SHA-256 koda za merenje, sa vremenom.
3. Izmeriti svih 24 fajla. U isti folder staviti `E7_zraci.csv`.
4. `python e8_analysis.py check FOLDER`. Ako u `refine.json` ima slučajeva, izmeriti ih na 135 položaja i ponoviti `check`.
5. Poslati ceo folder (oko 170 MB) i heš iz koraka 2. Naredbu `test` pokrećem ja, jednom.

Potrebni su numpy, pandas i scipy. `check` ne prikazuje nijedan ishod, pa sme da se pokreće koliko god treba.

## 13. Cena
Zrakova je 48, a slika 256. Po zraku i slici treba oko 42 prolaza sa gradijentom i 12 prolaza unapred, ukupno oko 0,6 miliona. E6 na punim ciljevima imao je oko 0,7 miliona i trajao 78 minuta, pa je procena oko sat vremena na istim GPU-ovima. Dopuna mreže dolazi povrh toga.
