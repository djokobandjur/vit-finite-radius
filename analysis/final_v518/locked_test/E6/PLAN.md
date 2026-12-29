# DECOUPLING E5-B: plan prve faze i glavnog testa

Verzija 1.1 za prvo zaključavanje, 25. 12. 2026. Nijedan rezultat po ovom protokolu još ne postoji. Pripreme v0.1 do v0.3 rađene su na 16 slika i ne ulaze u test.

Kod analize: `e5b_analysis.py`, SHA-256 `6daea320293544ec393c8aa41ecad0252e373ad2e38b4309f7e40e65363d55d6`

## 1. Pitanje
Pravilo nagiba i njegova provera ispitani su na 41 modelu, ali samo na pozicionim parametrima. E5-B pita važi li oboje i za težine:
- da li nagib gubitka na sredini zraka bolje od lokalnog GGN-a kaže koja od dve perturbacije više šteti datoj slici
- da li provera prepoznaje kada tom odgovoru ne treba verovati

## 2. Dva zaključavanja
1. **Pre prve faze:** ovaj plan i kod analize.
2. **Posle prve faze, a pre prve test slike:** samo stavke iz odeljka 8.

Pravilo, provera, pragovi, spisak modela, kriterijumi i kod analize se posle prvog zaključavanja ne menjaju. Ako se kasnije nađe greška u kodu analize, prijavljuju se rezultat pre i posle ispravke. Heševi se čuvaju uz vreme zaključavanja.

## 3. Modeli i težine
Dve grupe težina, svaka je poseban test: **qkv** (sve matrice `attn.qkv.weight`) i **mlp** (sve matrice `mlp.fc1.weight` i `mlp.fc2.weight` u blokovima). Menja se samo W + t·V, bez biasa. Sve ostalo je zamrznuto.

| Oznaka | Model | SHA-256 težina | qkv: slojeva, težina | mlp: slojeva, težina |
|---|---|---|---|---|
| augreg_vit_small | vit_small_patch16_224.augreg_in1k | c20a91d9… | 12, 5.308.416 | 24, 14.155.776 |
| deit_base | deit_base_patch16_224.fb_in1k | cd2da27b… | 12, 21.233.664 | 24, 56.623.104 |
| swin_tiny | swin_tiny_patch4_window7_224.ms_in1k | fb01861f… | 12, 6.469.632 | 24, 17.252.352 |
| swinv2_tiny | swinv2_tiny_window8_256.ms_in1k | c47f52b4… | 12, 6.469.632 | 24, 17.252.352 |
| beit_base | beit_base_patch16_224.in22k_ft_in22k_in1k | 045f8d32… | 12, 21.233.664 | 24, 56.623.104 |
| beitv2_base | beitv2_base_patch16_224.in1k_ft_in1k | f2a8bd0c… | 12, 21.233.664 | 24, 56.623.104 |
| relpos_small | vit_relpos_small_patch16_224.sw_in1k | 9f654e79… | 12, 5.308.416 | 24, 14.155.776 |
| medium_reg1 | vit_medium_patch16_reg1_gap_256.sbb_in1k | 174643dd… | 12, 9.437.184 | 24, 25.165.824 |
| moco_v3_base | MoCo v3 ViT-B, 300 epoha, linearna glava | 9f583fb4… | 12, 21.233.664 | 24, 56.623.104 |
| dinov2_small_reg4 | DINOv2 ViT-S/14, 4 registra, linearna glava | f4331770… | 12, 5.308.416 | 24, 14.155.776 |
| rope_mixed_deit_base | rope_mixed_deit_base_patch16_LS | 207849dd… | 12, 21.233.664 | 24, 56.623.104 |
| own_deit_P1 | sopstveni DeiT-B, seme 1 | f38972d2… | 12, 21.233.664 | 24, 56.623.104 |
| *prva faza:* augreg_vit_base | vit_base_patch16_224.augreg_in1k | 678a1ce4… | 12, 21.233.664 | 24, 56.623.104 |
| *prva faza:* swin_base | swin_base_patch4_window7_224.ms_in1k | 6544e464… | 24, 20.938.752 | 48, 55.836.672 |

Kod analize odbija ulaz ako se heš težina, broj slojeva ili broj težina ne slaže sa ovom tabelom. Zato:
- za `beit_base`, `beitv2_base` i `swinv2_tiny` postaviti `attn.qkv_bias_separate = True` u svim blokovima, inače se izlazi qkv slojeva ne mogu zabeležiti
- iz grupe mlp izuzeti sve slojeve sa `rel_pos` ili `cpb` u imenu, jer su to pozicioni parametri

## 4. Zraci
Skupovi A (1.280 slika) i C (256) su isti kao u radu.
1. **q** je vodeći sopstveni vektor GGN-a na celom skupu A, do relativnog reziduala 10⁻³.
2. **R** je manja od dve norme na kojima +q i −q dostižu cilj „sloj” na skupu C. Radijus se ne bira na drugi način.
3. **S1** je +Rq ili −Rq, onaj sa većim srednjim gubitkom na A.
4. **Full** je najbolji od pet uspona gubitka na A u lopti poluprečnika R. Početci norme R: q, −q i tri slučajna sa stalnim semenom. Svaki ide 100 koraka, pobednik do 200. Način izbora dužine koraka je isti za sve modele i fiksira se pre prve faze. Čuva se tačka sa najvećim gubitkom.
5. **Kalibracija.** S1 i Full se skaliraju na skupu C do svakog cilja, uz odstupanje do 2·10⁻⁵:
   - `layer` („sloj”), cilj 0,03: relativni pomeraj izlaza perturbovanih slojeva
   - `output` („izlaz”), cilj 0,05: relativni pomeraj logita klasa posle oduzimanja srednje vrednosti po klasama
   - formule su iste kao u v0.3 (`rho`)

## 5. Prva faza
Modeli `augreg_vit_base` i `swin_base`, obe grupe, prvih 256 slika iz liste E3, konačan kod. Odluka je posebna za svaku grupu i donosi je `e5b_analysis.py gates`, ovim redom:

| Uslov, na oba modela | Ako nije ispunjen |
|---|---|
| **Veličina.** Ni S1 ni Full ne dižu srednji gubitak na A za više od 0,08 CE, ni u jednoj kalibraciji | Oba cilja te grupe se prepolove (faktor 1/2, pa 1/4), a prva faza se za nju ponovi, sa novim R i novom pretragom. Posle 1/4 grupa staje |
| **Ustaljenost.** Poslednje udvostručenje broja koraka dodaje najviše 3% ukupnog porasta gubitka | Pobednik ide do 400 koraka, i ovde i u glavnom testu. Ako ni tada nije ispunjen, grupa staje |
| **Netrivijalnost.** Full je gori od S1 na 5 do 95% slika u svakoj kalibraciji | Grupa staje |

Zapisuje se, a ne odlučuje: odnos drugog i prvog početka posle 100 koraka i GPU sati. Da li je pravilo bilo uspešno na ova dva modela ne računa se dok glavni test nije završen.

Osnov za granice su dosadašnji rezultati za pozicione parametre. Na 36 od 41 modela nijedan zrak nije digao srednji gubitak za više od 0,08 CE. Udeo slika na kojima je Full gori bio je 5,5 do 91,7% u svih 126 kombinacija modela, skupa slika i kalibracije.

## 6. Merenje
- **Slike (E6-v1):** 1.024 nove slike, prvih po rastućem SHA-256 od teksta `E6-v1|ILSVRC2012_val_XXXXXXXX`. Izuzimaju se sve ranije korišćene, uključujući A, C, E i E2 do E5, kao i slike istog sadržaja.
- **Veličine:** gubitak CE, nagib L i GGN zakrivljenost G duž zraka na t = 0, 1/8, 1/4, 1/2, 3/4 i 7/8, i CE na t = 1. Dvostruka preciznost. Ako se od 1/8 i 7/8 odustane, to se odlučuje pre prve faze i otpada samo sporedni kriterijum 4.
- **Kontrola:** na svakoj pedesetoj slici nagib se računa i unazad i konačnim razlikama. Tolerancije su iste kao u E5-A. Ako za neki model padne više od 10% tih provera, merenje tog modela se ponavlja pre analize. Ako padne i drugi put, model se izostavlja i navodi.

## 7. Glavni test
Sve veličine su razlike Full − S1 za istu sliku, model, grupu i kalibraciju: ℓ(t) je razlika nagiba, g(t) razlika GGN zakrivljenosti, a D razlika porasta gubitka na kraju zraka.
- lokalni GGN: P₀ = ℓ(0) + g(0)/2
- pravilo nagiba: m₁ = ℓ(1/2)
- dva nagiba: m₂ = [ℓ(1/4) + ℓ(3/4)]/2
- spoljni nagibi: m₃ = [8ℓ(1/8) + 11ℓ(1/2) + 8ℓ(7/8)]/27
- provera: odgovor m₁ se zadržava ako je |c| < |m₁|, gde je c = 4(m₂ − m₁)/3

Poredak je pogrešan ako se znak razlikuje od znaka D. Nula se računa kao greška.

**Primarno, po jedan test za qkv i mlp.** Za svaki model: udeo grešaka m₁ minus udeo grešaka P₀, preko svih slika i obe kalibracije. Tačan dvostrani test promene znaka za prosek po modelima, sa Holmovom korekcijom za broj grupa koje su prošle prvu fazu. Potvrđeno je ako su ispunjena sva tri uslova: korigovano p < 0,05, prosek ispod nule, i prosek ispod nule u svakoj kalibraciji posebno.

**Sporedno, posebno za svaku grupu.** Navode se svi ishodi, a tvrdnja se izvodi samo ako je primarni test te grupe potvrđen.
1. **Provera:** zadržano je bar dve trećine poređenja, a jednostrana gornja granica 95% za udeo pogrešnih među zadržanima je ispod 2%. To su iste granice kao u drugom i trećem zaključanom testu.
2. **Dva nagiba prema jednom:** isti test kao primarni, za m₂ − m₁, p < 0,05 i isti smer u obe kalibracije.
3. **Provera prema margini:** udeo pogrešnih među zadržanima manji je nego među istim brojem poređenja sa najvećim |m₁|. Ceo interval 95% je ispod nule.
4. **Spoljni nagibi:** isti test za m₃ − m₂, p < 0,05 i isti smer u obe kalibracije.

**Očekivani obrasci**, za svaku grupu, svaki se prijavljuje kao ispunjen ili ne. U zagradi je koliko puta je važio za pozicione parametre istih 12 modela.
1. m₁ greši ređe od lokalnog GGN-a na bar 10 modela (11).
2. m₂ ne greši češće od m₁ na bar 10 modela (12).
3. m₁ greši ređe od boljeg od dva stalna odgovora na bar 10 modela (12).
4. Provera zadržava bar polovinu poređenja na bar 10 modela (11).

**Intervali:** 10.000 uzoraka po slikama, isti uzorci za sve modele, seme 20261226. Važe za ovih 12 modela. Uz njih se daju i intervali u kojima se uzorkuju i modeli.

**Obavezno uz glavni rezultat:** rezultat po modelu i po kalibraciji, bez BEiT-B i Swin V2-T, bez modela kojima pretraga nije ustaljena, bez poređenja kojima kontrola merenja nije prošla, bez po jednog modela, i provera sa ogradom (model kome ostaje manje od polovine poređenja odbija se ceo).

**Izuzeci:**
- Model kome S1 ili Full ne dostigne cilj izostavlja se iz te grupe i navodi. Ako u grupi nedostaje više od dva modela, grupa se ne tumači.
- Model kome Full nije ustaljen ostaje u glavnom zbiru.
- Nijedno poređenje se ne izbacuje zbog vrednosti rezultata.
- Analiza se pokreće jednom, na kompletnim zapisima.

## 8. Šta se upisuje posle prve faze
1. Koje grupe idu dalje, faktor ciljeva i broj koraka za svaku, i izlaz naredbe `gates`.
2. SHA-256 koda za FMLE, spiska E6 slika, težina i vektora S1 i Full za svih 12 modela.
3. Vreme drugog zaključavanja i vreme prve E6 slike.

## 9. Šta ishod znači za rad
| Ishod | U radu |
|---|---|
| Obe grupe potvrđene | Pravilo važi i za težine pažnje i MLP slojeva 12 modela. Rečenica ide u apstrakt, a ograničenje na pozicione parametre se menja |
| Jedna potvrđena | Tvrdnja se širi samo na nju. Druga se navodi u istoj rečenici |
| Nijedna | Tvrdnja ostaje na pozicionim parametrima, a neuspeh se navodi u ograničenjima i suplementu |
| Pravilo prolazi, provera ne | Pravilo se prenosi, a za proveru piše da ne dostiže granicu na težinama |
| Grupa stala u prvoj fazi | Navodi se u suplementu, sa razlogom |

## 10. Šanse, procenjene pre testa
Procena polazi od rezultata za pozicione parametre, jednom za svih 41 model, a jednom samo za ovih 12:
- Obe grupe prolaze primarni test sa više od 98% šanse ako je efekat kao do sada, 96 do 98% ako je upola manji i oko 80% ako je četiri puta manji.
- Kriterijum provere je rizičniji: 93 do 97% ako su greške kao do sada, a 60 do 68% ako su dvostruko češće.

## 11. Ulazne tabele
Primer obe tabele je u folderu `primer/` (vrednosti su samo za proveru formata).

**`cases.csv.gz`**, jedan red po modelu, grupi, kalibraciji, slici i zraku (za obe grupe 98.304 reda):
- `model`, `group` (qkv, mlp), `calibration` (layer, output), `image_id`, `ray` (S1, Full)
- `CE0 CE125 CE25 CE50 CE75 CE875 CE1`: gubitak te slike na t = 0, 1/8, 1/4, 1/2, 3/4, 7/8 i 1
- `L0 L125 L25 L50 L75 L875`: dCE/dt na istim položajima, za kalibrisan zrak (t = 1 je cela perturbacija)
- `G0 G125 G25 G50 G75 G875`: GGN zakrivljenost duž zraka
- `audit`: PASS ili FAIL gde je kontrola rađena, inače prazno

**`rays.csv`**, jedan red po modelu i grupi, kolone ovim redom:
- `model`, `group`, `factor` (1, 0.5 ili 0.25), `layers`, `dimension`, `weights_sha256`, `S1_sha256`, `Full_sha256`
- `clean_dev_ce`: srednji gubitak na A bez perturbacije; `R`: poluprečnik lopte
- `best_100`, `best_200`, `best_400`: srednji gubitak na A za najbolji početak posle toliko koraka, unutar lopte (`best_400` prazno ako nije rađeno); `second_100`: drugi najbolji početak
- `dev_S1_layer`, `dev_Full_layer`, `dev_S1_output`, `dev_Full_output`: srednji gubitak na A posle kalibracije
- `rho_S1_layer`, `rho_Full_layer`, `rho_S1_output`, `rho_Full_output`: dostignuti pomeraj na C
- `seconds`: vreme izrade zraka

Realni brojevi se upisuju bez zaokruživanja (Python `repr`).

## 12. Naredbe
```
python e5b_analysis.py check cases.csv.gz rays.csv             # samo format i sastav, ne prikazuje rezultat
python e5b_analysis.py gates cases.csv.gz rays.csv gates.json  # prva faza
python e5b_analysis.py test  cases.csv.gz rays.csv result.json # glavni test, jednom
```
`check` sme da se pokrene na FMLE-u kad god treba. Posle glavnog testa `test --rehearsal` na tabelama prve faze daje opisni rezultat za dva probna modela. Potrebni su numpy, pandas i scipy.

## 13. Izmene u odnosu na nacrt od 24. 12.
- **Donja granica porasta gubitka (0,01 CE) je ukinuta.** Na 17 od 41 ranijeg modela Full je bio ispod nje, a test je i tamo bio informativan.
- **Granice 10 i 90% su proširene na 5 i 95%.** Raniji opseg bi odbacio 16 od 126 dosadašnjih kombinacija, među njima dva sopstvena Swin-B modela na kojima je lokalni GGN grešio u 47 i 56% poređenja, a nagib u manje od 1%.
- **Uslov da drugi početak dostigne 95% prvog se samo zapisuje.** Test poredi dva zadata zraka i ne zavisi od toga da li je Full globalni maksimum. Tako je bilo i u E5-A.
- **Test slike su E6, a ne E5,** jer su E5 slike već otvorene u delu A.
- **Kriterijum provere je bez ograde po modelu,** kao u prethodna dva zaključana testa. Rezultat sa ogradom se daje uz njega.
- **Granica od 60 GPU sati nije uslov testa,** nego praktična odluka autora.
