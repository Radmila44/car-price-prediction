# Predikcija cijene polovnih automobila 

## 1. Opis projekta
Ovaj projekat predstavlja kompletan **end-to-end Machine Learning regresioni tok (pipeline)** za predviđanje tržišne cijene polovnih automobila u američkim dolarima (`priceUSD`) na osnovu njihovih tehničkih karakteristika, starosti, pređene kilometraže, stanja i tržišnog segmenta.

Projekat obuhvata sve faze rada na podacima:
1. Eksplorativnu analizu podataka (EDA)
2. Čišćenje i standardizaciju podataka (`data_cleaning.py`)
3. Inženjering karakteristika (`feature_engineering.py`)
4. Pretprocesiranje podataka pomoću `ColumnTransformer`-a (`data_preprocessing.py`)
5. Treniranje i evaluaciju početnog modela (`model_training.py`, `model_evaluation.py`)
6. Uporednu analizu više regresionih algoritama i izbor finalnog modela (`model_comparison.py`)

---

## 2. Skup podataka (`cars.csv`)
Koristi se skup podataka sa oglasima polovnih automobila (`data/cars.csv`), koji u sirovom obliku sadrži **56.244 zapisa** i **12 kolona**:
- **Ciljna promjenljiva:** `priceUSD` (cijena vozila u USD, raspon od 48 USD do 235.235 USD)
- **Numeričke kolone:** `year` (1910–2019), `mileage(kilometers)`, `volume(cm3)`
- **Kategorijske kolone:** `make` (96 marki), `model` (1.034 modela), `condition` (`with mileage`, `with damage`, `for parts`), `fuel_type` (`petrol`, `diesel`, `electrocar`), `color`, `transmission`, `drive_unit`, `segment`

### Ključni koraci pripreme podataka:
- **Čišćenje (`src/data_cleaning.py`):**
  - Standardizovani nazivi kolona (`mileage_km`, `volume_cm3`) i tekstualne vrijednosti; uklonjeno **87 potpunih duplikata** (ostalo **56.157 jedinstvenih vozila**).
  - Zadržana su vozila svih stanja (`with mileage`, `with damage`, `for parts`) jer realno učestvuju na tržištu, a `condition` nosi snažan cjenovni signal.
  - Nedostajuće vrijednosti u `segment` i `drive_unit` popunjene su mapiranjem po `(make, model)` (gdje 100% modela ima jedinstven segment), a preostale označene sa `"unknown"`.
  - Za električna vozila (`electrocar`) postavljeno je `volume_cm3 = 0`, ispravljene su greške dodate nule (`> 8.000 cm³` podijeljeno sa 10), a nerealno male zapremine (`< 600 cm³`) imputirane su medijanom modela.
  - Kilometraže unesene u hiljadama (`1–999 km` kod vozila starijih od 2018.) pomnožene su sa `1.000`, dok su nule i ekstremne vrijednosti (`> 1.000.000 km`) imputirane medijanom po kombinaciji `(year, segment)` uz rezervnu procjenu od `9.000 km` godišnje.
- **Inženjering karakteristika (`src/feature_engineering.py`):**
  - Kreirane su nove karakteristike: starost vozila (`car_age`), prosječna godišnja kilometraža (`km_per_year`), namjenska kategorija vozila (`vehicle_category`: `oldtimer`, `sport`, `luxury_business`, `family_suv`, `city_compact`), relativna kilometraža u odnosu na medijan segmenta i godišta (`mileage_ratio_to_segment`), te binarni pokazatelji `is_electric` i `is_awd`.
- **Pretprocesiranje (`src/data_preprocessing.py`):**
  - Numeričke kolone obrađene su pomoću `SimpleImputer(strategy="median")` i `StandardScaler()`.
  - Nominalne kategorijske kolone kodirane su pomoću `OneHotEncoder(handle_unknown="ignore")`.
  - Ordinalna kolona `condition` kodirana je pomoću `OrdinalEncoder` sa prirodnim redoslijedom: `["for parts", "with damage", "with mileage"]`.

---

## 3. Struktura projekta

```text
├── data/
│ ├── cars.csv # Sirovi skup podataka
│ ├── cars_cleaned.csv # Očišćeni podaci
│ └── cars_features.csv # Podaci sa izvedenim karakteristikama
├── models/
│ └── car_price_model.joblib
├── notebooks/
│ └── 01_eda_cars.ipynb # Eksplorativna analiza podataka (EDA)
├── src/
│ ├── data_cleaning.py # Pipeline za čišćenje podataka
│ ├── feature_engineering.py # Kreiranje novih karakteristika
│ ├── data_preprocessing.py # ColumnTransformer za pripremu ulaza
│ ├── model_training.py # Treniranje početnog modela
│ ├── model_evaluation.py # Evaluacija i analiza grešaka
│ └── model_comparison.py # Uporedna evaluacija više modela
├── requirements.txt
└── README.md
```

---

## 4. Kako pokrenuti projekat

1. **Instalacija potrebnih biblioteka:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Pokretanje skripti redom iz korenog foldera projekta:**
   ```bash
   # 1. Čišćenje sirovih podataka
   python src/data_cleaning.py

   # 2. Kreiranje novih karakteristika
   python src/feature_engineering.py

   # 3. Treniranje početnog modela (Linear Regression)
   python src/model_training.py

   # 4. Evaluacija početnog modela i analiza grešaka
   python src/model_evaluation.py

   # 5. Uporedna evaluacija svih regresionih modela
   python src/model_comparison.py
   ```

---

## 5. Testirani modeli i rezultati

Svi modeli su trenirani i testirani pod identičnim uslovima (`train_test_split` sa `test_size=0.2`, `random_state=42`) koristeći isti pipeline za pretprocesiranje i evaluirani pomoću metrika **MAE**, **RMSE** i **R²**:

| Model | MAE (USD) | RMSE (USD) | R² | Vrijeme treninga (s) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **1068.17** | **2785.59** | **0.8844** | 87.1 |
| Hist Gradient Boosting | 1201.66 | 2908.73 | 0.8739 | 29.9 |
| Decision Tree | 1366.39 | 3396.78 | 0.8281 | 7.1 |
| Gradient Boosting | 1545.57 | 2998.39 | 0.8661 | 341.8 |
| Linear Regression | 2058.67 | 4216.77 | 0.7351 | 7.2 |

---

## 6. Izbor finalnog modela i obrazloženje

Za finalni model izabran je **`Random Forest Regressor`**, iz sljedećih razloga:

1. **Najmanja prosječna greška (MAE = 1.068,17 USD):** U poređenju sa početnom linearnom regresijom (`MAE = 2.058,67 USD`), Random Forest smanjuje prosječnu grešku procjene cijene za gotovo **50%** (oko 990 USD po vozilu).
2. **Najbolja kontrola velikih promašaja (RMSE = 2.785,59 USD):** Za razliku od linearne regresije koja pravi velike greške na luksuznim i rijetkim vozilima (i povremeno predviđa negativne cijene za jeftina vozila), Random Forest uspješno hvata nelinearne odnose između starosti, kilometraže, marke/modela i segmenta vozila.
3. **Najviši koeficijent determinacije (R² = 0.8844):** Model objašnjava **88,44% varijacije** u cijenama polovnih automobila na neviđenim test podacima, čime nadmašuje pojedinačno stablo odlučivanja (`0.8281`) i metode gradijentnog pojačavanja (`0.8739` i `0.8661`).
4. **Dobar balans preciznosti i brzine izvršavanja:** Sa vremenom treninga od **87,1 s** (uz paralelno izvršavanje `n_jobs=-1`), znatno je brži od klasičnog `Gradient Boosting`-a (`341,8 s`), dok je `Hist Gradient Boosting` (`29,9 s`, `R² = 0.8739`) odlična brza alternativa za okruženja sa ograničenim resursima.

---

## 7. Analiza konkretne predikcije i tumačenje odstupanja

Kako bismo provjerili ponašanje finalnog **Random Forest** modela u praksi, testirali smo ga na konkretnom primjeru iz zadatka:
- **Vozilo:** Volkswagen Golf, 2014. godište, 1.6 dizel (`1.600 cm³`), manuelni mjenjač, prednji pogon, crna boja, `180.000 km`, stanje `with mileage`.
- **Predviđena cijena modela:** **12.724,22 USD** (u poređenju sa ilustrativnom referentnom cijenom od `9.990 USD` iz opisa zadatka).

### Zašto dolazi do ove razlike u odnosu na `9.990 USD`?
1. **Poređenje sa stvarnim oglasima iste marke i modela u datasetu:** Direktnim uvidom u zapise za **Volkswagen Golf (2014. godište)** unutar samog skupa podataka `cars.csv`, potvrđeno je da se stvarne oglasne cijene ovih vozila kreću u rasponu od **10.100 USD do 14.260 USD** (pri čemu slični `1.6 diesel` modeli sa `160.000 – 190.000 km` koštaju između **10.777 USD i 14.260 USD**). To pokazuje da model nije napravio nasumičnu grešku, već je dao **realističnu procjenu (12.724,22 USD) u skladu sa stvarnom raspodjelom cijena podataka na kojima je treniran**.
2. **Nedostajući tržišni faktori u tabeli:** Cijena konkretnog automobila na oglasima u praksi zavisi i od informacija koje nisu obuhvaćene ulaznim kolonama (paket dodatne opreme, nivo očuvanosti enterijera i limarije, servisna istorija, broj prethodnih vlasnika ili hitnost prodaje).
3. **Zaključak:** Ovakva provjera potvrđuje da model pouzdano uči odnose iz dostupnih podataka (`R² = 0.8844`, `MAE = 1.068,17 USD`), dok razlike u odnosu na pojedinačne referentne cijene proizilaze iz specifičnosti samog skupa podataka i karakteristika vozila koje nisu zabilježene u tabeli.
