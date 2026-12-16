# ⚽ Mennyit ér egy lövés? – xG modell nulláról

Várható gól (expected goals, xG) modell **41 052 lövés** alapján, [StatsBomb Open Data](https://github.com/statsbomb/open-data) felhasználásával.

![xG térkép](images/xg_heatmap.png)

## Kérdések
1. Milyen valószínűséggel lesz gól egy adott lövésből?
2. Mely tényezők számítanak a legtöbbet?
3. Kik lőttek a helyzeteik alapján vártnál több gólt?

## Adat és módszer
- **Tanítás:** a top 5 európai liga 2015/16-os adatai (38 318 lövés)
- **Teszt:** 2022-es VB és 2024-es Eb (2 734 lövés), vagyis későbbi, a tanításban nem szereplő tornák
- **Kihagyva:** büntetők és szétlövés
- **Jellemzők:** távolság, lövőszög, fejes, kapásból, nyomás alatt, szabadrúgás, kontra, védők a lövés útjában, kapus távolsága a kaputól
- **Modellek:** logisztikus regresszió és gradient boosting, konstans becsléssel és a StatsBomb saját xG-jével összevetve

## Eredmények

| Modell | Log loss ↓ | Brier ↓ | ROC AUC ↑ |
|---|---|---|---|
| StatsBomb xG (referencia) | 0,247 | 0,069 | 0,804 |
| **Gradient boosting** | **0,256** | **0,072** | **0,783** |
| Logisztikus regresszió | 0,259 | 0,073 | 0,782 |
| Konstans (átlag) | 0,306 | 0,083 | 0,500 |

- Kilenc egyszerű jellemzővel a modell megközelíti az iparági referenciát.
- A gradient boosting alig jobb a logisztikus regressziónál: a jellemzők megválasztása valószínűleg többet számít, mint a modell bonyolultsága.
- A legfontosabb tényező a lövőszög és a távolság.

![Kalibráció](images/calibration.png)
![Jellemzők fontossága](images/feature_importance.png)

## Befejezők (2015/16)
![Top befejezők](images/top_finishers.png)

Suárez 37 (nem büntetőből szerzett) gólt lőtt 24,1 xG-ből.

![Lövéstérkép](images/shot_map.png)

## Futtatás
```bash
pip install -r requirements.txt
python src/model.py
```
Az első futás letölti az 1666 meccs eseményadatait (több GB forgalom, néhány perc), utána a `data/shots.csv` gyorsítótárból dolgozik.

```
src/data.py    letöltés és jellemzők
src/model.py   tanítás, kiértékelés, ábrák
src/pitch.py   pályarajz
```

## Korlátok és továbbfejlesztés
- A gól − xG egyetlen szezonra zajos, önmagában nem bizonyít tartós befejezőképességet.
- A tanítás klubfutball, a teszt válogatott tornák: a két közeg eltérhet.
- A permutációs fontosság az összefüggő jellemzőknél (szög, távolság) óvatosan értelmezendő.
- Ötletek: passztípus mint jellemző, hiperparaméter-hangolás, több szezon, Streamlit app.

---
Adatforrás: **StatsBomb Open Data**.
