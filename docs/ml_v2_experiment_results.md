# AFDA ML Experiment Results: V1 vs V2 & 4-Strategy Split Ablation (2009–2018)

Tài liệu lưu trữ kết quả thực nghiệm chính thức cho pipeline ML (`spark/jobs/03_model.py`) tại mốc **v2.0-ml-operational**.

---

## 1. ML V1 (Static Schedule) vs ML V2 (Operational 2–4h Lag)

- **Train:** `2016–2017` (`11,117,555` rows `delay15` / `11,266,109` rows `severe`; balanced downsample: `1,669,151` / `1,691,526` rows).
- **Test:** `2018` (`2,476,831` rows `delay15` / `2,517,567` rows `severe`).

| Target | Version | Best Model | Dim | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Train Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `delay15` | V1 Baseline (`exports/models/v1_baseline/`) | Random Forest | `68` | `0.6401` | `0.2854` | `0.5887` | `0.2605` | `0.6248` | `0.3677` | `46.74s` |
| `delay15` | **V2 Operational (`exports/models/`)** | **Logistic Regression** | **`84`** | **`0.7114`** | **`0.4170`** | **`0.6829`** | **`0.3250`** | `0.6099` | **`0.4241`** | **`28.33s`** |
| `severe` | V1 Baseline (`exports/models/v1_baseline/`) | Random Forest | `68` | `0.6611` | `0.1407` | `0.6221` | `0.1210` | `0.6085` | `0.2019` | `47.21s` |
| `severe` | **V2 Operational (`exports/models/`)** | **Logistic Regression** | **`84`** | **`0.7645`** | **`0.3272`** | **`0.7552`** | **`0.1860`** | **`0.6267`** | **`0.2869`** | **`28.04s`** |

### Threshold Sweep & Top GBT Features (ML V2)
- `delay15` LR confusion (`@0.50`): `tp=289,173`, `fp=600,480`, `tn=1,402,220`, `fn=184,958`. Sweep: `@0.40` (R `0.7913`, P `0.2606`, F1 `0.3921`) → `@0.55` (R `0.5191`, P `0.3622`, F1 `0.4267`) → `@0.60` (R `0.4354`, P `0.4024`, F1 `0.4182`).
- `severe` LR confusion (`@0.50`): `tp=123,937`, `fp=542,371`, `tn=1,777,433`, `fn=73,826`. Sweep: `@0.40` (R `0.7694`, P `0.1378`, F1 `0.2338`) → `@0.60` (R `0.4992`, P `0.2467`, F1 `0.3302`).
- Top GBT importances (`delay15`): `carrier_lag_delay_rate_2_4h` (`0.21173`), `dest_lag_arr_delay_rate_2_4h` (`0.12307`), `origin_lag_avg_dep_delay_2_4h` (`0.07335`).
- Top GBT importances (`severe`): `origin_lag_severe_rate_2_4h` (`0.16627`), `carrier_lag_delay_rate_2_4h` (`0.13937`), `dest_lag_arr_delay_rate_2_4h` (`0.12055`), `carrier_lag_cancel_rate_2_4h` (`0.10725`).

---

## 2. 10-Year Structural & Concept Drift Findings (`61.56M` rows, `2009–2018`)

- **Dead / merged carriers (`CO, FL, NW, US, XE`):** accounted for `23.64%` (2009), `19.85%` (2010), `21.63%` (2011), `10.21%` (2012), `9.21%` (2013), `8.49%` (2014), `3.41%` (2015), `0.0%` (`2016–2018`).
- **2018 BTS threshold change (`1% → 0.5%`):** flights jumped `5,674,621 → 7,213,446` (`+27.1%`), carriers `12 → 18`, routes `4,780 → 6,365`; `20.07%` of 2018 flights come from 6 carriers absent in `2016–2017` (`9E, MQ, OH, YV` present in `2009–2015`; `G4, YX` brand new in `2018`).
- **Route delay15 drift vs `2018`:** `2017` (`r=0.7580`, `MAE=3.087 pp`), `2016` (`r=0.6804`, `MAE=3.504 pp`), `2014` (`r=0.6225`, `MAE=5.034 pp`), `2009` (`r=0.4060`, `MAE=4.853 pp`).

---

## 3. Controlled 4-Strategy Window-Split Ablation (`Test 2018`, ML V2 LR)

All 4 strategies were evaluated on the **exact same 2018 test sample** (`1,769,647` rows `delay15` / `1,798,751` rows `severe`):

| Strategy | Train Years | Pre-Sample Rows (`delay15` / `severe`) | ROC-AUC (`d15` / `sev`) | PR-AUC (`d15` / `sev`) | Recall (`d15` / `sev`) | Precision (`d15` / `sev`) | F1 (`d15` / `sev`) | Runtime (`d15` / `sev`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2yr` (Adopted)** | `2016–2017` | `11.12M` / `11.27M` | `0.7117` / `0.7642` | `0.4175` / `0.3273` | **`0.6095`** / **`0.6261`** | `0.3253` / `0.1859` | `0.4242` / `0.2867` | **`104.41s` / `87.73s`** |
| **`5yr`** | `2013–2017` | `28.77M` / `29.23M` | **`0.7126`** / `0.7663` | `0.4193` / `0.3309` | `0.5820` / `0.6071` | **`0.3380`** / **`0.1949`** | **`0.4276`** / **`0.2951`** | `114.61s` / `153.60s` |
| **`8:1:1` (Val `2017`)** | `2009–2016` | `47.78M` / `48.55M` | `0.7110` / `0.7662` | `0.4179` / `0.3308` | `0.5945` / `0.6134` | `0.3316` / `0.1932` | `0.4258` / `0.2938` | `182.61s` / `180.12s` |
| **`9:1` (Full Hist)** | `2009–2017` | `53.36M` / `54.22M` | `0.7123` / **`0.7675`** | **`0.4194`** / **`0.3321`** | `0.5985` / `0.6194` | `0.3314` / `0.1918` | `0.4266` / `0.2929` | `172.04s` / `190.26s` |

*(Validation `2017` on `8:1:1`: `delay15` ROC `0.7241` / PR `0.4215`; `severe` ROC `0.7751` / PR `0.3294`.)*

**Takeaway:** Scaling training data `4.8x` (`11.1M → 53.4M` rows) improves ROC-AUC by only `+0.06 pp` (`delay15`) and `+0.33 pp` (`severe`) while nearly doubling runtime and slightly lowering Recall. Because the dataset lacks exogenous weather (METAR) and ATC/aircraft-rotation feeds, **rolling 2-year training (`2016–2017 → 2018`)** is retained for production inference while the full `61.56M`-row `2009–2018` dataset drives HDFS storage, Spark ETL, analytics, and drift verification.
