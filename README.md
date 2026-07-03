# ROGII Wellbore Geology Prediction

> Kaggle Competition | [Competition Link](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction)

---

## Problem Statement

Roughly 10,000 horizontal wells are drilled worldwide every year. Steering a drill
bit through underground rock layers requires expert geological interpretation — a
process that is slow, expensive, and inconsistent.

This project builds a machine learning pipeline that predicts **TVT (True Vertical
Thickness)** along horizontal wellbores from real-time sensor data, automating the
geosteering process.

**TVT** tells us exactly which rock layer the drill bit is in at every foot of the
well. Predicting it accurately means the drill stays in the optimal zone, reducing
waste and improving energy recovery.

**Metric:** RMSE on TVT predictions (lower is better)

---

## Project Structure

```
ROGII - Wellbore Geology Prediction/
├── data/
│   ├── raw/
│   │   ├── train/          ← competition train wells (not tracked by git)
│   │   ├── test/           ← competition test wells (not tracked by git)
│   │   └── sample_submission.csv
│   └── processed/          ← engineered features as parquet (not tracked)
├── notebooks/
│   ├── 01_eda.ipynb                  ← Exploratory Data Analysis
│   ├── 02_feature_engineering.ipynb  ← Feature pipeline + validation
│   └── 03_modelling.ipynb            ← Training, OOF analysis, submission
├── src/
│   ├── __init__.py          ← Package exports
│   ├── data_loader.py       ← Raw CSV loading + PS detection
│   ├── features.py          ← Feature engineering (86 features)
│   ├── model.py             ← LightGBM training + inference
│   └── postprocess.py       ← Physical constraint enforcement
├── models/                  ← Saved fold models (not tracked by git)
├── outputs/
│   └── submissions/         ← Versioned submission files
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Domain Knowledge

### Key Terms

| Term | Meaning |
|------|---------|
| **MD** | Measured Depth — feet along the actual drill path |
| **GR** | Gamma Ray — low = sandstone (good zone), high = shale (bad zone) |
| **TVT** | True Vertical Thickness — the drill's position in the geological stack |
| **TVT_input** | Geologist's known TVT interpretation, available only before the Prediction Start |
| **PS** | Prediction Start — where `TVT_input` goes NaN and our model takes over |
| **Typewell** | A nearby vertical reference well showing the geological sequence |

### Core Insight

When Gamma Ray readings from the horizontal well are plotted against the TVT axis,
they match the typewell GR almost exactly. This means predicting TVT reduces to:

> *"At each depth point, find where in the typewell GR this GR signature best fits — that typewell depth is the TVT."*

This is the automated version of what a geologist does manually with their eyes.

---

## Pipeline Architecture

```
Raw CSV Files (train/ and test/)
↓
src/data_loader.py
  - Pair horizontal well + typewell per well
  - Detect Prediction Start (PS) from TVT_input going NaN
  - Tag each row: is_pred = True/False
  - reset_index(drop=True) after concat to guarantee a globally
    unique row index (previously each well's index restarted at 0,
    which silently corrupted downstream .loc-based lookups)
↓
src/features.py  [86 features, per-well isolation]
  - GR imputation (forward-fill + gr_was_null flag)
  - GR rolling stats (5 window sizes: 5, 15, 30, 50, 100 ft)
  - GR derivatives (diff1, diff5, diff20)
  - GR lag/lead context (lags: 1,2,5,10,20,50,100 ft)
  - Typewell sliding-window correlation (windows: 10, 25, 50 ft)
  - TVT continuity features (dip slope, linear projection, anchor)
  - 3D trajectory features (MD, XYZ derivatives, azimuth, DLS proxy)
  - reset_index(drop=True) after per-well concat (same fix as above)
↓
src/model.py
  - Memory-efficient parquet loading (columnar read, cast to float32)
  - GroupKFold CV (n_splits=3, grouped by well_id)
  - LightGBM ensemble, tuned for generalization (see Results)
  - OOF predictions for honest performance estimation
↓
src/postprocess.py
  - Gap correction at PS handoff (linear decay over 50 rows)
  - Savitzky-Golay smoothing (window=31, polyorder=2)
↓
submission.csv  (14,151 predictions)
```

---

## Results

### Baseline Submission (v1)

| Metric | Value |
|--------|-------|
| CV Strategy | GroupKFold (n_splits=3, grouped by well_id) |
| Feature columns | 86 |
| Training wells | 773 |
| Global OOF RMSE | 28.85 ft |
| Leaderboard RMSE | 946.31 ft |
| Leaderboard Position | 4117 / ~4200 |

> ⚠️ **Known issue under investigation:** the large gap between OOF RMSE (28.85 ft)
> and leaderboard RMSE (946.31 ft) indicates a train/test mismatch beyond normal
> generalization error. Suspected causes include an overly flexible model
> (`num_leaves=127`, light regularization) memorizing well-specific patterns, and
> a row-index bug in the loading pipeline that could have silently misaligned
> predictions during earlier inference runs. Both are being addressed in v2 — see
> Roadmap below.

### Key Findings from EDA

| Finding | Impact |
|---------|--------|
| TVT steps < 0.1 ft between consecutive rows | Justifies Savitzky-Golay smoothing |
| GR nulls cluster after PS (up to 47%) | Forward-fill imputation is physically correct |
| Typewell GR matches horizontal GR on TVT axis | Sliding-window correlation is valid |
| TVT slope (dip) is stable before PS | `tvt_slope_10` and `tvt_linear_proj` are strong features |
| Formation top columns absent from train wells | Excluded from model to prevent train/test mismatch |

### Feature Importance (Top 5, by average LightGBM gain)

| Feature | Description |
|---------|-------------|
| `last_known_tvt` | TVT value at PS-1 — the geological anchor |
| `tvt_linear_proj` | Linear dip extrapolation from PS |
| `Z` | Vertical depth coordinate |
| `MD` | Measured depth along the well |
| `tw_tvt_match_25` | Typewell correlation match at 25 ft window |

### Diagnostics

- **Train vs. validation RMSE gap (v1):** train ~3-5 ft vs. validation ~26-31 ft
  across folds — a strong signal of overfitting, addressed via regularization in v2.
- **Per-well OOF RMSE spread (v1):** ranged from 4.25 ft (best well) to 187.45 ft
  (worst well) across 773 wells, median 19.15 ft — a small number of wells are
  disproportionately hard to predict and are being investigated individually.

---

## How to Run Locally

### 1. Clone and set up environment

```bash
git clone https://github.com/Emakporpaul/ROGII---Wellbore-Geology-Prediction.git
cd "ROGII---Wellbore-Geology-Prediction"

python -m venv .venv
# Windows:
.venv\Scripts\Activate.ps1
# Mac/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Download competition data

Download from [Kaggle](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/data)
and place in:

```
data/raw/train/     ← all train well CSV files
data/raw/test/      ← all test well CSV files
data/raw/sample_submission.csv
```

### 3. Run the notebooks in order

```
notebooks/01_eda.ipynb                 ← understand the data
notebooks/02_feature_engineering.ipynb ← build features, save parquet
notebooks/03_modelling.ipynb           ← train, evaluate, submit
```

> Feature engineering on 773 train wells takes ~3 hours locally.
> The processed parquet files are not tracked by git due to size (2 GB).
>
> Running on a memory-constrained machine (< 8 GB available RAM)? Close other
> memory-heavy applications (browsers, IDE extensions) before running Cell 3 of
> `03_modelling.ipynb` — loading the full 5M-row train set requires several GB
> of free, contiguous RAM.

---

## What the Top Leaderboard Teams Are Doing

Top scores of ~5 ft RMSE suggest the following approach which we are
implementing next:

1. **Direct geometric TVT derivation** from formation top columns:
   ```
   TVT = typewell_TVT_at_formation_top - (Z_drill - Z_formation_top)
   ```
   This gives sub-0.2 ft RMSE from geometry alone — no GR correlation needed.

2. **Typewell Geology column** — maps named formation tops (ANCC, EGFDU etc.)
   to their exact TVT depths in the reference well.

3. **Ensemble of tree models** — LightGBM + XGBoost + CatBoost blended
   with optimally weighted averaging.

---

## Improvement Roadmap

| Priority | Action | Status | Expected Impact |
|----------|--------|--------|----------------|
| High | Fix duplicate row-index bug in `data_loader.py` / `features.py` (silent misalignment risk) | Fixed | Correctness — prevents silently wrong predictions |
| High | Tune LightGBM regularization (`num_leaves` 127→31, `min_child_samples` 20→100, stronger L1/L2) | Applied, results pending | Reduce train/val overfitting gap |
| High | Investigate worst-performing wells (per-well OOF RMSE outliers) | Pending | Understand ~187 ft error cases |
| High | Restore formation top features (ANCC→BUDA geometric derivation) | Pending | 946 → ~10 ft (est.) |
| High | Add XGBoost + CatBoost ensemble with optimal blend weights | Pending | -20% RMSE (est.) |
| Medium | Increase GroupKFold to n_splits=5 | Pending | More stable CV |
| Medium | Hyperparameter tuning with Optuna | Pending | -10% RMSE (est.) |
| Low | Remove zero-importance features | Not needed — all 86 features currently contribute | — |

---

## Author

**Paul Emakpor**
- GitHub: [@Emakporpaul](https://github.com/Emakporpaul)
- Hugging Face: [Emakporpaul](https://huggingface.co/Emakporpaul)
- LinkedIn: [Paul Emakpor](https://linkedin.com/in/paul-emakpor)

---

## License

This project is for educational and competition purposes.
Competition data is owned by ROGII and Kaggle — see
[competition rules](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/rules).