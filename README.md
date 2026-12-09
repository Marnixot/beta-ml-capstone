# Estimating stock market betas via machine learning: replication

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Marnixot/beta-ml-capstone/blob/main/capstone.ipynb)

Capstone project, AI for Finance (IE Master in Finance), Marnix Otto.
Replication of Drobetz, Hollstein, Otto & Prokopczuk (2025), "Estimating Stock Market Betas via Machine Learning",
*JFQA* 60(3), on US stocks, with an out-of-sample extension to 2020–2024 (after the paper's sample).

## How to reproduce the results
Open **`capstone.ipynb`** in Google Colab (the "Open in Colab" link) and choose **Runtime → Run all**.
The notebook downloads this repository by itself.

**Data.** The raw data come from WRDS (CRSP CIZ and Compustat) under a licence that does not allow publishing them,
so `data/` is not in this repository. The notebook has three options (`DATA` setting):
- `none` (default): shows every saved table and figure of the report (stored in `results/`). Works for anyone and recomputes nothing.
- `drive`: set by hand; recomputes the results from the author's private data folder on Google Drive (available on request for grading).
- `wrds`: downloads all data with your own WRDS login (`scripts/01_data.py`), then runs the whole pipeline.

With data available, `MODE` sets how much is recomputed:

| MODE | What it recomputes | Colab time (approx.) |
|---|---|---|
| `instant` | Accuracy tables and DM tests from the saved forecasts; redraws all figures | ~2 min |
| `quick` (default) | + look-ahead tests + full portfolio analysis | ~10–15 min |
| `rebuild` | + feature panel from the raw data | ~20–30 min |
| `full` | + retraining all models (45 test years) and variable importance | 10+ hours |

## Folder layout
```
capstone.ipynb            the reproducible notebook (final deliverable)
scripts/
  00_check_access.py      WRDS access and table inventory (needs a WRDS login)
  01_data.py              downloads raw data from WRDS (needs a WRDS login)
  02_features.py          target beta, benchmark betas and predictors -> data/processed/panel.parquet
  03_models.py            rolling training of LM, ELANET, RF, GBRT, NN1 -> data/predictions/
  04_evaluate.py          VW-MSE tables, Diebold-Mariano tests, figures 1-2
  05_portfolios.py        hedging, market-neutral anomalies, minimum-variance portfolios, costs
  06_interpret.py         variable importance and SHAP
tests/test_no_lookahead.py  automated checks that no feature uses future data
ref_data/Siccodes48.txt     Fama-French 48-industry definitions (Ken French's website)
data/ (not in this repository: WRDS licence)
  raw/                    WRDS downloads (parquet)
  processed/              stock-month panel
  predictions/            out-of-sample forecasts per model and test year (official results)
  predictions_v1_noclip/  first-run forecasts before the input-clipping fix (see deviations, item 18)
results/importance/       variable importance per model and test year
results/tables, results/figures   every table and figure in the report
docs/deviations.md        every difference from the paper, with the reason
docs/data_inventory.md    data sources, filters and sample sizes
docs/hyperparameters.csv  chosen hyperparameters per model and test year
docs/ai_log.md            disclosure of AI tool use
```

## Running outside Colab
Python 3.11 with the packages in `requirements.txt` (exact versions in `requirements-lock.txt`):
```bash
python -m venv .venv && .venv/bin/pip install -r requirements-lock.txt
.venv/bin/python scripts/02_features.py
./run_models.sh          # step 3 (Mac launcher; sets the LightGBM library path)
.venv/bin/python scripts/04_evaluate.py
.venv/bin/python scripts/05_portfolios.py
./run_interpret.sh       # step 6
```
Steps 0–1 need a WRDS account. The login is read from `~/.pgpass`; no credentials are stored in the code.
