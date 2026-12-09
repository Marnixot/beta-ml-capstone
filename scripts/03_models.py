"""
03_models.py  -  Step 3: train the ML models and forecast beta, year by year.

Rolling scheme, refit every year (example: test year 2000)
  train      : forecast months in 1989-1997 (9 years)
  validation : forecast months in 1998 -> pick the hyperparameters with the
               lowest value-weighted MSE (VW-MSE) in this year
  gap        : 1999 is skipped: its targets run into 2000 (the test year)
  final fit  : chosen hyperparameters, refit on train + validation (1989-1998);
               all those targets were known by the end of 1999
  test       : forecast every month of 2000 with that model
The test year is never used for tuning or fitting.

Models: LM, ELANET, RF, GBRT (LightGBM), NN1. Seed 42 everywhere.

Usage (from the project folder; use run_models.sh for the full overnight run,
because LightGBM needs an environment variable set before Python starts):
  ./run_models.sh                         # all models, test years 1980-2024
  ./run_models.sh --years 2000 2000       # one test year (timing test)
  ./run_models.sh --models LM,ELANET      # only some models

Output (resumable: a model-year that is already saved is skipped):
  data/predictions/<MODEL>/<YEAR>.parquet   forecasts for every stock-month
  docs/hyperparameters.csv                  chosen settings, validation error, time
"""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.neural_network import MLPRegressor

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "processed" / "panel.parquet"
PRED_DIR = ROOT / "data" / "predictions"
HP_LOG = ROOT / "docs" / "hyperparameters.csv"

FIRST_DATA_YEAR = 1970
TRAIN_YEARS = 9
TARGET_CLIP = (0.005, 0.995)   # clip extreme target betas, training data only
# Historical betas as model inputs: True = their actual values (winsorized each
# month at 0.5/99.5), False = cross-sectional ranks in [-1, 1] like the other
# characteristics. Actual values keep the level of beta (e.g. all betas rising
# in a crisis), which ranks throw away. See docs/deviations.md.
RAW_BETAS = True
CLIP_INPUTS = True     # False only with --no-clip (first-run specification, deviation 18)
BETA_COLS = ["OLS_3M_D", "OLS_1Y_D", "OLS_5Y_M"]

# Hyperparameter grids, tried on the validation year.
GRIDS = {
    "LM": [{}],                                               # nothing to tune
    "ELANET": [{"alpha": a, "l1_ratio": l}                    # 12 settings
               for a, l in itertools.product([1e-4, 1e-3, 1e-2, 1e-1], [0.1, 0.5, 0.9])],
    "RF": [{"max_depth": d, "max_features": f}                # 6 settings
           for d, f in itertools.product([6, 10, 15], [0.33, 0.66])],
    "GBRT": [{"num_leaves": n} for n in [7, 15, 31]],         # 3 settings + early stopping
    "NN1": [{"alpha": a, "learning_rate_init": lr}            # 6 settings
            for a, lr in itertools.product([1e-5, 1e-4, 1e-3], [1e-3, 1e-2])],
}


def make_model(name, hp, n_trees=None):
    """Create an (untrained) model with hyperparameters hp."""
    if name == "LM":
        return LinearRegression()
    if name == "ELANET":
        return ElasticNet(alpha=hp["alpha"], l1_ratio=hp["l1_ratio"], max_iter=5000, random_state=SEED)
    if name == "RF":
        # 300 trees; each tree sees a random 20% of the rows and needs at least
        # 100 stock-months per leaf, which keeps the trees from memorising noise
        return RandomForestRegressor(n_estimators=300, max_depth=hp["max_depth"],
                                     max_features=hp["max_features"], min_samples_leaf=100,
                                     max_samples=0.2, n_jobs=-1, random_state=SEED)
    if name == "GBRT":
        import lightgbm as lgb   # imported here: needs DYLD_LIBRARY_PATH (run_models.sh)
        return lgb.LGBMRegressor(learning_rate=0.05, n_estimators=n_trees or 2000,
                                 num_leaves=hp["num_leaves"], min_child_samples=100,
                                 subsample=0.5, subsample_freq=1, colsample_bytree=0.5,
                                 random_state=SEED, n_jobs=-1, verbose=-1)
    if name == "NN1":
        # one hidden layer with 32 neurons (ReLU), Adam optimiser; it stops when
        # the error on a random 10% of the training data stops improving
        return MLPRegressor(hidden_layer_sizes=(32,), alpha=hp["alpha"],
                            learning_rate_init=hp["learning_rate_init"], batch_size=1024,
                            max_iter=100, early_stopping=True, n_iter_no_change=5,
                            random_state=SEED)
    raise ValueError(name)


def vw_mse(df, pred):
    """Value-weighted MSE per month, averaged over months (the paper's measure)."""
    w = df["MCAP"] / df.groupby("mi")["MCAP"].transform("sum")
    return float(((df["BETA_FWD"] - pred) ** 2 * w).groupby(df["mi"]).sum().mean())


def load_panel():
    """Read the panel and build the model inputs X."""
    p = pd.read_parquet(PANEL)
    p["year"] = p["date"].dt.year
    rank_cols = [c for c in p.columns if c.startswith("r_")]
    if RAW_BETAS:
        rank_cols = [c for c in rank_cols if c[2:] not in BETA_COLS]
        for c in BETA_COLS:   # winsorize each month, using that month's values only
            q = p.groupby("mi")[c].quantile([0.005, 0.995]).unstack()
            w = p[c].clip(p["mi"].map(q[0.005]), p["mi"].map(q[0.995]))
            p["w_" + c] = w.fillna(w.groupby(p["mi"]).transform("median"))  # rare gaps: median
        rank_cols = ["w_" + c for c in BETA_COLS] + rank_cols
    # 47 industry dummies (industry 1 is the base category)
    ind = pd.get_dummies(p["FF48"].astype(int), prefix="IND").astype("float32")
    ind = ind.drop(columns="IND_1", errors="ignore")
    X = pd.concat([p[rank_cols].astype("float32"), p[["DFY"]].astype("float32"), ind], axis=1)
    return p, X


def clip_target(df):
    """Clip the training target at the 0.5/99.5 percentiles within each month."""
    q = df.groupby("mi")["BETA_FWD"].quantile(list(TARGET_CLIP)).unstack()
    return df["BETA_FWD"].clip(df["mi"].map(q[TARGET_CLIP[0]]), df["mi"].map(q[TARGET_CLIP[1]]))


def split_years(year, p):
    """Row indexes of the training, validation and test years for one test year."""
    tr_years = range(max(FIRST_DATA_YEAR, year - 2 - TRAIN_YEARS), year - 2)
    va_year = year - 2
    has_y = p["BETA_FWD"].notna()
    tr = p.index[p["year"].isin(tr_years) & has_y]
    va = p.index[(p["year"] == va_year) & has_y]
    te = p.index[p["year"] == year]
    return tr_years, va_year, tr, va, te


def scale_inputs(X, tr):
    """
    DFY is the only input not in [-1, 1]: standardise it with the training-period
    mean and standard deviation (only past information is used).
    """
    Xs = X.copy()
    mu, sd = X.loc[tr, "DFY"].mean(), X.loc[tr, "DFY"].std()
    Xs["DFY"] = (X["DFY"] - mu) / sd
    return Xs


def clip_inputs(Xs, rows):
    """
    Keep inputs inside the range seen in the fitting rows, so a model never
    extrapolates far beyond its experience (e.g. the default spread in 2008 was
    11.6 standard deviations above anything in the 1997-2006 training data).
    Bounds use only the fitting rows, i.e. past information. Tree models are
    unaffected: values beyond the training range already fall in the same leaf.
    See docs/deviations.md, item 18.
    """
    if not CLIP_INPUTS:                                         # --no-clip: first-run version
        return Xs
    cont = [c for c in Xs.columns if not c.startswith("IND_")]   # non-dummy inputs
    out = Xs.copy()
    out[cont] = Xs[cont].clip(Xs.loc[rows, cont].min(), Xs.loc[rows, cont].max(), axis=1)
    return out


def fit_final(name, hp, year, p, X):
    """
    Refit the chosen setting on train + validation. Returns the fitted model,
    the model inputs, and the row indexes (train+validation, test).
    Also used by 06_interpret.py to rebuild exactly the same models.
    """
    _, _, tr, va, te = split_years(year, p)
    trva = tr.append(va)
    Xf = clip_inputs(scale_inputs(X, tr), trva)  # final fit: bounds from train + validation
    model = make_model(name, hp, n_trees=hp.get("n_trees"))
    model.fit(Xf.loc[trva], clip_target(p.loc[trva]))
    return model, Xf, trva, te


def run_year(name, year, p, X):
    """Tune on the validation year, refit on train+validation, forecast the test year."""
    start = time.time()
    tr_years, va_year, tr, va, te = split_years(year, p)
    Xs = clip_inputs(scale_inputs(X, tr), tr)    # tuning: bounds from the training years
    y_tr = clip_target(p.loc[tr])

    # 1) try every setting: fit on train, measure VW-MSE on validation
    best = None
    for hp in GRIDS[name]:
        model = make_model(name, hp)
        if name == "GBRT":   # early stopping: add trees while the validation error falls
            import lightgbm as lgb
            model.fit(Xs.loc[tr], y_tr, eval_X=(Xs.loc[va],), eval_y=(p.loc[va, "BETA_FWD"],),
                      callbacks=[lgb.early_stopping(50, verbose=False)])
            hp = {**hp, "n_trees": int(model.best_iteration_)}
        else:
            model.fit(Xs.loc[tr], y_tr)
        score = vw_mse(p.loc[va], model.predict(Xs.loc[va]))
        if best is None or score < best[1]:
            best = (hp, score)
    hp, val_score = best

    # 2) refit the chosen setting on train + validation and forecast the test year
    model, Xf, trva, te = fit_final(name, hp, year, p, X)
    pred = model.predict(Xf.loc[te])

    out = p.loc[te, ["permno", "date"]].assign(pred=pred.astype("float32"))
    (PRED_DIR / name).mkdir(parents=True, exist_ok=True)
    out.to_parquet(PRED_DIR / name / f"{year}.parquet", index=False)

    secs = time.time() - start
    log = pd.DataFrame([{"model": name, "test_year": year,
                         "train_years": f"{tr_years.start}-{tr_years.stop - 1}", "val_year": va_year,
                         "n_train": len(tr), "hyperparameters": str(hp), "val_vw_mse": round(val_score, 5),
                         "seconds": round(secs)}])
    log.to_csv(HP_LOG, mode="a", header=not HP_LOG.exists(), index=False)
    print(f"{name:6s} {year}: val VW-MSE {val_score:.4f} with {hp}, {secs:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="LM,ELANET,GBRT,NN1,RF")
    ap.add_argument("--years", nargs=2, type=int, default=[1980, 2024])
    # --no-clip re-creates the first-run forecasts without input clipping (Annex B of
    # the report, deviation 18) in separate folders, so the official results stay untouched.
    ap.add_argument("--no-clip", action="store_true")
    args = ap.parse_args()
    if args.no_clip:
        CLIP_INPUTS = False
        PRED_DIR = ROOT / "data" / "predictions_v1_noclip"
        HP_LOG = ROOT / "docs" / "hyperparameters_v1_noclip.csv"

    p, X = load_panel()
    for name in args.models.split(","):
        for year in range(args.years[0], args.years[1] + 1):
            if (PRED_DIR / name / f"{year}.parquet").exists():
                continue                                   # already done: skip
            run_year(name, year, p, X)
    print("Done.")
