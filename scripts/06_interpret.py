"""
06_interpret.py  -  Step 6: which predictors drive the ML beta forecasts?

1. Variable importance (paper, Section V.B), for every test year:
   the model is rebuilt exactly as in 03_models.py (same data, same chosen
   hyperparameters, seed 42; checked to reproduce the saved forecasts). Then,
   one predictor at a time, all its test-year values are set to the predictor's
   median in the fitting data ("uninformative value"). Importance = increase in
   the test-year VW-MSE. Relative importance = importance / sum of importances
   (negative values set to 0), per year. The same is done for predictor
   categories (all variables of a category neutralised together). Industry
   dummies are excluded, as in the paper (its footnote 26).
2. SHAP values for GBRT on a sample of test-year stock-months: how each
   predictor pushes an individual forecast up or down, incl. non-linearity.

Run with:  ./run_interpret.sh     (sets the LightGBM library path; ~1.5-2 hours,
           resumable: finished model-years are skipped)
           ./run_interpret.sh figures   (only redraw the figures)
Outputs:   results/importance/<MODEL>_<YEAR>.csv, results/tables/t9_..., t10_...,
           results/figures/f4_..., f5_..., f6_...
"""

import ast
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IMP = ROOT / "results" / "importance"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
MODELS = ["GBRT", "NN1", "LM", "RF"]          # RF last: slowest
SHAP_YEARS = [1990, 2000, 2010, 2020]
SHAP_ROWS_PER_YEAR = 2500
SEED = 42
INK, INK2 = "#191919", "#666666"

# Re-use the exact model code of step 3.
spec = importlib.util.spec_from_file_location("models", ROOT / "scripts" / "03_models.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

# Predictor categories (paper's Table 1 grouping).
CATEGORIES = {
    "Historical betas": ["OLS_3M_D", "OLS_1Y_D", "OLS_5Y_M"],
    "Technical": ["ME", "TO", "ILLIQ", "MOM", "STREV", "LTREV", "IVOL", "RELPRC"],
    "Accounting": ["BM", "AT", "FINLEV", "PROF", "EP_VAR", "SP"],
    "Macro": ["DFY"],
}
PREDICTORS = [v for vs in CATEGORIES.values() for v in vs]


def input_col(X, var):
    """Name of a predictor's column in the model inputs (w_ = actual beta, r_ = rank)."""
    for c in (f"w_{var}", f"r_{var}", var):
        if c in X.columns:
            return c
    raise KeyError(var)


def importance_year(name, year, p, X, hp):
    """Absolute importance (VW-MSE increase, in % points) of each predictor and category."""
    model, Xf, trva, te = M.fit_final(name, hp, year, p, X)
    te = te[p.loc[te, "BETA_FWD"].notna()]                 # need the realised beta
    q = p.loc[te]
    base = M.vw_mse(q, model.predict(Xf.loc[te]))
    out = {}
    groups = {v: [v] for v in PREDICTORS} | {f"[{k}]": vs for k, vs in CATEGORIES.items()}
    for label, vars_ in groups.items():
        Xt = Xf.loc[te].copy()
        for v in vars_:
            c = input_col(Xf, v)
            Xt[c] = Xf.loc[trva, c].median()               # uninformative value
        out[label] = (M.vw_mse(q, model.predict(Xt)) - base) * 100
    return pd.Series(out, name=year), model, Xf, te


def run_importance(p, X):
    IMP.mkdir(parents=True, exist_ok=True)
    hps = pd.read_csv(ROOT / "docs" / "hyperparameters.csv")
    for name in MODELS:
        for year in range(1980, 2025):
            path = IMP / f"{name}_{year}.csv"
            if path.exists():
                continue
            hp = ast.literal_eval(hps[(hps.model == name) & (hps.test_year == year)].hyperparameters.iloc[0])
            imp, *_ = importance_year(name, year, p, X, hp)
            imp.to_csv(path, header=["importance"])
            print(f"{name} {year} done", flush=True)


def run_shap(p, X):
    import shap
    hps = pd.read_csv(ROOT / "docs" / "hyperparameters.csv")
    vals, data = [], []
    for year in SHAP_YEARS:
        hp = ast.literal_eval(hps[(hps.model == "GBRT") & (hps.test_year == year)].hyperparameters.iloc[0])
        model, Xf, trva, te = M.fit_final("GBRT", hp, year, p, X)
        rows = pd.Index(te).to_series().sample(min(SHAP_ROWS_PER_YEAR, len(te)), random_state=SEED).index
        sv = shap.TreeExplainer(model).shap_values(Xf.loc[rows])
        vals.append(pd.DataFrame(sv, columns=Xf.columns))
        data.append(Xf.loc[rows].reset_index(drop=True))
    sv, xd = pd.concat(vals, ignore_index=True), pd.concat(data, ignore_index=True)
    cols = [input_col(xd, v) for v in PREDICTORS]           # leave out industry dummies
    pd.DataFrame({"mean_abs_shap": sv[cols].abs().mean()}).sort_values("mean_abs_shap", ascending=False) \
        .to_csv(TAB / "t10_shap_gbrt.csv")
    plt.figure()
    shap.summary_plot(sv[cols].to_numpy(), xd[cols], max_display=12, show=False, plot_size=(8, 5))
    plt.title("GBRT: SHAP values (sample of test years 1990, 2000, 2010, 2020)", loc="left", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG / "f6_shap_gbrt.png", dpi=150)
    plt.close("all")


def summarise_and_plot():
    """Relative importance tables and figures from the per-year files."""
    rel_all = {}
    for name in MODELS:
        files = sorted(IMP.glob(f"{name}_*.csv"))
        if not files:
            continue
        a = pd.concat({int(f.stem.split("_")[1]): pd.read_csv(f, index_col=0)["importance"] for f in files}, axis=1)
        v = a.loc[PREDICTORS].clip(lower=0)
        rel_all[name] = (v / v.sum()).mean(axis=1)              # average of yearly shares
        cat = a.loc[[f"[{k}]" for k in CATEGORIES]].clip(lower=0)
        (cat / cat.sum()).T.to_csv(TAB / f"t9b_category_importance_by_year_{name}.csv")
    t = pd.DataFrame(rel_all).loc[PREDICTORS]
    t.round(4).to_csv(TAB / "t9_relative_importance.csv")
    print("Average relative importance (share of total)\n", t.round(3).to_string())

    # Figure 4: relative importance per predictor, one panel per model
    order = t.mean(axis=1).sort_values().index
    fig, axes = plt.subplots(1, len(t.columns), figsize=(3 * len(t.columns), 5), dpi=150, sharey=True)
    for ax, name in zip(np.atleast_1d(axes), t.columns):
        ax.barh(order, t.loc[order, name], color="#257de0", height=0.7)
        ax.set_title(name, loc="left", fontsize=10, color=INK)
        ax.tick_params(labelsize=8, colors=INK2)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    fig.suptitle("Relative variable importance (average share, test years 1980-2024)", x=0.01, ha="left",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "f4_variable_importance.png")
    plt.close(fig)

    # Figure 5: RF category importance over time (stacked shares)
    path = TAB / "t9b_category_importance_by_year_RF.csv"
    if path.exists():
        c = pd.read_csv(path, index_col=0)
        colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
        fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
        ax.stackplot(c.index, c.T.values, labels=[s.strip("[]") for s in c.columns], colors=colors,
                     edgecolor="white", linewidth=0.5)
        ax.set_xlim(c.index.min(), c.index.max()); ax.set_ylim(0, 1)
        ax.set_title("RF: relative importance of predictor categories by test year", loc="left", fontsize=10, color=INK)
        ax.tick_params(labelsize=8, colors=INK2)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.08))
        fig.tight_layout()
        fig.savefig(FIG / "f5_rf_category_importance_over_time.png")
        plt.close(fig)


if __name__ == "__main__":
    for d in (TAB, FIG):
        d.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] != ["figures"]:
        p, X = M.load_panel()
        run_shap(p, X)
        print("SHAP done", flush=True)
        run_importance(p, X)
    summarise_and_plot()
