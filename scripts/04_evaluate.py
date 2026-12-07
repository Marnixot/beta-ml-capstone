"""
04_evaluate.py  -  Step 4: statistical evaluation of the beta forecasts.

Inputs : data/processed/panel.parquet (target + benchmark betas)
         data/predictions/<MODEL>/<YEAR>.parquet (ML forecasts, final version)
         data/predictions_v1_noclip/ (first-run LM/ELANET/NN1, for robustness)
Outputs: results/tables/*.csv and results/figures/*.png

Run with:  .venv/bin/python scripts/04_evaluate.py   (about 2-5 minutes)

Measures
  VW-MSE  value-weighted mean squared error per month (weights = market cap at
          the forecast date), averaged over months, in % (paper, eq. 1).
  DM test Diebold-Mariano: d_t = VW-MSE_t(benchmark) - VW-MSE_t(ML model).
          A positive mean means the ML model is more accurate. The t-statistic
          uses Newey-West standard errors with 4 lags (CLAUDE.md); because the
          12-month targets overlap, a 12-lag version is reported as robustness.
Periods are defined by the FORECAST month: "2008" = forecasts made in 2008
(betas realised over the following 12 months).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"

BENCH = ["OLS_5Y_M", "OLS_1Y_D", "EWMA", "VASICEK"]
ML = ["LM", "ELANET", "RF", "GBRT", "NN1"]
MODELS = BENCH + ML
PERIODS = {"1980-2024": (1980, 2024), "1980-2019 (paper)": (1980, 2019),
           "2020-2024 (post-publication)": (2020, 2024),
           "2008": (2008, 2008), "2020": (2020, 2020), "2022": (2022, 2022)}

# Reference colours (validated categorical palette, light mode) and text inks.
COLORS = {"VASICEK": "#257de0", "RF": "#f47230", "GBRT": "#00b894",
          "NN1": "#6a4ce2", "OLS_1Y_D": "#8a8a8a"}
INK, INK2 = "#191919", "#666666"


def load():
    """Panel rows with an observed target from 1980 on, plus all forecasts."""
    p = pd.read_parquet(ROOT / "data" / "processed" / "panel.parquet",
                        columns=["permno", "date", "MCAP", "BETA_FWD"] + BENCH)
    p = p[(p["date"].dt.year >= 1980) & p["BETA_FWD"].notna()]
    for folder, suffix, models in [("predictions", "", ML),
                                   ("predictions_v1_noclip", "_v1", ["LM", "ELANET", "NN1"])]:
        if not (ROOT / "data" / folder).exists():   # first-run forecasts exist only in the author's
            continue                                 # data folder (not after a fresh retrain)
        for m in models:
            files = sorted((ROOT / "data" / folder / m).glob("*.parquet"))
            f = pd.concat(pd.read_parquet(x) for x in files).rename(columns={"pred": m + suffix})
            p = p.merge(f, on=["permno", "date"], how="left")
    missing = p[ML].isna().sum().sum()
    assert missing == 0, f"{missing} forecasts missing"
    return p.reset_index(drop=True)


def monthly_loss(p, models, mask=None):
    """VW squared error per month for each model (a months x models table)."""
    q = p if mask is None else p[mask]
    w = q["MCAP"] / q.groupby("date")["MCAP"].transform("sum")   # weights sum to 1 each month
    err = pd.DataFrame({m: (q["BETA_FWD"] - q[m]) ** 2 * w for m in models})
    return err.groupby(q["date"]).sum()


def in_period(index, years):
    return (index.year >= years[0]) & (index.year <= years[1])


def dm_test(d, lags):
    """Mean of d and its Newey-West t-statistic (regression of d on a constant)."""
    res = sm.OLS(d.values, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return res.params[0], res.tvalues[0]


def stars(t):
    """Significance stars for a two-sided test: * 10%, ** 5%, *** 1%."""
    a = abs(t)
    return "***" if a > 2.576 else "**" if a > 1.96 else "*" if a > 1.645 else ""


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    p = load()
    V1 = [c for c in ["LM_v1", "ELANET_v1", "NN1_v1"] if c in p.columns]   # empty after a fresh retrain
    L = monthly_loss(p, MODELS + V1)

    # ---- Table 1: VW-MSE (%) by period -------------------------------------
    t1 = pd.DataFrame({name: L[in_period(L.index, yrs)].mean() * 100 for name, yrs in PERIODS.items()}).T
    t1["months"] = [in_period(L.index, yrs).sum() for yrs in PERIODS.values()]
    t1.round(2).to_csv(TAB / "t1_vwmse_by_period.csv")
    print("VW-MSE (%) by period\n", t1[MODELS + ["months"]].round(2).to_string())

    # ---- Table 2: VW-MSE (%) by size group ---------------------------------
    # Each month, stocks are split into three equal-count groups by market cap;
    # VW-MSE is computed within each group.
    p["size"] = p.groupby("date")["MCAP"].transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["small", "mid", "large"]))
    t2 = pd.DataFrame({g: monthly_loss(p, MODELS, p["size"] == g).mean() * 100
                       for g in ["small", "mid", "large"]}).T
    t2.round(2).to_csv(TAB / "t2_vwmse_by_size.csv")
    print("\nVW-MSE (%) by size tercile\n", t2.round(2).to_string())

    # ---- Table 3: Diebold-Mariano tests (ML vs each benchmark) -------------
    rows = []
    for name, yrs in [("1980-2024", (1980, 2024)), ("1980-2019 (paper)", (1980, 2019)),
                      ("2020-2024 (post-publication)", (2020, 2024))]:
        Lp = L[in_period(L.index, yrs)]
        for ml in ML:
            for b in BENCH:
                d = (Lp[b] - Lp[ml]) * 100        # >0: ML model more accurate
                mean, t4 = dm_test(d, 4)
                _, t12 = dm_test(d, 12)
                rows.append({"period": name, "ml_model": ml, "benchmark": b,
                             "mean_diff_pct": round(mean, 3), "t_NW4": round(t4, 2),
                             "sig_NW4": stars(t4), "t_NW12": round(t12, 2), "sig_NW12": stars(t12)})
    t3 = pd.DataFrame(rows)
    t3.to_csv(TAB / "t3_diebold_mariano.csv", index=False)
    show = t3.assign(cell=t3["t_NW4"].astype(str) + t3["sig_NW4"])
    print("\nDiebold-Mariano t-statistics, NW(4) (positive = ML better than benchmark)")
    for name in show["period"].unique():
        print(f"\n{name}\n", show[show["period"] == name].pivot(index="ml_model", columns="benchmark",
                                                                values="cell").loc[ML, BENCH].to_string())

    # ---- Table 4: first run vs fixed run (input clipping, deviation 18) ----
    if V1:
        t4 = pd.DataFrame({name: L[in_period(L.index, yrs)][["LM_v1", "LM", "ELANET_v1", "ELANET",
                                                              "NN1_v1", "NN1"]].mean() * 100
                           for name, yrs in PERIODS.items()}).T
        t4.round(2).to_csv(TAB / "t4_clipping_robustness.csv")

    # ---- Figure 1: VW-MSE by forecast year ---------------------------------
    yearly = L.groupby(L.index.year).mean() * 100
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    for m in ["OLS_1Y_D", "VASICEK", "RF", "GBRT", "NN1"]:
        ax.plot(yearly.index, yearly[m], color=COLORS[m], lw=2 if m != "OLS_1Y_D" else 1.5,
                ls="--" if m == "OLS_1Y_D" else "-", label=m)
    ax.axvspan(2019.5, 2024.5, color="#000000", alpha=0.05, lw=0)
    ax.text(2022, ax.get_ylim()[1] * 0.95, "post-publication", ha="center", va="top", color=INK2, fontsize=8)
    style(ax, "Value-weighted MSE of beta forecasts by forecast year (%)", "forecast year", "VW-MSE (%)")
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "f1_vwmse_by_year.png")
    plt.close(fig)

    # ---- Figure 2: cumulative advantage of RF and GBRT over Vasicek --------
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    for m in ["RF", "GBRT", "NN1"]:
        cum = ((L["VASICEK"] - L[m]) * 100).cumsum()
        ax.plot(cum.index, cum, color=COLORS[m], lw=2, label=m)
        ax.annotate(m, (cum.index[-1], cum.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvspan(pd.Timestamp("2020-01-01"), L.index[-1], color="#000000", alpha=0.05, lw=0)
    style(ax, "Cumulative VW-MSE advantage over the Vasicek beta (rising = ML better)",
          "forecast month", "cumulative difference (% points)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "f2_cumulative_advantage_vs_vasicek.png")
    plt.close(fig)
    print(f"\nSaved tables to {TAB} and figures to {FIG}")


def style(ax, title, xlabel, ylabel):
    """Quiet axes: light grid, no top/right frame, grey labels."""
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    ax.set_ylabel(ylabel, fontsize=8, color=INK2)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.tick_params(labelsize=8, colors=INK2)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#cccccc")


if __name__ == "__main__":
    main()
