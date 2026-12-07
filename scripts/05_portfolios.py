"""
05_portfolios.py  -  Step 5: economic value of the beta forecasts.

Follows Section VI of Drobetz et al. (2025), plus an own extension
(turnover and transaction costs). Every analysis is run once per beta model:
benchmarks OLS_5Y_M, OLS_1Y_D, EWMA, VASICEK and ML models LM, ELANET, RF,
GBRT, NN1. Forecasts are made at the end of month t (1980-2024).

  A. Hedging error (MSHE): squared gap between a stock's excess return over
     the next 12 months and beta forecast x market excess return. Value-weighted.
  B. Anomaly hedging (paper Table 4): decile portfolios on size (ME),
     book-to-market (BM) and illiquidity (ILLIQ). In the top and bottom decile,
     weights are as close as possible to value weights, long-only, with a
     PREDICTED beta of exactly 1. A good beta model gives REALISED betas close
     to 1 (each side) and 0 (long-short).
  C. Anomaly performance (paper Table 5): market-neutral momentum (MOM),
     low idiosyncratic volatility (IVOL) and betting-against-beta (BAB, sorted
     on the model's own beta). Value-weighted extreme deciles, hedged with
     -predicted beta x market. Liquid stocks only (above the NYSE 20th size
     percentile). Alphas vs CAPM and Fama-French 5 factors.
  D. Minimum-variance portfolio (paper Table 6): covariance = market variance x
     beta beta' + idiosyncratic variances, long-only, max 5% per stock,
     monthly rebalancing, liquid stocks only.
  Own extension: monthly turnover and Sharpe ratio net of 10 and 25 bps
  one-way transaction costs, and results split 1980-2019 / 2020-2024.

Run with:  .venv/bin/python scripts/05_portfolios.py   (about 10-20 minutes)
Outputs:   results/tables/t5_... to t8_..., results/figures/f3_mvp_wealth.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"

BENCH = ["OLS_5Y_M", "OLS_1Y_D", "EWMA", "VASICEK"]
ML = ["LM", "ELANET", "RF", "GBRT", "NN1"]
MODELS = BENCH + ML
COSTS_BPS = [10, 25]          # one-way transaction costs (own extension)
MAX_WEIGHT = 0.05             # MVP: at most 5% in one stock
PERIODS = {"1980-2024": (1980, 2024), "1980-2019": (1980, 2019), "2020-2024": (2020, 2024)}
COLORS = {"VASICEK": "#257de0", "RF": "#f47230", "GBRT": "#00b894", "NN1": "#6a4ce2", "OLS_1Y_D": "#8a8a8a"}
INK, INK2 = "#191919", "#666666"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def month_index(d):
    return d.dt.year * 12 + d.dt.month - 1


def load():
    """Panel (forecast months 1980-2024) + ML forecasts + next-month returns."""
    cols = ["permno", "date", "mi", "MCAP", "BETA_FWD", "ME", "BM", "ILLIQ", "MOM", "IVOL",
            "VARY_1Y", "VARM_1Y", "COV_1Y"] + BENCH
    p = pd.read_parquet(ROOT / "data" / "processed" / "panel.parquet", columns=cols)
    p = p[(p["date"].dt.year >= 1980) & (p["date"].dt.year <= 2024)]
    for m in ML:
        f = pd.concat(pd.read_parquet(x) for x in sorted((ROOT / "data" / "predictions" / m).glob("*.parquet")))
        p = p.merge(f.rename(columns={"pred": m}), on=["permno", "date"], how="left")
    assert p[ML].notna().all().all(), "missing ML forecasts"

    # Monthly returns (CIZ returns already include delisting returns) and exchange.
    msf = pd.read_parquet(RAW / "crsp_monthly.parquet", columns=["permno", "mthcaldt", "mthret", "primaryexch"])
    msf["permno"] = msf["permno"].astype("int64")
    msf["mi"] = month_index(msf["mthcaldt"])
    msf["mthret"] = msf["mthret"].astype(float)
    msf = msf.drop_duplicates(["permno", "mi"])
    p = p.merge(msf[["permno", "mi", "primaryexch"]], on=["permno", "mi"], how="left")
    # Return in the month AFTER the forecast (t+1). A missing return (stock
    # disappears without a recorded return) is set to 0.
    nxt = msf[["permno", "mi", "mthret"]].assign(mi=lambda d: d["mi"] - 1).rename(columns={"mthret": "RET1"})
    p = p.merge(nxt, on=["permno", "mi"], how="left")
    p["RET1"] = p["RET1"].fillna(0.0)

    # Liquid stocks: market cap above the 20th percentile of NYSE stocks that month.
    nyse20 = p[p["primaryexch"] == "N"].groupby("mi")["MCAP"].quantile(0.2)
    p["LIQUID"] = p["MCAP"] >= p["mi"].map(nyse20)

    # Fama-French 5 factors; index = forecast month t, values = month t+1.
    ff5 = pd.read_parquet(RAW / "ff5_monthly.parquet")
    ff5["mi"] = month_index(pd.to_datetime(ff5["date"])) - 1
    ff5 = ff5.set_index("mi")[["mktrf", "smb", "hml", "rmw", "cma", "rf"]].astype(float)
    return p.reset_index(drop=True), msf, ff5


# ---------------------------------------------------------------------------
# Helpers: statistics
# ---------------------------------------------------------------------------
def nw_t(y, x=None, lags=4, null=0.0):
    """Coefficient and Newey-West t-statistic: mean of y (x=None) or regression on x."""
    y = np.asarray(y, float)
    X = np.ones((len(y), 1)) if x is None else sm.add_constant(np.asarray(x, float))
    r = sm.OLS(y - (null if x is None else 0), X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return r.params, r.tvalues


def perf(ret_ex, ret_total, turnover, ff5):
    """Annualised performance statistics of a monthly excess-return series."""
    out = {"mean_%": ret_ex.mean() * 1200, "vol_%": ret_ex.std() * np.sqrt(12) * 100}
    out["sharpe"] = out["mean_%"] / out["vol_%"]
    neg = ret_ex[ret_ex < 0]
    out["downside_vol_%"] = np.sqrt((neg ** 2).sum() / len(ret_ex)) * np.sqrt(12) * 100
    out["worst_month_%"] = ret_ex.min() * 100
    wealth = (1 + ret_total).cumprod()
    out["max_drawdown_%"] = (wealth / wealth.cummax() - 1).min() * 100
    out["turnover_%_month"] = turnover.mean() * 100
    for c in COSTS_BPS:   # net of costs: turnover x cost is subtracted every month
        net = ret_ex - turnover * c / 1e4
        out[f"sharpe_net_{c}bps"] = net.mean() * 12 / (net.std() * np.sqrt(12))
    f = ff5.loc[ret_ex.index]
    (a, b), (ta, tb) = nw_t(ret_ex, f["mktrf"], lags=4)
    out.update({"capm_alpha_%": a * 1200, "t_capm_alpha": ta, "beta_ex_post": b})
    params, tv = nw_t(ret_ex, f[["mktrf", "smb", "hml", "rmw", "cma"]], lags=4)
    out.update({"ff5_alpha_%": params[0] * 1200, "t_ff5_alpha": tv[0]})
    return out


def turnover_series(weights, rets):
    """
    Monthly turnover = sum |new weight - old weight after price drift|.
    weights: dict month -> Series(permno -> weight); rets: same for t+1 returns.
    """
    out, prev = {}, None
    for mi in sorted(weights):
        w = weights[mi]
        if prev is None:
            out[mi] = w.abs().sum()           # building the first portfolio
        else:
            pw, pr = prev
            drift = pw * (1 + pr.reindex(pw.index).fillna(0))
            gross = drift.abs().sum()
            drift = drift / gross * pw.abs().sum() if gross > 0 else drift
            out[mi] = w.subtract(drift, fill_value=0).abs().sum()
        prev = (w, rets[mi])
    return pd.Series(out)


# ---------------------------------------------------------------------------
# A. Hedging error over the next 12 months
# ---------------------------------------------------------------------------
def hedging_error(p, msf, ff5):
    # 12-month compounded returns t+1 ... t+12 from the monthly file, per stock.
    r = msf[["permno", "mi", "mthret"]].dropna()
    r["lr"] = np.log1p(r["mthret"].clip(lower=-0.99))
    grid = r.pivot(index="mi", columns="permno", values="lr")
    fwd = grid[::-1].rolling(12, min_periods=1).sum()[::-1].shift(-1)       # sum over t+1..t+12
    ret12 = np.expm1(fwd.stack().rename("R12")).reset_index()
    ret12.columns = ["mi", "permno", "R12"]
    mk = np.log1p(ff5["mktrf"] + ff5["rf"])   # ff5 is indexed by t with t+1 values
    rf = np.log1p(ff5["rf"])
    win = lambda s: s[::-1].rolling(12, min_periods=12).sum()[::-1]       # t+1..t+12 (index already t+1)
    m12, rf12 = np.expm1(win(mk)), np.expm1(win(rf))
    q = p.merge(ret12, on=["mi", "permno"], how="inner")
    q = q[q["mi"].isin(m12.dropna().index)]
    q["RE"] = q["R12"] - q["mi"].map(rf12)
    q["ME12"] = q["mi"].map(m12) - q["mi"].map(rf12)
    w = q["MCAP"] / q.groupby("mi")["MCAP"].transform("sum")
    rows = {}
    for name, (a, b) in PERIODS.items():
        s = q["date"].dt.year.between(a, b)
        rows[name] = {m: (((q["RE"] - q[m] * q["ME12"]) ** 2 * w)[s].groupby(q["mi"][s]).sum().mean() * 100)
                      for m in MODELS}
    t = pd.DataFrame(rows).T
    t.round(3).to_csv(TAB / "t5_hedging_error.csv")
    print("A. Mean squared hedging error (x100, value-weighted)\n", t.round(3).to_string())


# ---------------------------------------------------------------------------
# B. Anomaly hedging: realised betas of ex-ante beta-1 decile portfolios
# ---------------------------------------------------------------------------
def beta_one_weights(w0, beta):
    """
    Weights closest to w0 (sum of squared differences) with w >= 0 and
    sum(w * beta) = 1. Solution: w = max(0, w0 + lam * beta); lam by bisection.
    """
    lo, hi = -1e3, 1e3
    for _ in range(100):
        lam = (lo + hi) / 2
        if (np.maximum(0, w0 + lam * beta) * beta).sum() < 1:
            lo = lam
        else:
            hi = lam
    return np.maximum(0, w0 + (lo + hi) / 2 * beta)


def anomaly_hedging(p):
    q = p[p["BETA_FWD"].notna()]
    rows = []
    for anom in ["ME", "BM", "ILLIQ"]:
        d = q.dropna(subset=[anom]).copy()
        d["dec"] = d.groupby("mi")[anom].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False))
        for m in MODELS:
            ex = {"H": [], "L": []}
            for side, dec in [("H", 9), ("L", 0)]:
                for mi, g in d[d["dec"] == dec].groupby("mi"):
                    w0 = (g["MCAP"] / g["MCAP"].sum()).to_numpy()
                    w = beta_one_weights(w0, g[m].to_numpy())
                    ex[side].append((mi, (w * g["BETA_FWD"].to_numpy()).sum()))
            H = pd.Series(dict(ex["H"])); L = pd.Series(dict(ex["L"]))
            for name, s, null in [("H", H, 1.0), ("L", L, 1.0), ("HML", H - L, 0.0)]:
                coef, t = nw_t(s, lags=11, null=null)
                rows.append({"anomaly": anom, "model": m, "portfolio": name,
                             "ex_post_beta": round(s.mean(), 3), "null": null, "t_stat_vs_null": round(t[0], 2)})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "t6_anomaly_hedging.csv", index=False)
    show = t[t["portfolio"] == "HML"].pivot(index="model", columns="anomaly", values="ex_post_beta").loc[MODELS]
    print("\nB. Realised beta of ex-ante market-neutral long-short portfolios (target 0)\n", show.to_string())


# ---------------------------------------------------------------------------
# C. Market-neutral anomaly performance (liquid stocks)
# ---------------------------------------------------------------------------
def anomaly_performance(p, ff5):
    q = p[p["LIQUID"]].copy()
    rows = []
    for anom in ["MOM", "IVOL", "BAB"]:
        for m in MODELS:
            sort_var = m if anom == "BAB" else anom
            d = q.dropna(subset=[sort_var]).copy()
            d["dec"] = d.groupby("mi")[sort_var].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False))
            long_dec, short_dec = (9, 0) if anom == "MOM" else (0, 9)   # MOM: winners; IVOL/BAB: low
            ret, wts, rts = {}, {}, {}
            for mi, g in d[d["dec"].isin([long_dec, short_dec])].groupby("mi"):
                lg, sh = g[g["dec"] == long_dec], g[g["dec"] == short_dec]
                wl, ws = lg["MCAP"] / lg["MCAP"].sum(), sh["MCAP"] / sh["MCAP"].sum()
                beta_hat = (wl * lg[m]).sum() - (ws * sh[m]).sum()      # predicted beta of long-short
                raw = (wl * lg["RET1"]).sum() - (ws * sh["RET1"]).sum()
                ret[mi] = raw - beta_hat * ff5.loc[mi, "mktrf"]          # hedge with the market
                wts[mi] = pd.concat([wl.set_axis(lg["permno"]), -ws.set_axis(sh["permno"])])
                rts[mi] = pd.concat([lg.set_index("permno")["RET1"], sh.set_index("permno")["RET1"]])
            r = pd.Series(ret)
            to = turnover_series(wts, rts)
            for name, (a, b) in PERIODS.items():
                s = (r.index // 12 >= a) & (r.index // 12 <= b)
                st = perf(r[s], r[s] + ff5.loc[r.index[s], "rf"], to[s], ff5)
                rows.append({"anomaly": anom, "model": m, "period": name, **{k: round(v, 3) for k, v in st.items()}})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "t7_anomaly_performance.csv", index=False)
    show = t[t["period"] == "1980-2024"].pivot(index="model", columns="anomaly", values="ff5_alpha_%").loc[MODELS]
    print("\nC. FF5 alpha (% p.a.) of market-neutral anomaly strategies, 1980-2024\n", show.round(2).to_string())


# ---------------------------------------------------------------------------
# D. Minimum-variance portfolio (liquid stocks)
# ---------------------------------------------------------------------------
def mvp_weights(beta, d, s2, u=MAX_WEIGHT):
    """
    Minimise s2*(beta'w)^2 + sum(d*w^2) subject to sum(w)=1 and 0 <= w <= u.
    Optimality conditions give w_i = clip((nu - 2*s2*b*beta_i) / (2*d_i), 0, u)
    with b = beta'w. For a given b, nu is found by bisection (sum(w)=1); b is
    then found by bisection on b = beta'w(b) (beta'w(b) falls as b rises).
    """
    def w_for(b):
        lo, hi = -1e3, 1e3
        for _ in range(80):
            nu = (lo + hi) / 2
            if np.clip((nu - 2 * s2 * b * beta) / (2 * d), 0, u).sum() < 1:
                lo = nu
            else:
                hi = nu
        return np.clip(((lo + hi) / 2 - 2 * s2 * b * beta) / (2 * d), 0, u)
    blo, bhi = beta.min(), beta.max()
    for _ in range(50):
        b = (blo + bhi) / 2
        if (w_for(b) * beta).sum() > b:
            blo = b
        else:
            bhi = b
    w = w_for((blo + bhi) / 2)
    return w / w.sum()


def mvp(p, ff5):
    q = p[p["LIQUID"]].dropna(subset=["VARY_1Y", "COV_1Y", "VARM_1Y"]).copy()
    s2m = q.groupby("mi")["VARM_1Y"].median()          # market variance (daily, past year)
    rows, wealth = [], {}
    for m in MODELS:
        ret, wts, rts = {}, {}, {}
        for mi, g in q.dropna(subset=[m]).groupby("mi"):
            b = g[m].to_numpy()
            # idiosyncratic variance given this model's beta (daily, past year)
            d = np.clip(g["VARY_1Y"] - 2 * b * g["COV_1Y"] + b ** 2 * g["VARM_1Y"], 1e-7, None).to_numpy()
            w = mvp_weights(b, d, s2m[mi])
            ret[mi] = (w * g["RET1"].to_numpy()).sum() - ff5.loc[mi, "rf"]
            wts[mi] = pd.Series(w, index=g["permno"].to_numpy())
            rts[mi] = pd.Series(g["RET1"].to_numpy(), index=g["permno"].to_numpy())
        r = pd.Series(ret)
        to = turnover_series(wts, rts)
        wealth[m] = (1 + r + ff5.loc[r.index, "rf"]).cumprod()
        for name, (a, bb) in PERIODS.items():
            s = (r.index // 12 >= a) & (r.index // 12 <= bb)
            st = perf(r[s], r[s] + ff5.loc[r.index[s], "rf"], to[s], ff5)
            st["terminal_value_$1"] = (1 + r[s] + ff5.loc[r.index[s], "rf"]).prod()
            rows.append({"model": m, "period": name, **{k: round(v, 3) for k, v in st.items()}})
        print(f"  MVP {m} done", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "t8_min_variance.csv", index=False)
    print("\nD. Minimum-variance portfolios, 1980-2024\n",
          t[t["period"] == "1980-2024"].set_index("model")[["vol_%", "sharpe", "max_drawdown_%", "turnover_%_month",
                                                            "sharpe_net_25bps", "beta_ex_post"]].round(2).to_string())

    # Figure: growth of $1 in the MVP (log scale)
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    for m in ["OLS_1Y_D", "VASICEK", "RF", "GBRT", "NN1"]:
        x = pd.to_datetime({"year": wealth[m].index // 12, "month": wealth[m].index % 12 + 1, "day": 1}) + pd.offsets.MonthEnd(1)
        ax.plot(x, wealth[m].values, color=COLORS[m], lw=2 if m != "OLS_1Y_D" else 1.5,
                ls="--" if m == "OLS_1Y_D" else "-", label=m)
    ax.set_yscale("log")
    ax.set_title("Minimum-variance portfolio: growth of $1 (log scale)", loc="left", fontsize=10, color=INK)
    ax.set_ylabel("wealth ($)", fontsize=8, color=INK2)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.tick_params(labelsize=8, colors=INK2)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "f3_mvp_wealth.png")
    plt.close(fig)


def plot_hedging():
    """Figure: realised beta of the ex-ante market-neutral long-short portfolios (target 0)."""
    t = pd.read_csv(TAB / "t6_anomaly_hedging.csv")
    t = t[t["portfolio"] == "HML"].pivot(index="model", columns="anomaly", values="ex_post_beta").loc[MODELS]
    anoms = [("ME", "Size"), ("ILLIQ", "Illiquidity"), ("BM", "Book-to-market")]
    colors = ["#257de0", "#f47230", "#00b894"]
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    x = np.arange(len(MODELS))
    for k, ((a, label), c) in enumerate(zip(anoms, colors)):
        ax.bar(x + (k - 1) * 0.26, t[a], width=0.24, color=c, label=label)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(3.5, color="#cccccc", lw=0.8, ls=":")
    ax.text(1.5, ax.get_ylim()[1] * 0.92, "benchmarks", ha="center", fontsize=8, color=INK2)
    ax.text(6, ax.get_ylim()[1] * 0.92, "machine learning", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, MODELS, fontsize=8, color=INK2)
    ax.set_title("Realised beta of long-short portfolios built to have a predicted beta of 0 (closer to 0 = better)",
                 loc="left", fontsize=10, color=INK)
    ax.set_ylabel("realised beta, next 12 months", fontsize=8, color=INK2)
    ax.tick_params(labelsize=8, colors=INK2)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "f7_hedging_betas.png")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["figures"]:       # only redraw the figure from saved tables
        plot_hedging()
        sys.exit()
    p, msf, ff5 = load()
    hedging_error(p, msf, ff5)
    anomaly_hedging(p)
    anomaly_performance(p, ff5)
    mvp(p, ff5)
    plot_hedging()
    print(f"\nSaved tables to {TAB}")
