"""
02_features.py  -  Step 2: build the stock-month panel (target + predictors).

Output: data/processed/panel.parquet, one row per stock (permno) per month-end.
  - target       : BETA_FWD, realised beta over the NEXT 12 months
  - benchmarks   : OLS_1Y_D, OLS_5Y_M, EWMA, VASICEK (raw beta values)
  - predictors   : raw values plus a ranked version (prefix r_) in [-1, 1]
  - DFY          : default spread (macro, same for all stocks, not ranked)
  - FF48         : Fama-French 48 industry number (made into dummies in 03)
  - MCAP         : market cap in $ thousands (weight for value-weighted MSE)

Run with:  .venv/bin/python scripts/02_features.py
Definitions follow Table 1 of Drobetz et al. (2025); differences are listed in
docs/deviations.md. The look-ahead checks are in tests/test_no_lookahead.py.

Key idea used throughout ("sums trick"): a regression beta only needs a few
sums: n, sum(x), sum(y), sum(x*y), sum(x*x). So we first compute those sums for
every stock and month from the daily data (one pass over 72m rows). A beta over
any window of months (3, 12, 60...) is then just the sum of the monthly sums,
which is fast and exactly equal to running the regression on the daily data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings (all choices in one place, so they are easy to explain and change)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

ACCOUNTING_LAG = 6        # months after fiscal year-end before data is usable (CLAUDE.md)
ACCOUNTING_MAX_AGE = 12   # a report is used for at most 12 months after it becomes usable
MIN_DAYS_FWD = 150        # min valid daily returns for the 12-month target (~252 possible)
MIN_DAYS_1Y = 150         # same for the historical 1-year daily beta
MIN_DAYS_3M = 40          # min valid daily returns for the 3-month daily beta (~63 possible)
MIN_MONTHS_5Y = 24        # min valid monthly returns for the 5-year monthly beta (60 possible)
EWMA_HALFLIFE = 63        # EWMA beta: weight halves every 63 trading days (~3 months),
EWMA_WINDOW = 12          # computed over the last 12 months of daily data
FIRST_PANEL_MONTH = "1970-01"   # first month kept in the output panel
WINSOR = (0.005, 0.995)   # cross-sectional winsorizing percentiles

# Predictors that are ranked each month to [-1, 1] (firm characteristics).
PREDICTORS = ["OLS_3M_D", "OLS_1Y_D", "OLS_5Y_M",                    # historical betas
              "ME", "TO", "ILLIQ", "MOM", "STREV", "LTREV", "IVOL", "RELPRC",  # technical
              "BM", "AT", "FINLEV", "PROF", "EP_VAR", "SP"]           # accounting


def month_index(dates):
    """Turn dates into a running month number (Jan 1960 -> 23520) for easy arithmetic."""
    return dates.dt.year * 12 + dates.dt.month - 1


def beta_from_sums(n, sx, sy, sxy, sxx, min_n):
    """OLS slope of y on x from the five sums; NaN if fewer than min_n observations."""
    cov = sxy - sx * sy / n
    var = sxx - sx * sx / n
    beta = cov / var
    return beta.where(n >= min_n)


def window_sum(grid, cols, months, lag=0):
    """
    Sum of `cols` over a window of `months` months ending `lag` months before
    the current month, per stock. Uses cumulative sums: sum(a..b) = cs(b) - cs(a-1).
    `grid` must have one row for every month of every stock (no gaps), sorted.
    """
    g = grid.groupby("permno")[cols]
    cs = g.cumsum()
    # cumulative sum at the window end (current month minus lag)
    end = cs.groupby(grid["permno"]).shift(lag) if lag else cs
    # cumulative sum just before the window start; 0 if the window starts
    # before the stock's first month
    start = cs.groupby(grid["permno"]).shift(lag + months)
    first = grid.groupby("permno").cumcount() < lag + months   # window reaches before start
    start = start.where(~first, 0.0)
    out = end - start
    # rows where even the window end does not exist yet
    out[grid.groupby("permno").cumcount() < lag] = np.nan
    return out


# ---------------------------------------------------------------------------
# 1. Daily data -> monthly sums per stock
# ---------------------------------------------------------------------------
def load_ff():
    """Fama-French daily factors plus helper columns for each trading day."""
    ff = pd.read_parquet(RAW / "ff_daily.parquet")
    ff["date"] = pd.to_datetime(ff["date"])
    for c in ["mktrf", "smb", "hml", "rf", "umd"]:
        ff[c] = ff[c].astype(float)
    ff["mkt"] = ff["mktrf"] + ff["rf"]                  # total market return
    ff["mi"] = month_index(ff["date"]).astype("int64")
    # trading days left until the month end (0 on the last trading day): used
    # to give each day its exact EWMA weight relative to the month end
    ff["days_to_me"] = ff.groupby("mi").cumcount(ascending=False)
    return ff


def daily_to_monthly(first_year, last_year, ff, cutoff_mi=None):
    """
    Read the daily files year by year and return, per stock and month, the sums
    needed for all daily-based measures. `cutoff_mi` (used only by the
    look-ahead test) drops all days after that month.
    """
    lam = 0.5 ** (1 / EWMA_HALFLIFE)                    # daily EWMA decay factor
    parts = []
    for year in range(first_year, last_year + 1):
        path = RAW / "crsp_daily" / f"crsp_daily_{year}.parquet"
        if not path.exists():
            continue
        d = pd.read_parquet(path, columns=["permno", "dlycaldt", "dlyret", "dlyprc", "dlyvol", "dlycap"])
        d = d.rename(columns={"dlycaldt": "date"})
        d = d.merge(ff, on="date", how="inner")        # keep days with market data
        if cutoff_mi is not None:
            d = d[d["mi"] <= cutoff_mi]
        r = d["dlyret"].astype(float)
        ok = r.notna() & (r > -1)                       # valid return (log needs r > -1)

        # Log returns (continuously compounded), as in the paper, for all betas.
        y = np.log1p(r.where(ok))
        x = np.log1p(d["mkt"]).where(ok)
        w = (lam ** d["days_to_me"]).where(ok)          # EWMA weight within the month

        # Excess simple returns and the 3 Fama-French factors for IVOL.
        ye = (r - d["rf"]).where(ok)
        f1, f2, f3 = (d[c].where(ok) for c in ["mktrf", "smb", "hml"])

        s = pd.DataFrame({
            "permno": d["permno"].astype("int64"), "mi": d["mi"],
            # sums for plain OLS betas (log returns)
            "n": ok.astype(float), "sx": x, "sy": y, "sxy": x * y, "sxx": x * x, "syy": y * y,
            # weighted sums for the EWMA beta
            "w": w, "wx": w * x, "wy": w * y, "wxy": w * x * y, "wxx": w * x * x,
            # cross-products for the 3-factor regression (IVOL)
            "f1": f1, "f2": f2, "f3": f3, "f11": f1 * f1, "f12": f1 * f2, "f13": f1 * f3,
            "f22": f2 * f2, "f23": f2 * f3, "f33": f3 * f3,
            "e": ye, "e1": f1 * ye, "e2": f2 * ye, "e3": f3 * ye, "ee": ye * ye,
            # dollar volume (price x shares traded) and the highest market cap
            "dvol": (d["dlyprc"].abs() * d["dlyvol"]).astype(float),
            "maxcap": d["dlycap"].astype(float),
        })
        agg = {c: "sum" for c in s.columns if c not in ("permno", "mi", "maxcap")}
        agg["maxcap"] = "max"
        parts.append(s.groupby(["permno", "mi"], as_index=False).agg(agg))
    return pd.concat(parts, ignore_index=True)


def idio_vol(m):
    """
    IVOL: log standard deviation of the residuals of a daily Fama-French
    3-factor regression within the month (needs at least 15 days).
    Solves the normal equations (X'X) b = X'y for every stock-month at once.
    """
    n = m["n"].to_numpy()
    cols = [["n", "f1", "f2", "f3"], ["f1", "f11", "f12", "f13"],
            ["f2", "f12", "f22", "f23"], ["f3", "f13", "f23", "f33"]]
    XtX = np.stack([np.stack([m[c].to_numpy() for c in row], -1) for row in cols], -2)
    Xty = np.stack([m[c].to_numpy() for c in ["e", "e1", "e2", "e3"]], -1)
    ok = n >= 15
    b = np.full(Xty.shape, np.nan)
    # pinv (pseudo-inverse) instead of a plain inverse: safe if a matrix is singular
    b[ok] = (np.linalg.pinv(XtX[ok]) @ Xty[ok][..., None])[..., 0]
    ssr = m["ee"].to_numpy() - (b * Xty).sum(-1)       # residual sum of squares
    sd = np.sqrt(np.clip(ssr, 1e-12, None) / (n - 4))
    return pd.Series(np.where(ok, np.log(sd), np.nan), index=m.index)


# ---------------------------------------------------------------------------
# 2. Build the complete stock-month grid and all market-based measures
# ---------------------------------------------------------------------------
def build_panel(first_year=1965, last_year=2025, cutoff_mi=None):
    ff = load_ff()
    if cutoff_mi is not None:
        ff = ff[ff["mi"] <= cutoff_mi]

    # Monthly market log return and risk-free rate, and trading days per month.
    mk = ff.groupby("mi").agg(mkt_m=("mkt", lambda v: np.log1p(v).sum()),
                              rf_m=("rf", lambda v: np.log1p(v).sum()),
                              tdays=("date", "size")).reset_index()
    mk["cum_tdays"] = mk["tdays"].cumsum()              # trading days up to month end

    dm = daily_to_monthly(first_year, last_year, ff, cutoff_mi)
    dm["IVOL"] = idio_vol(dm)
    # Last month with data: the end of the CRSP daily file (Dec 2025), which is
    # earlier than the end of the Fama-French file (Sep 2026). A target is only
    # computed when its full 12-month window lies before this month's end.
    last_mi = int(min(ff["mi"].max(), dm["mi"].max()))

    # Monthly CRSP file (returns, market cap, identifiers).
    msf = pd.read_parquet(RAW / "crsp_monthly.parquet",
                          columns=["permno", "permco", "mthcaldt", "mthret", "mthcap", "siccd"])
    msf["permno"] = msf["permno"].astype("int64")
    msf["mi"] = month_index(msf["mthcaldt"]).astype("int64")
    msf = msf[(msf["mi"] <= last_mi) & (msf["mthcaldt"].dt.year >= 1960)]
    msf = msf.drop_duplicates(["permno", "mi"])
    # plain floats instead of pandas' nullable types (simpler NaN handling)
    for c in ["permco", "mthret", "mthcap", "siccd"]:
        msf[c] = msf[c].astype(float)

    # Complete grid: every month from a stock's first to its last month, plus
    # 12 extra months (but not past the data end) so the forward target can use
    # the daily returns of a stock that delists within the next year.
    span = pd.concat([msf[["permno", "mi"]], dm[["permno", "mi"]]]).groupby("permno")["mi"].agg(["min", "max"])
    span["max"] = np.minimum(span["max"] + 12, last_mi)
    grid = pd.DataFrame({
        "permno": np.repeat(span.index.values, (span["max"] - span["min"] + 1).values),
        "mi": np.concatenate([np.arange(a, b + 1) for a, b in zip(span["min"], span["max"])]),
    })
    grid = (grid.merge(dm, on=["permno", "mi"], how="left")
                .merge(msf.drop(columns="mthcaldt"), on=["permno", "mi"], how="left")
                .merge(mk, on="mi", how="left"))
    grid = grid.sort_values(["permno", "mi"]).reset_index(drop=True)
    sumcols = ["n", "sx", "sy", "sxy", "sxx", "syy"]
    grid[sumcols] = grid[sumcols].fillna(0.0)

    # --- Target: realised beta over months t+1 ... t+12 (daily log returns) ---
    fwd = window_sum(grid, sumcols, 12, lag=-12)        # window ends 12 months ahead
    grid["N_FWD"] = fwd["n"]
    grid["BETA_FWD"] = beta_from_sums(fwd["n"], fwd["sx"], fwd["sy"], fwd["sxy"], fwd["sxx"], MIN_DAYS_FWD)
    grid.loc[grid["mi"] + 12 > last_mi, "BETA_FWD"] = np.nan   # future not observed yet

    # --- Historical daily betas: 3 months and 1 year up to and including t ---
    h3 = window_sum(grid, sumcols, 3)
    grid["OLS_3M_D"] = beta_from_sums(h3["n"], h3["sx"], h3["sy"], h3["sxy"], h3["sxx"], MIN_DAYS_3M)
    h12 = window_sum(grid, sumcols, 12)
    grid["OLS_1Y_D"] = beta_from_sums(h12["n"], h12["sx"], h12["sy"], h12["sxy"], h12["sxx"], MIN_DAYS_1Y)
    # standard error^2 of OLS_1Y_D (needed for the Vasicek shrinkage)
    n = h12["n"]
    var_x = h12["sxx"] - h12["sx"] ** 2 / n
    var_y = h12["syy"] - h12["sy"] ** 2 / n
    resid = var_y - grid["OLS_1Y_D"] ** 2 * var_x
    grid["SE2_1Y"] = (resid / (n - 2)) / var_x
    # Daily variances and covariance over the last year (per day, log returns).
    # Used in 05_portfolios.py for the minimum-variance portfolio's covariance
    # forecast: idiosyncratic variance = var_y - 2*beta*cov + beta^2*var_m.
    grid["VARY_1Y"] = (var_y / n).where(n >= MIN_DAYS_1Y)
    grid["VARM_1Y"] = (var_x / n).where(n >= MIN_DAYS_1Y)
    grid["COV_1Y"] = ((h12["sxy"] - h12["sx"] * h12["sy"] / n) / n).where(n >= MIN_DAYS_1Y)

    # --- EWMA beta: last 12 months of daily data, weight halves every 63 days ---
    # A day's weight relative to month t = its weight within its own month times
    # lam^(trading days between its month end and the end of month t).
    lam = 0.5 ** (1 / EWMA_HALFLIFE)
    wcols = ["w", "wx", "wy", "wxy", "wxx"]
    grid[wcols] = grid[wcols].fillna(0.0)
    ew = pd.DataFrame(0.0, index=grid.index, columns=wcols)
    g = grid.groupby("permno")
    for k in range(EWMA_WINDOW):                         # month t, t-1, ..., t-11
        past = g[wcols + ["cum_tdays"]].shift(k)
        scale = lam ** (grid["cum_tdays"] - past["cum_tdays"])
        ew += past[wcols].mul(scale, axis=0).fillna(0.0)
    W = ew["w"]
    cov = ew["wxy"] / W - (ew["wx"] / W) * (ew["wy"] / W)
    var = ew["wxx"] / W - (ew["wx"] / W) ** 2
    grid["EWMA"] = (cov / var).where(h12["n"] >= MIN_DAYS_1Y)

    # --- 5-year monthly beta (monthly log returns, last 60 months) ---
    y_m = np.log1p(grid["mthret"].astype(float).where(grid["mthret"] > -1))
    mm = pd.DataFrame({"permno": grid["permno"], "n": y_m.notna().astype(float),
                       "sx": grid["mkt_m"].where(y_m.notna()), "sy": y_m})
    mm["sxy"], mm["sxx"] = mm["sx"] * mm["sy"], mm["sx"] ** 2
    mm = mm.fillna(0.0)
    h60 = window_sum(mm, ["n", "sx", "sy", "sxy", "sxx"], 60)
    grid["OLS_5Y_M"] = beta_from_sums(h60["n"], h60["sx"], h60["sy"], h60["sxy"], h60["sxx"], MIN_MONTHS_5Y)

    # --- Return-based technical indicators (monthly excess log returns) ---
    ex = (y_m - grid["rf_m"])                            # monthly excess log return
    rr = pd.DataFrame({"permno": grid["permno"], "n": ex.notna().astype(float), "s": ex.fillna(0.0)})
    mom = window_sum(rr, ["n", "s"], 11, lag=1)          # months t-11 ... t-1 ("12-1")
    grid["MOM"] = np.expm1(mom["s"]).where(mom["n"] >= 8)
    ltr = window_sum(rr, ["n", "s"], 24, lag=12)         # months t-35 ... t-12
    grid["LTREV"] = np.expm1(ltr["s"]).where(ltr["n"] >= 18)
    grid["STREV"] = np.expm1(ex)                         # current month t
    hist = window_sum(rr, ["n"], 36, lag=1)              # valid returns in t-36 ... t-1
    grid["HIST36"] = hist["n"]

    # --- Size, trading activity, relative price ---
    grid["MCAP"] = grid["mthcap"].astype(float)          # $ thousands
    grid["ME"] = np.log(grid["MCAP"])
    grid["TO"] = np.log(grid["dvol"].where(grid["dvol"] > 0))
    grid["ILLIQ"] = grid["mthret"].astype(float).abs() / (grid["dvol"] / 1e6)   # per $ million
    maxcap12 = pd.concat([g["maxcap"].shift(k) for k in range(12)], axis=1).max(axis=1)
    # Relative price = end-of-month price / highest daily price in the last year.
    # Computed with market cap instead of price, because CRSP prices are not
    # adjusted for stock splits but market cap is unaffected by them.
    grid["RELPRC"] = grid["MCAP"] / maxcap12

    # Firm-level market equity (all share classes of a company, permco).
    grid["ME_FIRM"] = grid.groupby(["permco", "mi"])["MCAP"].transform("sum")
    return grid, mk


# ---------------------------------------------------------------------------
# 3. Accounting data (6-month lag) and earnings variability
# ---------------------------------------------------------------------------
def add_accounting(grid):
    fa = pd.read_parquet(RAW / "comp_funda.parquet")
    for c in fa.columns:
        if c not in ("gvkey", "datadate"):
            fa[c] = fa[c].astype(float)
    # Book equity (Fama-French 1992/1993 definition):
    #   shareholders' equity  = seq, else ceq + pstk, else at - lt
    #   preferred stock       = redemption value, else liquidating value, else par value
    #   book equity           = shareholders' equity + deferred taxes - preferred stock
    se = fa["seq"].fillna(fa["ceq"] + fa["pstk"]).fillna(fa["at"] - fa["lt"])
    ps = fa["pstkrv"].fillna(fa["pstkl"]).fillna(fa["pstk"]).fillna(0.0)
    fa["BE"] = se + fa["txditc"].fillna(0.0) - ps
    fa["GP"] = fa["revt"] - fa["cogs"]                    # gross profit
    fa["avail_mi"] = month_index(fa["datadate"]).astype("int64") + ACCOUNTING_LAG   # first usable month
    fa = fa.sort_values(["gvkey", "datadate"]).drop_duplicates(["gvkey", "datadate"], keep="last")

    # gvkey -> permno via our CUSIP link (docs/deviations.md, item 1).
    link = pd.read_parquet(RAW / "link_cusip.parquet")[["gvkey", "permno"]]
    link["permno"] = link["permno"].astype("int64")
    fa = fa.merge(link, on="gvkey", how="inner")

    keep = ["permno", "avail_mi", "datadate", "BE", "at", "sale", "ib", "GP", "sich"]
    fa = fa[keep].sort_values("avail_mi")
    # For each stock-month use the latest report that is already usable
    # (avail_mi <= month) and at most ACCOUNTING_MAX_AGE months old.
    left = grid[["permno", "mi"]].reset_index().sort_values("mi")
    merged = pd.merge_asof(left, fa, left_on="mi", right_on="avail_mi", by="permno",
                           direction="backward", tolerance=ACCOUNTING_MAX_AGE - 1)
    merged = merged.set_index("index").sort_index()
    for c in keep[1:]:
        grid[c] = merged[c]

    me = grid["ME_FIRM"] * 1e-3                         # $ millions, same unit as Compustat
    grid["BM"] = np.log(grid["BE"].where(grid["BE"] > 0) / me)
    grid["AT"] = np.log(grid["at"].where(grid["at"] > 0))
    grid["FINLEV"] = np.log(grid["at"].where(grid["at"] > 0) / me)
    grid["PROF"] = grid["GP"] / grid["BE"].where(grid["BE"] > 0)
    grid["SP"] = np.log(grid["sale"].where(grid["sale"] > 0) / me)

    # EP_VAR: log standard deviation of monthly earnings-to-price over the last
    # 36 months (needs 24), using the latest usable earnings each month.
    ep = grid["ib"] / me
    e = pd.DataFrame({"permno": grid["permno"], "n": ep.notna().astype(float),
                      "s": ep.fillna(0.0), "ss": (ep ** 2).fillna(0.0)})
    w = window_sum(e, ["n", "s", "ss"], 36)
    var = (w["ss"] - w["s"] ** 2 / w["n"]) / (w["n"] - 1)
    grid["EP_VAR"] = np.log(np.sqrt(var.where((w["n"] >= 24) & (var > 0))))
    return grid


# ---------------------------------------------------------------------------
# 4. Industries, default spread, sample filters, Vasicek, ranking
# ---------------------------------------------------------------------------
def ff48_map():
    """Read Ken French's Siccodes48.txt (ref_data/) into a SIC -> industry lookup."""
    lookup = np.full(10000, 48)                          # default: 48 "Other"
    ind = None
    for line in (ROOT / "ref_data" / "Siccodes48.txt").read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if not line.startswith(" " * 5) and parts[0].isdigit():   # industry header line
            ind = int(parts[0])
        elif "-" in parts[0] and ind is not None:                 # a SIC range line
            a, b = parts[0].split("-")
            lookup[int(a):int(b) + 1] = ind
    return lookup


def finalize(grid):
    # Industry: Compustat historical SIC if available, else CRSP SIC.
    sic = grid["sich"].fillna(grid["siccd"].astype(float)).fillna(-1).astype(int)
    grid["FF48"] = np.where((sic >= 0) & (sic < 10000), ff48_map()[sic.clip(0, 9999).to_numpy()], 48)

    # Default spread (Moody's BAA - AAA), known at the end of each month. The
    # WRDS series ends in Jan 2025; later months repeat the last value (these
    # months have no observed 12-month target, so they are never used in models).
    rates = pd.read_parquet(RAW / "frb_rates_monthly.parquet").dropna()
    rates["mi"] = month_index(pd.to_datetime(rates["date"]))
    dfy = (rates["baa"].astype(float) - rates["aaa"].astype(float)).groupby(rates["mi"]).last()
    dfy = dfy.reindex(range(dfy.index.min(), int(grid["mi"].max()) + 1)).ffill()
    grid["DFY"] = grid["mi"].map(dfy)

    # Sample filters (paper, Section III, following Cosemans et al. 2016).
    first_mi = month_index(pd.Series(pd.to_datetime([FIRST_PANEL_MONTH]))).iloc[0]
    keep = ((grid["mi"] >= first_mi)
            & grid["mthret"].notna() & grid["MCAP"].gt(0)
            & (grid["BE"] >= 0)                          # non-negative book equity
            & (grid["sale"] > 0)                         # positive net sales
            & (grid["dvol"] > 0)                         # positive dollar volume
            & (grid["HIST36"] == 36))                    # 36 months of past returns
    p = grid.loc[keep].copy()

    # Vasicek (1973) shrinkage of OLS_1Y_D towards the cross-sectional mean:
    #   weight on own beta = cross-sectional variance / (that + own sampling variance)
    m = p.groupby("mi")["OLS_1Y_D"]
    cs_mean, cs_var = m.transform("mean"), m.transform("var")
    wgt = cs_var / (cs_var + p["SE2_1Y"])
    p["VASICEK"] = wgt * p["OLS_1Y_D"] + (1 - wgt) * cs_mean

    # Cross-sectional preprocessing per month, for each predictor:
    #   winsorize at 0.5/99.5 percentiles -> rank -> map to [-1, 1] -> fill
    #   missing with the cross-sectional median (simplification, deviations.md).
    for c in PREDICTORS:
        p[c] = p[c].replace([np.inf, -np.inf], np.nan)
        q = p.groupby("mi")[c].quantile(list(WINSOR)).unstack()
        lo, hi = p["mi"].map(q[WINSOR[0]]), p["mi"].map(q[WINSOR[1]])
        x = p[c].clip(lo, hi)
        rank = x.groupby(p["mi"]).rank(method="average")
        cnt = x.groupby(p["mi"]).transform("count")
        r = 2 * (rank - 1) / (cnt - 1) - 1
        p["r_" + c] = r.fillna(r.groupby(p["mi"]).transform("median"))

    p["date"] = pd.to_datetime({"year": p["mi"] // 12, "month": p["mi"] % 12 + 1, "day": 1}) + pd.offsets.MonthEnd(0)
    cols = (["permno", "permco", "date", "mi", "MCAP", "BETA_FWD", "N_FWD",
             "OLS_1Y_D", "OLS_5Y_M", "EWMA", "VASICEK", "DFY", "FF48", "datadate", "avail_mi",
             "VARY_1Y", "VARM_1Y", "COV_1Y"]
            + [c for c in PREDICTORS if c not in ("OLS_1Y_D", "OLS_5Y_M")]
            + ["r_" + c for c in PREDICTORS])
    return p[cols].reset_index(drop=True)


def build(first_year=1965, last_year=2025, cutoff_mi=None):
    """Full pipeline; the look-ahead test calls this with a cutoff month."""
    grid, _ = build_panel(first_year, last_year, cutoff_mi)
    grid = add_accounting(grid)
    return finalize(grid)


if __name__ == "__main__":
    panel = build()
    OUT.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT / "panel.parquet", index=False)

    # Short summary to check that the numbers look sensible.
    per_month = panel.groupby("date")["permno"].size()
    has_t = panel["BETA_FWD"].notna()
    print(f"Saved panel: {len(panel):,} stock-months, {panel['permno'].nunique():,} stocks, "
          f"{panel['date'].min():%Y-%m} to {panel['date'].max():%Y-%m}")
    print(f"Stocks per month: mean {per_month.mean():.0f}, min {per_month.min()}, max {per_month.max()}")
    print(f"Rows with observed target: {has_t.sum():,} (last month {panel.loc[has_t, 'date'].max():%Y-%m})")
    print(panel.loc[has_t, ["BETA_FWD", "OLS_1Y_D", "OLS_5Y_M", "EWMA", "VASICEK"]].describe().round(3).T)
    print("Missing share of raw predictors (filled with the median after ranking):")
    print(panel[PREDICTORS].isna().mean().round(3).to_string())
