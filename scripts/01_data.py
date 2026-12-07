"""
01_data.py  -  Step 1b: download the raw data from WRDS and save it as parquet.

What this script does
  small  : downloads the small tables (monthly stock file, security names
           history, delistings, Compustat annual + security, Fama-French
           daily factors, Moody's BAA/AAA yields for the default spread)
           and builds the CUSIP-based CRSP-Compustat link.
  ff5    : downloads only the Fama-French 5 factors (added in step 5).
  link   : rebuilds only the CUSIP link from the saved files (no WRDS).
  daily  : downloads the CRSP daily stock file one calendar year at a time.
           A year that is already saved is skipped, so the download can be
           stopped and restarted safely.

Usage (from the project folder):
  .venv/bin/python scripts/01_data.py small
  .venv/bin/python scripts/01_data.py daily 2020 2020     # one test year
  .venv/bin/python scripts/01_data.py daily 1965 2025     # full sample

Everything goes to data/raw/ (ignored by Git: WRDS data may not be shared).
The password is never in this file: the wrds package reads it from ~/.pgpass.
"""

import os                        # environment variables (WRDS username)
import sys                       # read the command-line arguments
import time                      # time each download
from pathlib import Path         # file paths that work on every computer

import pandas as pd              # tables (DataFrames)
import wrds                      # WRDS database client

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent      # the project folder
RAW = ROOT / "data" / "raw"                        # where raw files are saved
DAILY_DIR = RAW / "crsp_daily"                     # one parquet file per year

MONTHLY_START = "1960-01-01"   # monthly data start: 5 years before the daily
                               # data, so 5-year monthly betas exist early on
COMPUSTAT_START = "1960-01-01" # accounting data start (needs a few years of
                               # history for earnings variability)

# The universe filter: US common stocks on NYSE, AMEX and NASDAQ.
# This is WRDS's own translation of the legacy CRSP share codes 10/11 and
# exchange codes 1/2/3 into the new CIZ (version 2) fields:
#   sharetype='NS'          ordinary (not special) shares
#   securitytype='EQTY'     equity
#   securitysubtype='COM'   common stock (excludes ETFs, REITs, ADRs, funds)
#   usincflg='Y'            incorporated in the US
#   issuertype ACOR/CORP    issued by a company (not a fund or trust)
#   primaryexch N/A/Q       NYSE / AMEX (NYSE American) / NASDAQ
#   conditionaltype='RW'    regular-way trading (not "when issued")
#   tradingstatusflg='A'    actively trading
# Delisted stocks stay in: the filter is applied to each row while the stock
# was listed, so a stock that later disappears keeps all its history.
UNIVERSE_SQL = """
        sharetype = 'NS'
    AND securitytype = 'EQTY'
    AND securitysubtype = 'COM'
    AND usincflg = 'Y'
    AND issuertype IN ('ACOR', 'CORP')
    AND primaryexch IN ('N', 'A', 'Q')
    AND conditionaltype = 'RW'
    AND tradingstatusflg = 'A'
"""

# Compustat items needed for the accounting predictors (see CLAUDE.md):
#   book-to-market : seq, ceq, txditc, pstk, pstkrv, pstkl, at, lt
#   total assets   : at
#   leverage       : lt, dltt, dlc, at
#   profitability  : ib, ni, oibdp, revt, cogs, xsga, xint
#   earnings var.  : ib (5-year history)
#   sales-to-price : sale (with CRSP market cap)
#   also           : csho, prcc_f (Compustat share count and price, for checks),
#                    sich (historical SIC code, for industries)
FUNDA_ITEMS = ["at", "lt", "seq", "ceq", "txditc", "pstk", "pstkrv", "pstkl",
               "dltt", "dlc", "sale", "revt", "cogs", "xsga", "xint",
               "ib", "ni", "oibdp", "csho", "prcc_f", "sich"]


def connect():
    """Open a WRDS connection (password from ~/.pgpass, never in code)."""
    username = os.environ.get("WRDS_USERNAME", "marnixot")
    return wrds.Connection(wrds_username=username)


def save(df, name):
    """Save a table to data/raw/<name>.parquet and print its size."""
    path = RAW / f"{name}.parquet"
    df.to_parquet(path, index=False)
    print(f"  saved {name}: {len(df):,} rows, {df.shape[1]} columns -> {path.name}")


# ---------------------------------------------------------------------------
# Small tables
# ---------------------------------------------------------------------------
def download_small(db):
    RAW.mkdir(parents=True, exist_ok=True)

    # 1. CRSP monthly stock file, our universe only.
    #    mthret already includes the delisting return in the delisting month (CIZ).
    print("CRSP monthly stock file (msf_v2)")
    msf = db.raw_sql(f"""
        SELECT permno, permco, mthcaldt, mthret, mthretx, mthprc, mthcap,
               shrout, mthvol, primaryexch, siccd, cusip, hdrcusip, ticker
        FROM crsp.msf_v2
        WHERE mthcaldt >= '{MONTHLY_START}' AND {UNIVERSE_SQL}
    """, date_cols=["mthcaldt"])
    save(msf, "crsp_monthly")

    # 2. Security names/header history: whole table (small). Used for CUSIP
    #    history (link to Compustat), exchange and industry over time.
    print("CRSP security info history (stksecurityinfohist)")
    names = db.raw_sql("""
        SELECT permno, permco, secinfostartdt, secinfoenddt, securitybegdt,
               securityenddt, hdrcusip, cusip, ticker, securitynm, issuernm,
               primaryexch, sharetype, securitytype, securitysubtype,
               usincflg, issuertype, siccd
        FROM crsp.stksecurityinfohist
    """, date_cols=["secinfostartdt", "secinfoenddt", "securitybegdt", "securityenddt"])
    save(names, "crsp_names")

    # 3. Delistings: whole table (small). Delisting date, reason and return.
    print("CRSP delistings (stkdelists)")
    dl = db.raw_sql("""
        SELECT permno, delistingdt, delactiontype, delstatustype,
               delreasontype, delret, delretmisstype
        FROM crsp.stkdelists
    """, date_cols=["delistingdt"])
    save(dl, "crsp_delists")

    # 4. Compustat annual fundamentals with the standard filters.
    print("Compustat annual fundamentals (comp.funda)")
    funda = db.raw_sql(f"""
        SELECT gvkey, datadate, fyear, fyr, {", ".join(FUNDA_ITEMS)}
        FROM comp.funda
        WHERE indfmt = 'INDL' AND datafmt = 'STD' AND popsrc = 'D'
          AND consol = 'C' AND datadate >= '{COMPUSTAT_START}'
    """, date_cols=["datadate"])
    save(funda, "comp_funda")

    # 5. Compustat security table: the CUSIP of each security (for the link)
    #    and company table: the primary US issue of each firm (priusa).
    print("Compustat security + company (CUSIPs, primary issue)")
    sec = db.raw_sql("SELECT gvkey, iid, cusip, tic, excntry FROM comp.security")
    save(sec, "comp_security")
    comp = db.raw_sql("SELECT gvkey, conm, priusa, fic, loc FROM comp.company")
    save(comp, "comp_company")

    # 6. Fama-French daily factors: market excess return and risk-free rate.
    print("Fama-French daily factors (ff.factors_daily)")
    ff = db.raw_sql("SELECT date, mktrf, smb, hml, rf, umd FROM ff.factors_daily",
                    date_cols=["date"])
    save(ff, "ff_daily")

    download_ff5(db)

    # 7. Moody's BAA and AAA corporate bond yields (Federal Reserve data on
    #    WRDS). Default spread = BAA - AAA.
    print("Moody's BAA/AAA yields (frb.rates_monthly)")
    rates = db.raw_sql("SELECT date, baa, aaa FROM frb.rates_monthly", date_cols=["date"])
    save(rates, "frb_rates_monthly")

    build_cusip_link(msf, names, sec, comp)


def link_from_saved():
    """Rebuild only the CUSIP link from the files already in data/raw."""
    read = lambda name: pd.read_parquet(RAW / f"{name}.parquet")
    build_cusip_link(read("crsp_monthly"), read("crsp_names"),
                     read("comp_security"), read("comp_company"))


def download_ff5(db):
    """Fama-French 5 factors, monthly (for the portfolio alphas in 05_portfolios.py)."""
    print("Fama-French 5 factors, monthly (ff.fivefactors_monthly)")
    ff5 = db.raw_sql("SELECT * FROM ff.fivefactors_monthly", date_cols=["date"])
    save(ff5, "ff5_monthly")


# ---------------------------------------------------------------------------
# CUSIP link (replaces the CCM link table, which IE does not subscribe to)
# ---------------------------------------------------------------------------
def build_cusip_link(msf, names, sec, comp):
    """
    Link Compustat firms (gvkey) to CRSP stocks (permno) via the CUSIP.

    A CUSIP is a 9-character security identifier: 6 characters identify the
    issuer, 2 the specific issue, 1 is a check digit. CRSP stores the first
    8 characters, Compustat all 9. So we match on the first 8.
    Compustat keeps only the *current* CUSIP, so we compare it with every
    CUSIP the stock ever had in CRSP (the history in crsp_names), which also
    catches firms whose CUSIP changed (e.g. after a name change).
    See docs/deviations.md, item 1.
    """
    print("Building CUSIP link")
    sec = sec.dropna(subset=["cusip"]).copy()
    sec["cusip8"] = sec["cusip"].str[:8]               # 9 -> 8 characters

    # All (permno, cusip8) pairs ever seen in CRSP: historical and header CUSIP.
    crsp_cusips = pd.concat([
        names[["permno", "cusip"]].rename(columns={"cusip": "cusip8"}),
        names[["permno", "hdrcusip"]].rename(columns={"hdrcusip": "cusip8"}),
    ]).dropna().drop_duplicates()

    link = sec.merge(crsp_cusips, on="cusip8", how="inner")

    # A firm can have several share classes (iid). Prefer its primary US issue
    # (comp.company.priusa); if that is not matched, keep the other match.
    link = link.merge(comp[["gvkey", "priusa"]], on="gvkey", how="left")
    # (fillna: a missing priusa counts as "not the primary issue")
    link["primary"] = (link["iid"] == link["priusa"]).fillna(False).astype(int)
    link = (link.sort_values(["permno", "primary"], ascending=[True, False])
                .drop_duplicates("permno"))           # one gvkey per permno

    # Validity period: the life of the CRSP security.
    life = names.groupby("permno").agg(linkdt=("securitybegdt", "min"),
                                       linkenddt=("securityenddt", "max")).reset_index()
    link = link.merge(life, on="permno", how="left")
    link = link[["gvkey", "iid", "permno", "cusip8", "primary", "linkdt", "linkenddt"]]
    save(link, "link_cusip")

    # Match rate: share of the CRSP common stocks in our universe with a gvkey,
    # overall and weighted by market cap (what matters for value-weighted MSE).
    univ = msf.groupby("permno")["mthcap"].mean().rename("avgcap").reset_index()
    univ["matched"] = univ["permno"].isin(link["permno"])
    rate = univ["matched"].mean()
    vw = (univ["avgcap"] * univ["matched"]).sum() / univ["avgcap"].sum()
    print(f"  CRSP stocks in universe: {len(univ):,} | matched to Compustat: "
          f"{rate:.1%} of stocks, {vw:.1%} of average market cap")
    print(f"  permnos linked to >1 gvkey before de-duplication are resolved by primary issue")


# ---------------------------------------------------------------------------
# Daily stock file, one year at a time
# ---------------------------------------------------------------------------
def download_daily(db, first_year, last_year):
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    for year in range(first_year, last_year + 1):
        path = DAILY_DIR / f"crsp_daily_{year}.parquet"
        if path.exists():                       # already downloaded: skip it
            print(f"  {year}: already saved, skipping")
            continue
        start = time.time()
        # dlyret: daily total return (incl. dividends; CIZ also folds in the
        # delisting return). dlyprc can be negative in legacy CRSP when it is a
        # bid/ask midpoint; in CIZ it is positive and dlyprcflg says why.
        # dlycap: market cap in $ thousands. dlyvol: shares traded.
        df = db.raw_sql(f"""
            SELECT permno, dlycaldt, dlyret, dlyretx, dlyprc, dlyprcflg,
                   dlycap, shrout, dlyvol, primaryexch, siccd
            FROM crsp.dsf_v2
            WHERE dlycaldt BETWEEN '{year}-01-01' AND '{year}-12-31'
              AND {UNIVERSE_SQL}
        """, date_cols=["dlycaldt"])
        # Store as float32 where precision is not needed, to save disk space.
        for col in ["dlyprc", "dlycap", "shrout", "dlyvol"]:
            df[col] = df[col].astype("float32")
        df.to_parquet(path, index=False)
        print(f"  {year}: {len(df):,} rows, {df['permno'].nunique():,} stocks, "
              f"{path.stat().st_size / 1e6:.0f} MB, {time.time() - start:.0f}s")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else ""
    if task == "ff5":             # added in step 5: only the 5-factor file
        db = connect()
        download_ff5(db)
        db.close()
        sys.exit()
    if task == "link":            # works offline: no WRDS connection needed
        link_from_saved()
        sys.exit()
    db = connect()
    try:
        if task == "small":
            download_small(db)
        elif task == "daily":
            download_daily(db, int(sys.argv[2]), int(sys.argv[3]))
        else:
            print(__doc__)
    finally:
        db.close()   # always close the connection, even after an error
