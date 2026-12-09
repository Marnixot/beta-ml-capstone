# Data inventory (step 1a)

Checked on 2026-12-05 with `scripts/00_check_access.py` (WRDS user `marnixot`, IE Business School subscription).
Only metadata and one-row MIN/MAX date queries were run, so no data was downloaded.
The raw script output is in `docs/data_inventory_raw.md`.

## Summary

| Data | Exact WRDS table | Access | Date column | First date | Last date | Rows (approx.) |
|---|---|---|---|---|---|---|
| CRSP daily stock file (CIZ v2) | `crsp.dsf_v2` | Yes | `dlycaldt` | 1925-12-31 | 2025-12-31 | 110.3 m |
| CRSP monthly stock file (CIZ v2) | `crsp.msf_v2` | Yes | `mthcaldt` | 1925-12-31 | 2025-12-31 | 5.2 m |
| CRSP security names/header history | `crsp.stksecurityinfohist` | Yes | `secinfostartdt` | 1925-12-31 | 2025-12-31 | 191 k |
| CRSP delisting information | `crsp.stkdelists` | Yes | `delistingdt` | 1926-02-24 | 2025-12-30 | 30 k |
| CRSP-Compustat link (CCM) | `crsp.ccmxpf_lnkhist` | **No** (permission denied for schema `crsp_a_ccm`) | `linkdt` | – | – | 123 k |
| Compustat annual fundamentals | `comp.funda` | Yes | `datadate` | 1950-06-30 | 2027-05-31 (see note) | 943 k |
| Fama-French daily factors | `ff.factors_daily` | Yes | `date` | 1926-07-01 | 2026-09-30 | 26 k |

**Key implication.** CRSP data currently end on **2025-12-31**. Since the target is beta over the next
12 months, the last forecast whose outcome is fully observed is made at the end of **December 2024**.
The post-sample test therefore covers forecasts made in 2020–2024 (the paper's last forecasts are from Dec 2019).

## What each table contains

**`crsp.dsf_v2` – daily stock file.** One row per stock (`permno`) per trading day. It holds the daily
return (`dlyret`, which includes dividends), price (`dlyprc`), market cap (`dlycap`), shares outstanding
(`shrout`), volume (`dlyvol`), and the classification flags we need to filter the universe. We use it for
the target (realised 12-month beta), the daily historical betas, turnover, Amihud illiquidity and
idiosyncratic volatility.

**`crsp.msf_v2` – monthly stock file.** The same stocks at the monthly frequency: monthly return
(`mthret`), price, market cap (`mthcap`). We use it for the 5-year monthly beta, momentum, reversal, size
and the value weights in the evaluation.

**`crsp.stksecurityinfohist` – security names/header history.** One row per stock per period in which its
descriptive information stays the same. It includes the name, ticker, CUSIP, SIC industry code (`siccd`),
exchange (`primaryexch`) and share type. This is the CIZ replacement for the legacy `stocknames`/`msenames`
tables. The legacy share codes 10/11 (US common stocks) correspond to `sharetype='NS'`,
`securitytype='EQTY'`, `securitysubtype='COM'`, `usincflg='Y'`, `issuertype in ('ACOR','CORP')`.
NYSE/AMEX/NASDAQ correspond to `primaryexch in ('N','A','Q')`.

**`crsp.stkdelists` – delisting information.** One row per delisting event: the date (`delistingdt`),
the reason (`delreasontype`, for example a merger or bankruptcy) and the delisting return (`delret`).
In CIZ, the delisting return is also already folded into the stock's last return in `dsf_v2`/`msf_v2`.
This table lets us check that and document it, which avoids survivorship bias.

**`crsp.ccmxpf_lnkhist` – CRSP-Compustat link.** This table maps a Compustat firm (`gvkey`) to a CRSP
stock (`permno`) with valid-from/to dates. **IE's subscription does not include it.** We checked all
other CCM tables (`crsp.ccmxpf_linktable`, `crsp.linkhistory`, etc.) and they are blocked too.
`wrdsappssamp_all.ccmxpf_lnkhist` is readable, but it is only a sample (1,909 firms, links up to 2013),
so it cannot be used. **Fallback:** link by CUSIP. Compustat's `comp.security` has the CUSIP of each
security (readable, 58,916 firms), and CRSP's `stksecurityinfohist` has the CUSIP history. Matching
on the first 8 CUSIP digits is a standard alternative in the literature. It must be documented as a
deviation from the paper.

**`comp.funda` – Compustat annual fundamentals.** One row per firm (`gvkey`) per fiscal year (`datadate`
is the fiscal year-end). It contains about 950 balance-sheet and income-statement items. We filter it with
`indfmt='INDL', datafmt='STD', popsrc='D', consol='C'`. We use it for book-to-market, total assets,
leverage, profitability, earnings variability and sales-to-price, each lagged 6 months after `datadate`.
*Note:* one record has a `datadate` after today (2027-05-31). This is probably a data error or a planned
fiscal year-end. The 6-month lag rule makes it harmless, but we will drop dates after the sample end.

**`ff.factors_daily` – Fama-French daily factors.** One row per trading day. It contains the market excess
return (`mktrf`), the risk-free rate (`rf`), `smb`, `hml` and momentum (`umd`). The market return used for
all betas is `mktrf + rf`. It runs to 2026-09-30, so it is longer than CRSP and is not a constraint.

## Open points
1. ~~Decide on the CCM fallback.~~ Decided 2026-12-05: use the CUSIP link (see `docs/deviations.md`, item 1).
2. LightGBM needs the `libomp` system library on this Mac. This is parked until the modelling step
   (Colab has it).

## Step 1b downloads (data/raw/, 2026-12-05)

Made with `scripts/01_data.py`. The universe filter is US common stocks on NYSE/AMEX/NASDAQ
(CIZ fields, see the script).

| File | Source | Rows | Notes |
|---|---|---|---|
| `crsp_monthly.parquet` | `crsp.msf_v2`, from 1960 | 3,530,662 | universe filter applied |
| `crsp_names.parquet` | `crsp.stksecurityinfohist` | 191,048 | whole table |
| `crsp_delists.parquet` | `crsp.stkdelists` | 29,833 | whole table |
| `comp_funda.parquet` | `comp.funda`, from 1960, standard filters | 592,125 | 21 items |
| `comp_security.parquet` / `comp_company.parquet` | `comp.security` / `comp.company` | 78,306 / 58,916 | CUSIPs, primary US issue |
| `ff_daily.parquet` | `ff.factors_daily` | 26,338 | mktrf, rf, smb, hml, umd |
| `frb_rates_monthly.parquet` | `frb.rates_monthly` | 1,274 | Moody's BAA and AAA (default spread) |
| `link_cusip.parquet` | built (CUSIP link) | 33,467 | see below |
| `crsp_daily/crsp_daily_2020.parquet` | `crsp.dsf_v2`, test year | 912,272 | 3,918 stocks, 253 days |

**Checks**
- CUSIP link coverage: 80.9% of the 26,460 universe stocks, **96.2% of average market cap**.
  The unmatched stocks are mostly small firms without Compustat coverage.
- CUSIP link accuracy against the readable CCM sample (`wrdsappssamp_all.ccmxpf_lnkhist`, 1,927 links):
  94.9% of those permnos are found, and 96.1% of those get the same gvkey as CCM.
- Delisting returns: for all 20,051 stocks with a delisting return in their last month, `mthret` is not
  missing, which confirms that CIZ folds the delisting return into the regular return.
- Daily 2020: no duplicate stock-days, 0.04% missing returns, NASDAQ 62% / NYSE 34% / AMEX 4% of rows.

**Full daily download (2026-12-05):** `crsp_daily/crsp_daily_1965.parquet` … `crsp_daily_2025.parquet`
(61 files, **71,742,187 rows**, 1.2 GB, about 20 minutes). Examples: 1965 has 2,168 stocks (NYSE/AMEX only,
since NASDAQ enters CRSP in Dec 1972), 1980 has 5,064, 2000 has 7,235 (the peak), 2008 has 4,733 and
2025 has 3,962.

## Step 2: feature panel (data/processed/panel.parquet, 2026-12-06)

Made with `scripts/02_features.py` (about 7 minutes). Look-ahead checks are in `tests/test_no_lookahead.py` (all pass).

- 1,959,669 stock-months, 15,639 stocks, Jan 1970 to Dec 2025. On average 2,916 stocks per month
  (min 1,255, max 4,497).
- Target (`BETA_FWD`) observed for 1,836,312 rows. The last forecast month with a full 12-month target is Dec 2024.
- The value-weighted average realised beta is 1.01, as it should be (the market has a beta of 1).
- Sanity check against the paper (Table 2, value-weighted MSE in %, forecasts Dec 1979–Dec 2019):

| | OLS_5Y_M | OLS_1Y_D | EWMA | VASICEK |
|---|---|---|---|---|
| Paper | 19.17 | 9.70 | 9.55 / 9.44 (S / L) | 8.91 |
| This replication | 22.61 | 10.70 | 10.79 | 10.08 |

  The ranking of the benchmarks is the same, and the levels are about 10% higher (larger sample, see deviations.md item 14).
