"""
00_check_access.py  -  Step 1a: WRDS data access check and inventory.

What this script does (no large downloads):
  1. Logs in to WRDS using the password saved in ~/.pgpass (never in code).
  2. For each table we need, checks that the table exists and that we may read it.
  3. Asks WRDS for the first and last date in the table (MIN/MAX).
     WRDS computes this on its own servers, so only ONE row comes back.
  4. Prints the number of columns and a few column names, so we know the layout.
  5. Writes everything to docs/data_inventory_raw.md for the inventory document.

Run with:  .venv/bin/python scripts/00_check_access.py
"""

import os                        # to read the optional WRDS_USERNAME environment variable
import time                      # to measure how long each query takes
from pathlib import Path         # to build file paths that work on any computer

import wrds                      # official WRDS client (uses ~/.pgpass for the login)

# ---------------------------------------------------------------------------
# The tables we want to check.
# Each entry: (description, library, table, date column, extra SQL filter).
# The date column is the one that tells us which period the table covers.
# The extra filter is used only for comp.funda, to count the standard
# industrial annual records we will actually use (see CLAUDE.md).
# ---------------------------------------------------------------------------
TABLES = [
    ("CRSP daily stock file (CIZ v2)",       "crsp", "dsf_v2",               "dlycaldt",       ""),
    ("CRSP monthly stock file (CIZ v2)",     "crsp", "msf_v2",               "mthcaldt",       ""),
    ("CRSP security names/header history",   "crsp", "stksecurityinfohist",  "secinfostartdt", ""),
    ("CRSP delisting information",           "crsp", "stkdelists",           "delistingdt",    ""),
    ("CRSP-Compustat link table (CCM)",      "crsp", "ccmxpf_lnkhist",       "linkdt",         ""),
    ("Compustat annual fundamentals",        "comp", "funda",                "datadate",
     "WHERE indfmt='INDL' AND datafmt='STD' AND popsrc='D' AND consol='C'"),
    ("Fama-French daily factors",            "ff",   "factors_daily",        "date",           ""),
]

# Where the raw results are written (a Markdown table we copy into the inventory).
OUT_FILE = Path(__file__).resolve().parent.parent / "docs" / "data_inventory_raw.md"


def main():
    # Open the connection. The PASSWORD is never in the code: the wrds package
    # reads it from ~/.pgpass, which only this Mac user can read.
    # The username is not secret, but it differs from the Mac login name
    # ("marnixotto"), so we pass it explicitly. It can be overridden with the
    # WRDS_USERNAME environment variable (useful later in Colab).
    username = os.environ.get("WRDS_USERNAME", "marnixot")
    db = wrds.Connection(wrds_username=username)

    # Ask WRDS which libraries (databases) this account can see.
    libraries = set(db.list_libraries())

    rows = []  # results collected here, one row per table
    for desc, lib, table, date_col, where in TABLES:
        print(f"\n=== {desc}: {lib}.{table} ===")

        # Step A: is the library visible to our account at all?
        if lib not in libraries:
            print(f"  NO ACCESS: library '{lib}' is not available to this account")
            rows.append((desc, f"{lib}.{table}", "no access to library", "", "", ""))
            continue

        # Step B: does the table exist in that library? (confirms the exact name)
        if table not in db.list_tables(library=lib):
            print(f"  NOT FOUND: table '{table}' does not exist in library '{lib}'")
            rows.append((desc, f"{lib}.{table}", "table not found", "", "", ""))
            continue

        # Step C: read the column list (metadata only, no data rows).
        cols = db.describe_table(library=lib, table=table)
        n_cols = len(cols)
        first_cols = ", ".join(cols["name"].head(8))

        # Step D: the small query. MIN and MAX of the date column are computed
        # on the WRDS server; we receive a single row with two dates.
        sql = f"SELECT MIN({date_col}) AS first_date, MAX({date_col}) AS last_date FROM {lib}.{table} {where}"
        start = time.time()
        try:
            res = db.raw_sql(sql)
        except Exception as err:          # e.g. permission denied on this table
            print(f"  QUERY FAILED: {err}")
            rows.append((desc, f"{lib}.{table}", f"query failed: {type(err).__name__}", "", "", ""))
            db.connection.rollback()      # reset the connection after an error
            continue
        secs = time.time() - start

        first, last = res.loc[0, "first_date"], res.loc[0, "last_date"]
        print(f"  access OK | {date_col}: {first} -> {last} | {n_cols} columns | {secs:.1f}s")
        print(f"  first columns: {first_cols}")
        rows.append((desc, f"{lib}.{table}", "OK", f"{date_col}", f"{first} to {last}", f"{n_cols}"))

    db.close()  # always close the connection when done

    # Write a Markdown table with the results.
    lines = ["| Data | Exact table | Access | Date column | First to last date | Columns |",
             "|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    OUT_FILE.parent.mkdir(exist_ok=True)
    OUT_FILE.write_text("\n".join(lines) + "\n")
    print(f"\nSaved results to {OUT_FILE}")


# Run main() only when the file is executed directly (not when imported).
if __name__ == "__main__":
    main()
