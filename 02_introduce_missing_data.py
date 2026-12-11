"""
02_introduce_missing_data.py
----------------------------
Creates a separate working copy of the raw hockey dataset and introduces
approximately 5% controlled missing values (MCAR) in selected input-feature
columns: Team Name, GF, GA, and +/-.

Important safeguards:
- The original raw CSV (data/hockey_teams_raw.csv) is NEVER modified.
- Target-related columns (Wins, Win %) are strictly untouched.
- Year is kept complete so chronological train-test splitting by Year can be
  performed cleanly before fitting any imputer (preventing data leakage).

Group Members (BSEFall23 - Data Science):
- bsef23m524 Muhammad Haseeb
- bsef23m526 Abdullah
- bsef23m542 Muhammad Usman Tariq
- bsef23m546 Muhammad Zubair
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_CSV_PATH = DATA_DIR / "hockey_teams_raw.csv"
WORKING_CSV_PATH = DATA_DIR / "hockey_teams_missing_5pct.csv"
REPORT_PATH = DATA_DIR / "missing_data_report.json"

RANDOM_SEED = 42
MISSING_FRACTION = 0.05
SELECTED_INPUT_COLUMNS = ["Team Name", "GF", "GA", "+/-"]
PROTECTED_COLUMNS = ["Wins", "Win %", "Year", "Losses", "OT Losses"]


def main() -> None:
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {RAW_CSV_PATH}. Run 01_scrape_hockey_data.py first."
        )

    raw_df = pd.read_csv(RAW_CSV_PATH)
    working_df = raw_df.copy()

    rng = np.random.default_rng(RANDOM_SEED)
    n_rows = len(working_df)
    n_missing_per_col = int(round(n_rows * MISSING_FRACTION))

    column_details = {}
    for col in SELECTED_INPUT_COLUMNS:
        valid_indices = working_df.index[working_df[col].notna()].to_numpy()
        chosen_indices = rng.choice(valid_indices, size=n_missing_per_col, replace=False)
        working_df.loc[chosen_indices, col] = np.nan
        column_details[col] = {
            "introduced_missing_count": int(len(chosen_indices)),
            "introduced_missing_pct": round(100.0 * len(chosen_indices) / n_rows, 2),
            "total_missing_after": int(working_df[col].isna().sum()),
            "total_missing_pct_after": round(100.0 * working_df[col].isna().mean(), 2),
        }

    # Verify protected columns were not altered
    assert working_df["Wins"].equals(raw_df["Wins"]), "Wins column was unexpectedly modified!"
    assert working_df["Win %"].equals(raw_df["Win %"]), "Win % column was unexpectedly modified!"
    assert working_df["Year"].equals(raw_df["Year"]), "Year column was unexpectedly modified!"

    working_df.to_csv(WORKING_CSV_PATH, index=False)

    total_selected_cells = n_rows * len(SELECTED_INPUT_COLUMNS)
    total_introduced = sum(d["introduced_missing_count"] for d in column_details.values())

    report = {
        "random_seed": RANDOM_SEED,
        "mechanism": "Missing Completely At Random (MCAR) uniform random sampling without replacement per selected column",
        "target_missing_fraction": MISSING_FRACTION,
        "total_rows": int(n_rows),
        "selected_input_columns": SELECTED_INPUT_COLUMNS,
        "protected_columns": PROTECTED_COLUMNS,
        "reason_year_protected": "Kept complete to allow exact chronological train-test splitting by Year prior to fitting imputers (zero data leakage).",
        "total_selected_cells": int(total_selected_cells),
        "total_introduced_missing_cells": int(total_introduced),
        "overall_introduced_pct_in_selected_features": round(100.0 * total_introduced / total_selected_cells, 2),
        "per_column_summary": column_details,
        "raw_file_unchanged": str(RAW_CSV_PATH.name),
        "working_file_created": str(WORKING_CSV_PATH.name),
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Controlled missing-data working copy created successfully!")
    print(f"Working CSV saved to : {WORKING_CSV_PATH}")
    print(f"Report saved to      : {REPORT_PATH}")
    print(f"Overall introduced missingness across selected features: {report['overall_introduced_pct_in_selected_features']}%")
    print("\nMissing values per column in working dataset:")
    summary_df = pd.DataFrame(
        {
            "Missing Count": working_df.isna().sum(),
            "Missing %": (working_df.isna().mean() * 100).round(2),
        }
    )
    print(summary_df)


if __name__ == "__main__":
    main()
