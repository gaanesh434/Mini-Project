"""
Data Integrity Audit Script for mock_portfolio.csv
Validates headers, types, row count, and prints preview.
"""

import pandas as pd
from pathlib import Path


def run_audit():
    print("=" * 60)
    print("DATA INTEGRITY AUDIT: mock_portfolio.csv")
    print("=" * 60)

    csv_path = Path("data/structured/mock_portfolio.csv")
    print(f"\nFile path: {csv_path.resolve()}")
    print(f"File exists: {csv_path.exists()}")

    # Load CSV
    df = pd.read_csv(csv_path)

    # 1. Header Validation
    expected_cols = ["Client_Name", "Ticker", "Shares", "Performance_YTD", "Risk_Profile"]
    actual_cols = list(df.columns)
    print(f"\n--- Header Validation ---")
    print(f"Expected columns: {expected_cols}")
    print(f"Actual columns:   {actual_cols}")
    header_match = actual_cols == expected_cols
    status = "PASSED" if header_match else "FAILED"
    print(f"Header check: {status}")

    # 2. Type Check - Performance_YTD
    print(f"\n--- Type Check: Performance_YTD ---")
    perf_col = df["Performance_YTD"]
    print(f"Data type: {perf_col.dtype}")
    has_pct = perf_col.astype(str).str.contains("%").any()
    is_numeric = pd.api.types.is_numeric_dtype(perf_col)
    print(f"All numeric (no text): {is_numeric}")
    print(f'Contains "%" signs: {has_pct}')
    type_check = is_numeric and not has_pct
    status = "PASSED" if type_check else "FAILED"
    print(f"Type check: {status}")

    # 3. Row Count
    print(f"\n--- Row Count ---")
    row_count = len(df)
    print(f"Total rows: {row_count}")
    row_check = row_count >= 5
    status = "PASSED" if row_check else "FAILED"
    print(f"At least 5 rows: {status}")

    # 4. Print Preview (first 3 rows)
    print(f"\n--- Print Preview (First 3 Rows) ---")
    print(df.head(3).to_string(index=False))

    # 5. Unique clients
    print(f"\n--- Unique Clients ---")
    clients = df["Client_Name"].unique()
    print(f"Clients: {list(clients)}")
    print(f"Total unique clients: {len(clients)}")

    # Summary
    print("\n" + "=" * 60)
    all_passed = header_match and type_check and row_check
    if all_passed:
        print("DATA AUDIT COMPLETE - CSV IS STABLE")
    else:
        print("DATA AUDIT FAILED - CHECK ERRORS ABOVE")
    print("=" * 60)


if __name__ == "__main__":
    run_audit()
