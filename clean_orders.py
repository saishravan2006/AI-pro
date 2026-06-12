"""
=============================================================================
  Data Cleaning Pipeline  —  orders_v2.csv
  Role    : Expert Data Engineer
  Purpose : Ingest a messy order dataset, normalise every field, export a
            clean CSV (with email), and write a formatted report.md.
=============================================================================

Dependencies  (already installed)
------------
  pip install pandas python-dateutil

Run
---
  python clean_orders.py

What this script fixes
----------------------
  Names   → irregular capitalisation, leading / trailing / internal spaces
  Dates   → mixed formats: YYYY-MM-DD | DD/MM/YYYY | "Apr 10, 2026" | "Mar 6, 2026"
  Amounts → currency prefixes (Rs., INR, $, £, €), commas, string-type numbers
  Email   → passed through as-is (already clean in v2)
=============================================================================
"""

import re
import sys
import locale
from pathlib import Path
from datetime import date
import pandas as pd
from dateutil import parser as date_parser

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

INPUT_FILE   = "orders_v2.csv"    # switched to the new export with email column
OUTPUT_CSV   = "clean_orders.csv"
OUTPUT_REPORT = "report.md"


# ─────────────────────────────────────────────────────────────────────────────
#  INDIAN NUMBER FORMATTER  (e.g.  123456 → "1,23,456")
# ─────────────────────────────────────────────────────────────────────────────

def fmt_inr(amount: float) -> str:
    """
    Format a float using the Indian numbering system with the ₹ symbol.
    Indian grouping: last 3 digits, then groups of 2.
      e.g.  100000  →  ₹ 1,00,000
            9999    →  ₹ 9,999
            3449.5  →  ₹ 3,449.50
    """
    if pd.isna(amount):
        return "₹ —"
    # Split integer and decimal parts
    rounded = round(amount, 2)
    int_part = int(rounded)
    dec_part = rounded - int_part

    # Build Indian-style grouping on the integer portion
    s = str(int_part)
    if len(s) <= 3:
        grouped = s
    else:
        # Last 3 digits
        last3 = s[-3:]
        rest  = s[:-3]
        # Group the rest in pairs from the right
        pairs = []
        while len(rest) > 2:
            pairs.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            pairs.append(rest)
        pairs.reverse()
        grouped = ",".join(pairs) + "," + last3

    # Append decimal portion
    dec_str = f"{dec_part:.2f}"[1:]   # ".xx"
    return f"₹ {grouped}{dec_str}"


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 — LOAD
# ─────────────────────────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """Read the CSV; normalise column headers; bail out if file is missing."""
    try:
        df = pd.read_csv(filepath, dtype=str, keep_default_na=False)
        df.columns = df.columns.str.strip()
        print(f"  [✓] Loaded  '{filepath}'  →  {len(df)} rows, {len(df.columns)} columns")
        print(f"      Columns: {list(df.columns)}")
        return df
    except FileNotFoundError:
        sys.exit(
            f"\n  [✗] File not found: '{filepath}'\n"
            "      Make sure the script lives in the same folder as the CSV.\n"
        )


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2 — HELPER / TRANSFORMATION FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def clean_name(value: str) -> str:
    """
    Strip leading/trailing/internal whitespace and apply Title Case.
      '  ananya nair '  →  'Ananya Nair'
      'ROHAN SINGH'     →  'Rohan Singh'
    """
    if not isinstance(value, str) or value.strip() == "":
        return value
    return " ".join(value.split()).title()


def clean_email(value: str) -> str:
    """
    Strip whitespace and lowercase the email address.
    The v2 data is already clean, but we normalise anyway for safety.
    """
    if not isinstance(value, str) or value.strip() == "":
        return value
    return value.strip().lower()


# Pre-compiled regex to detect already-correct ISO dates → skip dateutil for these
_ISO_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')


def clean_date(value: str) -> str:
    """
    Parse any date string in the dataset and return ISO 8601 (YYYY-MM-DD).

    Formats handled:
      2026-03-22      → already ISO (short-circuited, no dateutil needed)
      15/03/2026      → DD/MM/YYYY  (dayfirst=True)
      03/04/2026      → DD/MM/YYYY  (dayfirst=True → April 3, not March 4)
      Apr 10, 2026    → text month, two-digit day (unambiguous)
      Mar 6, 2026     → text month, single-digit day (unambiguous)

    On failure the raw string is kept so the validation step can flag it.
    """
    if not isinstance(value, str) or value.strip() == "":
        return value
    v = value.strip()
    # Short-circuit: already in YYYY-MM-DD — return as-is, no parsing needed
    if _ISO_RE.match(v):
        return v
    try:
        # dayfirst=True: for ambiguous DD/MM vs MM/DD slash dates, prefer DD first
        parsed = date_parser.parse(v, dayfirst=True)
        return parsed.strftime("%Y-%m-%d")
    except (ValueError, OverflowError):
        return v


def clean_amount(value: str) -> float:
    """
    Convert a messy monetary string to a plain float.
      'Rs. 3499'  →  3499.0   (dot after Rs must be stripped too)
      'Rs 3499'   →  3499.0
      'INR 1299'  →  1299.0
      '9,999'     →  9999.0
      '3449.00'   →  3449.0

    BUG FIXED: the previous version used \b word boundaries around 'Rs\.?'
    which caused 'Rs. 3499' to only strip 'Rs' (the \b fails after the dot
    because dot→space is non-word to non-word, so it backtracks and drops
    the dot from the match), leaving '. 3499' → '.3499' → 0.3499.
    Fix: drop \b entirely — match currency literals directly, no boundaries.
    """
    if not isinstance(value, str) or value.strip() == "":
        return float("nan")

    raw = value.strip()

    # ── Strip currency codes/words (NO word-boundary anchors) ────────────────
    # The pattern covers the full prefix including an optional trailing dot.
    # Order matters: longer tokens (INR, USD …) before shorter ones (Rs).
    raw = re.sub(
        r'INR|USD|GBP|EUR|AED|SGD|Rs\.?|₹|\$|£|€',
        '', raw, flags=re.IGNORECASE
    )

    # ── Remove everything that isn't a digit, decimal point, or minus ────────
    raw = re.sub(r'[^\d.\-]', '', raw).strip()

    if raw in ("", "."):
        return float("nan")
    try:
        return float(raw)
    except ValueError:
        return float("nan")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3 — APPLY TRANSFORMATIONS
# ─────────────────────────────────────────────────────────────────────────────

def apply_transformations(df: pd.DataFrame) -> pd.DataFrame:
    """Run all cleaning functions and return the cleaned DataFrame."""
    print("\n  Applying transformations …")

    df["customer_name"] = df["customer_name"].apply(clean_name)
    print("    [✓] customer_name  →  whitespace stripped, Title Case applied")

    df["email"] = df["email"].apply(clean_email)
    print("    [✓] email          →  stripped & lowercased (carried through)")

    df["order_date"] = df["order_date"].apply(clean_date)
    print("    [✓] order_date     →  all formats unified to YYYY-MM-DD (ISO 8601)")

    df["amount"] = df["amount"].apply(clean_amount)
    print("    [✓] amount         →  currency symbols / commas removed, cast to float")

    return df


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 — VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def validate(df: pd.DataFrame) -> None:
    """Flag any rows where date or amount could not be parsed."""
    iso_pattern    = r"^\d{4}-\d{2}-\d{2}$"
    failed_dates   = df[~df["order_date"].str.match(iso_pattern, na=False)]
    failed_amounts = df[df["amount"].isna()]
    all_ok = True

    if not failed_dates.empty:
        all_ok = False
        print(f"\n  [!] WARNING — {len(failed_dates)} date(s) could not be parsed:")
        print(failed_dates[["order_id", "order_date"]].to_string(index=False))

    if not failed_amounts.empty:
        all_ok = False
        print(f"\n  [!] WARNING — {len(failed_amounts)} amount(s) could not be parsed:")
        print(failed_amounts[["order_id", "amount"]].to_string(index=False))

    if all_ok:
        print("    [✓] Validation passed — no unparseable dates or amounts")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5 — EXPORT CLEAN CSV
# ─────────────────────────────────────────────────────────────────────────────

def export_csv(df: pd.DataFrame, filepath: str) -> None:
    """Save the cleaned DataFrame to CSV (no row-index column)."""
    df.to_csv(filepath, index=False)
    print(f"\n  [✓] Clean CSV saved  →  '{filepath}'")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 6 — BUILD SUMMARY METRICS
# ─────────────────────────────────────────────────────────────────────────────

def build_metrics(df: pd.DataFrame) -> dict:
    """Compute all summary statistics and return them as a dictionary."""
    revenue_by_item = (
        df.groupby("item")["amount"]
        .agg(total_revenue="sum", order_count="count")
        .sort_values("total_revenue", ascending=False)
    )

    orders_by_customer = (
        df.groupby("customer_name")["amount"]
        .agg(total_spent="sum", order_count="count")
        .sort_values("total_spent", ascending=False)
        .head(5)
    )

    return {
        "total_orders":      len(df),
        "total_value":       df["amount"].sum(),
        "avg_value":         df["amount"].mean(),
        "min_row":           df.loc[df["amount"].idxmin()],
        "max_row":           df.loc[df["amount"].idxmax()],
        "date_start":        df["order_date"].min(),
        "date_end":          df["order_date"].max(),
        "unique_customers":  df["customer_name"].nunique(),
        "unique_items":      df["item"].nunique(),
        "top_item":          df["item"].value_counts().idxmax(),
        "revenue_by_item":   revenue_by_item,
        "top_customers":     orders_by_customer,
        "generated_on":      date.today().strftime("%d %B %Y"),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 7 — PRINT CONSOLE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(m: dict) -> None:
    """Print a rich summary to the console using Indian ₹ formatting."""
    bar = "=" * 64
    print(f"\n{bar}")
    print("  SUMMARY REPORT")
    print(bar)
    print(f"  Total Orders          :  {m['total_orders']}")
    print(f"  Total Order Value     :  {fmt_inr(m['total_value'])}")
    print(f"  Average Order Value   :  {fmt_inr(m['avg_value'])}")
    print(f"  Smallest Order        :  {fmt_inr(m['min_row']['amount'])}  ({m['min_row']['order_id']})")
    print(f"  Largest Order         :  {fmt_inr(m['max_row']['amount'])}  ({m['max_row']['order_id']})")
    print(f"  Date Range            :  {m['date_start']}  →  {m['date_end']}")
    print(f"  Unique Customers      :  {m['unique_customers']}")
    print(f"  Unique Items          :  {m['unique_items']}")
    print(f"  Most Ordered Item     :  {m['top_item']}")
    print(f"\n  Revenue by Item:")
    for item, row in m["revenue_by_item"].iterrows():
        print(f"    • {item:<22}  {fmt_inr(row['total_revenue'])}  ({int(row['order_count'])} orders)")
    print(bar)
    print("\n  [✓] Pipeline complete.\n")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 8 — WRITE report.md
# ─────────────────────────────────────────────────────────────────────────────

def write_report_md(m: dict, filepath: str) -> None:
    """
    Write a well-formatted Markdown report to report.md.
    All monetary values use Indian number formatting (₹ X,XX,XXX.XX).
    """
    # Build revenue-by-item table rows
    item_rows = ""
    for rank, (item, row) in enumerate(m["revenue_by_item"].iterrows(), start=1):
        item_rows += (
            f"| {rank} | {item} | {fmt_inr(row['total_revenue'])} "
            f"| {int(row['order_count'])} |\n"
        )

    # Build top-customers table rows
    cust_rows = ""
    for rank, (name, row) in enumerate(m["top_customers"].iterrows(), start=1):
        cust_rows += (
            f"| {rank} | {name} | {fmt_inr(row['total_spent'])} "
            f"| {int(row['order_count'])} |\n"
        )

    md = f"""# 📦 Order Data — Cleaning & Summary Report

> **Generated on:** {m['generated_on']}
> **Source file:** `orders_v2.csv` → cleaned to `clean_orders.csv`

---

## 1. Pipeline Overview

The raw export (`orders_v2.csv`) contained the following issues that were
automatically resolved by the cleaning pipeline:

| Field | Issues Found | Fix Applied |
|-------|-------------|-------------|
| `customer_name` | Irregular capitalisation, extra whitespace | Title Case + whitespace strip |
| `email` | Minor whitespace | Stripped & lowercased |
| `order_date` | Mixed formats (ISO, DD/MM/YYYY, text months) | Unified to **ISO 8601** `YYYY-MM-DD` |
| `amount` | Currency prefixes (`Rs.`, `INR`), commas, string types | Numeric `float`, displayed in **₹ Indian format** |

---

## 2. Key Metrics

| Metric | Value |
|--------|-------|
| **Total Orders** | {m['total_orders']} |
| **Total Order Value** | {fmt_inr(m['total_value'])} |
| **Average Order Value** | {fmt_inr(m['avg_value'])} |
| **Smallest Order** | {fmt_inr(m['min_row']['amount'])} ({m['min_row']['order_id']}) |
| **Largest Order** | {fmt_inr(m['max_row']['amount'])} ({m['max_row']['order_id']}) |
| **Date Range** | {m['date_start']} → {m['date_end']} |
| **Unique Customers** | {m['unique_customers']} |
| **Unique Product Types** | {m['unique_items']} |
| **Most Ordered Item** | {m['top_item']} |

---

## 3. Revenue by Product

| Rank | Item | Total Revenue | Orders |
|------|------|--------------|--------|
{item_rows}

---

## 4. Top 5 Customers by Spend

| Rank | Customer | Total Spent | Orders |
|------|----------|------------|--------|
{cust_rows}

---

## 5. Output Files

| File | Description |
|------|-------------|
| `clean_orders.csv` | Fully cleaned dataset with `email` column included |
| `report.md` | This summary report |

---

*Report auto-generated by `clean_orders.py`.*
"""

    Path(filepath).write_text(md, encoding="utf-8")
    print(f"  [✓] Report saved     →  '{filepath}'")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    bar = "=" * 64
    print(f"\n{bar}")
    print("  Order Data Cleaning Pipeline  (v2 — with email)")
    print(bar)

    df = load_data(INPUT_FILE)
    df = apply_transformations(df)
    validate(df)
    export_csv(df, OUTPUT_CSV)

    metrics = build_metrics(df)
    print_summary(metrics)
    write_report_md(metrics, OUTPUT_REPORT)


if __name__ == "__main__":
    main()
