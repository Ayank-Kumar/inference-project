# fetch_nse_tri.py
"""
Pull or stitch all 13 official NSE Total Return Index (TRI) CSVs into data/nse_tri/
matching the exact filenames expected by config.py and step1_module_a.py.

Usage:
  1) Automated pull from niftyindices.com:
       python fetch_nse_tri.py
       python fetch_nse_tri.py --start 2005-01-01 --chunked
  2) Stitch manually downloaded CSVs placed in data/raw_chunks/<SeriesName>/*.csv:
       python fetch_nse_tri.py --stitch
"""

import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

import config as cfg

BASE_PAGE = "https://www.niftyindices.com/reports/historical-data"
TRI_ENDPOINT = "https://www.niftyindices.com/Backpage.aspx/getTotalReturnIndexString"
RAW_CHUNKS_DIR = cfg.BASE_DIR / "data" / "raw_chunks"

# Browser-like User-Agent is mandatory; non-browser UAs stall until read timeout on niftyindices.com
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Content-Type": "application/json; charset=UTF-8",
    "X-Requested-With": "XMLHttpRequest",
    "Origin": "https://www.niftyindices.com",
    "Referer": BASE_PAGE,
}

# Candidate canonical names probed in order against niftyindices.com for each series in config.py
NSE_NAME_CANDIDATES: dict[str, list[str]] = {
    cfg.BENCHMARK_NAME: ["NIFTY 50"],
    "Financials":       ["NIFTY FINANCIAL SERVICES"],
    "IT":               ["NIFTY IT"],
    "Auto":             ["NIFTY AUTO"],
    "FMCG":             ["NIFTY FMCG"],
    "Pharma":           ["NIFTY PHARMA"],
    "Metal":            ["NIFTY METAL"],
    "Realty":           ["NIFTY REALTY"],
    "Media":            ["NIFTY MEDIA"],
    "OilGas":           ["NIFTY OIL & GAS", "NIFTY OIL AND GAS", "NIFTY OIL AND GAS INDEX"],
    "ConsDur":          ["NIFTY CONSUMER DURABLES", "NIFTY CONSUMER DURABLES INDEX"],
    "Power":            ["NIFTY POWER", "NIFTY POWER INDEX"],
    "Chemicals":        ["NIFTY CHEMICALS", "NIFTY CHEMICALS INDEX"],
}


def target_file_map() -> dict[str, Path]:
    """Return mapping of Clean_Name -> exact target CSV path expected by config.py."""
    mapping = {cfg.BENCHMARK_NAME: cfg.DATA_DIR / cfg.BENCHMARK_CSV}
    for clean_name, (csv_filename, _) in cfg.SECTOR_MAP.items():
        mapping[clean_name] = cfg.DATA_DIR / csv_filename
    return mapping


def fmt_nse_date(d: date) -> str:
    return d.strftime("%d-%b-%Y")


def post_tri_request(
    session: requests.Session,
    index_name: str,
    start_dt: date,
    end_dt: date,
    retries: int = 3,
    timeout: int = 45,
) -> list[dict]:
    """
    Call getTotalReturnIndexString. Note: ASP.NET requires `cinfo` to be a
    single-quoted string (NOT a nested JSON dict), and returns `d` doubly JSON-encoded.
    """
    cinfo_str = (
        f"{{'name':'{index_name}',"
        f"'startDate':'{fmt_nse_date(start_dt)}',"
        f"'endDate':'{fmt_nse_date(end_dt)}',"
        f"'indexName':'{index_name}'}}"
    )
    payload = json.dumps({"cinfo": cinfo_str})

    for attempt in range(1, retries + 1):
        try:
            resp = session.post(TRI_ENDPOINT, data=payload, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            raw_d = resp.json().get("d", "[]")
            rows = json.loads(raw_d) if isinstance(raw_d, str) else raw_d
            return rows if isinstance(rows, list) else []
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(
                    f"Request failed for '{index_name}' ({start_dt}..{end_dt}): {exc}"
                ) from exc
            time.sleep(1.5 * attempt)
    return []


def resolve_canonical_name(
    session: requests.Session, candidates: list[str], end_dt: date
) -> str | None:
    """Probe candidate names on a 45-day window to confirm the exact spelling NSE accepts."""
    probe_start = end_dt - timedelta(days=45)
    for cand in candidates:
        try:
            rows = post_tri_request(session, cand, probe_start, end_dt, retries=2, timeout=25)
            if rows:
                return cand
        except Exception:
            continue
        time.sleep(0.3)
    return None


def fetch_series_rows(
    session: requests.Session,
    index_name: str,
    start_dt: date,
    end_dt: date,
    force_chunked: bool = False,
) -> list[dict]:
    """Try single-call full-history fetch first; automatically fall back to 364-day chunks."""
    if not force_chunked:
        try:
            rows = post_tri_request(session, index_name, start_dt, end_dt, retries=2, timeout=60)
            if len(rows) > 250:
                return rows
        except Exception as exc:
            print(f"    Single-shot fetch failed ({exc}); falling back to 364-day chunks...")

    all_rows: list[dict] = []
    cur_start = start_dt
    while cur_start <= end_dt:
        cur_end = min(cur_start + timedelta(days=364), end_dt)
        chunk = post_tri_request(session, index_name, cur_start, cur_end, retries=3, timeout=45)
        if chunk:
            all_rows.extend(chunk)
        cur_start = cur_end + timedelta(days=1)
        time.sleep(0.45)
    return all_rows


def normalize_and_save(df_raw: pd.DataFrame, out_path: Path, index_label: str) -> dict:
    """Normalize columns, deduplicate dates, sort ascending, and save clean TRI CSV."""
    df = df_raw.copy()
    df.columns = [c.strip() for c in df.columns]

    date_col = next((c for c in df.columns if "date" in c.lower()), df.columns[0])
    tri_col = next(
        (c for c in df.columns if "total" in c.lower() or "tri" in c.lower()),
        next((c for c in df.columns if "close" in c.lower()), df.columns[-1]),
    )
    if "total" not in tri_col.lower() and "tri" not in tri_col.lower():
        print(f"    [WARN] '{index_label}' had no TotalReturnsIndex column; used '{tri_col}'.")

    out = pd.DataFrame(
        {
            "Date": pd.to_datetime(df[date_col], format="mixed", dayfirst=True, errors="coerce"),
            "Index Name": index_label,
            "TotalReturnsIndex": pd.to_numeric(
                df[tri_col].astype(str).str.replace(",", "", regex=False).str.strip(),
                errors="coerce",
            ),
        }
    )
    out = (
        out.dropna(subset=["Date", "TotalReturnsIndex"])
        .drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    return {
        "Series": index_label,
        "First_Date": out["Date"].iloc[0] if not out.empty else "EMPTY",
        "Last_Date": out["Date"].iloc[-1] if not out.empty else "EMPTY",
        "N_Rows": len(out),
        "Saved_File": out_path.name,
    }


def run_api_fetch(start_dt: date, end_dt: date, force_chunked: bool, overwrite: bool):
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    print(f"Seeding session cookies from {BASE_PAGE}...")
    try:
        session.get(BASE_PAGE, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=25)
    except Exception as exc:
        print(f"[WARN] Cookie warm-up warning (continuing anyway): {exc}")

    targets = target_file_map()
    summary_rows = []
    failed = []

    for clean_name, out_path in targets.items():
        if out_path.exists() and not overwrite:
            existing = pd.read_csv(out_path)
            print(f"[SKIP] {clean_name:12s} -> {out_path.name} already exists ({len(existing)} rows). Use --overwrite to refresh.")
            summary_rows.append(
                {
                    "Series": clean_name,
                    "Matched_NSE_Name": "(cached)",
                    "First_Date": existing["Date"].iloc[0],
                    "Last_Date": existing["Date"].iloc[-1],
                    "N_Rows": len(existing),
                    "Saved_File": out_path.name,
                }
            )
            continue

        candidates = NSE_NAME_CANDIDATES[clean_name]
        print(f"[FETCH] {clean_name:12s} | probing {candidates}...")
        matched = resolve_canonical_name(session, candidates, end_dt)
        if not matched:
            print(f"  [ERROR] None of {candidates} returned data from niftyindices.com.")
            failed.append(clean_name)
            continue

        rows = fetch_series_rows(session, matched, start_dt, end_dt, force_chunked=force_chunked)
        if not rows:
            print(f"  [ERROR] Matched '{matched}' returned 0 rows for {start_dt}..{end_dt}.")
            failed.append(clean_name)
            continue

        info = normalize_and_save(pd.DataFrame(rows), out_path, matched)
        info["Series"] = clean_name
        info["Matched_NSE_Name"] = matched
        summary_rows.append(info)
        print(f"  [OK] {matched} -> {info['First_Date']} to {info['Last_Date']} ({info['N_Rows']} rows)")
        time.sleep(0.5)

    print_fetch_summary(summary_rows, failed)


def run_manual_stitch():
    """
    Merge manually downloaded yearly CSVs located in:
      data/raw_chunks/<Clean_Name>/*.csv   (e.g. data/raw_chunks/NIFTY50/*.csv, data/raw_chunks/IT/*.csv)
    """
    targets = target_file_map()
    summary_rows = []
    missing = []

    for clean_name, out_path in targets.items():
        folder = RAW_CHUNKS_DIR / clean_name
        csv_files = sorted(folder.glob("*.csv")) if folder.exists() else []
        if not csv_files:
            missing.append(f"{clean_name} (expected folder: {folder})")
            continue

        frames = [pd.read_csv(f) for f in csv_files]
        merged = pd.concat(frames, ignore_index=True)
        info = normalize_and_save(merged, out_path, clean_name)
        info["Matched_NSE_Name"] = f"{len(csv_files)} stitched file(s)"
        summary_rows.append(info)
        print(f"[STITCHED] {clean_name:12s}: {len(csv_files)} files -> {info['First_Date']} to {info['Last_Date']} ({info['N_Rows']} rows)")

    print_fetch_summary(summary_rows, missing)


def print_fetch_summary(summary_rows: list[dict], failures: list[str]):
    print("\n=== NSE TRI DATA SUMMARY ===")
    if summary_rows:
        df_sum = pd.DataFrame(summary_rows)[
            ["Series", "Matched_NSE_Name", "First_Date", "Last_Date", "N_Rows", "Saved_File"]
        ]
        print(df_sum.to_string(index=False))
        valid_starts = [r["First_Date"] for r in summary_rows if r["First_Date"] != "EMPTY"]
        if len(valid_starts) == len(target_file_map()):
            common_start = max(valid_starts)
            print(f"\nAll 13 CSVs ready in {cfg.DATA_DIR}")
            print(f"Resulting Balanced Common_Start: {common_start}")
            if common_start > "2012-01-01":
                print(
                    "[CHECK] One or more sectors start after 2012. Inspect First_Date above "
                    "to see which index sets the common-inception boundary before running Step 1."
                )
    if failures:
        print("\n[ACTION NEEDED] The following series were not fetched/stitched:")
        for item in failures:
            print(f"  - {item}")


def main():
    parser = argparse.ArgumentParser(description="Fetch or stitch 13 official NSE TRI CSVs.")
    parser.add_argument("--start", default="2005-01-01", help="Start date YYYY-MM-DD (default: 2005-01-01)")
    parser.add_argument("--end", default=date.today().strftime("%Y-%m-%d"), help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--chunked", action="store_true", help="Force 364-day chunking instead of single-shot fetch")
    parser.add_argument("--overwrite", action="store_true", help="Re-download even if CSV already exists")
    parser.add_argument("--stitch", action="store_true", help="Stitch manual CSVs from data/raw_chunks/<Series>/")
    args = parser.parse_args()

    if args.stitch:
        run_manual_stitch()
    else:
        start_dt = date.fromisoformat(args.start)
        end_dt = date.fromisoformat(args.end)
        run_api_fetch(start_dt, end_dt, force_chunked=args.chunked, overwrite=args.overwrite)


if __name__ == "__main__":
    main()