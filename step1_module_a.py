# step1_module_a.py
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import config as cfg

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", context="talk")


def load_nse_tri_csv(filepath) -> pd.Series:
    """Parse standard niftyindices.com Historical/TRI CSV format robustly."""
    df = pd.read_csv(filepath)
    df.columns = [c.strip() for c in df.columns]

    date_col = next((c for c in df.columns if "date" in c.lower()), df.columns[0])
    # Prefer Total Returns Index column if present; otherwise Close
    val_col = next(
        (c for c in df.columns if "total" in c.lower() or "tri" in c.lower()),
        next((c for c in df.columns if "close" in c.lower()), df.columns[-1]),
    )

    df[date_col] = pd.to_datetime(df[date_col], format="mixed", dayfirst=True)
    df[val_col] = pd.to_numeric(
        df[val_col].astype(str).str.replace(",", "", regex=False), errors="coerce"
    )
    series = (
        df.dropna(subset=[date_col, val_col])
        .drop_duplicates(subset=[date_col])
        .set_index(date_col)[val_col]
        .sort_index()
    )
    return series


def load_raw_prices() -> pd.DataFrame:
    """Load NIFTY 50 benchmark + 12 sectors from NSE TRI CSVs or yfinance fallback."""
    series_dict = {}

    if cfg.DATA_SOURCE == "csv":
        bench_path = cfg.DATA_DIR / cfg.BENCHMARK_CSV
        if not bench_path.exists():
            raise FileNotFoundError(
                f"Missing {bench_path}. Download TRI CSVs from niftyindices.com "
                f"or set DATA_SOURCE = 'yfinance' in config.py for a quick dry run."
            )
        series_dict[cfg.BENCHMARK_NAME] = load_nse_tri_csv(bench_path)
        for name, (csv_file, _) in cfg.SECTOR_MAP.items():
            path = cfg.DATA_DIR / csv_file
            if not path.exists():
                raise FileNotFoundError(f"Missing sector CSV: {path}")
            series_dict[name] = load_nse_tri_csv(path)

    elif cfg.DATA_SOURCE == "yfinance":
        import yfinance as yf

        print(
            "[AUDIT WARNING] Using yfinance Price Return fallback. "
            "For final submission, switch to NSE TRI CSVs to avoid dividend omission "
            "and truncated early history."
        )
        tickers = {cfg.BENCHMARK_NAME: cfg.BENCHMARK_YF}
        tickers.update({name: yf_tkr for name, (_, yf_tkr) in cfg.SECTOR_MAP.items()})

        raw = yf.download(
            list(tickers.values()),
            start=cfg.START_DATE_HINT,
            auto_adjust=True,
            progress=False,
        )
        close_df = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        for clean_name, yf_tkr in tickers.items():
            if yf_tkr in close_df.columns:
                series_dict[clean_name] = close_df[yf_tkr].dropna().sort_index()
            else:
                raise ValueError(f"Ticker {yf_tkr} returned no data from yfinance.")
    else:
        raise ValueError("cfg.DATA_SOURCE must be 'csv' or 'yfinance'.")

    # Outer-join first so we can audit exact start dates & missingness before trimming
    raw_panel = pd.DataFrame(series_dict).sort_index()
    raw_panel.index.name = "Date"
    return raw_panel


def audit_and_clean_panel(raw_panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Handle missing early history via strict Common-Inception Trimming.
    Audit pre-trim start dates, post-trim dropouts, and apply at most 1-day ffill.
    """
    audit_rows = []
    for col in raw_panel.columns:
        s = raw_panel[col]
        first_dt = s.first_valid_index()
        last_dt = s.last_valid_index()
        audit_rows.append(
            {
                "Series": col,
                "First_Valid_Date": first_dt.strftime("%Y-%m-%d"),
                "Last_Valid_Date": last_dt.strftime("%Y-%m-%d"),
                "Raw_Valid_Obs": int(s.notna().sum()),
            }
        )

    # 1. Common inception date = latest start date across all 13 series
    common_start = max(raw_panel[c].first_valid_index() for c in raw_panel.columns)
    common_end = min(raw_panel[c].last_valid_index() for c in raw_panel.columns)

    # Align strictly to benchmark trading calendar within [common_start, common_end]
    bench_dates = raw_panel.loc[common_start:common_end, cfg.BENCHMARK_NAME].dropna().index
    panel = raw_panel.reindex(bench_dates).copy()

    # 2. Log post-inception missing ticks before limited ffill
    post_missing = panel.isna().sum()
    panel_ffill = panel.ffill(limit=1)
    ffilled_ticks = post_missing - panel_ffill.isna().sum()

    # Drop any remaining rows with multi-day missingness (never fabricate multi-day prices)
    clean_panel = panel_ffill.dropna(how="any")
    dropped_dates = len(panel) - len(clean_panel)

    audit_df = pd.DataFrame(audit_rows)
    audit_df["Common_Start"] = common_start.strftime("%Y-%m-%d")
    audit_df["Common_End"] = common_end.strftime("%Y-%m-%d")
    audit_df["Post_Inception_NaNs"] = audit_df["Series"].map(post_missing.to_dict())
    audit_df["SingleDay_FFilled"] = audit_df["Series"].map(ffilled_ticks.to_dict())
    audit_df["Dropped_MultiDay_Rows"] = dropped_dates
    audit_df["Final_Balanced_Obs"] = len(clean_panel)

    return clean_panel, audit_df


def detect_crash_regimes(
    bench_prices: pd.Series,
    threshold: float = cfg.CRASH_THRESHOLD,
    min_days: int = cfg.MIN_CRASH_DAYS,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Deterministic peak-to-trough crash detector on NIFTY 50:
    Each drawdown episode runs from an all-time high (DD=0) to the next all-time high.
    If min(DD) <= threshold, the crash phase is strictly (peak_date, trough_date].
    """
    running_max = bench_prices.cummax()
    dd = bench_prices / running_max - 1.0
    dates = bench_prices.index

    episodes = []
    peak_date = dates[0]
    trough_date = dates[0]
    min_dd = 0.0

    for i, dt in enumerate(dates):
        cur_dd = dd.iloc[i]
        if cur_dd == 0.0:
            if min_dd <= threshold:
                n_days = int(((dates > peak_date) & (dates <= trough_date)).sum())
                if n_days >= min_days:
                    episodes.append(
                        {
                            "Episode_ID": len(episodes) + 1,
                            "Peak_Date": peak_date,
                            "Trough_Date": trough_date,
                            "Recovery_Date": dt,
                            "Crash_Trading_Days": n_days,
                            "Max_Drawdown_Pct": round(min_dd * 100.0, 2),
                        }
                    )
            peak_date = dt
            trough_date = dt
            min_dd = 0.0
        else:
            if cur_dd < min_dd:
                min_dd = cur_dd
                trough_date = dt

    # Handle open drawdown at end of sample if it already breached threshold
    if min_dd <= threshold:
        n_days = int(((dates > peak_date) & (dates <= trough_date)).sum())
        if n_days >= min_days:
            episodes.append(
                {
                    "Episode_ID": len(episodes) + 1,
                    "Peak_Date": peak_date,
                    "Trough_Date": trough_date,
                    "Recovery_Date": pd.NaT,
                    "Crash_Trading_Days": n_days,
                    "Max_Drawdown_Pct": round(min_dd * 100.0, 2),
                }
            )

    episodes_df = pd.DataFrame(episodes)

    # Map every trading date to its crash Episode_ID (0 = Normal / Non-Crash)
    episode_id_series = pd.Series(0, index=dates, name="Episode_ID", dtype=int)
    for _, row in episodes_df.iterrows():
        mask = (dates > row["Peak_Date"]) & (dates <= row["Trough_Date"])
        episode_id_series.loc[mask] = int(row["Episode_ID"])

    return episodes_df, episode_id_series


def compute_normality_diagnostics(
    log_returns: pd.DataFrame, episode_ids: pd.Series
) -> pd.DataFrame:
    """Module A normality & fat-tail tests (Jarque-Bera & Shapiro-Wilk) by regime."""
    rows = []
    crash_mask = episode_ids.reindex(log_returns.index) > 0

    for regime_name, mask in [("Normal", ~crash_mask), ("Crash", crash_mask)]:
        sub = log_returns.loc[mask]
        for col in log_returns.columns:
            x = sub[col].dropna().to_numpy()
            jb_stat, jb_p = stats.jarque_bera(x)
            # Shapiro-Wilk caps at 5000 obs; subsample deterministically only if > 5000
            x_sw = x if len(x) <= 5000 else np.random.default_rng(cfg.RANDOM_SEED).choice(x, 5000, replace=False)
            sw_stat, sw_p = stats.shapiro(x_sw)
            rows.append(
                {
                    "Regime": regime_name,
                    "Series": col,
                    "N_Days": len(x),
                    "Ann_Mean_Pct": round(x.mean() * 252 * 100, 2),
                    "Ann_Vol_Pct": round(x.std(ddof=1) * np.sqrt(252) * 100, 2),
                    "Skewness": round(float(stats.skew(x)), 3),
                    "Excess_Kurtosis": round(float(stats.kurtosis(x)), 3),
                    "JB_Stat": round(float(jb_stat), 2),
                    "JB_pval": jb_p,
                    "Shapiro_W": round(float(sw_stat), 4),
                    "Shapiro_pval": sw_p,
                }
            )
    return pd.DataFrame(rows)


def plot_module_a_visuals(
    clean_prices: pd.DataFrame,
    log_returns: pd.DataFrame,
    episodes_df: pd.DataFrame,
    episode_ids: pd.Series,
):
    sectors = list(cfg.SECTOR_MAP.keys())
    crash_mask = episode_ids.reindex(log_returns.index) > 0

    # --- Figure 1: NIFTY 50 & Shaded Crash Regimes ---
    bench = clean_prices[cfg.BENCHMARK_NAME]
    dd = (bench / bench.cummax() - 1.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(bench.index, bench.values, color="#1f4e79", lw=1.6, label="NIFTY 50")
    ax1.set_yscale("log")
    ax1.set_ylabel("Index Level (Log Scale)")
    ax1.set_title("Module A: Rule-Based Market Crash Regimes (NIFTY 50 Drawdown <= -15%)")

    ax2.fill_between(dd.index, dd.values, 0, color="#c0392b", alpha=0.25)
    ax2.plot(dd.index, dd.values, color="#c0392b", lw=1.0)
    ax2.axhline(cfg.CRASH_THRESHOLD * 100, color="black", ls="--", lw=1.1, label="-15% Threshold")
    ax2.set_ylabel("Drawdown (%)")

    for _, row in episodes_df.iterrows():
        for ax in (ax1, ax2):
            ax.axvspan(row["Peak_Date"], row["Trough_Date"], color="#e74c3c", alpha=0.22)
        ax1.annotate(
            f"C{int(row['Episode_ID'])}: {row['Max_Drawdown_Pct']:.0f}%",
            xy=(row["Trough_Date"], bench.loc[row["Trough_Date"]]),
            xytext=(0, -18),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#922b21",
        )
    ax2.legend(loc="lower left", fontsize=10)
    plt.tight_layout()
    plt.savefig(cfg.OUT_DIR / "fig1_crash_regimes.png", dpi=200)
    plt.close()

    # --- Figure 2: Q-Q Plots Proving Fat Tails in Crash Returns ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    showcase = [cfg.BENCHMARK_NAME, "Financials", "Pharma"]
    for ax, col in zip(axes, showcase):
        x = log_returns.loc[crash_mask, col].dropna().to_numpy()
        z = (x - x.mean()) / x.std(ddof=1)
        stats.probplot(z, dist="norm", plot=ax)
        ax.get_lines()[0].set_color("#2e86c1")
        ax.get_lines()[0].set_markersize(4)
        ax.get_lines()[1].set_color("#c0392b")
        ax.set_title(f"{col} Crash Returns\n(Kurt={stats.kurtosis(x):.2f}, Skew={stats.skew(x):.2f})", fontsize=11)
    fig.suptitle("Module A Diagnostic: Standardized Crash Log-Returns vs. Gaussian Q-Q", y=1.03, fontsize=13)
    plt.tight_layout()
    plt.savefig(cfg.OUT_DIR / "fig2_qq_normality.png", dpi=200, bbox_inches="tight")
    plt.close()

    # --- Figure 3: Correlation Contagion Heatmap (Normal vs. Crash) ---
    corr_norm = log_returns.loc[~crash_mask, sectors].corr()
    corr_crash = log_returns.loc[crash_mask, sectors].corr()
    triu_idx = np.triu_indices(len(sectors), k=1)
    mean_rho_norm = corr_norm.to_numpy()[triu_idx].mean()
    mean_rho_crash = corr_crash.to_numpy()[triu_idx].mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))
    sns.heatmap(corr_norm, ax=ax1, vmin=0, vmax=1, cmap="YlGnBu", annot=True, fmt=".2f", annot_kws={"size": 8}, cbar=False)
    ax1.set_title(f"Normal Regimes (Mean Cross-Corr = {mean_rho_norm:.3f})", fontsize=12)
    sns.heatmap(corr_crash, ax=ax2, vmin=0, vmax=1, cmap="YlOrRd", annot=True, fmt=".2f", annot_kws={"size": 8})
    ax2.set_title(f"Crash Regimes (Mean Cross-Corr = {mean_rho_crash:.3f})", fontsize=12)
    fig.suptitle("Module A: Cross-Sector Correlation Contagion Under Market Stress", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(cfg.OUT_DIR / "fig3_correlation_contagion.png", dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[CONTAGION CHECK] Mean pairwise correlation: Normal={mean_rho_norm:.3f} -> Crash={mean_rho_crash:.3f}")


def main():
    raw_panel = load_raw_prices()
    clean_prices, audit_df = audit_and_clean_panel(raw_panel)

    # Simple returns are mathematically required for exact cross-sectional portfolio aggregation;
    # Log returns are used for time-additive normality diagnostics.
    simple_returns = clean_prices.pct_change().dropna()
    log_returns = np.log(clean_prices / clean_prices.shift(1)).dropna()

    episodes_df, episode_ids = detect_crash_regimes(clean_prices[cfg.BENCHMARK_NAME])
    audit_df.to_csv(cfg.OUT_DIR / "module_a_data_audit.csv", index=False)
    print(audit_df[["Series", "First_Valid_Date", "Common_Start", "Final_Balanced_Obs"]].to_string(index=False))
    
    if episodes_df.empty:
        raise RuntimeError(
            "No crash regimes exceeded CRASH_THRESHOLD in the common-inception window. "
            "Check your data start date (use NSE TRI CSVs so history begins ~2007)."
        )

    normality_df = compute_normality_diagnostics(log_returns, episode_ids)

    # Export Module A deliverables & clean inputs for Step 2
    audit_df.to_csv(cfg.OUT_DIR / "module_a_data_audit.csv", index=False)
    episodes_df.to_csv(cfg.OUT_DIR / "module_a_crash_episodes.csv", index=False)
    normality_df.to_csv(cfg.OUT_DIR / "module_a_normality_stats.csv", index=False)
    clean_prices.to_csv(cfg.OUT_DIR / "clean_prices.csv")
    simple_returns.to_csv(cfg.OUT_DIR / "simple_returns.csv")
    episode_ids.to_csv(cfg.OUT_DIR / "episode_ids.csv")

    plot_module_a_visuals(clean_prices, log_returns, episodes_df, episode_ids)

    print("\n=== MODULE A COMPLETE ===")
    print(f"Balanced panel: {clean_prices.index[0].date()} to {clean_prices.index[-1].date()} ({len(clean_prices)} days)")
    print(f"Detected {len(episodes_df)} crash episodes totaling {int((episode_ids > 0).sum())} crash trading days:")
    print(episodes_df.to_string(index=False))


if __name__ == "__main__":
    main()