# config.py
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "nse_tri"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Switch to "csv" once you download the 13 TRI CSVs from niftyindices.com
# Use "yfinance" for an immediate dry run (Price Return fallback)
DATA_SOURCE = "yfinance"  # options: "csv" | "yfinance"

# 12 non-overlapping NIFTY sectors:
# Format: "Clean_Name": ("csv_filename_in_data_nse_tri", "yfinance_fallback_ticker")
SECTOR_MAP = {
    "Financials":  ("NIFTY_FINANCIAL_SERVICES_TRI.csv", "^NSEBANK"),
    "IT":          ("NIFTY_IT_TRI.csv",                 "^CNXIT"),
    "Auto":        ("NIFTY_AUTO_TRI.csv",               "^CNXAUTO"),
    "FMCG":        ("NIFTY_FMCG_TRI.csv",               "^CNXFMCG"),
    "Pharma":      ("NIFTY_PHARMA_TRI.csv",             "^CNXPHARMA"),
    "Metal":       ("NIFTY_METAL_TRI.csv",              "^CNXMETAL"),
    "Realty":      ("NIFTY_REALTY_TRI.csv",             "^CNXREALTY"),
    "Media":       ("NIFTY_MEDIA_TRI.csv",              "^CNXMNC"),
    "OilGas":      ("NIFTY_OIL_AND_GAS_TRI.csv",        "^CNXENERGY"),
    "ConsDur":     ("NIFTY_CONSUMER_DURABLES_TRI.csv",  "^CNXCONSUM"),
    "Power":       ("NIFTY_POWER_TRI.csv",              "^CNXINFRA"),
    "Chemicals":   ("NIFTY_CHEMICALS_TRI.csv",          "PIDILITIND.NS"),
}

BENCHMARK_NAME = "NIFTY50"
BENCHMARK_CSV = "NIFTY_50_TRI.csv"
BENCHMARK_YF = "^NSEI"

# Analysis hyperparameters
START_DATE_HINT = "2006-01-01"   # Download start hint; auto-trimmed to common inception
CRASH_THRESHOLD = -0.15          # Peak-to-trough NIFTY 50 drawdown <= -15%
MIN_CRASH_DAYS = 10              # Ignore ultra-brief micro-drawdowns
BETA_LOOKBACK_DAYS = 252         # Strict pre-crash estimation window [t0-252, t0-1]
TAIL_LOSS_CUTOFF = -0.02         # Binary proportion p_hat: daily return < -2%
CVAR_ALPHA = 0.95                # 95% Expected Shortfall (worst 5% crash days)
BLOCK_LENGTH = 10                # Moving block bootstrap length (trading days)
N_BOOT = 500                  # Synchronized bootstrap replicates
RANDOM_SEED = 42
TIERS = [1, 3, 6, 12]