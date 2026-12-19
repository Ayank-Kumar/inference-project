# Project Context: NIFTY Sector Diversification & Tail-Risk Inference (Stat3)

## 1. Objective
Academic quantitative research project for Statistical Inference (Modules A, B, C).
Goal: Quantify crash downside risk and marginal diversification benefit across
12 non-overlapping NIFTY sectors at tiers k in {1, 3, 6, 12}, comparing
combinatorial C(12,k) and beta-stratified portfolios via 95% CVaR, Synchronized
Moving Block Bootstrapping, and Holm-Bonferroni–adjusted hypothesis tests.

## 2. Repository Structure & Execution Order
Run inside `.venv` from the repo root in strict sequential order:
1. `config.py`          — Central paths, 12-sector map, hyperparameters, DATA_SOURCE flag
2. `step1_module_a.py`  — Data audit, common-inception trim, crash detection (DD <= -15%),
                          Jarque-Bera/Shapiro normality checks, contagion heatmaps (fig1–fig3)
3. `step2_module_b.py`  — C(12,k) & trailing-252d beta-stratified portfolios, peak-reset 1/k
                          weights, synchronized moving block bootstrap, 95% CVaR (fig4–fig6)
4. `step3_module_c.py`  — H1 (CAGR/return drag), H2 (F vs Brown-Forsythe/Levene variance),
                          H3 (tail-day proportion < -2%), H3b (paired CVaR), H4 (contagion),
                          blocked sign-flip permutation tests, Holm-Bonferroni, power curves (fig7–fig9)

## 3. Current Execution Phase
- **Now (Dry Run / Debugging):** `DATA_SOURCE = "yfinance"` in `config.py` (Price Return fallback).
- **Final Submission Run:** `DATA_SOURCE = "csv"` using 13 Total Return Index (TRI) CSVs from
  `niftyindices.com` placed in `data/nse_tri/`.

## 4. Non-Negotiable Statistical Invariants (DO NOT BREAK WHILE DEBUGGING)
When fixing bugs, optimizing speed, or refactoring, NEVER violate these rules:
1. **No synthetic back-filling:** Missing early history must be handled strictly via
   balanced common-inception trimming (`max(first_valid_index)`), never back-filled.
   Post-inception gaps allow at most `ffill(limit=1)`; drop multi-day missing rows.
2. **Simple vs. log returns:** Portfolio cross-sectional aggregation (`G_ep @ W`) MUST use
   simple returns (`simple_returns.csv`). Log returns are only for time-additive normality diagnostics.
3. **Zero look-ahead bias:** Beta-stratification weights for each crash episode MUST use only
   trailing pre-crash data `[t0 - 252, t0 - 1]`. Weights reset strictly to `1/k` at crash peak `t0`
   so effective constituents `N_eff = 1 / sum(w^2) == k`.
4. **Synchronized, seam-safe block bootstrap:** Resample DATE indices (`idx`) once per draw `b`
   and apply that exact same `idx` across all 12 sectors and all tiers `k` simultaneously so
   cross-sector crash contagion is preserved. Block starts must not cross episode seams
   (`ep_ids[s] == ep_ids[s + L - 1]`).
5. **No pseudoreplication in Module C:** Never flatten `(T, M_k)` matrices into `T * M_k`
   observations for hypothesis tests. Keep true sample size equal to `T` crash trading days
   using daily cross-sectional expected risk scores and paired within-day differences.
6. **Exact empirical p-values:** Permutation and bootstrap p-values must use `(count + 1) / (N + 1)`
   with Holm-Bonferroni FWER adjustment across tier comparisons.

## 5. Known Debugging Watch-Outs & Allowed Temporary Tweaks
- **yfinance column layout:** Newer `yfinance` returns MultiIndex columns `(Price, Ticker)`.
  Verify `close_df` resolves cleanly and check if `NIFTY_CONSR_DURBL.NS` fails or starts post-2020
  (if it blocks dry-run crash detection, temporarily swap its YF fallback ticker in `config.py`
  for testing ONLY—do not alter the 12-sector CSV map).
- **Zero crashes in dry run:** If `Common_Start` on YF is post-2020 and triggers an empty
  `episodes_df`, temporarily test with `CRASH_THRESHOLD = -0.10` for dry-run debugging, then
  restore `-0.15` for the final TRI CSV run.
- **Speed during debugging:** Temporarily lower `N_BOOT = 500` in `config.py` and `N_PERM = 1_000`
  in `step3_module_c.py` for fast iteration; restore `10_000` before generating final report assets.
- **SciPy edge cases:** Guard `stats.wilcoxon` against all-zero difference arrays and check
  `stats.shapiro` sample-size cap (5,000 obs).

## 6. Required Artifacts (`outputs/`)
- **Data/Handoff:** `clean_prices.csv`, `simple_returns.csv`, `episode_ids.csv`,
  `module_b_crash_returns.npz`, `module_b_bootstrap_draws.csv`
- **Report Tables:** `module_a_data_audit.csv`, `module_a_crash_episodes.csv`,
  `module_a_normality_stats.csv`, `module_b_beta_strata_audit.csv`, `module_b_tier_summary.csv`,
  `module_c_h1_longrun_returns.csv`, `module_c_h1_tests.csv`,
  `module_c_hypothesis_scorecard.csv`, `module_c_h4_contagion.csv`,
  `module_c_block_sensitivity.csv`
- **Charts (9 PNGs):** `fig1_crash_regimes.png` through `fig9_contagion_efficacy.png`