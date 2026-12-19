# Project Context: NIFTY Sector Diversification & Tail-Risk Inference (Stat3)

## 1. Objective
Academic quantitative research project for Statistical Inference (Modules A, B, C).
Goal: Quantify crash downside risk and marginal diversification benefit across
12 non-overlapping NIFTY sectors at tiers k in {1, 3, 6, 12}, comparing
combinatorial C(12,k) and trailing-beta-stratified portfolios via 95% CVaR,
Synchronized Episode-Stratified Circular Block Bootstrapping, and
Holm-Bonferroni–adjusted hypothesis & economic materiality tests.

## 2. Repository Structure & Execution Order
Run inside `.venv` from the repo root in strict sequential order:
0. `fetch_nse_tri.py`   — Fetches all 13 official NSE TRI CSVs from niftyindices.com
                          (`getTotalReturnIndexString` with browser UA + single-quoted `cinfo`)
                          or stitches manual downloads (`--stitch`) into `data/nse_tri/`
1. `config.py`          — Central paths, 12-sector map, hyperparameters, DATA_SOURCE flag
2. `step1_module_a.py`  — Data audit (printed & saved before crash-empty guard),
                          common-inception trim, deterministic crash detection (DD <= -15%),
                          Jarque-Bera/Shapiro normality checks, contagion heatmaps (fig1–fig3)
3. `step2_module_b.py`  — C(12,k) & trailing-252d beta-stratified portfolios, peak-reset 1/k
                          weights, Synchronized Episode-Stratified Circular Block Bootstrap,
                          95% CVaR & selection-risk dispersion (fig4–fig6)
4. `step3_module_c.py`  — H1 (CAGR/variance drain vs. Top-3 sectors), H2 (Classical F vs.
                          Brown-Forsythe, Jensen-consistent mean-vol Point_Delta), H3 (Two-Prop Z
                          vs. 2x2 Pearson Chi-Square on tail days < -2%), H3b (paired 95% CVaR +
                          -0.10 pp economic materiality test), H4 (contagion), 10,000-iter blocked
                          sign-flip permutation tests, Holm-Bonferroni FWER, circular block-length
                          sensitivity (L in {5, 10, 20}), and Power curves (fig7–fig9)

## 3. Current Project Status & Transition Checklist
- **Completed (Dry-Run Baseline — Verified):**
  - Pipeline ran cleanly end-to-end on `DATA_SOURCE = "yfinance"` with `N_BOOT = 500`,
    dry-run tickers `Media -> ^CNXMNC`, `ConsDur -> ^CNXCONSUM`, `Chemicals -> PIDILITIND.NS`
    (common window `2011-07-12` to `2026-12-18`, 6 crash episodes, T = 846 crash days).
  - Presentation deliverables built from provisional dry-run outputs:
    `Stat3_Diversification_Inference_Advisory_Deck.pptx` (12 slides, 3 speakers, 15 min) and
    `Stat3_15Min_3Speaker_Recording_Script.docx`.
- **Next (Final Report Run — Official NSE TRI Data):**
  1. Run `python fetch_nse_tri.py` and verify all 13 CSVs in `data/nse_tri/` plus `Common_Start`.
  2. In `config.py`, set `DATA_SOURCE = "csv"`, `CRASH_THRESHOLD = -0.15`, `N_BOOT = 10_000`.
  3. Confirm `N_PERM = 10_000` in `step3_module_c.py`.
  4. Re-run `python step1_module_a.py && python step2_module_b.py && python step3_module_c.py`.
  5. Use finalized `outputs/*.csv` and `outputs/fig1..fig9.png` to generate the 12–15 page report.

## 4. Non-Negotiable Statistical Invariants (DO NOT BREAK WHILE DEBUGGING)
When fixing bugs, optimizing speed, or refactoring, NEVER violate these rules:
1. **No synthetic back-filling:** Handle missing early history strictly via balanced
   common-inception trimming (`max(first_valid_index)`), never back-filled. Post-inception gaps
   allow at most `ffill(limit=1)`; drop multi-day missing rows.
2. **Simple vs. log returns:** Portfolio cross-sectional aggregation (`G_ep @ W`) MUST use
   simple returns (`simple_returns.csv`). Log returns are only for time-additive normality checks.
3. **Zero look-ahead bias:** Beta-stratification weights for each crash episode MUST use only
   trailing pre-crash data `[t0 - 252, t0 - 1]`. Weights reset strictly to `1/k` at crash peak `t0`
   so effective constituents `N_eff = 1 / sum(w^2) == k`.
4. **Synchronized Episode-Stratified Circular Block Bootstrap:** Draw circular blocks (`% t_ep`)
   independently within each crash episode so crash troughs at episode endpoints have exact equal
   inclusion probability (eliminating moving-block edge bias) and no block crosses episode seams.
   Apply the exact same resampled date vector `idx` simultaneously across all 12 sectors and all
   tiers `k` so cross-sector crash contagion is preserved. Keep `run_block_length_sensitivity` in
   Step 3 aligned with this exact circular resampling method.
5. **Jensen-consistent estimator matching (H2):** Compute `H2_Crash_Variance` `Point_Delta` from
   cross-sectional mean annualized volatility `mean_vols` (matching Step 2's bootstrap estimator
   `E[sigma_p]`), NOT `sqrt(E[sigma_p^2])`, so `Point_Delta` sits cleanly inside its 95% CI.
6. **No pseudoreplication in Module C:** Never flatten `(T, M_k)` matrices into `T * M_k`
   observations for hypothesis tests. Keep true sample size locked at `T` crash trading days
   using daily cross-sectional expected risk scores and within-day paired differences.
7. **Exact empirical p-values & materiality separation:** Permutation, bootstrap, and `-0.10 pp`
   daily CVaR materiality p-values MUST use `(count + 1) / (N + 1)` with Holm-Bonferroni FWER
   adjustment within each `(Protocol, Hypothesis)` family. Keep `H3_Tail_Proportion` robust check
   as 2x2 Pearson Chi-Square (`stats.chi2_contingency`).

## 5. Known Debugging Watch-Outs
- **niftyindices.com API quirks (`fetch_nse_tri.py`):**
  - Must send a `Mozilla/5.0 ...` `User-Agent`; Python default UAs hang silently until timeout.
  - `cinfo` in POST JSON MUST remain a single-quoted string; nested JSON objects return `{"d":"[]"}`.
  - Response `resp.json()["d"]` is doubly JSON-encoded (`json.loads` twice).
  - If an index name returns empty, check `NSE_NAME_CANDIDATES` or verify its canonical name in
    NSE's official Benchmark Codes list; fallback to `--stitch` if needed.
- **Late TRI inception trap:** After fetching all 13 TRI CSVs, check `First_Date` for `Power`,
  `Chemicals`, `ConsDur`, and `Realty`. If one newly launched index starts post-2015 and cuts off
  historical crashes (e.g., 2008 GFC, 2011, 2015–16), flag it before finalizing the panel.
- **SciPy edge cases:** Guard `stats.wilcoxon` against all-zero difference arrays, guard
  `stats.chi2_contingency` against zero-sum columns, and respect `stats.shapiro`'s 5,000-obs cap.

## 6. Required Artifacts (`outputs/`)
- **Data/Handoff:** `clean_prices.csv`, `simple_returns.csv`, `episode_ids.csv`,
  `module_b_crash_returns.npz`, `module_b_bootstrap_draws.csv`
- **Report Tables (10 CSVs):** `module_a_data_audit.csv`, `module_a_crash_episodes.csv`,
  `module_a_normality_stats.csv`, `module_b_beta_strata_audit.csv`, `module_b_tier_summary.csv`,
  `module_c_h1_longrun_returns.csv`, `module_c_h1_tests.csv`,
  `module_c_hypothesis_scorecard.csv` (includes `Holm_Material_p` & `Material_at_0.05`),
  `module_c_h4_contagion.csv`, `module_c_block_sensitivity.csv` (includes `Material_0.10pp_p`)
- **Charts (9 PNGs):** `fig1_crash_regimes.png` through `fig9_contagion_efficacy.png`