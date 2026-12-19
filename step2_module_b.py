# step2_module_b.py
from itertools import combinations, product
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import config as cfg

sns.set_theme(style="whitegrid", context="talk")


def build_combinatorial_weights(n_sectors: int, k: int) -> np.ndarray:
    """Return (n_sectors, C(n_sectors, k)) equal-weight matrix W with N_eff = k."""
    combos = list(combinations(range(n_sectors), k))
    W = np.zeros((n_sectors, len(combos)), dtype=np.float64)
    for col_idx, grp in enumerate(combos):
        W[list(grp), col_idx] = 1.0 / k
    # Sanity check: effective number of constituents N_eff = 1 / sum(w^2) == k
    n_eff = 1.0 / np.sum(W ** 2, axis=0)
    assert np.allclose(n_eff, k), f"Weighting violation: N_eff != {k}"
    return W


def build_beta_stratified_weights(
    trailing_sector_rets: np.ndarray,
    trailing_mkt_rets: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Zero look-ahead beta-stratified portfolio builder:
    Rank 12 sectors into 3 strata of 4 sectors (Low, Mid, High pre-crash beta).
    Draw k/3 sectors from each stratum (k=3 -> 64, k=6 -> 216).
    """
    n_sectors = trailing_sector_rets.shape[1]
    mkt_var = np.var(trailing_mkt_rets, ddof=1)
    covs = np.cov(trailing_sector_rets.T, trailing_mkt_rets, ddof=1)[:n_sectors, -1]
    betas = covs / mkt_var

    if k in (1, n_sectors):
        W = build_combinatorial_weights(n_sectors, k)
        return W, betas @ W

    assert k % 3 == 0, "Stratified sampling across 3 beta strata requires k divisible by 3."
    per_stratum = k // 3
    order = np.argsort(betas)
    low_s, mid_s, high_s = order[0:4], order[4:8], order[8:12]

    combos = list(
        product(
            combinations(low_s, per_stratum),
            combinations(mid_s, per_stratum),
            combinations(high_s, per_stratum),
        )
    )
    W = np.zeros((n_sectors, len(combos)), dtype=np.float64)
    for col_idx, (c_low, c_mid, c_high) in enumerate(combos):
        idx = list(c_low) + list(c_mid) + list(c_high)
        W[idx, col_idx] = 1.0 / k
    return W, betas @ W


def compute_peak_reset_episode_returns(R_ep: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Reset portfolio weights to W (1/k) on crash peak t0 and track exact daily
    simple returns through the crash trough: V_t = cumprod(1 + R_ep) @ W.
    """
    G_ep = np.cumprod(1.0 + R_ep, axis=0)         # (T_ep, 12)
    V_ep = G_ep @ W                               # (T_ep, M)
    V_full = np.vstack([np.ones((1, W.shape[1])), V_ep])
    return V_full[1:] / V_full[:-1] - 1.0         # (T_ep, M)


def assemble_crash_return_matrices(
    simple_returns: pd.DataFrame,
    episodes_df: pd.DataFrame,
) -> tuple[dict, dict, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Build pooled daily crash return matrices (T_crash, M_k) for every tier k
    under both Full Combinatorial and Trailing-Beta-Stratified protocols.
    """
    sectors = list(cfg.SECTOR_MAP.keys())
    comb_weights = {k: build_combinatorial_weights(len(sectors), k) for k in cfg.TIERS}

    comb_chunks = {k: [] for k in cfg.TIERS}
    strat_chunks = {k: [] for k in cfg.TIERS}
    mkt_chunks = []
    ep_id_chunks = []
    beta_audit_rows = []

    for _, ep in episodes_df.iterrows():
        ep_id = int(ep["Episode_ID"])
        peak_dt = pd.Timestamp(ep["Peak_Date"])
        trough_dt = pd.Timestamp(ep["Trough_Date"])

        # Strict out-of-sample crash window: (peak_dt, trough_dt]
        crash_slice = simple_returns.loc[(simple_returns.index > peak_dt) & (simple_returns.index <= trough_dt)]
        R_ep = crash_slice[sectors].to_numpy(dtype=np.float64)
        mkt_ep = crash_slice[cfg.BENCHMARK_NAME].to_numpy(dtype=np.float64)

        # Strict pre-crash trailing window: [t0 - 252, t0 - 1] (zero look-ahead)
        pre_slice = simple_returns.loc[simple_returns.index < peak_dt].tail(cfg.BETA_LOOKBACK_DAYS)
        if len(pre_slice) < 60:
            print(
                f"[NOTE] Episode {ep_id} ({peak_dt.date()}) has only {len(pre_slice)} pre-crash days "
                f"available for trailing beta estimation."
            )
        R_pre = pre_slice[sectors].to_numpy(dtype=np.float64)
        mkt_pre = pre_slice[cfg.BENCHMARK_NAME].to_numpy(dtype=np.float64)

        mkt_chunks.append(mkt_ep)
        ep_id_chunks.append(np.full(len(R_ep), ep_id, dtype=int))

        for k in cfg.TIERS:
            # 1. Full Combinatorial C(12, k)
            comb_chunks[k].append(compute_peak_reset_episode_returns(R_ep, comb_weights[k]))

            # 2. Trailing-Beta Stratified
            W_strat, port_betas = build_beta_stratified_weights(R_pre, mkt_pre, k)
            strat_chunks[k].append(compute_peak_reset_episode_returns(R_ep, W_strat))

            beta_audit_rows.append(
                {
                    "Episode_ID": ep_id,
                    "Tier_k": k,
                    "N_Strat_Portfolios": W_strat.shape[1],
                    "Mean_PreCrash_Beta": round(float(port_betas.mean()), 4),
                    "SD_PreCrash_Beta": round(float(port_betas.std(ddof=0)), 4),
                }
            )

    comb_mats = {k: np.vstack(comb_chunks[k]).astype(np.float32) for k in cfg.TIERS}
    strat_mats = {k: np.vstack(strat_chunks[k]).astype(np.float32) for k in cfg.TIERS}
    mkt_crash = np.concatenate(mkt_chunks).astype(np.float32)
    ep_ids_crash = np.concatenate(ep_id_chunks)
    beta_audit_df = pd.DataFrame(beta_audit_rows)

    return comb_mats, strat_mats, mkt_crash, ep_ids_crash, beta_audit_df


def fast_cvar_95(returns_mat: np.ndarray, alpha: float = cfg.CVAR_ALPHA) -> np.ndarray:
    """
    Vectorized empirical 95% CVaR (Expected Shortfall) as positive % daily loss:
    CVaR_alpha = E[L | L >= VaR_alpha], where L = -R. Uses O(T) np.partition.
    """
    losses = -returns_mat
    T = losses.shape[0]
    n_tail = max(1, int(np.ceil((1.0 - alpha) * T)))
    kth = T - n_tail
    part = np.partition(losses, kth, axis=0)
    return part[kth:, :].mean(axis=0) * 100.0


def compute_portfolio_metrics(R: np.ndarray, mkt: np.ndarray) -> dict[str, np.ndarray]:
    """Compute cross-sectional vector of Module B estimators across all M portfolios."""
    ann_mean_pct = R.mean(axis=0) * 252.0 * 100.0
    ann_vol_unbiased_pct = R.std(axis=0, ddof=1) * np.sqrt(252.0) * 100.0
    ann_vol_mle_pct = R.std(axis=0, ddof=0) * np.sqrt(252.0) * 100.0
    tail_prop_pct = (R < cfg.TAIL_LOSS_CUTOFF).mean(axis=0) * 100.0
    cvar95_pct = fast_cvar_95(R)

    # CAPM idiosyncratic residual volatility (isolating diversifiable risk)
    mkt_c = mkt - mkt.mean()
    R_c = R - R.mean(axis=0, keepdims=True)
    betas = (mkt_c[:, None] * R_c).sum(axis=0) / np.sum(mkt_c ** 2)
    resids = R_c - mkt_c[:, None] * betas[None, :]
    idio_vol_pct = np.sqrt(np.sum(resids ** 2, axis=0) / max(1, len(mkt) - 2)) * np.sqrt(252.0) * 100.0

    return {
        "Ann_Mean_Pct": ann_mean_pct,
        "Ann_Vol_Unbiased_Pct": ann_vol_unbiased_pct,
        "Ann_Vol_MLE_Pct": ann_vol_mle_pct,
        "Idio_Vol_Pct": idio_vol_pct,
        "Tail_Prop_Pct": tail_prop_pct,
        "CVaR95_Loss_Pct": cvar95_pct,
    }


def synchronized_moving_block_bootstrap(
    comb_mats: dict[int, np.ndarray],
    strat_mats: dict[int, np.ndarray],
    ep_ids_crash: np.ndarray,
    block_length: int = cfg.BLOCK_LENGTH,
    n_boot: int = cfg.N_BOOT,
    seed: int = cfg.RANDOM_SEED,
) -> pd.DataFrame:
    """
    Synchronized, Episode-Stratified Circular Block Bootstrap:
    1. Draws circular blocks within each crash episode independently so every
       day—including crash troughs—has equal inclusion probability and no block
       crosses an episode seam.
    2. Applies the exact same resampled date vector `idx` to every tier k and both
       protocols simultaneously, preserving volatility clustering AND crash contagion.
    """
    T = len(ep_ids_crash)
    rng = np.random.default_rng(seed)

    # --- NEW: Precompute per-episode circular block specs once outside the loop ---
    ep_specs = []
    for ep in np.unique(ep_ids_crash):
        ep_idx = np.where(ep_ids_crash == ep)[0]
        t_ep = len(ep_idx)
        L_ep = min(block_length, t_ep)
        n_blk = int(np.ceil(t_ep / L_ep))
        offsets = np.arange(L_ep)[None, :]
        ep_specs.append((ep_idx, t_ep, n_blk, offsets))

    # Pre-allocate trace columns
    records = {}
    for proto in ("Comb", "Strat"):
        for k in cfg.TIERS:
            for metric in ("Mean", "Vol", "TailP", "CVaR95"):
                records[f"{proto}_k{k}_{metric}"] = np.empty(n_boot, dtype=np.float32)

    print(
        f"Running {n_boot:,} synchronized Circular Block Bootstrap draws "
        f"(T={T}, L={block_length}, episodes={len(ep_specs)})..."
    )

    for b in range(n_boot):
        # --- NEW: Draw circular blocks per episode and concatenate ---
        idx_parts = []
        for ep_idx, t_ep, n_blk, offsets in ep_specs:
            starts = rng.integers(0, t_ep, size=n_blk)
            local_idx = ((starts[:, None] + offsets) % t_ep).ravel()[:t_ep]
            idx_parts.append(ep_idx[local_idx])
        idx = np.concatenate(idx_parts)

        for proto, mat_dict in (("Comb", comb_mats), ("Strat", strat_mats)):
            for k in cfg.TIERS:
                R_b = mat_dict[k][idx, :]
                records[f"{proto}_k{k}_Mean"][b] = R_b.mean() * 252.0 * 100.0
                records[f"{proto}_k{k}_Vol"][b] = R_b.std(axis=0, ddof=1).mean() * np.sqrt(252.0) * 100.0
                records[f"{proto}_k{k}_TailP"][b] = (R_b < cfg.TAIL_LOSS_CUTOFF).mean() * 100.0
                records[f"{proto}_k{k}_CVaR95"][b] = fast_cvar_95(R_b).mean()

        if (b + 1) % 2000 == 0:
            print(f"  Completed {b + 1:,} / {n_boot:,} draws")

    boot_df = pd.DataFrame(records)
    boot_df.index.name = "Boot_Iter"
    return boot_df

def summarize_tier_estimates(
    comb_mats: dict, strat_mats: dict, mkt_crash: np.ndarray, boot_df: pd.DataFrame
) -> pd.DataFrame:
    """Combine observed point estimates, cross-sectional dispersion, and 95% Bootstrap CIs."""
    rows = []
    for proto, mat_dict in (("Comb", comb_mats), ("Strat", strat_mats)):
        for k in cfg.TIERS:
            m = compute_portfolio_metrics(mat_dict[k], mkt_crash)
            cvar_boot = boot_df[f"{proto}_k{k}_CVaR95"].to_numpy()
            vol_boot = boot_df[f"{proto}_k{k}_Vol"].to_numpy()
            tail_boot = boot_df[f"{proto}_k{k}_TailP"].to_numpy()

            rows.append(
                {
                    "Protocol": proto,
                    "Tier_k": k,
                    "N_Portfolios": mat_dict[k].shape[1],
                    "Mean_Ann_Ret_Pct": round(float(m["Ann_Mean_Pct"].mean()), 2),
                    "Vol_Unbiased_Pct": round(float(m["Ann_Vol_Unbiased_Pct"].mean()), 2),
                    "Vol_MLE_Pct": round(float(m["Ann_Vol_MLE_Pct"].mean()), 2),
                    "Vol_CI95_Low": round(float(np.percentile(vol_boot, 2.5)), 2),
                    "Vol_CI95_High": round(float(np.percentile(vol_boot, 97.5)), 2),
                    "Idio_Vol_Pct": round(float(m["Idio_Vol_Pct"].mean()), 2),
                    "TailProp_lt_2pct": round(float(m["Tail_Prop_Pct"].mean()), 2),
                    "TailProp_CI95_Low": round(float(np.percentile(tail_boot, 2.5)), 2),
                    "TailProp_CI95_High": round(float(np.percentile(tail_boot, 97.5)), 2),
                    "CVaR95_Loss_Pct": round(float(m["CVaR95_Loss_Pct"].mean()), 3),
                    "CVaR95_CI95_Low": round(float(np.percentile(cvar_boot, 2.5)), 3),
                    "CVaR95_CI95_High": round(float(np.percentile(cvar_boot, 97.5)), 3),
                    # Cross-sectional portfolio selection spread (5th to 95th percentile across M_k portfolios)
                    "CVaR95_XSec_P05": round(float(np.percentile(m["CVaR95_Loss_Pct"], 5)), 3),
                    "CVaR95_XSec_P95": round(float(np.percentile(m["CVaR95_Loss_Pct"], 95)), 3),
                }
            )
    return pd.DataFrame(rows)


def plot_module_b_visuals(
    summary_df: pd.DataFrame,
    comb_mats: dict,
    strat_mats: dict,
    mkt_crash: np.ndarray,
    boot_df: pd.DataFrame,
):
    # --- Figure 4: Diversification Curve (95% CVaR & Volatility with Bootstrap 95% CIs) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))

    for proto, color, offset, label in (
        ("Comb", "#1f4e79", -0.15, "Full Combinatorial C(12,k)"),
        ("Strat", "#d35400", 0.15, "Beta-Stratified"),
    ):
        sub = summary_df[summary_df["Protocol"] == proto].sort_values("Tier_k")
        x = np.arange(len(cfg.TIERS)) + offset

        # Panel 1: 95% CVaR
        y_cvar = sub["CVaR95_Loss_Pct"].to_numpy()
        yerr_cvar = np.vstack([y_cvar - sub["CVaR95_CI95_Low"].to_numpy(), sub["CVaR95_CI95_High"].to_numpy() - y_cvar])
        ax1.errorbar(x, y_cvar, yerr=yerr_cvar, fmt="-o", color=color, capsize=5, lw=2.2, label=label)

        # Panel 2: Annualized Crash Volatility
        y_vol = sub["Vol_Unbiased_Pct"].to_numpy()
        yerr_vol = np.vstack([y_vol - sub["Vol_CI95_Low"].to_numpy(), sub["Vol_CI95_High"].to_numpy() - y_vol])
        ax2.errorbar(x, y_vol, yerr=yerr_vol, fmt="-s", color=color, capsize=5, lw=2.2, label=label)

    for ax, ylabel, title in (
        (ax1, "Daily 95% CVaR Loss (%)", "Crash Tail Risk (95% CVaR) with Block-Bootstrap 95% CI"),
        (ax2, "Annualized Crash Volatility (%)", "Crash Volatility with Block-Bootstrap 95% CI"),
    ):
        ax.set_xticks(range(len(cfg.TIERS)))
        ax.set_xticklabels([f"k = {k}" for k in cfg.TIERS])
        ax.set_xlabel("Diversification Tier (Number of Sectors)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11.5)
        ax.legend(fontsize=9.5)

    plt.tight_layout()
    plt.savefig(cfg.OUT_DIR / "fig4_cvar_vol_curve.png", dpi=200)
    plt.close()

    # --- Figure 5: Cross-Sectional Portfolio Dispersion (Selection Risk Collapse) ---
    plot_rows = []
    for proto, mat_dict in (("Combinatorial", comb_mats), ("Beta-Stratified", strat_mats)):
        for k in cfg.TIERS:
            vals = fast_cvar_95(mat_dict[k])
            for v in vals:
                plot_rows.append({"Protocol": proto, "Tier": f"k={k}", "CVaR95_Loss_Pct": float(v)})
    disp_df = pd.DataFrame(plot_rows)

    fig, ax = plt.subplots(figsize=(11, 5.6))
    sns.violinplot(
        data=disp_df,
        x="Tier",
        y="CVaR95_Loss_Pct",
        hue="Protocol",
        split=True,
        inner="quartile",
        palette={"Combinatorial": "#5dade2", "Beta-Stratified": "#f5b041"},
        ax=ax,
    )
    ax.set_title("Cross-Sectional Selection Risk: 95% CVaR Dispersion Across All Portfolios", fontsize=13)
    ax.set_ylabel("Portfolio Daily 95% CVaR Loss (%)")
    ax.set_xlabel("Diversification Tier")
    plt.tight_layout()
    plt.savefig(cfg.OUT_DIR / "fig5_cross_sectional_cvar.png", dpi=200)
    plt.close()

    # --- Figure 6: Synchronized Block-Bootstrap Sampling Distributions (Comb) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    palette = ["#c0392b", "#e67e22", "#2980b9", "#27ae60"]
    for k, col in zip(cfg.TIERS, palette):
        sns.kdeplot(boot_df[f"Comb_k{k}_CVaR95"], ax=ax1, fill=True, alpha=0.25, lw=2, color=col, label=f"k = {k}")
        sns.kdeplot(boot_df[f"Comb_k{k}_TailP"], ax=ax2, fill=True, alpha=0.25, lw=2, color=col, label=f"k = {k}")

    ax1.set_title("Block-Bootstrap Sampling Distribution: 95% CVaR", fontsize=12)
    ax1.set_xlabel("Daily 95% CVaR Loss (%)")
    ax1.legend()

    ax2.set_title("Block-Bootstrap Sampling Distribution: Tail-Day Proportion (p_hat)", fontsize=12)
    ax2.set_xlabel("Share of Crash Days with Return Below -2% (%)")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(cfg.OUT_DIR / "fig6_bootstrap_distributions.png", dpi=200)
    plt.close()


def main():
    simple_returns = pd.read_csv(cfg.OUT_DIR / "simple_returns.csv", index_col="Date", parse_dates=True)
    episodes_df = pd.read_csv(cfg.OUT_DIR / "module_a_crash_episodes.csv")

    comb_mats, strat_mats, mkt_crash, ep_ids_crash, beta_audit_df = assemble_crash_return_matrices(
        simple_returns, episodes_df
    )
    boot_df = synchronized_moving_block_bootstrap(comb_mats, strat_mats, ep_ids_crash)
    summary_df = summarize_tier_estimates(comb_mats, strat_mats, mkt_crash, boot_df)

    # Save Module B deliverables + compressed NPZ handoff for Step 3 (Person 3 / Module C)
    beta_audit_df.to_csv(cfg.OUT_DIR / "module_b_beta_strata_audit.csv", index=False)
    summary_df.to_csv(cfg.OUT_DIR / "module_b_tier_summary.csv", index=False)
    boot_df.to_csv(cfg.OUT_DIR / "module_b_bootstrap_draws.csv")

    npz_payload = {"mkt_crash": mkt_crash, "ep_ids_crash": ep_ids_crash}
    for k in cfg.TIERS:
        npz_payload[f"comb_k{k}"] = comb_mats[k]
        npz_payload[f"strat_k{k}"] = strat_mats[k]
    np.savez_compressed(cfg.OUT_DIR / "module_b_crash_returns.npz", **npz_payload)

    plot_module_b_visuals(summary_df, comb_mats, strat_mats, mkt_crash, boot_df)

    print("\n=== MODULE B COMPLETE ===")
    print(summary_df[["Protocol", "Tier_k", "N_Portfolios", "Vol_Unbiased_Pct", "CVaR95_Loss_Pct", "CVaR95_CI95_Low", "CVaR95_CI95_High"]].to_string(index=False))


if __name__ == "__main__":
    main()