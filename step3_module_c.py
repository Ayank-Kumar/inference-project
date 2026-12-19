# step3_module_c.py
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import config as cfg

sns.set_theme(style="whitegrid", context="talk")

# Stepwise marginal jumps + overall benchmark jump
TIER_PAIRS = [(1, 3), (3, 6), (6, 12), (1, 12)]
N_PERM = 10_000


def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni family-wise error rate (FWER) adjustment."""
    pvals = np.asarray(pvals, dtype=np.float64)
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj_ranked = ranked * (m - np.arange(m))
    adj_ranked = np.minimum(1.0, np.maximum.accumulate(adj_ranked))
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_ranked
    return adj


def fast_cvar_95(returns_mat: np.ndarray, alpha: float = cfg.CVAR_ALPHA) -> np.ndarray:
    """Vectorized empirical 95% CVaR (positive % daily loss)."""
    losses = -returns_mat
    T = losses.shape[0]
    n_tail = max(1, int(np.ceil((1.0 - alpha) * T)))
    kth = T - n_tail
    part = np.partition(losses, kth, axis=0)
    return part[kth:, :].mean(axis=0) * 100.0


def block_sign_flip_permutation(
    diff_series: np.ndarray,
    ep_ids: np.ndarray,
    block_len: int = cfg.BLOCK_LENGTH,
    n_perm: int = N_PERM,
    seed: int = cfg.RANDOM_SEED,
) -> float:
    """
    One-sided matched-pair Blocked Sign-Flip Permutation Test (H1: mean(diff) < 0).
    Partitions each crash episode into contiguous blocks of length `block_len`
    and flips block signs uniformly at random, preserving serial dependence.
    """
    block_sums = []
    for ep in np.unique(ep_ids):
        ep_vals = diff_series[ep_ids == ep]
        for start in range(0, len(ep_vals), block_len):
            block_sums.append(ep_vals[start : start + block_len].sum())
    block_sums = np.asarray(block_sums, dtype=np.float64)

    obs_mean = diff_series.mean()
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(block_sums)))
    perm_means = (signs @ block_sums) / len(diff_series)

    # Exact conservative empirical p-value: (count + 1) / (N_perm + 1)
    return float((np.sum(perm_means <= obs_mean) + 1) / (n_perm + 1))


def build_daily_risk_series(R: np.ndarray) -> dict[str, np.ndarray]:
    """
    Compute cross-sectional expected daily risk series (length T) without
    pseudoreplication or return-averaging collapse.
    """
    mu_m = R.mean(axis=0, keepdims=True)
    med_m = np.median(R, axis=0, keepdims=True)
    return {
        "sq_dev": ((R - mu_m) ** 2).mean(axis=1),            # E_m[(R - mu)^2] on day t
        "abs_dev_mean": np.abs(R - mu_m).mean(axis=1),       # Levene daily score
        "abs_dev_med": np.abs(R - med_m).mean(axis=1),       # Brown-Forsythe daily score
        "tail_rate": (R < cfg.TAIL_LOSS_CUTOFF).mean(axis=1) # Daily share of portfolios < -2%
    }


def run_h1_longrun_return_drag(simple_returns: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    H1 (Return Drag): Evaluate full-sample CAGR & arithmetic returns across tiers
    plus direct comparison of k=12 vs. top-performing concentrated sectors.
    """
    sectors = list(cfg.SECTOR_MAP.keys())
    R_full = simple_returns[sectors].to_numpy(dtype=np.float64)
    T_full = len(R_full)
    years = T_full / 252.0

    cagr_by_tier = {}
    summary_rows = []
    for k in cfg.TIERS:
        combos = list(combinations(range(len(sectors)), k))
        W = np.zeros((len(sectors), len(combos)), dtype=np.float64)
        for j, grp in enumerate(combos):
            W[list(grp), j] = 1.0 / k
        port_rets = R_full @ W  # Daily equal-weight rebalanced full-sample returns
        cum_wealth = np.prod(1.0 + port_rets, axis=0)
        cagrs = (cum_wealth ** (1.0 / years) - 1.0) * 100.0
        ann_arith = port_rets.mean(axis=0) * 252.0 * 100.0
        cagr_by_tier[k] = cagrs
        summary_rows.append(
            {
                "Tier_k": k,
                "N_Portfolios": len(combos),
                "Mean_Arith_Ret_Pct": round(float(ann_arith.mean()), 2),
                "Mean_CAGR_Pct": round(float(cagrs.mean()), 2),
                "Median_CAGR_Pct": round(float(np.median(cagrs)), 2),
                "P90_CAGR_Pct": round(float(np.percentile(cagrs, 90)), 2),
                "P10_CAGR_Pct": round(float(np.percentile(cagrs, 10)), 2),
            }
        )

    # Omnibus tests on CAGR across k = 1, 3, 6 (k=12 has N=1 portfolio)
    f_anova, p_anova = stats.f_oneway(cagr_by_tier[1], cagr_by_tier[3], cagr_by_tier[6])
    h_kw, p_kw = stats.kruskal(cagr_by_tier[1], cagr_by_tier[3], cagr_by_tier[6])

    # Direct investor dilemma: Top-3 historical winning sectors vs. k=12 diversified
    top3_idx = np.argsort(cagr_by_tier[1])[-3:]
    r_top3 = R_full[:, top3_idx].mean(axis=1)
    r_k12 = R_full.mean(axis=1)
    t_welch, p_welch = stats.ttest_ind(r_k12, r_top3, equal_var=False, alternative="less")
    u_mw, p_mw = stats.mannwhitneyu(r_k12, r_top3, alternative="less")
    ks_stat, p_ks = stats.ks_2samp(r_k12, r_top3)

    h1_meta = {
        "ANOVA_CAGR_F": round(float(f_anova), 3),
        "ANOVA_CAGR_p": float(p_anova),
        "Kruskal_CAGR_H": round(float(h_kw), 3),
        "Kruskal_CAGR_p": float(p_kw),
        "Top3_Sectors": [sectors[i] for i in top3_idx],
        "Welch_k12_vs_Top3_t": round(float(t_welch), 3),
        "Welch_k12_vs_Top3_p": float(p_welch),
        "MannWhitney_k12_vs_Top3_p": float(p_mw),
        "KS_k12_vs_Top3_stat": round(float(ks_stat), 4),
        "KS_k12_vs_Top3_p": float(p_ks),
    }
    return pd.DataFrame(summary_rows), h1_meta


def run_stepwise_hypothesis_scorecard(
    npz_data,
    boot_df: pd.DataFrame,
    cvar_materiality_pp: float = -0.10,
) -> pd.DataFrame:
    """
    Build the complete Module C Hypothesis Scorecard across Comb and Strat protocols
    for H2 (Variance), H3 (Tail-Day Proportion), and H3b (95% CVaR Reduction +
    0.10 pp economic materiality test).
    """
    ep_ids = npz_data["ep_ids_crash"]
    T = len(ep_ids)
    rows = []

    for proto, prefix in (("Comb", "comb"), ("Strat", "strat")):
        daily_scores = {
            k: build_daily_risk_series(npz_data[f"{prefix}_k{k}"].astype(np.float64))
            for k in cfg.TIERS
        }
        # mean_vars for classical F-ratio; mean_vols for Jensen-consistent Point_Delta
        mean_vars = {
            k: float(npz_data[f"{prefix}_k{k}"].astype(np.float64).var(axis=0, ddof=1).mean())
            for k in cfg.TIERS
        }
        mean_vols = {
            k: float(
                npz_data[f"{prefix}_k{k}"].astype(np.float64).std(axis=0, ddof=1).mean()
                * np.sqrt(252.0)
                * 100.0
            )
            for k in cfg.TIERS
        }

        for k1, k2 in TIER_PAIRS:
            s1, s2 = daily_scores[k1], daily_scores[k2]

            # --- H2: Crash Variance Reduction (H1: sigma^2_k2 < sigma^2_k1) ---
            f_ratio = mean_vars[k1] / mean_vars[k2]
            p_f_classical = float(stats.f.sf(f_ratio, T - 1, T - 1))

            # One-sided Brown-Forsythe (median-centered robust dispersion test)
            _, p_bf = stats.ttest_ind(
                s2["abs_dev_med"], s1["abs_dev_med"], equal_var=False, alternative="less"
            )

            # Paired within-day squared deviation tests (cancels macro crash severity)
            d_sq = s2["sq_dev"] - s1["sq_dev"]
            _, p_wilcox_var = stats.wilcoxon(d_sq, alternative="less")
            p_perm_var = block_sign_flip_permutation(
                d_sq, ep_ids, seed=cfg.RANDOM_SEED + k1 * 10 + k2
            )

            # Paired block-bootstrap delta Volatility (matches mean_vols estimator)
            d_vol_boot = (
                boot_df[f"{proto}_k{k2}_Vol"] - boot_df[f"{proto}_k{k1}_Vol"]
            ).to_numpy()
            p_boot_vol = float((np.sum(d_vol_boot >= 0.0) + 1) / (len(d_vol_boot) + 1))

            rows.append(
                {
                    "Protocol": proto,
                    "Hypothesis": "H2_Crash_Variance",
                    "Comparison": f"k={k1} -> k={k2}",
                    "Point_Delta": round(mean_vols[k2] - mean_vols[k1], 2),
                    "Delta_Unit": "Ann Vol (pp)",
                    "Parametric_Test": "Classical F-test",
                    "Parametric_p": p_f_classical,
                    "Robust_Test": "Brown-Forsythe",
                    "Robust_p": float(p_bf),
                    "Paired_Wilcoxon_p": float(p_wilcox_var),
                    "Blocked_Perm_p": p_perm_var,
                    "Boot_Paired_p": p_boot_vol,
                    "Boot_Material_p": np.nan,
                    "Boot_CI95_Low": round(float(np.percentile(d_vol_boot, 2.5)), 2),
                    "Boot_CI95_High": round(float(np.percentile(d_vol_boot, 97.5)), 2),
                }
            )

            # --- H3: Tail-Day Proportion (H1: p_k2 < p_k1, return < -2%) ---
            p1 = float(s1["tail_rate"].mean())
            p2 = float(s2["tail_rate"].mean())
            p_pool = 0.5 * (p1 + p2)
            se_p = np.sqrt(max(1e-12, p_pool * (1.0 - p_pool) * (2.0 / T)))
            z_prop = (p2 - p1) / se_p
            p_z_prop = float(stats.norm.cdf(z_prop))

            # 2x2 Pearson Chi-Square test on expected tail vs. non-tail day counts
            c1, c2 = p1 * T, p2 * T
            cont_table = np.array([[c1, T - c1], [c2, T - c2]], dtype=np.float64)
            if cont_table.sum(axis=0).min() > 0.0:
                _, p_chi2, _, _ = stats.chi2_contingency(cont_table, correction=False)
            else:
                p_chi2 = 1.0

            d_tail = s2["tail_rate"] - s1["tail_rate"]
            nonzero = d_tail[d_tail != 0]
            _, p_wilcox_tail = (
                stats.wilcoxon(nonzero, alternative="less") if len(nonzero) > 0 else (0.0, 1.0)
            )
            p_perm_tail = block_sign_flip_permutation(
                d_tail, ep_ids, seed=cfg.RANDOM_SEED + 100 + k1 * 10 + k2
            )

            d_tail_boot = (
                boot_df[f"{proto}_k{k2}_TailP"] - boot_df[f"{proto}_k{k1}_TailP"]
            ).to_numpy()
            p_boot_tail = float((np.sum(d_tail_boot >= 0.0) + 1) / (len(d_tail_boot) + 1))

            rows.append(
                {
                    "Protocol": proto,
                    "Hypothesis": "H3_Tail_Proportion",
                    "Comparison": f"k={k1} -> k={k2}",
                    "Point_Delta": round((p2 - p1) * 100.0, 2),
                    "Delta_Unit": "Tail Days (pp)",
                    "Parametric_Test": "Two-Prop Z-test",
                    "Parametric_p": p_z_prop,
                    "Robust_Test": "Chi-Square (2-sided)",
                    "Robust_p": float(p_chi2),
                    "Paired_Wilcoxon_p": float(p_wilcox_tail),
                    "Blocked_Perm_p": p_perm_tail,
                    "Boot_Paired_p": p_boot_tail,
                    "Boot_Material_p": np.nan,
                    "Boot_CI95_Low": round(float(np.percentile(d_tail_boot, 2.5)), 2),
                    "Boot_CI95_High": round(float(np.percentile(d_tail_boot, 97.5)), 2),
                }
            )

            # --- H3b: 95% CVaR Reduction + 0.10 pp Materiality Test ---
            r1_mat = npz_data[f"{prefix}_k{k1}"].astype(np.float64)
            r2_mat = npz_data[f"{prefix}_k{k2}"].astype(np.float64)
            obs_cvar1 = float(fast_cvar_95(r1_mat).mean())
            obs_cvar2 = float(fast_cvar_95(r2_mat).mean())

            d_cvar_boot = (
                boot_df[f"{proto}_k{k2}_CVaR95"] - boot_df[f"{proto}_k{k1}_CVaR95"]
            ).to_numpy()
            # Test 1: Statistical non-zero drop (H0: delta >= 0)
            p_boot_cvar = float((np.sum(d_cvar_boot >= 0.0) + 1) / (len(d_cvar_boot) + 1))
            # Test 2: Economic materiality (H0: delta >= -0.10 pp daily CVaR)
            p_mat_cvar = float(
                (np.sum(d_cvar_boot >= cvar_materiality_pp) + 1) / (len(d_cvar_boot) + 1)
            )

            # Daily excess-loss decomposition for blocked permutation cross-check
            q95_1 = np.quantile(-r1_mat, cfg.CVAR_ALPHA, axis=0, keepdims=True)
            q95_2 = np.quantile(-r2_mat, cfg.CVAR_ALPHA, axis=0, keepdims=True)
            es_t1 = (q95_1 + np.maximum(-r1_mat - q95_1, 0.0) / (1.0 - cfg.CVAR_ALPHA)).mean(axis=1) * 100.0
            es_t2 = (q95_2 + np.maximum(-r2_mat - q95_2, 0.0) / (1.0 - cfg.CVAR_ALPHA)).mean(axis=1) * 100.0
            d_es_t = es_t2 - es_t1
            _, p_wilcox_cvar = stats.wilcoxon(d_es_t, alternative="less")
            p_perm_cvar = block_sign_flip_permutation(
                d_es_t, ep_ids, seed=cfg.RANDOM_SEED + 200 + k1 * 10 + k2
            )

            rows.append(
                {
                    "Protocol": proto,
                    "Hypothesis": "H3b_CVaR95_TailRisk",
                    "Comparison": f"k={k1} -> k={k2}",
                    "Point_Delta": round(obs_cvar2 - obs_cvar1, 3),
                    "Delta_Unit": "Daily CVaR (pp)",
                    "Parametric_Test": "N/A (Non-Parametric)",
                    "Parametric_p": np.nan,
                    "Robust_Test": "Block-Boot Paired",
                    "Robust_p": p_boot_cvar,
                    "Paired_Wilcoxon_p": float(p_wilcox_cvar),
                    "Blocked_Perm_p": p_perm_cvar,
                    "Boot_Paired_p": p_boot_cvar,
                    "Boot_Material_p": p_mat_cvar,
                    "Boot_CI95_Low": round(float(np.percentile(d_cvar_boot, 2.5)), 3),
                    "Boot_CI95_High": round(float(np.percentile(d_cvar_boot, 97.5)), 3),
                }
            )

    scorecard = pd.DataFrame(rows)

    # Apply Holm-Bonferroni correction within each (Protocol, Hypothesis) family of 4 comparisons
    for col_in, col_out in (
        ("Blocked_Perm_p", "Holm_Perm_p"),
        ("Boot_Paired_p", "Holm_Boot_p"),
        ("Boot_Material_p", "Holm_Material_p"),
    ):
        scorecard[col_out] = np.nan
        for (proto, hyp), grp in scorecard.groupby(["Protocol", "Hypothesis"]):
            if grp[col_in].notna().all():
                scorecard.loc[grp.index, col_out] = holm_bonferroni(grp[col_in].to_numpy())

    scorecard["Significant_at_0.05"] = (scorecard["Holm_Boot_p"] < 0.05) & (
        scorecard["Holm_Perm_p"] < 0.05
    )
    scorecard["Material_at_0.05"] = np.where(
        scorecard["Holm_Material_p"].notna(),
        scorecard["Holm_Material_p"] < 0.05,
        np.nan,
    )
    return scorecard

def run_h4_contagion_test(
    simple_returns: pd.DataFrame, episode_ids: pd.Series, n_boot: int = 5_000
) -> pd.DataFrame:
    """
    H4 (Contagion Effect): Test whether percentage variance reduction from k=1 -> k=12
    weakens during Crash regimes vs. Normal regimes due to cross-sector correlation spikes.
    """
    sectors = list(cfg.SECTOR_MAP.keys())
    ep_aligned = episode_ids.reindex(simple_returns.index).fillna(0).astype(int)
    R_norm = simple_returns.loc[ep_aligned == 0, sectors].to_numpy(dtype=np.float64)
    R_crash = simple_returns.loc[ep_aligned > 0, sectors].to_numpy(dtype=np.float64)

    def vr_and_corr(R: np.ndarray) -> tuple[float, float]:
        mean_single_var = R.var(axis=0, ddof=1).mean()
        ew12_var = R.mean(axis=1).var(ddof=1)
        vr_pct = (1.0 - ew12_var / mean_single_var) * 100.0
        C = np.corrcoef(R, rowvar=False)
        mean_rho = C[np.triu_indices(C.shape[0], k=1)].mean()
        return float(vr_pct), float(mean_rho)

    vr_norm, rho_norm = vr_and_corr(R_norm)
    vr_crash, rho_crash = vr_and_corr(R_crash)

    # Moving Block Bootstrap on Normal and Crash panels independently
    rng = np.random.default_rng(cfg.RANDOM_SEED + 999)
    L = cfg.BLOCK_LENGTH
    offsets = np.arange(L)[None, :]

    def boot_vr_rho(R: np.ndarray):
        T = len(R)
        n_blk = int(np.ceil(T / L))
        vrs = np.empty(n_boot)
        rhos = np.empty(n_boot)
        for b in range(n_boot):
            starts = rng.integers(0, T - L + 1, size=n_blk)
            idx = (starts[:, None] + offsets).ravel()[:T]
            vrs[b], rhos[b] = vr_and_corr(R[idx])
        return vrs, rhos

    vr_n_b, rho_n_b = boot_vr_rho(R_norm)
    vr_c_b, rho_c_b = boot_vr_rho(R_crash)

    diff_vr = vr_c_b - vr_n_b      # H1: VR_crash < VR_normal (negative)
    diff_rho = rho_c_b - rho_n_b   # H1: rho_crash > rho_normal (positive)

    p_vr = float((np.sum(diff_vr >= 0.0) + 1) / (n_boot + 1))
    p_rho = float((np.sum(diff_rho <= 0.0) + 1) / (n_boot + 1))

    return pd.DataFrame(
        [
            {
                "Metric": "Variance_Reduction_k1_to_k12_Pct",
                "Normal_Regime": round(vr_norm, 2),
                "Crash_Regime": round(vr_crash, 2),
                "Crash_Minus_Normal": round(vr_crash - vr_norm, 2),
                "Boot_CI95_Low": round(float(np.percentile(diff_vr, 2.5)), 2),
                "Boot_CI95_High": round(float(np.percentile(diff_vr, 97.5)), 2),
                "OneSided_Boot_p": p_vr,
            },
            {
                "Metric": "Mean_Pairwise_Correlation_Rho",
                "Normal_Regime": round(rho_norm, 3),
                "Crash_Regime": round(rho_crash, 3),
                "Crash_Minus_Normal": round(rho_crash - rho_norm, 3),
                "Boot_CI95_Low": round(float(np.percentile(diff_rho, 2.5)), 3),
                "Boot_CI95_High": round(float(np.percentile(diff_rho, 97.5)), 3),
                "OneSided_Boot_p": p_rho,
            },
        ]
    )


def run_block_length_sensitivity(
    npz_data,
    lengths=(5, 10, 20),
    n_boot: int = 2_000,
    cvar_materiality_pp: float = -0.10,
) -> pd.DataFrame:
    """
    Appendix robustness check: verify 95% CVaR CIs and 0.10 pp materiality
    are stable across L in {5, 10, 20} using episode-stratified circular blocks.
    """
    ep_ids = npz_data["ep_ids_crash"]
    unique_eps = np.unique(ep_ids)
    mats = {k: npz_data[f"comb_k{k}"].astype(np.float32) for k in cfg.TIERS}
    rows = []

    for L_req in lengths:
        rng = np.random.default_rng(cfg.RANDOM_SEED + L_req)

        # Precompute per-episode circular block specs for this block length
        ep_specs = []
        for ep in unique_eps:
            ep_idx = np.where(ep_ids == ep)[0]
            t_ep = len(ep_idx)
            L_ep = min(L_req, t_ep)
            n_blk = int(np.ceil(t_ep / L_ep))
            offsets = np.arange(L_ep)[None, :]
            ep_specs.append((ep_idx, t_ep, n_blk, offsets))

        boot_cvar = {k: np.empty(n_boot, dtype=np.float32) for k in cfg.TIERS}

        for b in range(n_boot):
            idx_parts = []
            for ep_idx, t_ep, n_blk, offsets in ep_specs:
                starts = rng.integers(0, t_ep, size=n_blk)
                local_idx = ((starts[:, None] + offsets) % t_ep).ravel()[:t_ep]
                idx_parts.append(ep_idx[local_idx])
            idx = np.concatenate(idx_parts)

            for k in cfg.TIERS:
                boot_cvar[k][b] = fast_cvar_95(mats[k][idx]).mean()

        for k1, k2 in ((1, 3), (3, 6), (6, 12)):
            diff = boot_cvar[k2] - boot_cvar[k1]
            rows.append(
                {
                    "Block_Length_L": L_req,
                    "Comparison": f"k={k1} -> k={k2}",
                    "Mean_Delta_CVaR95": round(float(diff.mean()), 3),
                    "CI95_Low": round(float(np.percentile(diff, 2.5)), 3),
                    "CI95_High": round(float(np.percentile(diff, 97.5)), 3),
                    "OneSided_p": float((np.sum(diff >= 0.0) + 1) / (n_boot + 1)),
                    "Material_0.10pp_p": float(
                        (np.sum(diff >= cvar_materiality_pp) + 1) / (n_boot + 1)
                    ),
                }
            )
    return pd.DataFrame(rows)

def plot_module_c_visuals(
    boot_df: pd.DataFrame, h4_df: pd.DataFrame, t_crash: int
):
    # --- Figure 7: Paired Block-Bootstrap Density of Delta 95% CVaR vs. Zero ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=False)
    step_pairs = [(1, 3, "#1f4e79"), (3, 6, "#2e86c1"), (6, 12, "#d35400")]

    for ax, (k1, k2, col) in zip(axes, step_pairs):
        d_cvar = (boot_df[f"Comb_k{k2}_CVaR95"] - boot_df[f"Comb_k{k1}_CVaR95"]).to_numpy()
        ci_lo, ci_hi = np.percentile(d_cvar, [2.5, 97.5])
        p_val = (np.sum(d_cvar >= 0.0) + 1) / (len(d_cvar) + 1)

        sns.kdeplot(d_cvar, ax=ax, fill=True, color=col, alpha=0.30, lw=2.2)
        ax.axvline(0.0, color="#c0392b", ls="--", lw=1.8, label="H0: Zero Drop")
        ax.axvline(ci_hi, color="black", ls=":", lw=1.4, label=f"95% CI [{ci_lo:.2f}, {ci_hi:.2f}]")
        ax.axvline(ci_lo, color="black", ls=":", lw=1.4)
        ax.set_title(f"Step: k={k1} -> k={k2}\nMean={d_cvar.mean():.2f} pp | p={p_val:.4f}", fontsize=11.5)
        ax.set_xlabel("Paired Delta 95% CVaR (pp; Negative = Safer)")
        ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Module C: Paired Block-Bootstrap Test of Marginal Tail-Risk (95% CVaR) Reduction", y=1.03, fontsize=13.5)
    plt.tight_layout()
    plt.savefig(cfg.OUT_DIR / "fig7_paired_cvar_diff.png", dpi=200, bbox_inches="tight")
    plt.close()

    # --- Figure 8: Analytical Statistical Power Curves (Mean Return vs. Variance) ---
    n_grid = np.unique(np.concatenate([np.arange(30, 600, 10), np.arange(600, 5200, 50)]))
    alpha = 0.05
    z_crit = stats.norm.ppf(1.0 - alpha)

    # Power to detect Variance Reduction (one-sided F-test) for 15% and 20% vol drops
    def f_power(vol_ratio: float) -> np.ndarray:
        df = n_grid - 1
        f_crit = stats.f.ppf(1.0 - alpha, df, df)
        return stats.f.sf((vol_ratio ** 2) * f_crit, df, df)

    # Power to detect Annualized Mean Return Drag (2% and 4%/yr at 25% annualized vol)
    def mean_power(delta_mu_ann: float, sigma_ann: float = 0.25) -> np.ndarray:
        ncp = (delta_mu_ann / sigma_ann) * np.sqrt(n_grid / (2.0 * 252.0))
        return 1.0 - stats.norm.cdf(z_crit - ncp)

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    ax.plot(n_grid, f_power(0.80) * 100, lw=2.5, color="#1e8449", label="Variance Test: 20% Vol Drop (sigma2/sigma1 = 0.80)")
    ax.plot(n_grid, f_power(0.85) * 100, lw=2.5, color="#2e86c1", label="Variance Test: 15% Vol Drop (sigma2/sigma1 = 0.85)")
    ax.plot(n_grid, mean_power(0.04) * 100, lw=2.3, ls="--", color="#d35400", label="Mean Test: 4%/yr Return Drag (sigma = 25%)")
    ax.plot(n_grid, mean_power(0.02) * 100, lw=2.3, ls=":", color="#c0392b", label="Mean Test: 2%/yr Return Drag (sigma = 25%)")

    ax.axhline(80.0, color="gray", ls="-.", lw=1.2, label="80% Target Power")
    ax.axvline(t_crash, color="black", ls="--", lw=1.6, label=f"Observed Crash Sample (T = {t_crash} days)")

    ax.set_xlim(0, 5000)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Sample Size (Trading Days; ~252 Days = 1 Year)")
    ax.set_ylabel("Statistical Power (1 - Beta) [%]")
    ax.set_title("Module C Power Analysis (Alpha = 0.05): Why Risk Reduction Is Provable While Mean Drag Is Noisy", fontsize=12)
    ax.legend(loc="center right", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(cfg.OUT_DIR / "fig8_power_curves.png", dpi=200)
    plt.close()

    # --- Figure 9: Regime Contagion Impact (H4) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    vr_row = h4_df.iloc[0]
    rho_row = h4_df.iloc[1]

    ax1.bar(["Normal Regimes", "Crash Regimes"], [vr_row["Normal_Regime"], vr_row["Crash_Regime"]],
            color=["#2e86c1", "#c0392b"], width=0.52)
    ax1.set_ylabel("Variance Reduction k=1 -> k=12 (%)")
    ax1.set_title(f"Diversification Efficacy Drop\n(Delta={vr_row['Crash_Minus_Normal']:+.2f} pp, p={vr_row['OneSided_Boot_p']:.4f})", fontsize=11)

    ax2.bar(["Normal Regimes", "Crash Regimes"], [rho_row["Normal_Regime"], rho_row["Crash_Regime"]],
            color=["#2e86c1", "#c0392b"], width=0.52)
    ax2.set_ylabel("Mean Cross-Sector Correlation (Rho)")
    ax2.set_title(f"Correlation Contagion Spike\n(Delta={rho_row['Crash_Minus_Normal']:+.3f}, p={rho_row['OneSided_Boot_p']:.4f})", fontsize=11)
    ax2.set_ylim(0, 1.0)

    fig.suptitle("Module C (H4): Diversification Weakens Under Crash Contagion", y=1.03, fontsize=13)
    plt.tight_layout()
    plt.savefig(cfg.OUT_DIR / "fig9_contagion_efficacy.png", dpi=200, bbox_inches="tight")
    plt.close()


def main():
    simple_returns = pd.read_csv(cfg.OUT_DIR / "simple_returns.csv", index_col="Date", parse_dates=True)
    episode_ids = pd.read_csv(cfg.OUT_DIR / "episode_ids.csv", index_col="Date", parse_dates=True)["Episode_ID"]
    boot_df = pd.read_csv(cfg.OUT_DIR / "module_b_bootstrap_draws.csv", index_col="Boot_Iter")
    npz_data = np.load(cfg.OUT_DIR / "module_b_crash_returns.npz")

    h1_df, h1_meta = run_h1_longrun_return_drag(simple_returns)
    scorecard = run_stepwise_hypothesis_scorecard(npz_data, boot_df)
    h4_df = run_h4_contagion_test(simple_returns, episode_ids)
    sens_df = run_block_length_sensitivity(npz_data)

    # Export all Module C deliverables
    h1_df.to_csv(cfg.OUT_DIR / "module_c_h1_longrun_returns.csv", index=False)
    pd.DataFrame([h1_meta]).to_csv(cfg.OUT_DIR / "module_c_h1_tests.csv", index=False)
    scorecard.to_csv(cfg.OUT_DIR / "module_c_hypothesis_scorecard.csv", index=False)
    h4_df.to_csv(cfg.OUT_DIR / "module_c_h4_contagion.csv", index=False)
    sens_df.to_csv(cfg.OUT_DIR / "module_c_block_sensitivity.csv", index=False)

    plot_module_c_visuals(boot_df, h4_df, t_crash=len(npz_data["ep_ids_crash"]))

    print("\n=== MODULE C COMPLETE ===")
    print("\n--- H1: Long-Run Return / CAGR Summary ---")
    print(h1_df.to_string(index=False))
    print(f"H1 Tests: ANOVA CAGR p={h1_meta['ANOVA_CAGR_p']:.4f} | "
          f"k=12 vs Top-3 Sectors ({', '.join(h1_meta['Top3_Sectors'])}) Welch p={h1_meta['Welch_k12_vs_Top3_p']:.4f}")

    print("\n--- H2 / H3 / 95% CVaR Hypothesis Scorecard (Full Combinatorial) ---")
    cols = ["Hypothesis", "Comparison", "Point_Delta", "Delta_Unit", "Parametric_p", "Holm_Perm_p", "Holm_Boot_p", "Significant_at_0.05"]
    print(scorecard[scorecard["Protocol"] == "Comb"][cols].to_string(index=False))

    print("\n--- H4: Regime Contagion Test ---")
    print(h4_df.to_string(index=False))

    print("\n--- Appendix: Block-Length Sensitivity (L = 5, 10, 20) ---")
    print(sens_df.to_string(index=False))


if __name__ == "__main__":
    main()