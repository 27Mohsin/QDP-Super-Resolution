#!/usr/bin/env python3
"""
matched_budget_probe.py -- the matched-budget probe curve and the
pair-clustered inference behind the held-out test.

(1) The matched-budget probe curve.  The letter's claim is about selection
    between two architectures at an IDENTICAL budget, where every count-based
    proxy is tied and supplies no ordering at all.  The shipped probe curves
    rank all four architectures, which lets a scale cue do the work, so the
    restricted curve is computed here directly from the per-image evaluations
    of the matched pair.

(2) Pair-clustered inference for the held-out test.  The 294 held-out
    decisions come from 6 architecture pairs, so a binomial interval that
    treats them as independent is anticonservative.  The violation rate is
    re-expressed with a cluster bootstrap over pairs, and per-axis exact
    intervals are reported beside it.

Usage: python3 -I matched_budget_probe.py <package_root> [results_dir]
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
RES = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results")
RNG_SEED = 20261207
DRAWS = 20000
SUBSET_SIZES = [1, 2, 3, 5, 10, 20, 50, 100]

EVAL = os.path.join(ROOT, "reproducibility_package",
                    "02_fresh_global_skip_vs_baseline", "evaluation")


def _read(path, psnr_candidates, ssim_candidates):
    d = pd.read_csv(path)
    cols = {c.lower(): c for c in d.columns}
    psnr = next(cols[c] for c in psnr_candidates if c in cols)
    ssim = next(cols[c] for c in ssim_candidates if c in cols)
    out = d[["image_id", psnr, ssim]].copy()
    out.columns = ["image_id", "psnr", "ssim"]
    return out.sort_values("image_id").reset_index(drop=True)


P32 = ["rgb_psnr_db", "psnr_rgb", "psnr_db"]
S32 = ["rgb_ssim", "ssim_rgb", "ssim"]


def load_matched_pair():
    """Per-image FP32, INT8 and damage for the two 143,744-parameter variants."""
    arms = {}
    for name, stem in (("GlobalSkip", "skip"), ("Baseline", "baseline")):
        fp32 = _read(os.path.join(EVAL, f"{stem}_eval_div2k_100_fp32.csv"), P32, S32)
        int8 = _read(os.path.join(EVAL, f"{stem}_eval_div2k_100_int8.csv"), P32, S32)
        assert (fp32.image_id.values == int8.image_id.values).all(), name
        arms[name] = {
            "image_id": fp32.image_id.values,
            "fp32_psnr": fp32.psnr.values, "int8_psnr": int8.psnr.values,
            "fp32_ssim": fp32.ssim.values, "int8_ssim": int8.ssim.values,
            # damage = the loss on conversion, so larger is worse
            "dmg_psnr": fp32.psnr.values - int8.psnr.values,
            "dmg_ssim": fp32.ssim.values - int8.ssim.values,
        }
    assert (arms["GlobalSkip"]["image_id"] == arms["Baseline"]["image_id"]).all()
    return arms


def probe_curve(arms, metric):
    """P(the criterion picks the better-in-INT8 arm | k random images).

    The ground truth is the full-set INT8 winner in this metric.  The damage
    criterion picks the arm with the smaller mean damage on the k images; the
    FP32 criterion picks the arm with the better mean FP32 quality on the SAME
    k images.  Both are read on the identical draw, so the comparison is paired.
    """
    gs, bl = arms["GlobalSkip"], arms["Baseline"]
    n = len(gs["image_id"])
    truth = "GlobalSkip" if gs[f"int8_{metric}"].mean() > bl[f"int8_{metric}"].mean() else "Baseline"

    d_dmg = gs[f"dmg_{metric}"] - bl[f"dmg_{metric}"]      # <0 => GS loses less
    d_fp32 = gs[f"fp32_{metric}"] - bl[f"fp32_{metric}"]    # >0 => GS looks better in FP32

    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for k in SUBSET_SIZES:
        if k == n:
            p_dmg = float((d_dmg.mean() < 0) == (truth == "GlobalSkip"))
            p_fp = float((d_fp32.mean() > 0) == (truth == "GlobalSkip"))
        else:
            idx = np.array([rng.choice(n, size=k, replace=False) for _ in range(DRAWS)])
            m_dmg = d_dmg[idx].mean(axis=1)
            m_fp = d_fp32[idx].mean(axis=1)
            pick_dmg_gs = m_dmg < 0
            pick_fp_gs = m_fp > 0
            want_gs = (truth == "GlobalSkip")
            p_dmg = float((pick_dmg_gs == want_gs).mean())
            p_fp = float((pick_fp_gs == want_gs).mean())
        rows.append({"metric": metric.upper(), "k": k,
                     "p_correct_damage": round(p_dmg, 5),
                     "p_correct_fp32": round(p_fp, 5)})

    # the derived sample size, from the separation of the paired difference
    d_sep = abs(float(d_dmg.mean())) / float(d_dmg.std(ddof=1))
    k_needed = (stats.norm.ppf(0.95) / d_sep) ** 2
    return rows, {
        "metric": metric.upper(),
        # NOTE. This sizing is for the DAMAGE-ONLY criterion: d is the separation
        # of the paired damage difference alone. The procedure of the letter keeps
        # the floating-point term, so its separation is |mean delta| / sd(Delta)
        # and its budget is the k_probe column of deployment_gap_probe.csv, which
        # is 4 for DIV2K PSNR where the damage-only rule asks for 10. The two are
        # different criteria and their budgets must not be quoted interchangeably.
        "criterion": "damage gap alone (not the probe of the letter)",
        "int8_winner_full_set": truth,
        "mean_damage_difference": float(d_dmg.mean()),
        "sd_damage_difference": float(d_dmg.std(ddof=1)),
        "separation_d": d_sep,
        "k_required_at_95pct_from_rule_damage_only": float(k_needed),
        "k_required_rounded_up_damage_only": int(np.ceil(k_needed)),
        "k_required_at_95pct_from_rule": float(k_needed),
        "k_required_rounded_up": int(np.ceil(k_needed)),
        "images_favouring_winner_on_damage": int((d_dmg < 0).sum() if truth == "GlobalSkip" else (d_dmg > 0).sum()),
        "images_favouring_winner_on_fp32": int((d_fp32 > 0).sum() if truth == "GlobalSkip" else (d_fp32 < 0).sum()),
        "n_images": int(len(d_dmg)),
    }


def clustered_held_out(res_dir):
    """Re-express the held-out violation rate with pairs as the cluster."""
    mo = json.load(open(os.path.join(res_dir, "margin_out_of_sample.json")))
    dec = pd.DataFrame(mo["decisions"])
    spoke = dec[dec.predicted_invariant].copy()
    spoke["violation"] = spoke.reversed_in_held_out_context.astype(bool)

    n_spoke, n_viol = len(spoke), int(spoke.violation.sum())
    point = n_viol / n_spoke

    lo_b, hi_b = stats.beta.ppf([0.025, 0.975],
                                [n_viol, n_viol + 1],
                                [n_spoke - n_viol + 1, n_spoke - n_viol])
    binom_ci = [float(np.nan_to_num(lo_b)), float(np.nan_to_num(hi_b, nan=1.0))]

    pairs = sorted(spoke.pair.unique())
    groups = {p: spoke[spoke.pair == p] for p in pairs}
    rng = np.random.default_rng(RNG_SEED)
    boot = []
    for _ in range(20000):
        drawn = rng.choice(pairs, size=len(pairs), replace=True)
        sub = pd.concat([groups[p] for p in drawn])
        boot.append(sub.violation.mean())
    boot = np.array(boot)
    clus_ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    per_pair = (spoke.groupby("pair")
                     .agg(n_spoke=("violation", "size"), n_viol=("violation", "sum"))
                     .reset_index())
    per_pair["rate"] = per_pair.n_viol / per_pair.n_spoke

    per_axis = []
    for ax, g in dec.groupby("axis"):
        s = g[g.predicted_invariant]
        nv = int(s.reversed_in_held_out_context.astype(bool).sum())
        ns = len(s)
        if ns:
            lo, hi = stats.beta.ppf([0.025, 0.975], [nv, nv + 1], [ns - nv + 1, ns - nv])
            lo = float(np.nan_to_num(lo)); hi = float(np.nan_to_num(hi, nan=1.0))
        else:
            lo = hi = float("nan")
        per_axis.append({"axis": ax, "n_decisions": len(g), "n_rule_speaks": ns,
                         "n_violations": nv,
                         "violation_rate": (nv / ns) if ns else float("nan"),
                         "ci95_low": lo, "ci95_high": hi,
                         "n_reversals": int(g.reversed_in_held_out_context.astype(bool).sum())})

    return {
        "n_clusters_pairs": len(pairs),
        "n_rule_speaks": n_spoke,
        "n_violations": n_viol,
        "violation_rate": point,
        "ci95_binomial_independent": binom_ci,
        "ci95_cluster_bootstrap_over_pairs": clus_ci,
        "cluster_ci_is_wider": bool((clus_ci[1] - clus_ci[0]) > (binom_ci[1] - binom_ci[0])),
        "reading": ("The 294 decisions are not independent: they come from 6 architecture "
                    "pairs re-measured across contexts and axes, so the binomial interval "
                    "that treats them as independent is not the right one. Resampling the "
                    "6 pairs gives the cluster interval reported here. With only 6 clusters "
                    "the bootstrap is itself coarse and does not have to come out wider "
                    "than the binomial one; here it does not. The letter therefore quotes "
                    "BOTH intervals and claims precision for neither."),
    }, per_pair, pd.DataFrame(per_axis)


def main():
    os.makedirs(RES, exist_ok=True)
    arms = load_matched_pair()

    curves, sizing = [], []
    for metric in ("ssim", "psnr"):
        rows, info = probe_curve(arms, metric)
        curves += rows
        sizing.append(info)
    curves = pd.DataFrame(curves)

    clustered, per_pair, per_axis = clustered_held_out(RES)

    def at(metric, k, col):
        m = curves[(curves.metric == metric) & (curves.k == k)]
        return float(m[col].iloc[0])

    out = {
        "description": ("The matched-budget probe curve and pair-clustered inference for "
                        "the held-out test. Both are computed from the shipped evidence; "
                        "neither re-uses a number from another result file except the "
                        "held-out decisions themselves."),
        "protocol": {
            "pair": "GlobalSkip vs Baseline, both 143,744 parameters and eight residual blocks",
            "dataset": "DIV2K validation 0801-0900, 1280x720 LR, 3-pixel border shave",
            "draws_per_point": DRAWS, "rng_seed": RNG_SEED, "subset_sizes": SUBSET_SIZES,
        },
        "matched_budget_sizing": sizing,
        "headline": {
            "ssim_damage_k1": at("SSIM", 1, "p_correct_damage"),
            "ssim_damage_k5": at("SSIM", 5, "p_correct_damage"),
            "ssim_fp32_k1": at("SSIM", 1, "p_correct_fp32"),
            "ssim_fp32_k100": at("SSIM", 100, "p_correct_fp32"),
            "psnr_damage_k1": at("PSNR", 1, "p_correct_damage"),
            "psnr_damage_k5": at("PSNR", 5, "p_correct_damage"),
            "psnr_fp32_k100": at("PSNR", 100, "p_correct_fp32"),
        },
        "held_out_clustered": clustered,
        "per_pair": per_pair.to_dict(orient="records"),
        "per_axis": per_axis.to_dict(orient="records"),
    }

    with open(os.path.join(RES, "matched_budget_probe.json"), "w") as f:
        json.dump(out, f, indent=2)
    curves.to_csv(os.path.join(RES, "matched_budget_probe.csv"), index=False)
    per_axis.to_csv(os.path.join(RES, "held_out_per_axis.csv"), index=False)

    print("matched_budget_probe: matched pair =", sizing[0]["int8_winner_full_set"],
          "wins in INT8 on the full set")
    for s in sizing:
        print(f"  {s['metric']}: d={s['separation_d']:.3f} -> rule asks for k>={s['k_required_rounded_up']}; "
              f"{s['images_favouring_winner_on_damage']}/{s['n_images']} images favour the winner on damage, "
              f"{s['images_favouring_winner_on_fp32']}/{s['n_images']} on FP32")
    print(curves.to_string(index=False))
    print("\nheld-out, pairs as clusters:")
    c = clustered
    print(f"  {c['n_violations']}/{c['n_rule_speaks']} = {100*c['violation_rate']:.2f}%")
    print(f"  binomial CI  [{100*c['ci95_binomial_independent'][0]:.1f}, {100*c['ci95_binomial_independent'][1]:.1f}]")
    print(f"  cluster  CI  [{100*c['ci95_cluster_bootstrap_over_pairs'][0]:.1f}, {100*c['ci95_cluster_bootstrap_over_pairs'][1]:.1f}]")
    print("\nper axis:\n" + per_axis.to_string(index=False))
    print("\nwrote matched_budget_probe.{json,csv} and held_out_per_axis.csv")


if __name__ == "__main__":
    main()
