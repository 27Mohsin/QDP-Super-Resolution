#!/usr/bin/env python3
"""What survives INT8 conversion, and what a cheap probe can recover.

The letter's negative claim is that the FP32 architecture ranking does not
survive post-training quantization. This script establishes the four
positive statements that live in the same evidence and answer the obvious
follow-up question -- if FP32 does not predict the deployed ordering, what
does.

Results produced
----------------
1. Aggregate significance of the rank permutation.
   The eight per-block Kendall tau values are each computed over only four
   architectures, so none of them is individually significant. The claim,
   however, is about the collection. Two aggregate tests are run: an exact
   permutation test on the mean tau against the null that the INT8 ordering
   is a uniformly random relabelling of the four architectures, and a sign
   test on tau <= 0 across blocks. These are what the letter should quote.

2. Transferability of quantization damage against transferability of FP32
   quality. The ordering of the four architectures by FP32 quality moves
   between dataset-metric blocks; the ordering by quantization damage does
   not. Both are quantified as mean pairwise Kendall tau over all block
   pairs, so the contrast is a number rather than an assertion.

3. A cheap proxy for the deployed ordering. Ranking the architectures by
   quantization damage measured on one dataset and metric predicts the INT8
   ordering on a different dataset and metric. Every proxy-target pair is
   reported, with the FP32 ranking of the target block as the baseline a
   practitioner would otherwise use.

4. Why FP32 cannot predict: the scale of the two competing terms. For every
   model pair in every block the FP32 quality gap and the quantization
   damage gap are compared. INT8 quality is FP32 quality minus damage, so an
   ordering survives only when the FP32 gap dominates the damage gap. It
   usually does not, and the ratio says by how much.

5. Variance amplification. Post-training quantization inflates the
   seed-to-seed standard deviation of every quality metric. The
   amplification factor is pooled across the 32 model-block cells with a
   sign test and a bootstrap median, and its ordering across architectures
   is compared with the damage ordering. The consequence is a seed budget:
   the number of retrained seeds needed at 80 % power to resolve the
   measured contrasts, before and after quantization.

Inputs (all inside the project):
    multiseed_evidence/final_three_seed_analysis_v1/three_seed_mean_std.csv
    multiseed_evidence/combined_quality_master_v1/three_seed_quality_mean_std.csv

Usage:
    python3 -I invariance_what_transfers.py <project_root> <output_dir>

Writes invariance_what_transfers.csv / .json and
variance_amplification.csv into <output_dir>.
"""

import csv
import itertools
import json
import os
import sys
from itertools import permutations

import numpy as np
from scipy import stats

MODELS = ["B1", "B2", "Baseline", "GlobalSkip"]
SEEDS = [42, 123, 2026]
N_SEEDS = len(SEEDS)
BOOTSTRAP = 20000
BOOTSTRAP_SEED = 20261204

# (metric, higher_is_better, fp32 column, int8 column, damage column)
DIV2K_METRICS = [
    ("PSNR", True, "fp32_psnr_db_mean", "int8_psnr_db_mean", "psnr_drop_db_mean"),
    ("SSIM", True, "fp32_ssim_mean", "int8_ssim_mean", "ssim_drop_mean"),
]
CROSS_METRICS = DIV2K_METRICS + [
    ("LPIPS", False, "fp32_lpips_mean", "int8_lpips_mean", "lpips_delta_mean"),
]
DIV2K_SD = [
    ("PSNR", "fp32_psnr_db_std", "int8_psnr_db_std"),
    ("SSIM", "fp32_ssim_std", "int8_ssim_std"),
]
CROSS_SD = DIV2K_SD + [("LPIPS", "fp32_lpips_std", "int8_lpips_std")]


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def rank_order(values, higher_is_better):
    """Architectures best first under the given quantity."""
    return sorted(MODELS, key=lambda m: values[m], reverse=higher_is_better)


def tau_between_orders(order_a, order_b):
    a = [order_a.index(m) for m in MODELS]
    b = [order_b.index(m) for m in MODELS]
    return float(stats.kendalltau(a, b).statistic)


def collect_blocks(root):
    """One block per (dataset, metric): FP32, INT8 and damage, three-seed means."""
    div = {r["model"]: r for r in read_csv(os.path.join(
        root, "multiseed_evidence/final_three_seed_analysis_v1/three_seed_mean_std.csv"))}
    cross = {(r["dataset"], r["model"]): r for r in read_csv(os.path.join(
        root, "multiseed_evidence/combined_quality_master_v1/three_seed_quality_mean_std.csv"))}

    blocks = {}
    for metric, hib, fcol, icol, dcol in DIV2K_METRICS:
        blocks[("DIV2K100", metric)] = dict(
            higher_is_better=hib,
            fp32={m: float(div[m][fcol]) for m in MODELS},
            int8={m: float(div[m][icol]) for m in MODELS},
            damage={m: float(div[m][dcol]) for m in MODELS})
    for dataset in ("Set5", "Urban100"):
        for metric, hib, fcol, icol, dcol in CROSS_METRICS:
            blocks[(dataset, metric)] = dict(
                higher_is_better=hib,
                fp32={m: float(cross[(dataset, m)][fcol]) for m in MODELS},
                int8={m: float(cross[(dataset, m)][icol]) for m in MODELS},
                damage={m: float(cross[(dataset, m)][dcol]) for m in MODELS})
    return blocks


def collect_sds(root):
    """Seed-level standard deviations, FP32 and INT8, for every model-block cell."""
    div = {r["model"]: r for r in read_csv(os.path.join(
        root, "multiseed_evidence/final_three_seed_analysis_v1/three_seed_mean_std.csv"))}
    cross = {(r["dataset"], r["model"]): r for r in read_csv(os.path.join(
        root, "multiseed_evidence/combined_quality_master_v1/three_seed_quality_mean_std.csv"))}
    rows = []
    for metric, fcol, icol in DIV2K_SD:
        for m in MODELS:
            rows.append(dict(dataset="DIV2K100", metric=metric, model=m,
                             sd_fp32=float(div[m][fcol]), sd_int8=float(div[m][icol])))
    for dataset in ("Set5", "Urban100"):
        for metric, fcol, icol in CROSS_SD:
            for m in MODELS:
                rows.append(dict(dataset=dataset, metric=metric, model=m,
                                 sd_fp32=float(cross[(dataset, m)][fcol]),
                                 sd_int8=float(cross[(dataset, m)][icol])))
    return rows


# --------------------------------------------------------------------------
# 1. Aggregate significance of the permutation
# --------------------------------------------------------------------------

def aggregate_rank_test(blocks):
    """Is the collection of eight tau values below what chance relabelling gives?

    Null: in each block the INT8 ordering is an independent uniform
    permutation of the four architectures, so tau has the exact distribution
    of Kendall's tau between a fixed order and a random one over n = 4. Under
    that null E[tau] = 0. The test statistic is the observed mean tau over
    the eight blocks and the p value is exact by enumeration of the 24
    orderings per block, evaluated by Monte Carlo over the eight-block mean
    because 24**8 is large.
    """
    keys = sorted(blocks)
    taus = []
    for key in keys:
        block = blocks[key]
        hib = block["higher_is_better"]
        taus.append(tau_between_orders(rank_order(block["fp32"], hib),
                                       rank_order(block["int8"], hib)))
    taus = np.array(taus)
    observed = float(taus.mean())

    # Exact per-block tau distribution against a fixed reference ordering.
    reference = list(range(4))
    support = np.array([float(stats.kendalltau(reference, list(p)).statistic)
                        for p in permutations(reference)])

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.choice(support, size=(200000, len(keys)), replace=True).mean(axis=1)
    p_lower = float((draws <= observed + 1e-12).mean())

    n_le_zero = int((taus <= 0).sum())
    # Under the null, P(tau <= 0) for n = 4 is the mass of the support at or below 0.
    p_block = float((support <= 0).mean())
    sign_p = float(stats.binomtest(n_le_zero, len(taus), p_block,
                                   alternative="greater").pvalue)

    return dict(
        n_blocks=len(keys),
        blocks=[f"{d}/{m}" for d, m in keys],
        tau=[float(t) for t in taus],
        mean_tau=observed,
        null_mean_tau=0.0,
        null_sd_mean_tau=float(support.std() / np.sqrt(len(keys))),
        permutation_p_one_sided=p_lower,
        n_blocks_tau_le_zero=n_le_zero,
        null_prob_tau_le_zero=p_block,
        sign_test_p_one_sided=sign_p,
        n_monte_carlo=200000), taus


# --------------------------------------------------------------------------
# 2. What transfers between blocks
# --------------------------------------------------------------------------

def transferability(blocks):
    """Mean pairwise tau of the FP32, INT8 and damage orderings across blocks."""
    keys = sorted(blocks)
    orders = {"fp32": {}, "int8": {}, "damage": {}}
    for key in keys:
        block = blocks[key]
        hib = block["higher_is_better"]
        orders["fp32"][key] = rank_order(block["fp32"], hib)
        orders["int8"][key] = rank_order(block["int8"], hib)
        # Damage is always signed so that a larger value means more damage,
        # including the LPIPS delta, so least damaged comes first.
        orders["damage"][key] = sorted(MODELS, key=lambda m: block["damage"][m])

    out = {}
    for name, per_block in orders.items():
        taus = [tau_between_orders(per_block[a], per_block[b])
                for a, b in itertools.combinations(keys, 2)]
        out[name] = dict(
            n_block_pairs=len(taus),
            mean_tau=float(np.mean(taus)),
            min_tau=float(np.min(taus)),
            max_tau=float(np.max(taus)),
            all_identical=bool(np.allclose(taus, 1.0)),
            n_pairs_tau_1=int(sum(1 for t in taus if abs(t - 1.0) < 1e-9)))
    out["orders"] = {f"{d}/{m}": {k: per_block[(d, m)]
                                  for k, per_block in orders.items()}
                     for d, m in keys}
    return out, orders


# --------------------------------------------------------------------------
# 3. The cheap proxy
# --------------------------------------------------------------------------

def proxy_predictor(blocks, orders):
    """Does a damage ranking from one block predict the INT8 ordering of another?"""
    keys = sorted(blocks)
    rows = []
    for proxy in keys:
        for target in keys:
            if proxy == target:
                continue
            truth = orders["int8"][target]
            rows.append(dict(
                proxy_dataset=proxy[0], proxy_metric=proxy[1],
                target_dataset=target[0], target_metric=target[1],
                tau_damage_proxy_vs_int8_target=tau_between_orders(
                    orders["damage"][proxy], truth),
                tau_fp32_target_vs_int8_target=tau_between_orders(
                    orders["fp32"][target], truth),
                tau_fp32_proxy_vs_int8_target=tau_between_orders(
                    orders["fp32"][proxy], truth)))
    dmg = np.array([r["tau_damage_proxy_vs_int8_target"] for r in rows])
    fp_same = np.array([r["tau_fp32_target_vs_int8_target"] for r in rows])
    fp_proxy = np.array([r["tau_fp32_proxy_vs_int8_target"] for r in rows])
    wil = stats.wilcoxon(dmg, fp_same, alternative="greater")
    summary = dict(
        n_proxy_target_pairs=len(rows),
        mean_tau_damage_proxy=float(dmg.mean()),
        min_tau_damage_proxy=float(dmg.min()),
        n_pairs_damage_beats_fp32=int((dmg > fp_same).sum()),
        n_pairs_damage_ties_fp32=int((dmg == fp_same).sum()),
        n_pairs_damage_loses_fp32=int((dmg < fp_same).sum()),
        mean_tau_fp32_same_block=float(fp_same.mean()),
        mean_tau_fp32_other_block=float(fp_proxy.mean()),
        wilcoxon_damage_gt_fp32_p=float(wil.pvalue),
        sign_test_p=float(stats.binomtest(int((dmg > fp_same).sum()),
                                          int((dmg != fp_same).sum()), 0.5,
                                          alternative="greater").pvalue))
    # The cheapest possible probe: Set5 is five images.
    cheap = [r for r in rows if r["proxy_dataset"] == "Set5"
             and r["target_dataset"] == "DIV2K100"]
    summary["cheapest_probe"] = dict(
        description="damage measured on the five Set5 images, any metric, "
                    "used to rank for DIV2K-100 INT8 quality",
        n_pairs=len(cheap),
        tau_damage=[r["tau_damage_proxy_vs_int8_target"] for r in cheap],
        tau_fp32_baseline=[r["tau_fp32_target_vs_int8_target"] for r in cheap],
        mean_tau_damage=float(np.mean([r["tau_damage_proxy_vs_int8_target"]
                                       for r in cheap])),
        mean_tau_fp32_baseline=float(np.mean([r["tau_fp32_target_vs_int8_target"]
                                              for r in cheap])))
    return rows, summary


# --------------------------------------------------------------------------
# 4. The scale of the two competing terms
# --------------------------------------------------------------------------

def gap_scales(blocks):
    """FP32 quality gaps against quantization damage gaps, every pair and block."""
    rows = []
    for (dataset, metric), block in sorted(blocks.items()):
        sign = 1.0 if block["higher_is_better"] else -1.0
        for a, b in itertools.combinations(MODELS, 2):
            gap_fp32 = sign * (block["fp32"][a] - block["fp32"][b])
            gap_int8 = sign * (block["int8"][a] - block["int8"][b])
            gap_damage = block["damage"][a] - block["damage"][b]
            rows.append(dict(
                dataset=dataset, metric=metric, pair=f"{a}-{b}",
                gap_fp32=float(gap_fp32), gap_int8=float(gap_int8),
                gap_damage=float(gap_damage),
                abs_gap_fp32=abs(float(gap_fp32)),
                abs_gap_damage=abs(float(gap_damage)),
                damage_over_fp32=(abs(gap_damage) / abs(gap_fp32)
                                  if gap_fp32 != 0 else float("inf")),
                order_preserved=bool(gap_fp32 * gap_int8 > 0)))
    finite = np.array([r["damage_over_fp32"] for r in rows
                       if np.isfinite(r["damage_over_fp32"])])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = np.median(rng.choice(finite, size=(BOOTSTRAP, finite.size),
                                replace=True), axis=1)
    n_gt1 = int((finite > 1).sum())
    summary = dict(
        basis=("the 48 architecture-pair by DATASET-METRIC-BLOCK comparisons "
               "(8 blocks x 6 pairs), each block aggregated over the three seeds. "
               "This is NOT the 48 pair-by-per-image-set tally of "
               "deployment_gap_probe.json; the two bases give 43 and 41 cells with "
               "the damage gap larger and must never be interchanged"),
        n_pairs=len(rows),
        n_with_finite_ratio=int(finite.size),
        median_damage_over_fp32=float(np.median(finite)),
        ci95_median=[float(np.percentile(boot, 2.5)),
                     float(np.percentile(boot, 97.5))],
        quartiles=[float(x) for x in np.percentile(finite, [25, 50, 75])],
        n_damage_gap_larger=n_gt1,
        frac_damage_gap_larger=float(n_gt1 / finite.size),
        sign_test_p=float(stats.binomtest(n_gt1, int(finite.size), 0.5,
                                          alternative="greater").pvalue),
        n_order_preserved=int(sum(1 for r in rows if r["order_preserved"])),
        n_order_reversed=int(sum(1 for r in rows if not r["order_preserved"])),
        bootstrap_draws=BOOTSTRAP)
    return rows, summary


# --------------------------------------------------------------------------
# 5. Variance amplification and the seed budget
# --------------------------------------------------------------------------

def variance_amplification(sd_rows):
    """How much post-training quantization inflates seed-to-seed variability."""
    rows = []
    for r in sd_rows:
        amp = r["sd_int8"] / r["sd_fp32"] if r["sd_fp32"] > 0 else float("inf")
        rows.append(dict(r, amplification=float(amp),
                         log_amplification=float(np.log(amp))))
    logs = np.array([r["log_amplification"] for r in rows
                     if np.isfinite(r["log_amplification"])])
    n_amp = int((logs > 0).sum())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = np.median(rng.choice(logs, size=(BOOTSTRAP, logs.size),
                                replace=True), axis=1)
    per_model = {}
    for m in MODELS:
        v = np.array([r["log_amplification"] for r in rows if r["model"] == m])
        per_model[m] = float(np.exp(np.median(v)))
    amp_order = sorted(MODELS, key=lambda m: per_model[m])

    summary = dict(
        n_cells=int(logs.size),
        n_amplified=n_amp,
        median_amplification=float(np.exp(np.median(logs))),
        ci95_median_amplification=[float(np.exp(np.percentile(boot, 2.5))),
                                   float(np.exp(np.percentile(boot, 97.5)))],
        geometric_mean_amplification=float(np.exp(logs.mean())),
        min_amplification=float(np.exp(logs.min())),
        max_amplification=float(np.exp(logs.max())),
        sign_test_p_one_sided=float(stats.binomtest(
            n_amp, int(logs.size), 0.5, alternative="greater").pvalue),
        wilcoxon_p_one_sided=float(stats.wilcoxon(
            logs, alternative="greater").pvalue),
        per_model_median_amplification=per_model,
        amplification_order_least_first=amp_order,
        bootstrap_draws=BOOTSTRAP)
    return rows, summary, amp_order


def seed_budget(root):
    """Seeds needed at 80 % power to resolve the measured DIV2K-100 contrasts.

    Two independent groups of retrained models, two-sided alpha = 0.05,
    power 0.80, using the measured three-seed standard deviations. The point
    of the table is the contrast between the FP32 and the INT8 requirement
    for the same architecture pair.
    """
    div = {r["model"]: r for r in read_csv(os.path.join(
        root, "multiseed_evidence/final_three_seed_analysis_v1/three_seed_mean_std.csv"))}
    z_alpha, z_beta = 1.959963985, 0.841621234
    rows = []
    spec = [("PSNR", "fp32_psnr_db_mean", "fp32_psnr_db_std",
             "int8_psnr_db_mean", "int8_psnr_db_std"),
            ("SSIM", "fp32_ssim_mean", "fp32_ssim_std",
             "int8_ssim_mean", "int8_ssim_std")]
    for metric, fm, fs, im, isd in spec:
        for a, b in [("GlobalSkip", "Baseline"), ("B1", "B2")]:
            for precision, mcol, scol in [("FP32", fm, fs), ("INT8", im, isd)]:
                gap = abs(float(div[a][mcol]) - float(div[b][mcol]))
                sd = float(np.sqrt((float(div[a][scol]) ** 2
                                    + float(div[b][scol]) ** 2) / 2.0))
                dz = gap / sd if sd > 0 else float("inf")
                n = ((z_alpha + z_beta) / dz) ** 2 if dz > 0 else float("inf")
                rows.append(dict(metric=metric, precision=precision,
                                 pair=f"{a}-{b}", gap=float(gap),
                                 pooled_sd=sd, standardised_effect=float(dz),
                                 seeds_needed=int(np.ceil(n))))
    return rows


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: invariance_what_transfers.py <project_root> <output_dir>")
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    blocks = collect_blocks(root)
    sd_rows = collect_sds(root)

    rank_test, taus = aggregate_rank_test(blocks)
    transfer, orders = transferability(blocks)
    proxy_rows, proxy_summary = proxy_predictor(blocks, orders)
    gap_rows, gap_summary = gap_scales(blocks)
    var_rows, var_summary, amp_order = variance_amplification(sd_rows)
    budget = seed_budget(root)

    damage_order = orders["damage"][("DIV2K100", "PSNR")]
    var_summary["damage_order_least_first"] = damage_order
    var_summary["tau_amplification_vs_damage_order"] = tau_between_orders(
        amp_order, damage_order)

    payload = dict(
        description="What survives INT8 conversion: aggregate significance of "
                    "the rank permutation, transferability of quantization "
                    "damage against FP32 quality, a cheap damage probe that "
                    "recovers the deployed ordering, the relative scale of the "
                    "FP32 and damage gaps, and the variance post-training "
                    "quantization adds.",
        n_models=len(MODELS), models=MODELS, n_seeds=N_SEEDS, seeds=SEEDS,
        aggregate_rank_test=rank_test,
        transferability=transfer,
        proxy_predictor=proxy_summary,
        proxy_detail=proxy_rows,
        gap_scales=gap_summary,
        gap_detail=gap_rows,
        variance_amplification=var_summary,
        seed_budget=budget)

    with open(os.path.join(outdir, "invariance_what_transfers.json"), "w") as h:
        json.dump(payload, h, indent=2)

    with open(os.path.join(outdir, "invariance_what_transfers.csv"), "w",
              newline="") as h:
        w = csv.writer(h)
        w.writerow(["quantity", "value"])
        w.writerow(["n_blocks", rank_test["n_blocks"]])
        w.writerow(["mean_tau", f"{rank_test['mean_tau']:.6f}"])
        w.writerow(["permutation_p_one_sided",
                    f"{rank_test['permutation_p_one_sided']:.6f}"])
        w.writerow(["n_blocks_tau_le_zero", rank_test["n_blocks_tau_le_zero"]])
        w.writerow(["sign_test_p_one_sided",
                    f"{rank_test['sign_test_p_one_sided']:.6f}"])
        for name in ("fp32", "int8", "damage"):
            w.writerow([f"transfer_mean_tau_{name}",
                        f"{transfer[name]['mean_tau']:.6f}"])
            w.writerow([f"transfer_min_tau_{name}",
                        f"{transfer[name]['min_tau']:.6f}"])
        w.writerow(["proxy_mean_tau_damage",
                    f"{proxy_summary['mean_tau_damage_proxy']:.6f}"])
        w.writerow(["proxy_mean_tau_fp32_same_block",
                    f"{proxy_summary['mean_tau_fp32_same_block']:.6f}"])
        w.writerow(["proxy_cheapest_mean_tau_damage",
                    f"{proxy_summary['cheapest_probe']['mean_tau_damage']:.6f}"])
        w.writerow(["proxy_cheapest_mean_tau_fp32",
                    f"{proxy_summary['cheapest_probe']['mean_tau_fp32_baseline']:.6f}"])
        w.writerow(["median_damage_over_fp32_gap",
                    f"{gap_summary['median_damage_over_fp32']:.6f}"])
        w.writerow(["median_damage_over_fp32_gap_ci95",
                    f"[{gap_summary['ci95_median'][0]:.4f},"
                    f"{gap_summary['ci95_median'][1]:.4f}]"])
        w.writerow(["n_damage_gap_larger",
                    f"{gap_summary['n_damage_gap_larger']}/"
                    f"{gap_summary['n_with_finite_ratio']}"])
        w.writerow(["median_variance_amplification",
                    f"{var_summary['median_amplification']:.6f}"])
        w.writerow(["median_variance_amplification_ci95",
                    f"[{var_summary['ci95_median_amplification'][0]:.4f},"
                    f"{var_summary['ci95_median_amplification'][1]:.4f}]"])
        w.writerow(["n_cells_amplified",
                    f"{var_summary['n_amplified']}/{var_summary['n_cells']}"])
        w.writerow(["variance_amplification_sign_p",
                    f"{var_summary['sign_test_p_one_sided']:.3e}"])

    with open(os.path.join(outdir, "variance_amplification.csv"), "w",
              newline="") as h:
        w = csv.DictWriter(h, fieldnames=["dataset", "metric", "model",
                                          "sd_fp32", "sd_int8", "amplification"])
        w.writeheader()
        for r in var_rows:
            w.writerow({k: r[k] for k in w.fieldnames})

    print("aggregate rank test: mean tau=%+.4f over %d blocks, "
          "permutation p=%.4f, tau<=0 in %d, sign p=%.4f"
          % (rank_test["mean_tau"], rank_test["n_blocks"],
             rank_test["permutation_p_one_sided"],
             rank_test["n_blocks_tau_le_zero"],
             rank_test["sign_test_p_one_sided"]))
    print("transferability: damage mean tau=%+.3f (min %+.3f, identical=%s), "
          "FP32 mean tau=%+.3f (min %+.3f), INT8 mean tau=%+.3f"
          % (transfer["damage"]["mean_tau"], transfer["damage"]["min_tau"],
             transfer["damage"]["all_identical"], transfer["fp32"]["mean_tau"],
             transfer["fp32"]["min_tau"], transfer["int8"]["mean_tau"]))
    print("cheap probe: Set5 damage -> DIV2K INT8 mean tau=%+.2f against "
          "FP32 baseline %+.2f; damage beats same-block FP32 in %d of %d pairs "
          "(sign p=%.3e)"
          % (proxy_summary["cheapest_probe"]["mean_tau_damage"],
             proxy_summary["cheapest_probe"]["mean_tau_fp32_baseline"],
             proxy_summary["n_pairs_damage_beats_fp32"],
             proxy_summary["n_proxy_target_pairs"],
             proxy_summary["sign_test_p"]))
    print("gap scales: damage gap is a median %.2fx the FP32 gap "
          "(95%% CI [%.2f, %.2f]), larger in %d of %d pairs, sign p=%.3e"
          % (gap_summary["median_damage_over_fp32"],
             gap_summary["ci95_median"][0], gap_summary["ci95_median"][1],
             gap_summary["n_damage_gap_larger"],
             gap_summary["n_with_finite_ratio"], gap_summary["sign_test_p"]))
    print("variance: median amplification %.2fx (95%% CI [%.2f, %.2f]), "
          "amplified in %d of %d cells, sign p=%.3e; amplification order %s, "
          "damage order %s, tau=%+.2f"
          % (var_summary["median_amplification"],
             var_summary["ci95_median_amplification"][0],
             var_summary["ci95_median_amplification"][1],
             var_summary["n_amplified"], var_summary["n_cells"],
             var_summary["sign_test_p_one_sided"],
             " < ".join(var_summary["amplification_order_least_first"]),
             " < ".join(var_summary["damage_order_least_first"]),
             var_summary["tau_amplification_vs_damage_order"]))
    for r in budget:
        print("seed budget: %s %s %s gap=%.6f dz=%.2f -> n>=%d"
              % (r["metric"], r["precision"], r["pair"], r["gap"],
                 r["standardised_effect"], r["seeds_needed"]))
    print("wrote invariance_what_transfers.{csv,json} and "
          "variance_amplification.csv into %s" % outdir)


if __name__ == "__main__":
    main()
