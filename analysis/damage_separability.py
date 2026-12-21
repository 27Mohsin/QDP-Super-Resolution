#!/usr/bin/env python3
"""Separability of quantization damage into an architecture factor and an
image factor, and what that buys.

The letter observes that per-image quantization damage "behaves like a factor
on a large shared content term". This script tests that as a model rather
than as a correlation, and then uses the fitted model for three things the
observation alone cannot do.

1. Separability. For each per-image set, damage is fitted as a rank-one
   product, architecture factor x image factor. Reported as the share of
   per-image damage variance a rank-one fit carries, and, where damage is
   strictly positive so the product becomes a sum in logs, as an explicit
   two-way decomposition into architecture, image and interaction shares.

2. The architecture factor itself. One number per architecture, normalised
   to the least damaged. This is the invariant the letter reports as an
   *ordering*, reported instead as a magnitude, and it is what another group
   can measure and compare against for their own architectures.

3. Prediction. Separability implies a per-image agreement rate and a probe
   sample size, both computable from two fitted quantities. Both are checked
   against the observed rates, so the model is tested and not just fitted:
     - the probability that one image reproduces the four-way damage order,
       against the observed count out of 100;
     - the number of images k a pairwise damage comparison needs, from
       P(correct) = Phi(d sqrt(k)) with d the architecture log-gap over the
       per-image spread, against a Monte-Carlo probe that ranks by mean
       damage on k drawn images.

It also records why the same images cannot do this in FP32 (the per-image
damage ratio is near constant, the per-image FP32 difference is not), how
the recovery rate depends on which image is drawn, and the behaviour in the
one regime where damage changes sign (Urban100 in LPIPS), where the
architecture factor still orders the architectures.

Inputs (all inside the project):
    reproducibility_package/01_fresh_depth_b1_vs_b2/evaluation/*.csv
    reproducibility_package/02_fresh_global_skip_vs_baseline/evaluation/*.csv
    multiseed_evidence/cross_dataset_fixed_720p_lpips_v1/*/*/*/lpips.csv
    reproducibility_package/02_fresh_global_skip_vs_baseline/
        checkpoints_metadata/{skip,baseline}_graph_audit.json

Usage:
    python3 -I damage_separability.py <project_root> <output_dir>

Writes damage_separability.csv and damage_separability.json into <output_dir>.
"""

import csv
import itertools
import json
import os
import sys

import numpy as np
from scipy import stats

MODELS = ["B1", "B2", "GlobalSkip", "Baseline"]
MODEL_ID = {
    "B1": "TitanV12_DepthB1_FreshControl",
    "B2": "TitanV12_DepthB2_FreshControl",
    "GlobalSkip": "TitanV12_GlobalSkip_FreshControl",
    "Baseline": "TitanV12NoKD_FreshSkipControl",
}
SEED_DIRS = ["seed_0042", "seed_0123", "seed_2026"]
SEED_OF = {"seed_0042": 42, "seed_0123": 123, "seed_2026": 2026}
PAIRS = list(itertools.combinations(range(len(MODELS)), 2))
RNG_SEED = 20261205
DRAWS = 20000
KS = [1, 2, 3, 5, 10, 20]


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def psnr_ssim_columns(rows):
    """The two evaluation CSV layouts differ in column names, not content."""
    keys = rows[0].keys()
    psnr = next(k for k in keys if "psnr" in k.lower())
    ssim = next(k for k in keys if "ssim" in k.lower())
    return (np.array([float(r[psnr]) for r in rows]),
            np.array([float(r[ssim]) for r in rows]))


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------

def load_per_image_sets(root):
    """Every per-image damage matrix the evidence package holds.

    Returns a list of dicts, each with a 100x4 (or 5x4) damage matrix whose
    columns follow MODELS, plus the matching FP32 quality matrix.
    """
    p1 = os.path.join(root, "reproducibility_package",
                      "01_fresh_depth_b1_vs_b2", "evaluation")
    p2 = os.path.join(root, "reproducibility_package",
                      "02_fresh_global_skip_vs_baseline", "evaluation")
    div_sources = {
        "B1": (os.path.join(p1, "B1_eval_div2k_100_fp32.csv"),
               os.path.join(p1, "B1_eval_div2k_100_int8.csv")),
        "B2": (os.path.join(p1, "B2_eval_div2k_100_fp32.csv"),
               os.path.join(p1, "B2_eval_div2k_100_int8.csv")),
        "GlobalSkip": (os.path.join(p2, "skip_eval_div2k_100_fp32.csv"),
                       os.path.join(p2, "skip_eval_div2k_100_int8.csv")),
        "Baseline": (os.path.join(p2, "baseline_eval_div2k_100_fp32.csv"),
                     os.path.join(p2, "baseline_eval_div2k_100_int8.csv")),
    }
    psnr_fp, psnr_i8, ssim_fp, ssim_i8 = {}, {}, {}, {}
    for model, (fp32_path, int8_path) in div_sources.items():
        fp32, int8 = read_csv(fp32_path), read_csv(int8_path)
        if [r["image_id"] for r in fp32] != [r["image_id"] for r in int8]:
            raise SystemExit("image ids disagree for %s" % model)
        psnr_fp[model], ssim_fp[model] = psnr_ssim_columns(fp32)
        psnr_i8[model], ssim_i8[model] = psnr_ssim_columns(int8)

    sets = []
    for metric, fp, i8 in [("PSNR", psnr_fp, psnr_i8),
                           ("SSIM", ssim_fp, ssim_i8)]:
        sets.append(dict(
            dataset="DIV2K100", metric=metric, seed=42,
            damage=np.column_stack([fp[m] - i8[m] for m in MODELS]),
            fp32=np.column_stack([fp[m] for m in MODELS])))

    base = os.path.join(root, "multiseed_evidence",
                        "cross_dataset_fixed_720p_lpips_v1")
    for dataset in ("Set5", "Urban100"):
        for seed_dir in SEED_DIRS:
            dmg, fp32 = [], []
            for model in MODELS:
                rows = read_csv(os.path.join(base, dataset, MODEL_ID[model],
                                             seed_dir, "lpips.csv"))
                # LPIPS: lower is better, so the int8-minus-fp32 delta is
                # already damage in the same sense as a PSNR or SSIM drop.
                dmg.append(np.array(
                    [float(r["lpips_delta_int8_minus_fp32"]) for r in rows]))
                # FP32 LPIPS negated, so that larger is better everywhere.
                fp32.append(np.array(
                    [-float(r["fp32_lpips_alex"]) for r in rows]))
            sets.append(dict(
                dataset=dataset, metric="LPIPS", seed=SEED_OF[seed_dir],
                damage=np.column_stack(dmg), fp32=np.column_stack(fp32)))
    return sets


def load_graph_counts(root):
    meta = os.path.join(root, "reproducibility_package",
                        "02_fresh_global_skip_vs_baseline",
                        "checkpoints_metadata")
    out = {}
    for model, name in [("GlobalSkip", "skip_graph_audit.json"),
                        ("Baseline", "baseline_graph_audit.json")]:
        with open(os.path.join(meta, name)) as handle:
            audit = json.load(handle)
        out[model] = dict(
            total_operators=int(audit["total_operators"]),
            n_add=int(audit["operator_counts"].get("ADD", 0)),
            n_conv=int(audit["operator_counts"].get("CONV_2D", 0)),
            total_tensors=int(audit["total_tensors"]))
    return out


# --------------------------------------------------------------------------
# 1 and 2: separability and the architecture factor
# --------------------------------------------------------------------------

def rank_one_fit(damage):
    """Share of per-image damage variance carried by a rank-one product.

    Uncentred, because the model under test is damage = arch x image, not a
    deviation from a mean. Signed damage is handled, so this also covers the
    Urban100 LPIPS sets where quantization improves most images.
    """
    _, sv, vt = np.linalg.svd(damage, full_matrices=False)
    share = float(sv[0] ** 2 / (sv ** 2).sum())
    factor = vt[0] * np.sign(vt[0][np.argmax(np.abs(vt[0]))])
    return share, factor / factor[0]


def log_additive_fit(damage):
    """Two-way decomposition of log damage; None unless damage is positive."""
    if not np.all(damage > 0):
        return None
    logs = np.log(damage)
    grand = logs.mean()
    arch = logs.mean(axis=0) - grand
    image = logs.mean(axis=1) - grand
    resid = logs - (grand + image[:, None] + arch[None, :])
    ss_total = float(((logs - grand) ** 2).sum())
    n_img, n_arch = logs.shape
    return dict(
        r_squared=float(1.0 - (resid ** 2).sum() / ss_total),
        share_architecture_pct=float(n_img * (arch ** 2).sum() / ss_total * 100),
        share_image_pct=float(n_arch * (image ** 2).sum() / ss_total * 100),
        share_interaction_pct=float((resid ** 2).sum() / ss_total * 100),
        log_arch=arch, image=image, resid=resid,
        multiplier={m: float(np.exp(arch[i] - arch.min()))
                    for i, m in enumerate(MODELS)})


def separability(sets):
    rows = []
    for s in sets:
        share, factor = rank_one_fit(s["damage"])
        log_fit = log_additive_fit(s["damage"])
        mean_dmg = s["damage"].mean(axis=0)
        order = [MODELS[i] for i in np.argsort(mean_dmg)]
        rows.append(dict(
            dataset=s["dataset"], metric=s["metric"], seed=s["seed"],
            n_images=int(s["damage"].shape[0]),
            rank_one_variance_share_pct=share * 100,
            architecture_factor={m: float(factor[i])
                                 for i, m in enumerate(MODELS)},
            damage_order_least_first=order,
            all_damage_positive=bool(np.all(s["damage"] > 0)),
            frac_images_damage_negative={
                m: float((s["damage"][:, i] < 0).mean())
                for i, m in enumerate(MODELS)},
            log_additive=None if log_fit is None else {
                k: log_fit[k] for k in
                ("r_squared", "share_architecture_pct", "share_image_pct",
                 "share_interaction_pct", "multiplier")}))
    shares = [r["rank_one_variance_share_pct"] for r in rows]
    orders = {" < ".join(r["damage_order_least_first"]) for r in rows}
    factor_ranges = {
        m: [float(min(r["architecture_factor"][m] for r in rows)),
            float(max(r["architecture_factor"][m] for r in rows))]
        for m in MODELS}
    # Is the architecture factor monotone in the reference damage order?
    ref = rows[1]["damage_order_least_first"]
    monotone = sum(
        1 for r in rows
        if [r["architecture_factor"][m] for m in ref] ==
        sorted([r["architecture_factor"][m] for m in ref]))
    summary = dict(
        n_sets=len(rows),
        rank_one_variance_share_pct_min=float(min(shares)),
        rank_one_variance_share_pct_max=float(max(shares)),
        rank_one_variance_share_pct_median=float(np.median(shares)),
        n_distinct_damage_orders=len(orders),
        damage_order_least_first=sorted(orders),
        architecture_factor_range=factor_ranges,
        n_sets_factor_monotone_in_damage_order=monotone,
        n_sets_all_damage_positive=sum(1 for r in rows
                                       if r["all_damage_positive"]))
    return rows, summary


# --------------------------------------------------------------------------
# 3: prediction
# --------------------------------------------------------------------------

def reference_profile(reference_set):
    """The per-image damage curves the mechanism figure draws.

    Images are ordered by the fitted image factor, so a product model shows
    as four curves that rise together and keep their spacing.
    """
    damage = reference_set["damage"]
    fit = log_additive_fit(reference_set["damage"])
    order = np.argsort(fit["image"])
    return dict(
        dataset=reference_set["dataset"], metric=reference_set["metric"],
        seed=reference_set["seed"], n_images=int(damage.shape[0]),
        image_rank=list(range(1, damage.shape[0] + 1)),
        damage_sorted_by_image_factor={
            m: [float(v) for v in damage[order, i]]
            for i, m in enumerate(MODELS)},
        multiplier=fit["multiplier"])


def predictive_check(reference_set, rng):
    """Does the fitted model reproduce the observed per-image agreement?

    The model says a single image carries the architecture log-factor plus an
    interaction term. Drawing interaction rows from the fitted residuals (so
    their correlation across architectures is kept) gives a predicted rate
    for the four-way order and for every pair, with nothing fitted to those
    rates themselves.
    """
    damage = reference_set["damage"]
    fit = log_additive_fit(damage)
    if fit is None:
        raise SystemExit("reference set must have strictly positive damage")
    arch, resid = fit["log_arch"], fit["resid"]
    n_img = resid.shape[0]
    target = np.argsort(arch)

    exact = 0
    pair_hits = {p: 0 for p in PAIRS}
    for _ in range(DRAWS):
        value = arch + resid[rng.integers(0, n_img)]
        if list(np.argsort(value)) == list(target):
            exact += 1
        for i, j in PAIRS:
            if np.sign(value[i] - value[j]) == np.sign(arch[i] - arch[j]):
                pair_hits[(i, j)] += 1

    mean_dmg = damage.mean(axis=0)
    obs_target = list(np.argsort(mean_dmg))
    obs_exact = sum(1 for r in range(n_img)
                    if list(np.argsort(damage[r])) == obs_target)
    pairs = []
    for i, j in PAIRS:
        obs = float(np.mean(
            np.sign(damage[:, i] - damage[:, j]) ==
            np.sign(mean_dmg[i] - mean_dmg[j])))
        pairs.append(dict(
            pair="%s-%s" % (MODELS[i], MODELS[j]),
            predicted=pair_hits[(i, j)] / DRAWS, observed=obs))
    return dict(
        reference_set="%s %s seed %d" % (reference_set["dataset"],
                                         reference_set["metric"],
                                         reference_set["seed"]),
        n_images=n_img, draws=DRAWS,
        residual_mean_offdiagonal_correlation=float(
            (np.corrcoef(resid.T).sum() - len(MODELS)) /
            (len(MODELS) * (len(MODELS) - 1))),
        p_exact_order_predicted=exact / DRAWS,
        p_exact_order_observed=obs_exact / n_img,
        n_exact_observed=obs_exact,
        max_abs_error_exact=abs(exact / DRAWS - obs_exact / n_img),
        pairs=pairs,
        max_abs_error_pairs=float(max(abs(p["predicted"] - p["observed"])
                                      for p in pairs)))


def probe_sample_size(reference_set, rng):
    """Images needed per pairwise damage comparison, formula against probe.

    Effect size d = |difference of architecture log-factors| divided by the
    standard deviation of the per-image log damage ratio. The mean of k
    images then gives P(correct) = Phi(d sqrt(k)), so k = (z_alpha / d)^2.
    The Monte-Carlo column runs the probe the letter recommends: draw k
    images, rank by mean damage, check the pair.
    """
    damage = reference_set["damage"]
    fit = log_additive_fit(reference_set["damage"])
    arch = fit["log_arch"]
    logs = np.log(damage)
    mean_dmg = damage.mean(axis=0)
    n_img = damage.shape[0]

    rows = []
    for i, j in PAIRS:
        ratio = logs[:, i] - logs[:, j]
        gap = float(abs(arch[i] - arch[j]))
        spread = float(ratio.std(ddof=1))
        d = gap / spread
        row = dict(pair="%s-%s" % (MODELS[i], MODELS[j]),
                   architecture_log_gap=gap,
                   per_image_log_ratio_sd=spread, effect_size_d=d,
                   k_for_0p95=int(np.ceil((stats.norm.ppf(0.95) / d) ** 2)),
                   k_for_0p99=int(np.ceil((stats.norm.ppf(0.99) / d) ** 2)),
                   curve=[])
        for k in KS:
            hits = 0
            for _ in range(DRAWS):
                idx = rng.integers(0, n_img, k)
                a_mean = damage[idx, i].mean()
                b_mean = damage[idx, j].mean()
                if np.sign(a_mean - b_mean) == np.sign(mean_dmg[i] -
                                                       mean_dmg[j]):
                    hits += 1
            row["curve"].append(dict(
                k=k, predicted=float(stats.norm.cdf(d * np.sqrt(k))),
                monte_carlo=hits / DRAWS))
        rows.append(row)

    errors = [abs(c["predicted"] - c["monte_carlo"])
              for r in rows for c in r["curve"]]
    err_k5 = [abs(c["predicted"] - c["monte_carlo"])
              for r in rows for c in r["curve"] if c["k"] == 5]
    return dict(
        reference_set="%s %s seed %d" % (reference_set["dataset"],
                                         reference_set["metric"],
                                         reference_set["seed"]),
        formula="P(correct pair order on k images) = Phi(d sqrt(k)), "
                "k = (z_alpha / d)^2",
        draws=DRAWS, subset_sizes=KS, per_pair=rows,
        k_for_0p95_max=int(max(r["k_for_0p95"] for r in rows)),
        k_for_0p99_max=int(max(r["k_for_0p99"] for r in rows)),
        effect_size_range=[float(min(r["effect_size_d"] for r in rows)),
                           float(max(r["effect_size_d"] for r in rows))],
        max_abs_error=float(max(errors)),
        max_abs_error_at_k5=float(max(err_k5)))


# --------------------------------------------------------------------------
# why FP32 cannot do it on the same images
# --------------------------------------------------------------------------

def ratio_constancy(reference_set):
    damage = reference_set["damage"]
    fp32 = reference_set["fp32"]
    least = int(np.argmin(damage.mean(axis=0)))
    rows = []
    for i, model in enumerate(MODELS):
        if i == least:
            continue
        ratio = damage[:, i] / damage[:, least]
        diff = fp32[:, i] - fp32[:, least]
        rows.append(dict(
            pair="%s/%s" % (model, MODELS[least]),
            damage_ratio_mean=float(ratio.mean()),
            damage_ratio_cv_pct=float(ratio.std(ddof=1) / ratio.mean() * 100),
            damage_ratio_frac_above_one=float((ratio > 1).mean()),
            fp32_difference_mean=float(diff.mean()),
            fp32_difference_sd=float(diff.std(ddof=1)),
            fp32_sign_agrees_with_its_mean=float(
                (np.sign(diff) == np.sign(diff.mean())).mean())))
    return dict(
        reference_set="%s %s seed %d" % (reference_set["dataset"],
                                         reference_set["metric"],
                                         reference_set["seed"]),
        reference_architecture=MODELS[least], per_pair=rows,
        damage_ratio_cv_pct_range=[
            float(min(r["damage_ratio_cv_pct"] for r in rows)),
            float(max(r["damage_ratio_cv_pct"] for r in rows))],
        fp32_sign_agreement_range=[
            float(min(r["fp32_sign_agrees_with_its_mean"] for r in rows)),
            float(max(r["fp32_sign_agrees_with_its_mean"] for r in rows))])


def difficulty_dependence(reference_set, n_quartiles=4):
    """Does it matter which image is drawn?"""
    damage = reference_set["damage"]
    fp32 = reference_set["fp32"]
    order = list(np.argsort(damage.mean(axis=0)))
    recovered = np.array([list(np.argsort(damage[r])) == order
                          for r in range(damage.shape[0])])
    difficulty = fp32.mean(axis=1)
    edges = np.quantile(difficulty, np.linspace(0, 1, n_quartiles + 1))
    edges[-1] += 1e-9
    bucket = np.clip(np.searchsorted(edges, difficulty, side="right") - 1,
                     0, n_quartiles - 1)
    rows = []
    for q in range(n_quartiles):
        sel = bucket == q
        rows.append(dict(quartile=q + 1, n=int(sel.sum()),
                         n_recovered=int(recovered[sel].sum()),
                         recovery_rate=float(recovered[sel].mean()),
                         mean_fp32_quality=float(difficulty[sel].mean())))
    table = np.array([[r["n_recovered"], r["n"] - r["n_recovered"]]
                      for r in rows])
    chi2 = stats.chi2_contingency(table)
    rho = stats.spearmanr(difficulty, recovered.astype(float))
    return dict(
        reference_set="%s %s seed %d" % (reference_set["dataset"],
                                         reference_set["metric"],
                                         reference_set["seed"]),
        quartiles=rows,
        overall_recovery_rate=float(recovered.mean()),
        worst_quartile_recovery_rate=float(min(r["recovery_rate"]
                                               for r in rows)),
        best_quartile_recovery_rate=float(max(r["recovery_rate"]
                                              for r in rows)),
        chi2_p=float(chi2.pvalue),
        spearman_quality_vs_recovery=float(rho.statistic),
        spearman_p=float(rho.pvalue))


def sign_flip_regime(sets):
    """Urban100 in LPIPS: quantization improves most images, order survives."""
    rows = []
    for s in sets:
        if not (s["dataset"] == "Urban100" and s["metric"] == "LPIPS"):
            continue
        frac = {m: float((s["damage"][:, i] < 0).mean())
                for i, m in enumerate(MODELS)}
        mean = {m: float(s["damage"][:, i].mean())
                for i, m in enumerate(MODELS)}
        tau, _ = stats.kendalltau([frac[m] for m in MODELS],
                                  [-mean[m] for m in MODELS])
        rows.append(dict(seed=s["seed"], frac_images_improved=frac,
                         mean_damage=mean,
                         tau_frac_improved_vs_less_damage=float(tau),
                         order_least_damaged_first=[
                             MODELS[i] for i in
                             np.argsort(s["damage"].mean(axis=0))]))
    mean_frac = {m: float(np.mean([r["frac_images_improved"][m]
                                   for r in rows])) for m in MODELS}
    mean_dmg = {m: float(np.mean([r["mean_damage"][m] for r in rows]))
                for m in MODELS}
    tau, _ = stats.kendalltau([mean_frac[m] for m in MODELS],
                              [-mean_dmg[m] for m in MODELS])
    return dict(
        n_seeds=len(rows), per_seed=rows,
        mean_frac_images_improved=mean_frac, mean_damage=mean_dmg,
        n_architectures_mean_damage_negative=sum(1 for m in MODELS
                                                 if mean_dmg[m] < 0),
        tau_frac_improved_vs_less_damage=float(tau),
        n_seeds_order_unchanged=sum(
            1 for r in rows
            if r["order_least_damaged_first"] == MODELS))


def graph_counts_control(root, reference_set):
    """Operator and skip counts do not order damage; placement does."""
    counts = load_graph_counts(root)
    fit = log_additive_fit(reference_set["damage"])
    mult = fit["multiplier"]
    gs, bl = counts["GlobalSkip"], counts["Baseline"]
    return dict(
        counts=counts,
        damage_multiplier={m: mult[m] for m in ("GlobalSkip", "Baseline")},
        globalskip_has_more_operators=bool(
            gs["total_operators"] > bl["total_operators"]),
        globalskip_has_more_adds=bool(gs["n_add"] > bl["n_add"]),
        convolution_count_equal=bool(gs["n_conv"] == bl["n_conv"]),
        globalskip_less_damaged=bool(mult["GlobalSkip"] < mult["Baseline"]),
        note=("At equal convolution count the variant with one more operator "
              "and one more Add is the less damaged of the two, so neither "
              "operator count nor skip count orders damage."))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    sets = load_per_image_sets(root)
    reference = next(s for s in sets if s["dataset"] == "DIV2K100"
                     and s["metric"] == "SSIM")

    per_set, sep = separability(sets)
    prediction = predictive_check(reference, rng)
    sample_size = probe_sample_size(reference, rng)
    ratios = ratio_constancy(reference)
    difficulty = difficulty_dependence(reference)
    signflip = sign_flip_regime(sets)
    graph = graph_counts_control(root, reference)

    ref_fit = per_set[1]["log_additive"]
    payload = dict(
        description=("Rank-one separability of per-image quantization damage "
                     "into an architecture factor and an image factor; the "
                     "architecture factor as a magnitude; and the per-image "
                     "agreement rate and probe sample size the fitted model "
                     "predicts, each checked against the observed rate."),
        models=MODELS, rng_seed=RNG_SEED,
        separability=sep,
        reference_decomposition=ref_fit,
        reference_profile=reference_profile(reference),
        per_set=per_set,
        prediction=prediction,
        probe_sample_size=sample_size,
        ratio_constancy=ratios,
        difficulty_dependence=difficulty,
        sign_flip_regime=signflip,
        graph_counts_control=graph,
    )
    with open(os.path.join(out_dir, "damage_separability.json"), "w") as fh:
        json.dump(payload, fh, indent=2)

    with open(os.path.join(out_dir, "damage_separability.csv"), "w",
              newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dataset", "metric", "seed", "n_images",
                         "rank_one_variance_share_pct", "log_r_squared",
                         "share_architecture_pct", "share_image_pct",
                         "share_interaction_pct"] +
                        ["factor_%s" % m for m in MODELS])
        for row in per_set:
            la = row["log_additive"]
            writer.writerow(
                [row["dataset"], row["metric"], row["seed"], row["n_images"],
                 "%.3f" % row["rank_one_variance_share_pct"],
                 "" if la is None else "%.4f" % la["r_squared"],
                 "" if la is None else "%.2f" % la["share_architecture_pct"],
                 "" if la is None else "%.2f" % la["share_image_pct"],
                 "" if la is None else "%.2f" % la["share_interaction_pct"]] +
                ["%.4f" % row["architecture_factor"][m] for m in MODELS])

    print("damage_separability: %d per-image sets" % sep["n_sets"])
    print("  rank-one share of per-image damage variance: %.1f%%-%.1f%%"
          % (sep["rank_one_variance_share_pct_min"],
             sep["rank_one_variance_share_pct_max"]))
    print("  damage order: %d distinct over %d sets (%s)"
          % (sep["n_distinct_damage_orders"], sep["n_sets"],
             sep["damage_order_least_first"][0]))
    print("  reference decomposition (DIV2K SSIM): R2 %.3f, architecture "
          "%.1f%%, image %.1f%%, interaction %.1f%%"
          % (ref_fit["r_squared"], ref_fit["share_architecture_pct"],
             ref_fit["share_image_pct"], ref_fit["share_interaction_pct"]))
    print("  multipliers: %s"
          % ", ".join("%s %.2f" % (m, ref_fit["multiplier"][m])
                      for m in MODELS))
    print("  predicted P(one image gives the four-way order) %.3f vs "
          "observed %.3f; worst pair error %.3f"
          % (prediction["p_exact_order_predicted"],
             prediction["p_exact_order_observed"],
             prediction["max_abs_error_pairs"]))
    print("  sample size: every pair at k=%d for 0.95; formula vs probe "
          "max error %.3f at k=5"
          % (sample_size["k_for_0p95_max"],
             sample_size["max_abs_error_at_k5"]))
    print("  damage ratio CV %.0f%%-%.0f%% while the FP32 difference keeps "
          "its own sign on only %.2f-%.2f of images"
          % (ratios["damage_ratio_cv_pct_range"][0],
             ratios["damage_ratio_cv_pct_range"][1],
             ratios["fp32_sign_agreement_range"][0],
             ratios["fp32_sign_agreement_range"][1]))
    print("  recovery by image difficulty: %.2f worst quartile vs %.2f best "
          "(chi2 p=%.3f)"
          % (difficulty["worst_quartile_recovery_rate"],
             difficulty["best_quartile_recovery_rate"], difficulty["chi2_p"]))
    print("  sign-flip regime (Urban100 LPIPS): %d of 4 architectures gain "
          "on average, order unchanged at %d of %d seeds, tau=%.2f"
          % (signflip["n_architectures_mean_damage_negative"],
             signflip["n_seeds_order_unchanged"], signflip["n_seeds"],
             signflip["tau_frac_improved_vs_less_damage"]))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: damage_separability.py <root> <out_dir>")
    main(sys.argv[1], sys.argv[2])
