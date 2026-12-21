#!/usr/bin/env python3
"""
deployment_gap_probe.py -- the procedure the letter proposes, scored end to end.

THE ESTIMATOR.  For two candidate architectures i and j and image n, write
the per-image floating-point quality gap phi_n = q^{32}_{ni} - q^{32}_{nj},
the deployed gap delta_n = q^{8}_{ni} - q^{8}_{nj} and the damage gap
Delta_n  = (q^{32}_{ni}-q^{8}_{ni}) - (q^{32}_{nj}-q^{8}_{nj}).  Identically,
delta_n = phi_n - Delta_n.  A practitioner comparing candidates has already
measured phi on the whole floating-point evaluation set; what is missing is
the damage term, and only that term needs quantized inference.  The probe
therefore estimates

    deployed gap  =  mean_N(phi)  -  mean_k(Delta),

the first term from the floating-point ablation already in hand, the second
from k quantized images.  Three reference criteria are scored on the same
draws: the deployed gap read directly on the probe images (mean_k(delta)),
the damage gap alone (-mean_k(Delta), the biased variant), and the
floating-point gap alone (mean_N(phi), which uses no quantized image).

THE SAMPLE SIZE.  d = |E[estimate]| / sd(per-image term), k >= (z_{1-a}/d)^2.

WHAT THIS SCRIPT REPORTS.  For every architecture pair and every per-image
evaluation set in the evidence package: d, the sample size the rule asks for,
and the Monte-Carlo probability that the procedure run at exactly that sample
size names the architecture that is in fact better after conversion.  Nothing
is fitted; the rule is closed form and the accuracy is empirical.

Usage: python3 -I deployment_gap_probe.py <package_root> [results_dir]
"""
import json, math, os, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
RES = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(ROOT, "results")

RNG_SEED = 20261208
DRAWS = 20000
PILOT = 5                           # images used to size the budget in the two-stage run
TWO_STAGE_DRAWS = 4000
ALPHA = 0.05
Z = 1.6448536269514722              # one-sided 95 % normal quantile
NOMINAL = 1.0 - ALPHA

ARCHS = ["B1", "B2", "GS", "BL"]
MATCHED = frozenset(("GS", "BL"))
MATCHED_PARAMS = 143744

DIV2K_FILES = {
    "B1": ("01_fresh_depth_b1_vs_b2", "B1_eval_div2k_100"),
    "B2": ("01_fresh_depth_b1_vs_b2", "B2_eval_div2k_100"),
    "GS": ("02_fresh_global_skip_vs_baseline", "skip_eval_div2k_100"),
    "BL": ("02_fresh_global_skip_vs_baseline", "baseline_eval_div2k_100"),
}
LPIPS_DIRS = {
    "B1": "TitanV12_DepthB1_FreshControl",
    "B2": "TitanV12_DepthB2_FreshControl",
    "GS": "TitanV12_GlobalSkip_FreshControl",
    "BL": "TitanV12NoKD_FreshSkipControl",
}
LPIPS_SEEDS = {"seed_0042": 42, "seed_0123": 123, "seed_2026": 2026}
P32 = ["rgb_psnr_db", "psnr_rgb", "psnr_db"]
S32 = ["rgb_ssim", "ssim_rgb", "ssim"]


def _read_div2k(path):
    d = pd.read_csv(path)
    cols = {c.lower(): c for c in d.columns}
    psnr = next(cols[c] for c in P32 if c in cols)
    ssim = next(cols[c] for c in S32 if c in cols)
    out = d[["image_id", psnr, ssim]].copy()
    out.columns = ["image_id", "psnr", "ssim"]
    return out.sort_values("image_id").reset_index(drop=True)


def load_sets():
    """{(dataset, metric, seed): {arch: (q_fp32, q_int8)}}, quality higher-is-better."""
    sets = {}
    base = os.path.join(ROOT, "reproducibility_package")
    div = {}
    for a, (pkg, stem) in DIV2K_FILES.items():
        fp = _read_div2k(os.path.join(base, pkg, "evaluation", f"{stem}_fp32.csv"))
        q8 = _read_div2k(os.path.join(base, pkg, "evaluation", f"{stem}_int8.csv"))
        assert (fp.image_id.values == q8.image_id.values).all(), a
        div[a] = (fp, q8)
    ids0 = div["B1"][0].image_id.values
    for a in ARCHS:
        assert (div[a][0].image_id.values == ids0).all(), a
    for metric in ("psnr", "ssim"):
        sets[("DIV2K100", metric.upper(), 42)] = {
            a: (div[a][0][metric].values.astype(float), div[a][1][metric].values.astype(float))
            for a in ARCHS}

    cd = os.path.join(ROOT, "multiseed_evidence", "cross_dataset_fixed_720p_lpips_v1")
    for ds in ("Set5", "Urban100"):
        for sd_dir, seed in LPIPS_SEEDS.items():
            arms, ids, ok = {}, None, True
            for a, dname in LPIPS_DIRS.items():
                p = os.path.join(cd, ds, dname, sd_dir, "lpips.csv")
                if not os.path.exists(p):
                    ok = False
                    break
                t = pd.read_csv(p).sort_values("image_id").reset_index(drop=True)
                if ids is None:
                    ids = t.image_id.values
                elif not (t.image_id.values == ids).all():
                    ok = False
                    break
                # LPIPS is lower-is-better, so negate to make quality higher-is-better
                arms[a] = (-t["fp32_lpips_alex"].values.astype(float),
                           -t["int8_lpips_alex"].values.astype(float))
            if ok and len(arms) == len(ARCHS):
                sets[(ds, "LPIPS", seed)] = arms
    return sets


def _sep(values):
    """|mean| / sd of a per-image term, and the sign of its mean."""
    mu = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    if sd <= 0:
        return (float("inf") if mu != 0 else 0.0), mu, sd
    return abs(mu) / sd, mu, sd


def _k_from_rule(d):
    if not np.isfinite(d) or d <= 0:
        return None
    return int(math.ceil((Z / d) ** 2))


def main():
    rng = np.random.default_rng(RNG_SEED)
    sets = load_sets()
    rows = []
    for (ds, metric, seed), arms in sorted(sets.items()):
        n = len(next(iter(arms.values()))[0])
        for a, b in [(x, y) for ix, x in enumerate(ARCHS) for y in ARCHS[ix + 1:]]:
            fa, ia = arms[a]
            fb, ib = arms[b]
            # orient the pair so the first member is the architecture that is in
            # fact better after conversion on the full set in this metric
            if ia.mean() >= ib.mean():
                w, l = a, b
            else:
                w, l = b, a
            fw, iw = arms[w]
            fl, il = arms[l]
            phi = fw - fl                      # floating-point gap, per image
            delta = iw - il                    # deployed gap, per image
            Delta = phi - delta                # damage gap, per image
            phi_bar = float(np.mean(phi))      # from the ablation, full set

            terms = {
                # the procedure: the full-set floating-point gap minus the probed damage gap
                "probe": phi_bar - Delta,
                # reference 1: the deployed gap read directly on the probe images
                "int8_direct": delta,
                # reference 2: the damage gap alone, which drops the floating-point term
                "damage_only": -Delta,
            }
            rec = dict(dataset=ds, metric=metric, seed=seed, n_images=n,
                       pair=f"{w}-{l}", int8_winner=w,
                       matched_budget=bool(frozenset((a, b)) == MATCHED),
                       phi_mean=phi_bar, delta_mean=float(np.mean(delta)),
                       damage_gap_mean=float(np.mean(Delta)),
                       sd_phi=float(np.std(phi, ddof=1)),
                       sd_delta=float(np.std(delta, ddof=1)),
                       sd_damage=float(np.std(Delta, ddof=1)),
                       fp32_only_sign_correct=bool(phi_bar > 0))
            rec["variance_reduction_sd_ratio"] = (
                rec["sd_delta"] / rec["sd_damage"] if rec["sd_damage"] > 0 else None)
            rec["gap_ratio_damage_over_fp32"] = (
                abs(rec["damage_gap_mean"]) / abs(phi_bar) if phi_bar != 0 else None)

            idx_cache = {}
            for name, vals in terms.items():
                d, mu, sd = _sep(vals)
                k = _k_from_rule(d)
                rec[f"d_{name}"] = d
                rec[f"k_{name}"] = k
                rec[f"sign_{name}_correct"] = bool(mu > 0)
                acc = None
                if k is not None and mu > 0:
                    kk = int(min(k, n))
                    if kk not in idx_cache:
                        idx_cache[kk] = np.array(
                            [rng.choice(n, size=kk, replace=False) for _ in range(DRAWS)])
                    acc = float(np.mean(vals[idx_cache[kk]].mean(axis=1) > 0))
                rec[f"accuracy_at_k_{name}"] = acc
                rec[f"k_within_set_{name}"] = (k is not None and k <= n)
            rows.append(rec)

    df = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    df.to_csv(os.path.join(RES, "deployment_gap_probe.csv"), index=False)

    # the procedure's accuracy as a function of the image budget, on the pair
    # matched at an identical parameter count, in every per-image set
    grid = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100]
    crows = []
    for (ds, metric, seed), arms in sorted(sets.items()):
        n = len(next(iter(arms.values()))[0])
        a, b = "GS", "BL"
        fa, ia = arms[a]
        fb, ib = arms[b]
        w, l = (a, b) if ia.mean() >= ib.mean() else (b, a)
        fw, iw = arms[w]
        fl, il = arms[l]
        phi, delta = fw - fl, iw - il
        Delta = phi - delta
        vals = float(np.mean(phi)) - Delta
        d, _, _ = _sep(vals)
        k_star = _k_from_rule(d)
        for k in [g for g in grid if g <= n]:
            idx = np.array([rng.choice(n, size=k, replace=False) for _ in range(DRAWS)])
            crows.append(dict(dataset=ds, metric=metric, seed=seed, n_images=n, k=k,
                              accuracy=float(np.mean(vals[idx].mean(axis=1) > 0)),
                              separation_d=d, k_star=k_star))
    pd.DataFrame(crows).to_csv(
        os.path.join(RES, "deployment_gap_probe_curves.csv"), index=False)

    # The budget rule needs d, and d needs images. The two-stage run closes
    # that loop: a pilot of PILOT images estimates the separation with a
    # t-quantile for its own degrees of freedom, the budget is filled to k,
    # and the decision is taken on those k. If the pilot asks for more images
    # than the set holds, the probe declines rather than answering.
    tq = float(stats.t.ppf(1.0 - ALPHA, PILOT - 1))
    trows = []
    for (ds, metric, seed), arms in sorted(sets.items()):
        n = len(next(iter(arms.values()))[0])
        if PILOT > n:
            continue
        for a, b in [(x, y) for ix, x in enumerate(ARCHS) for y in ARCHS[ix + 1:]]:
            w, l = (a, b) if arms[a][1].mean() >= arms[b][1].mean() else (b, a)
            phi = arms[w][0] - arms[l][0]
            delta = arms[w][1] - arms[l][1]
            vals = float(np.mean(phi)) - (phi - delta)
            n_speak = n_correct = 0
            ks = []
            for _ in range(TWO_STAGE_DRAWS):
                perm = rng.permutation(n)
                pilot = vals[perm[:PILOT]]
                sd = float(np.std(pilot, ddof=1))
                mu = float(np.mean(pilot))
                k = PILOT if sd <= 0 else max(PILOT, int(math.ceil((tq * sd / abs(mu)) ** 2))) \
                    if mu != 0 else n + 1
                if k > n:
                    continue
                n_speak += 1
                ks.append(k)
                n_correct += int(vals[perm[:k]].mean() > 0)
            trows.append(dict(
                dataset=ds, metric=metric, seed=seed, pair=f"{w}-{l}",
                matched_budget=bool(frozenset((a, b)) == MATCHED),
                n_images=n, pilot=PILOT,
                share_of_draws_the_probe_speaks=n_speak / TWO_STAGE_DRAWS,
                accuracy_when_it_speaks=(n_correct / n_speak) if n_speak else None,
                median_budget=(float(np.median(ks)) if ks else None)))
    tdf = pd.DataFrame(trows)
    tdf.to_csv(os.path.join(RES, "deployment_gap_probe_two_stage.csv"), index=False)

    def _blk(sub):
        ok = sub[sub.k_within_set_probe & sub.sign_probe_correct]
        meets = ok.accuracy_at_k_probe >= NOMINAL
        return dict(
            n_cells=int(len(sub)),
            # NOTE. sign_probe_correct is an identity, not a result: the pair is
            # oriented by its full-set INT8 winner, and the full-set estimate
            # phi_bar - mean(Delta) is identically the full-set deployed gap by
            # (1). It is kept only as an arithmetic self-check of the identity
            # and must not be quoted as evidence. The same holds for
            # sign_int8_direct_correct. Only sign_damage_only_correct and
            # fp32_only_sign_correct carry information.
            n_sign_correct=int(sub.sign_probe_correct.sum()),
            n_sign_correct_is_identity=True,
            n_k_within_set=int(ok.shape[0]),
            n_meets_nominal=int(meets.sum()),
            median_accuracy_at_k=None if len(ok) == 0 else float(ok.accuracy_at_k_probe.median()),
            min_accuracy_at_k=None if len(ok) == 0 else float(ok.accuracy_at_k_probe.min()),
            # k statistics over the cells the rule resolves inside the set ...
            basis_of_k_statistics="cells whose prescribed k fits the evaluation set",
            median_k=None if len(ok) == 0 else float(ok.k_probe.median()),
            k_range=None if len(ok) == 0 else [int(ok.k_probe.min()), int(ok.k_probe.max())],
            # ... and over every cell, including the ones declared unresolvable
            median_k_all_cells=float(sub.k_probe.median()),
            k_range_all_cells=[int(sub.k_probe.min()), int(sub.k_probe.max())],
        )

    both = df[np.isfinite(df.k_probe.astype(float)) & np.isfinite(df.k_int8_direct.astype(float))]
    ratio = (both.k_int8_direct / both.k_probe).astype(float)
    mb = df[df.matched_budget]

    out = dict(
        description=(
            "The selection procedure scored end to end. The deployed quality gap is "
            "estimated as the full-set floating-point gap minus the damage gap probed on k "
            "quantized images; k is fixed in advance by the closed-form rule; the accuracy "
            "reported is the Monte-Carlo probability that the procedure run at exactly that "
            "k names the architecture that is in fact better after conversion. Two reference "
            "criteria are scored on the identical draws: the deployed gap read directly on "
            "the probe images, and the damage gap alone."),
        protocol=dict(rng_seed=RNG_SEED, draws_per_cell=DRAWS, alpha=ALPHA, z_one_sided=Z,
                      nominal_accuracy=NOMINAL,
                      sampling="without replacement; every criterion read on the same draw",
                      ground_truth="the full-set INT8 winner of the pair in that metric",
                      sample_size_rule=("k >= c (z_{1-alpha}/d)^2 with c = 1 here, "
                                        "because the two architectures are read on the "
                                        "same images; d = |mean| / sd of the per-image term"),
                      identity_warning=("the full-set probe estimate equals the full-set "
                                        "deployed gap by the identity, so its sign is "
                                        "correct by construction in every cell and is "
                                        "reported only as a self-check")),
        inventory=dict(
            n_cells=int(len(df)),
            n_evaluation_sets=int(df.groupby(["dataset", "metric", "seed"]).ngroups),
            n_architecture_pairs=6,
            datasets=sorted(df.dataset.unique().tolist()),
            metrics=sorted(df.metric.unique().tolist()),
            images_per_set={f"{d}/{m}": int(v) for (d, m), v
                            in df.groupby(["dataset", "metric"]).n_images.first().items()},
        ),
        procedure_all_pairs=_blk(df),
        procedure_matched_budget=_blk(mb),
        matched_budget_cells=[
            {k: r[k] for k in ("dataset", "metric", "seed", "d_probe", "k_probe",
                               "accuracy_at_k_probe", "d_int8_direct", "k_int8_direct",
                               "accuracy_at_k_int8_direct", "d_damage_only", "k_damage_only",
                               "accuracy_at_k_damage_only", "fp32_only_sign_correct",
                               "variance_reduction_sd_ratio", "gap_ratio_damage_over_fp32")}
            for r in mb.to_dict("records")],
        reference_criteria=dict(
            n_cells=int(len(df)),
            int8_direct=dict(
                n_k_le_probe_k=int((both.k_int8_direct <= both.k_probe).sum()),
                n_k_gt_probe_k=int((both.k_int8_direct > both.k_probe).sum()),
                median_k_ratio_over_probe=float(np.median(ratio)),
                k_ratio_range=[float(ratio.min()), float(ratio.max())],
                n_sign_correct=int(df.sign_int8_direct_correct.sum()),
            ),
            damage_only=dict(
                n_sign_correct=int(df.sign_damage_only_correct.sum()),
                n_sign_wrong=int((~df.sign_damage_only_correct).sum()),
                n_sign_wrong_matched_budget=int((~mb.sign_damage_only_correct).sum()),
            ),
            fp32_only=dict(
                n_sign_correct=int(df.fp32_only_sign_correct.sum()),
                n_sign_wrong=int((~df.fp32_only_sign_correct).sum()),
                n_sign_wrong_matched_budget=int((~mb.fp32_only_sign_correct).sum()),
                note=("the floating-point criterion uses no quantized image, so it has no "
                      "sample size to derive; its error is a fixed inversion rate"),
            ),
        ),
        dropping_the_floating_point_term=dict(
            rule=("the damage gap alone keeps the sign of the deployed gap wherever the damage "
                  "gap exceeds the floating-point gap; the condition is sufficient and not "
                  "necessary, so the damage term can also be right where the ratio is below "
                  "one; the ratio is computable from the same per-image measurements"),
            basis=("the 48 architecture-pair by PER-IMAGE-SET cells of this file "
                   "(8 per-image sets x 6 pairs). This is NOT the 48 pair-by-block "
                   "tally of invariance_what_transfers.json, which aggregates each "
                   "dataset-metric block over seeds; the two bases give 41 and 43 "
                   "cells with the damage gap larger and must never be interchanged"),
            n_cells_ratio_above_one=int((df.gap_ratio_damage_over_fp32 > 1).sum()),
            n_sign_wrong_where_ratio_above_one=int(
                ((df.gap_ratio_damage_over_fp32 > 1) & (~df.sign_damage_only_correct)).sum()),
            n_cells_ratio_at_or_below_one=int((df.gap_ratio_damage_over_fp32 <= 1).sum()),
            n_sign_wrong_where_ratio_at_or_below_one=int(
                ((df.gap_ratio_damage_over_fp32 <= 1) & (~df.sign_damage_only_correct)).sum()),
            median_gap_ratio=float(df.gap_ratio_damage_over_fp32.median()),
        ),
        unresolvable_at_this_budget=dict(
            n_cells=int((~df.k_within_set_probe).sum()),
            note=("the rule asks for more images than the evaluation set holds; these are pairs "
                  "whose deployed gap is inside the per-image spread, and declaring them "
                  "unresolvable at the available budget is the procedure's correct answer"),
            cells=[{k: r[k] for k in ("dataset", "metric", "seed", "pair", "n_images",
                                      "k_probe", "delta_mean")}
                   for r in df[~df.k_within_set_probe].to_dict("records")],
        ),
        two_stage=dict(
            pilot_images=PILOT,
            draws_per_cell=TWO_STAGE_DRAWS,
            note=("the budget rule needs the separation, and the separation needs "
                  "images; this run estimates it on a pilot with a t-quantile for the "
                  "pilot's degrees of freedom, fills the budget to k >= pilot, and "
                  "declines when the pilot asks for more images than the set holds. "
                  "The pilot images are part of the k, so k is the total number of "
                  "images converted, never pilot + k"),
            degenerate_note=(
                "a set that holds no more images than the pilot is degenerate: the "
                "pilot is the whole set, k is forced to n, and the decision is the "
                "full-set answer, so the cell is correct by construction and carries "
                "no evidence. The Set5 sets hold %d images, which is the pilot size, "
                "so their cells are reported separately and excluded from the "
                "non-degenerate counts below." % PILOT),
            n_cells=int(len(tdf)),
            n_meets_nominal=int((tdf.accuracy_when_it_speaks >= NOMINAL).sum()),
            median_accuracy=float(tdf.accuracy_when_it_speaks.median()),
            median_budget=float(tdf.median_budget.median()),
            n_cells_degenerate=int((tdf.n_images <= PILOT).sum()),
            n_cells_non_degenerate=int((tdf.n_images > PILOT).sum()),
            n_meets_nominal_non_degenerate=int(
                ((tdf.n_images > PILOT) & (tdf.accuracy_when_it_speaks >= NOMINAL)).sum()),
            median_budget_non_degenerate=float(
                tdf[tdf.n_images > PILOT].median_budget.median()),
            matched_budget=dict(
                n_cells=int(tdf.matched_budget.sum()),
                n_meets_nominal=int((tdf[tdf.matched_budget].accuracy_when_it_speaks
                                     >= NOMINAL).sum()),
                median_budget=float(tdf[tdf.matched_budget].median_budget.median()),
                min_accuracy=float(tdf[tdf.matched_budget].accuracy_when_it_speaks.min()),
                n_cells_non_degenerate=int(
                    (tdf.matched_budget & (tdf.n_images > PILOT)).sum()),
                n_meets_nominal_non_degenerate=int(
                    (tdf.matched_budget & (tdf.n_images > PILOT)
                     & (tdf.accuracy_when_it_speaks >= NOMINAL)).sum()),
                median_budget_non_degenerate=float(
                    tdf[tdf.matched_budget & (tdf.n_images > PILOT)].median_budget.median()),
                min_accuracy_non_degenerate=float(
                    tdf[tdf.matched_budget & (tdf.n_images > PILOT)]
                    .accuracy_when_it_speaks.min()),
            ),
        ),
        variance_reduction=dict(
            median_sd_ratio_delta_over_damage=float(df.variance_reduction_sd_ratio.median()),
            sd_ratio_range=[float(df.variance_reduction_sd_ratio.min()),
                            float(df.variance_reduction_sd_ratio.max())],
            median_sd_ratio_matched_budget=float(mb.variance_reduction_sd_ratio.median()),
            note=("the per-image floating-point difference is the dominant noise term in the "
                  "deployed gap; holding it at its full-set mean instead of re-estimating it "
                  "on the probe images is what buys the sample size"),
        ),
    )
    with open(os.path.join(RES, "deployment_gap_probe.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "matched_budget_cells"}, indent=2))


if __name__ == "__main__":
    main()
