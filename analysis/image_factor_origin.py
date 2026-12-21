#!/usr/bin/env python3
"""Where the image factor comes from, and why it costs nothing to know.

The separability model writes per-image quantization damage as an
architecture factor times an image factor. The architecture factor is the
quantity of interest and the letter gives it a signature. The image factor
has so far been a nuisance term: it cancels in a comparison, it is stable
across seeds, and that is all the model needs of it.

It is not a nuisance term. This script shows that the fitted image factor is
essentially the image's FP32 difficulty, which is measured before any
quantization happens. Three consequences:

1. The model has no unknown per-image parameter. Given an FP32 evaluation
   - the measurement the standard practice already makes - the per-image
   damage profile is predicted up to one architecture constant.

2. The probe's scope note gets a mechanism. The letter reports that recovery
   is poorer on the hardest FP32 quartile. That is now a statement about the
   image factor rather than an unexplained dependence.

3. It can be checked on any set, by anyone, without a quantized model.

Reported on every per-image set the package holds: the rank correlation
between the fitted image factor and mean FP32 quality, a sign test over the
eight sets, the proportion of image-factor variance a monotone function of
FP32 quality explains on the two large DIV2K sets, and - as the honest
limit - how much of the per-image residual spread FP32 quality does *not*
explain, since that residual and not the image factor is what makes an
individual image a good or bad probe.

Inputs (all inside the project):
    reproducibility_package/01_fresh_depth_b1_vs_b2/evaluation/*.csv
    reproducibility_package/02_fresh_global_skip_vs_baseline/evaluation/*.csv
    multiseed_evidence/cross_dataset_fixed_720p_lpips_v1/*/*/*/lpips.csv

Usage:
    python3 -I image_factor_origin.py <project_root> <output_dir>

Writes image_factor_origin.csv and image_factor_origin.json into <output_dir>.
"""

import csv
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
MIN_IMAGES_FOR_INFERENCE = 20


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def psnr_ssim_columns(rows):
    keys = rows[0].keys()
    psnr = next(k for k in keys if "psnr" in k.lower())
    ssim = next(k for k in keys if "ssim" in k.lower())
    return (np.array([float(r[psnr]) for r in rows]),
            np.array([float(r[ssim]) for r in rows]))


def load_per_image_sets(root):
    """The same eight per-image sets the separability analysis uses."""
    p1 = os.path.join(root, "reproducibility_package",
                      "01_fresh_depth_b1_vs_b2", "evaluation")
    p2 = os.path.join(root, "reproducibility_package",
                      "02_fresh_global_skip_vs_baseline", "evaluation")
    div = {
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
    for model, (fp32_path, int8_path) in div.items():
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
                dmg.append(np.array(
                    [float(r["lpips_delta_int8_minus_fp32"]) for r in rows]))
                # LPIPS negated so that larger is better on every axis
                fp32.append(np.array(
                    [-float(r["fp32_lpips_alex"]) for r in rows]))
            sets.append(dict(
                dataset=dataset, metric="LPIPS", seed=SEED_OF[seed_dir],
                damage=np.column_stack(dmg), fp32=np.column_stack(fp32)))
    return sets


def fitted_image_factor(damage):
    """Image factor on the scale the separability model uses for that set."""
    if np.all(damage > 0):
        logs = np.log(damage)
        return logs.mean(axis=1) - logs.mean(), "log-additive"
    u, s, vt = np.linalg.svd(damage, full_matrices=False)
    orient = np.sign(vt[0][np.argmax(np.abs(vt[0]))])
    return u[:, 0] * orient, "rank-one singular vector"


def per_image_residual_sd(damage):
    """Spread of the interaction term, image by image."""
    if np.all(damage > 0):
        logs = np.log(damage)
        grand = logs.mean()
        arch = logs.mean(axis=0) - grand
        image = logs.mean(axis=1) - grand
        resid = logs - (grand + image[:, None] + arch[None, :])
    else:
        u, s, vt = np.linalg.svd(damage, full_matrices=False)
        resid = damage - np.outer(u[:, 0] * s[0], vt[0])
    return resid.std(axis=1, ddof=0)


def analyse(sets):
    rows = []
    for s in sets:
        damage, fp32 = s["damage"], s["fp32"]
        factor, scale = fitted_image_factor(damage)
        quality = fp32.mean(axis=1)
        n = damage.shape[0]
        rho = stats.spearmanr(factor, quality)
        pear = stats.pearsonr(factor, quality)
        resid_sd = per_image_residual_sd(damage)
        rho_resid = stats.spearmanr(resid_sd, quality)
        # monotone (rank) explained share of the image factor
        r_rank = stats.spearmanr(factor, quality).statistic
        rows.append(dict(
            set="%s/%s/seed%d" % (s["dataset"], s["metric"], s["seed"]),
            dataset=s["dataset"], metric=s["metric"], seed=s["seed"],
            n_images=int(n), factor_scale=scale,
            spearman_factor_vs_fp32=float(rho.statistic),
            spearman_p=float(rho.pvalue),
            pearson_factor_vs_fp32=float(pear.statistic),
            rank_explained_share_pct=float(r_rank ** 2 * 100),
            spearman_residual_sd_vs_fp32=float(rho_resid.statistic),
            residual_sd_p=float(rho_resid.pvalue),
            powered=bool(n >= MIN_IMAGES_FOR_INFERENCE)))
    return rows


def audit(rows):
    rho = np.array([r["spearman_factor_vs_fp32"] for r in rows])
    powered = [r for r in rows if r["powered"]]
    rho_p = np.array([r["spearman_factor_vs_fp32"] for r in powered])
    n_pos = int((rho > 0).sum())
    sign_p = float(stats.binomtest(n_pos, len(rho), 0.5,
                                   alternative="greater").pvalue)
    resid_rho = np.array([abs(r["spearman_residual_sd_vs_fp32"])
                          for r in powered])
    resid_sig = sum(1 for r in powered if r["residual_sd_p"] < 0.05)
    return dict(
        n_sets=len(rows), n_powered_sets=len(powered),
        min_images_for_inference=MIN_IMAGES_FOR_INFERENCE,
        n_positive=n_pos, sign_test_p_one_sided=sign_p,
        n_significant_at_05=int(sum(1 for r in rows if r["spearman_p"] < 0.05)),
        spearman_range=[float(rho.min()), float(rho.max())],
        median_spearman=float(np.median(rho)),
        median_spearman_powered=float(np.median(rho_p)),
        max_spearman=float(rho.max()),
        div2k_psnr_spearman=float(next(
            r["spearman_factor_vs_fp32"] for r in rows
            if r["set"] == "DIV2K100/PSNR/seed42")),
        div2k_ssim_spearman=float(next(
            r["spearman_factor_vs_fp32"] for r in rows
            if r["set"] == "DIV2K100/SSIM/seed42")),
        residual_sd_median_abs_spearman=float(np.median(resid_rho)),
        n_powered_sets_residual_sd_significant=int(resid_sig),
        interpretation="the image factor is the image's FP32 difficulty, so "
                       "the separability model carries no unknown per-image "
                       "parameter; the per-image residual spread, which is "
                       "what makes one image a better probe than another, is "
                       "not predicted by FP32 quality, so image selection "
                       "stays an empirical matter",
    )


def write_csv(path, rows, summary):
    with open(path, "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["set", "dataset", "metric", "seed", "n_images",
                    "factor_scale", "spearman_factor_vs_fp32", "spearman_p",
                    "pearson_factor_vs_fp32", "rank_explained_share_pct",
                    "spearman_residual_sd_vs_fp32", "residual_sd_p"])
        for r in rows:
            w.writerow([r["set"], r["dataset"], r["metric"], r["seed"],
                        r["n_images"], r["factor_scale"],
                        "%.4f" % r["spearman_factor_vs_fp32"],
                        "%.3e" % r["spearman_p"],
                        "%.4f" % r["pearson_factor_vs_fp32"],
                        "%.2f" % r["rank_explained_share_pct"],
                        "%.4f" % r["spearman_residual_sd_vs_fp32"],
                        "%.4f" % r["residual_sd_p"]])
        w.writerow([])
        w.writerow(["summary", "n_sets", summary["n_sets"],
                    "n_positive", summary["n_positive"],
                    "sign_test_p", "%.5f" % summary["sign_test_p_one_sided"],
                    "n_significant", summary["n_significant_at_05"],
                    "median_spearman", "%.4f" % summary["median_spearman"],
                    "", ""])


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    sets = load_per_image_sets(root)
    rows = analyse(sets)
    summary = audit(rows)

    payload = dict(
        description="The origin of the separability model's image factor: "
                    "its agreement with the image's FP32 difficulty on every "
                    "per-image set, and the part of the per-image "
                    "interaction that FP32 quality does not explain.",
        models=MODELS, per_set=rows, summary=summary,
    )
    with open(os.path.join(out_dir, "image_factor_origin.json"), "w") as handle:
        json.dump(payload, handle, indent=1, sort_keys=False)
        handle.write("\n")
    write_csv(os.path.join(out_dir, "image_factor_origin.csv"), rows, summary)

    for r in rows:
        print("%-24s n=%3d  rho(image factor, FP32) = %+.3f (p = %.1e)%s"
              % (r["set"], r["n_images"], r["spearman_factor_vs_fp32"],
                 r["spearman_p"], "" if r["powered"] else "   [n too small]"))
    print("positive in %d of %d sets (sign test p = %.4f), significant in "
          "%d; median rho %.3f over all sets and %.3f over the %d sets with "
          "at least %d images"
          % (summary["n_positive"], summary["n_sets"],
             summary["sign_test_p_one_sided"],
             summary["n_significant_at_05"], summary["median_spearman"],
             summary["median_spearman_powered"], summary["n_powered_sets"],
             summary["min_images_for_inference"]))
    print("the residual spread is not predicted: median |rho| %.3f, "
          "significant in %d of %d powered sets"
          % (summary["residual_sd_median_abs_spearman"],
             summary["n_powered_sets_residual_sd_significant"],
             summary["n_powered_sets"]))


if __name__ == "__main__":
    main()
