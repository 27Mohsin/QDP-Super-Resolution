#!/usr/bin/env python3
"""Rank-order agreement between the FP32 and the INT8 architecture ranking.

The letter asserts that architecture rankings are not quantization-invariant.
This script tests that assertion in the form in which it is stated: it ranks
the four locked-protocol architectures under FP32 and again under INT8, in
each dataset and each quality metric available in the evidence package, and
reports Kendall's tau between the two rankings.

It also runs, for each quantity, a one-way ANOVA across the four
architectures over the three training seeds. That test answers the obvious
objection to a rank-permutation result: if the FP32 differences were inside
seed noise, a reshuffle would carry no information. They are not.

Inputs (all inside the project):
    multiseed_evidence/final_three_seed_analysis_v1/three_seed_mean_std.csv
    multiseed_evidence/final_three_seed_analysis_v1/per_seed_comparison.csv
    multiseed_evidence/combined_quality_master_v1/three_seed_quality_mean_std.csv
    multiseed_evidence/combined_quality_master_v1/per_seed_quality.csv

Usage:
    python3 -I ranking_invariance.py <project_root> <output_dir>

Writes ranking_invariance.csv and ranking_invariance.json into <output_dir>.
"""

import csv
import json
import os
import sys

import numpy as np
from scipy import stats

MODELS = ["B1", "B2", "Baseline", "GlobalSkip"]
SEEDS = [42, 123, 2026]


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def kendall(fp32, int8, higher_is_better):
    """Tau between the FP32 and INT8 orderings over the four architectures."""
    sign = 1.0 if higher_is_better else -1.0
    a = [sign * fp32[m] for m in MODELS]
    b = [sign * int8[m] for m in MODELS]
    tau, p = stats.kendalltau(a, b)
    return float(tau), float(p)


def order(values, higher_is_better):
    return sorted(MODELS, key=lambda m: values[m], reverse=higher_is_better)


def collect_blocks(root):
    """One block per (dataset, metric): FP32 and INT8 means over three seeds."""
    div = {r["model"]: r
           for r in read_csv(os.path.join(
               root, "multiseed_evidence/final_three_seed_analysis_v1",
               "three_seed_mean_std.csv"))}
    cross = read_csv(os.path.join(
        root, "multiseed_evidence/combined_quality_master_v1",
        "three_seed_quality_mean_std.csv"))

    blocks = []
    for metric, fk, ik, hib in [("PSNR", "fp32_psnr_db_mean", "int8_psnr_db_mean", True),
                                ("SSIM", "fp32_ssim_mean", "int8_ssim_mean", True)]:
        blocks.append(dict(
            dataset="DIV2K100", metric=metric, higher_is_better=hib,
            fp32={m: float(div[m][fk]) for m in MODELS},
            int8={m: float(div[m][ik]) for m in MODELS}))
    for dataset in ["Set5", "Urban100"]:
        sub = {r["model"]: r for r in cross if r["dataset"] == dataset}
        for metric, fk, ik, hib in [
                ("PSNR", "fp32_psnr_db_mean", "int8_psnr_db_mean", True),
                ("SSIM", "fp32_ssim_mean", "int8_ssim_mean", True),
                ("LPIPS", "fp32_lpips_mean", "int8_lpips_mean", False)]:
            blocks.append(dict(
                dataset=dataset, metric=metric, higher_is_better=hib,
                fp32={m: float(sub[m][fk]) for m in MODELS},
                int8={m: float(sub[m][ik]) for m in MODELS}))
    return blocks


def per_seed_tau(root):
    """Tau per individual seed on DIV2K, for PSNR and SSIM.

    Reported because the two metrics behave differently: the PSNR ranking is
    not stable enough per seed to be inverted reliably, while the SSIM
    ranking is inverted at every seed.
    """
    rows = read_csv(os.path.join(
        root, "multiseed_evidence/final_three_seed_analysis_v1",
        "per_seed_comparison.csv"))
    out = []
    for metric, fk, ik in [("PSNR", "fp32_psnr_db", "int8_psnr_db"),
                           ("SSIM", "fp32_ssim", "int8_ssim")]:
        for seed in SEEDS:
            fp32 = {r["model"]: float(r[fk]) for r in rows if int(r["seed"]) == seed}
            int8 = {r["model"]: float(r[ik]) for r in rows if int(r["seed"]) == seed}
            tau, p = kendall(fp32, int8, True)
            out.append(dict(dataset="DIV2K100", metric=metric, seed=seed,
                            kendall_tau=tau, kendall_p=p,
                            fp32_order=order(fp32, True),
                            int8_order=order(int8, True)))
    return out


def anova(root):
    """One-way ANOVA across the four architectures, three seeds per cell."""
    rows = read_csv(os.path.join(
        root, "multiseed_evidence/final_three_seed_analysis_v1",
        "per_seed_comparison.csv"))
    cross = read_csv(os.path.join(
        root, "multiseed_evidence/combined_quality_master_v1",
        "per_seed_quality.csv"))
    out = []
    for field, label in [("fp32_psnr_db", "FP32 PSNR"), ("int8_psnr_db", "INT8 PSNR"),
                         ("psnr_drop_db", "PTQ PSNR drop"), ("fp32_ssim", "FP32 SSIM"),
                         ("int8_ssim", "INT8 SSIM"), ("ssim_drop", "PTQ SSIM drop")]:
        groups = [[float(r[field]) for r in rows if r["model"] == m] for m in MODELS]
        f, p = stats.f_oneway(*groups)
        out.append(dict(dataset="DIV2K100", quantity=label, f_stat=float(f), p_value=float(p)))
    for dataset in ["Set5", "Urban100"]:
        for field, label in [("fp32_psnr_db", "FP32 PSNR"), ("psnr_drop_db", "PTQ PSNR drop"),
                             ("fp32_lpips", "FP32 LPIPS"), ("lpips_delta", "PTQ LPIPS delta")]:
            groups = [[float(r[field]) for r in cross
                       if r["model"] == m and r["dataset"] == dataset] for m in MODELS]
            f, p = stats.f_oneway(*groups)
            out.append(dict(dataset=dataset, quantity=label,
                            f_stat=float(f), p_value=float(p)))
    return out


def damage_orderings(root):
    """Ordering of the four architectures by PTQ damage, per dataset and metric."""
    div = {r["model"]: r
           for r in read_csv(os.path.join(
               root, "multiseed_evidence/final_three_seed_analysis_v1",
               "three_seed_mean_std.csv"))}
    cross = read_csv(os.path.join(
        root, "multiseed_evidence/combined_quality_master_v1",
        "three_seed_quality_mean_std.csv"))
    out = []
    for metric, key in [("PSNR drop", "psnr_drop_db_mean"), ("SSIM drop", "ssim_drop_mean")]:
        vals = {m: float(div[m][key]) for m in MODELS}
        out.append(dict(dataset="DIV2K100", metric=metric,
                        ordering=sorted(MODELS, key=lambda m: vals[m]),
                        values={m: vals[m] for m in MODELS}))
    for dataset in ["Set5", "Urban100"]:
        sub = {r["model"]: r for r in cross if r["dataset"] == dataset}
        for metric, key in [("PSNR drop", "psnr_drop_db_mean"),
                            ("SSIM drop", "ssim_drop_mean"),
                            ("LPIPS delta", "lpips_delta_mean")]:
            vals = {m: float(sub[m][key]) for m in MODELS}
            out.append(dict(dataset=dataset, metric=metric,
                            ordering=sorted(MODELS, key=lambda m: vals[m]),
                            values={m: vals[m] for m in MODELS}))
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: ranking_invariance.py <project_root> <output_dir>")
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    blocks = collect_blocks(root)
    rank_rows = []
    for b in blocks:
        tau, p = kendall(b["fp32"], b["int8"], b["higher_is_better"])
        fo = order(b["fp32"], b["higher_is_better"])
        io = order(b["int8"], b["higher_is_better"])
        rank_rows.append(dict(
            dataset=b["dataset"], metric=b["metric"], kendall_tau=tau, kendall_p=p,
            fp32_order="|".join(fo), int8_order="|".join(io),
            fp32_best=fo[0], int8_best=io[0], fp32_worst=fo[-1], int8_worst=io[-1],
            fp32_best_is_int8_worst=bool(fo[0] == io[-1]),
            baseline_fp32_rank=fo.index("Baseline") + 1,
            baseline_int8_rank=io.index("Baseline") + 1,
            b1_fp32_rank=fo.index("B1") + 1,
            b1_int8_rank=io.index("B1") + 1))

    damage = damage_orderings(root)
    unique_damage = sorted({"|".join(d["ordering"]) for d in damage})
    taus = [r["kendall_tau"] for r in rank_rows]

    summary = dict(
        n_blocks=len(rank_rows),
        mean_kendall_tau=float(np.mean(taus)),
        min_kendall_tau=float(min(taus)),
        blocks_with_tau_le_zero=int(sum(1 for t in taus if t <= 0.0)),
        blocks_where_fp32_best_is_int8_worst=int(
            sum(1 for r in rank_rows if r["fp32_best_is_int8_worst"])),
        baseline_int8_last_in_blocks=int(
            sum(1 for r in rank_rows if r["baseline_int8_rank"] == len(MODELS))),
        damage_ordering_blocks=len(damage),
        damage_ordering_distinct=len(unique_damage),
        damage_ordering_modal=unique_damage[0] if len(unique_damage) == 1 else None)

    payload = dict(
        description=("Kendall tau between the FP32 and the INT8 architecture "
                     "ranking, per dataset and metric; ordering of the same "
                     "architectures by PTQ damage; per-seed tau on DIV2K; and "
                     "one-way ANOVA across architectures over three seeds."),
        models=MODELS, seeds=SEEDS, summary=summary,
        ranking_blocks=rank_rows, per_seed=per_seed_tau(root),
        damage_orderings=damage, anova=anova(root))

    with open(os.path.join(outdir, "ranking_invariance.json"), "w") as handle:
        json.dump(payload, handle, indent=2)
    with open(os.path.join(outdir, "ranking_invariance.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rank_rows[0].keys()))
        writer.writeheader()
        writer.writerows(rank_rows)

    print("ranking_invariance: %d blocks, mean tau %+.3f, tau<=0 in %d, "
          "FP32-best is INT8-worst in %d, Baseline INT8-last in %d/%d"
          % (summary["n_blocks"], summary["mean_kendall_tau"],
             summary["blocks_with_tau_le_zero"],
             summary["blocks_where_fp32_best_is_int8_worst"],
             summary["baseline_int8_last_in_blocks"], summary["n_blocks"]))
    print("damage ordering: %d/%d blocks share the single ordering %s"
          % (summary["damage_ordering_blocks"] if summary["damage_ordering_modal"] else 0,
             summary["damage_ordering_blocks"], summary["damage_ordering_modal"]))


if __name__ == "__main__":
    main()
