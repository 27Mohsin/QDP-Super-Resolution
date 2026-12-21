#!/usr/bin/env python3
"""One criterion for whether a ranking survives a change of context.

The letter reports three separate non-invariances and one invariance: the
FP32 quality ranking permutes under INT8 conversion, the latency ranking
permutes across accelerator generations, the damage ranking does not permute
at all, and an FP32 comparison is safe exactly where its own gap exceeds the
gap in damage. The last of these is already a quantitative rule. This script
shows that the other three obey the same rule, in a form that applies to any
ranking axis and needs nothing but the measurements already taken.

Write a measured cost (smaller is better) for architecture i in context r as
an additive two-way model, in the scale on which the context effect is
additive,

    x_{ri} = mu + rho_r + alpha_i + e_{ri} ,

with rho_r the context, alpha_i the architecture and e_{ri} the interaction.
The ranking of the architectures is the alpha-ordering, and context r
reverses a pair (i,j) only if the interaction difference outweighs the
architecture gap. So define that pair's *invariance margin*

    m_{ij} = |alpha_i - alpha_j| / max_r |e_{ri} - e_{rj}| ,

and the sufficient condition is m_{ij} > 1: no observed context can reverse
the pair. This is the same inequality as the letter's FP32 validity rule --
a gap against the term the comparison omits -- with the omitted term now the
interaction between architecture and context.

What the criterion buys over counting inversions is that it separates two
things a variance decomposition confuses. A small interaction does not make
a ranking safe: on the five accelerators the interaction carries under 2 % of
the variance of log latency and still permutes the ranking, because the pair
it has to overturn is separated by less than that. Per-image damage has a
*larger* interaction share and never permutes, because its architecture gaps
are several times the interaction. Invariance is a property of the ratio,
not of either term.

Axes measured here, each in the scale on which its context effect is
additive, and each row standardised to its own architecture spread so that
the eight dataset-metric blocks and the five accelerators are comparable:

    latency        5 accelerators x 4 architectures, log ms
    cycles         5 accelerators x 4 architectures, log execution cycles
    fp32_quality   8 dataset-metric blocks x 4 architectures
    int8_quality   8 dataset-metric blocks x 4 architectures
    damage         8 dataset-metric blocks x 4 architectures, signed damage

Inputs (all inside the project):
    multiseed_evidence/aihub_multiseed_v1/<SOC>/<model>/<seed>/profiler_raw_*.json
    multiseed_evidence/final_three_seed_analysis_v1/three_seed_mean_std.csv
    multiseed_evidence/combined_quality_master_v1/three_seed_quality_mean_std.csv

Usage:
    python3 -I invariance_margin.py <project_root> <output_dir>

Writes invariance_margin.csv and invariance_margin.json into <output_dir>.
"""

import csv
import glob
import itertools
import json
import os
import sys

import numpy as np

MODELS = ["B1", "B2", "GlobalSkip", "Baseline"]
MODEL_ID = {
    "B1": "TitanV12_DepthB1_FreshControl",
    "B2": "TitanV12_DepthB2_FreshControl",
    "GlobalSkip": "TitanV12_GlobalSkip_FreshControl",
    "Baseline": "TitanV12NoKD_FreshSkipControl",
}
SOCS = ["SM8450", "SM8550", "SM8650", "SM8750", "SM8850"]
HEXAGON = {"SM8450": "v69", "SM8550": "v73", "SM8650": "v75",
           "SM8750": "v79", "SM8850": "v81"}
PROFILE_SEEDS = ["seed_0123", "seed_2026"]
PAIRS = list(itertools.combinations(range(len(MODELS)), 2))


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------

def load_latency_and_cycles(root):
    """Mean of the individual inference times, and total execution cycles."""
    latency = np.zeros((len(SOCS), len(MODELS)))
    cycles = np.zeros((len(SOCS), len(MODELS)))
    for r, soc in enumerate(SOCS):
        for c, model in enumerate(MODELS):
            lat, cyc = [], []
            for seed in PROFILE_SEEDS:
                pattern = os.path.join(
                    root, "multiseed_evidence", "aihub_multiseed_v1", soc,
                    MODEL_ID[model], seed, "profiler_raw_*.json")
                found = glob.glob(pattern)
                if len(found) != 1:
                    raise SystemExit("expected one profile at %s" % pattern)
                with open(found[0]) as handle:
                    raw = json.load(handle)
                times = np.array(
                    raw["execution_summary"]["all_inference_times"], float)
                lat.append(times.mean() / 1000.0)
                cyc.append(sum(float(op["execution_cycles"])
                               for op in raw["execution_detail"]))
            latency[r, c] = float(np.mean(lat))
            cycles[r, c] = float(np.mean(cyc))
    return latency, cycles


def load_quality_blocks(root):
    """Eight dataset-metric blocks of three-seed means, over four models.

    Returns fp32, int8 and damage matrices in 'cost' convention (smaller is
    better) with every metric oriented the same way, plus the block labels.
    """
    div = {r["model"]: r for r in read_csv(os.path.join(
        root, "multiseed_evidence", "final_three_seed_analysis_v1",
        "three_seed_mean_std.csv"))}
    cross = {}
    for row in read_csv(os.path.join(
            root, "multiseed_evidence", "combined_quality_master_v1",
            "three_seed_quality_mean_std.csv")):
        cross[(row["dataset"], row["model"])] = row

    blocks, fp32, int8, damage = [], [], [], []

    # DIV2K-100, PSNR and SSIM: larger is better, so cost is the negative
    for metric, fp_key, i8_key in [("PSNR", "fp32_psnr_db_mean",
                                    "int8_psnr_db_mean"),
                                   ("SSIM", "fp32_ssim_mean",
                                    "int8_ssim_mean")]:
        blocks.append("DIV2K100/%s" % metric)
        fp32.append([-float(div[m][fp_key]) for m in MODELS])
        int8.append([-float(div[m][i8_key]) for m in MODELS])
        damage.append([float(div[m][fp_key]) - float(div[m][i8_key])
                       for m in MODELS])

    for dataset in ("Set5", "Urban100"):
        for metric, fp_key, i8_key, higher_is_better in [
                ("PSNR", "fp32_psnr_db_mean", "int8_psnr_db_mean", True),
                ("SSIM", "fp32_ssim_mean", "int8_ssim_mean", True),
                ("LPIPS", "fp32_lpips_mean", "int8_lpips_mean", False)]:
            sign = -1.0 if higher_is_better else 1.0
            blocks.append("%s/%s" % (dataset, metric))
            fp32.append([sign * float(cross[(dataset, m)][fp_key])
                         for m in MODELS])
            int8.append([sign * float(cross[(dataset, m)][i8_key])
                         for m in MODELS])
            # damage is a cost in every metric: a PSNR or SSIM drop, or an
            # LPIPS rise. With sign = -1 for a larger-is-better metric,
            # sign * (int8 - fp32) is the loss in both cases.
            damage.append([sign * (float(cross[(dataset, m)][i8_key])
                                   - float(cross[(dataset, m)][fp_key]))
                           for m in MODELS])
    return (blocks, np.array(fp32), np.array(int8), np.array(damage))


# --------------------------------------------------------------------------
# the criterion
# --------------------------------------------------------------------------

def standardise_rows(matrix):
    """Each context in units of its own architecture spread.

    Required because the eight blocks are in decibels, SSIM units and LPIPS
    units, and the five accelerators differ in overall speed; without it an
    additive model across contexts is not defined. Centring and scaling a row
    leaves the row's own ranking untouched, so nothing about invariance is
    changed by it.
    """
    centred = matrix - matrix.mean(axis=1, keepdims=True)
    sd = matrix.std(axis=1, ddof=1, keepdims=True)
    return centred / sd


def margins(matrix, contexts, label, scale):
    """Two-way fit, per-pair invariance margin, and the observed inversions."""
    if scale == "log":
        if not np.all(matrix > 0):
            raise SystemExit("log scale asked for a matrix with "
                             "non-positive entries (%s)" % label)
        values = np.log(matrix)
    elif scale == "linear":
        values = np.array(matrix, float)
    else:
        raise SystemExit("unknown scale %s" % scale)
    z = standardise_rows(values)

    grand = z.mean()
    rho = z.mean(axis=1) - grand
    alpha = z.mean(axis=0) - grand
    interaction = z - (grand + rho[:, None] + alpha[None, :])
    total = float(((z - grand) ** 2).sum())
    share_inter = 100.0 * float((interaction ** 2).sum()) / total
    share_arch = 100.0 * float(len(rho) * (alpha ** 2).sum()) / total
    share_ctx = 100.0 * float(len(alpha) * (rho ** 2).sum()) / total

    rows = []
    for i, j in PAIRS:
        gap = float(abs(alpha[i] - alpha[j]))
        deviation = np.abs(interaction[:, i] - interaction[:, j])
        worst = float(deviation.max())
        margin = gap / worst if worst > 0 else float("inf")
        expected = float(np.sign(alpha[i] - alpha[j]))
        observed = np.sign(z[:, i] - z[:, j])
        reversed_at = [contexts[r] for r in range(len(contexts))
                       if float(observed[r]) != expected]
        rows.append(dict(
            axis=label, pair="%s-%s" % (MODELS[i], MODELS[j]),
            architecture_gap=gap, max_interaction_difference=worst,
            margin=margin, guaranteed_invariant=bool(margin > 1.0),
            n_contexts=len(contexts), n_inversions=len(reversed_at),
            inverting_contexts=reversed_at))
    order = [MODELS[i] for i in np.argsort(alpha)]
    return dict(
        axis=label, scale=scale, n_contexts=len(contexts), contexts=contexts,
        architecture_order_best_first=" < ".join(order),
        alpha={m: float(a) for m, a in zip(MODELS, alpha)},
        share_context_pct=share_ctx, share_architecture_pct=share_arch,
        share_interaction_pct=share_inter,
        min_margin=float(min(r["margin"] for r in rows)),
        max_margin=float(max(r["margin"] for r in rows)),
        n_pairs_guaranteed=int(sum(r["guaranteed_invariant"] for r in rows)),
        n_pairs_inverting=int(sum(r["n_inversions"] > 0 for r in rows)),
        total_inversions=int(sum(r["n_inversions"] for r in rows)),
        pairs=rows,
    )


def audit(axes):
    """Does the sufficient condition ever fail, and does it discriminate?"""
    rows = [p for a in axes for p in a["pairs"]]
    guaranteed = [p for p in rows if p["guaranteed_invariant"]]
    unguaranteed = [p for p in rows if not p["guaranteed_invariant"]]
    inverting = [p for p in rows if p["n_inversions"] > 0]
    return dict(
        n_axes=len(axes), n_pairs=len(rows),
        n_guaranteed=len(guaranteed),
        n_guaranteed_that_invert=int(sum(p["n_inversions"] > 0
                                         for p in guaranteed)),
        n_unguaranteed=len(unguaranteed),
        n_unguaranteed_that_invert=int(sum(p["n_inversions"] > 0
                                           for p in unguaranteed)),
        n_inverting=len(inverting),
        all_inverting_pairs_have_margin_below_one=bool(
            all(p["margin"] < 1.0 for p in inverting)),
        max_margin_among_inverting=(float(max(p["margin"] for p in inverting))
                                    if inverting else None),
        min_margin_among_guaranteed=(float(min(p["margin"]
                                               for p in guaranteed))
                                     if guaranteed else None),
        condition="margin > 1 is sufficient for invariance over the "
                  "contexts measured; it is not necessary, so a margin "
                  "below 1 is a warning and not a prediction of reversal",
    )


def write_csv(path, axes, summary):
    with open(path, "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["axis", "scale", "n_contexts", "share_context_pct",
                    "share_architecture_pct", "share_interaction_pct",
                    "pair", "architecture_gap",
                    "max_interaction_difference", "margin",
                    "guaranteed_invariant", "n_inversions"])
        for a in axes:
            for p in a["pairs"]:
                w.writerow([a["axis"], a["scale"], a["n_contexts"],
                            "%.1f" % a["share_context_pct"],
                            "%.1f" % a["share_architecture_pct"],
                            "%.1f" % a["share_interaction_pct"],
                            p["pair"], "%.4f" % p["architecture_gap"],
                            "%.4f" % p["max_interaction_difference"],
                            "%.3f" % p["margin"],
                            int(p["guaranteed_invariant"]),
                            p["n_inversions"]])
        w.writerow([])
        w.writerow(["summary", "n_pairs", summary["n_pairs"],
                    "n_guaranteed", summary["n_guaranteed"],
                    "n_guaranteed_that_invert",
                    summary["n_guaranteed_that_invert"],
                    "n_inverting", summary["n_inverting"], "", "", "", ""])


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    latency, cycles = load_latency_and_cycles(root)
    blocks, fp32, int8, damage = load_quality_blocks(root)
    device_labels = ["%s/%s" % (s, HEXAGON[s]) for s in SOCS]

    axes = [
        margins(latency, device_labels, "latency", "log"),
        margins(cycles, device_labels, "cycles", "log"),
        margins(fp32, blocks, "fp32_quality", "linear"),
        margins(int8, blocks, "int8_quality", "linear"),
        # damage is taken on the signed values, not in logs, so that the one
        # block family where quantization improves a metric (Urban100 in
        # LPIPS) is included rather than dropped; the row standardisation
        # already removes the per-block scale that logs would have removed
        margins(damage, blocks, "damage", "linear"),
    ]
    summary = audit(axes)

    payload = dict(
        description="An invariance margin - the architecture gap divided by "
                    "the largest architecture-by-context interaction "
                    "difference - evaluated on every ranking axis the "
                    "evidence package measures.",
        models=MODELS, criterion=summary["condition"],
        axes=axes, summary=summary,
    )
    with open(os.path.join(out_dir, "invariance_margin.json"), "w") as handle:
        json.dump(payload, handle, indent=1, sort_keys=False)
        handle.write("\n")
    write_csv(os.path.join(out_dir, "invariance_margin.csv"), axes, summary)

    for a in axes:
        print("%-13s %d contexts  interaction %4.1f%%  margins %.2f-%.2f  "
              "pairs guaranteed %d/6  inverting %d/6  order %s"
              % (a["axis"], a["n_contexts"], a["share_interaction_pct"],
                 a["min_margin"], a["max_margin"], a["n_pairs_guaranteed"],
                 a["n_pairs_inverting"], a["architecture_order_best_first"]))
    print("over %d pairs on %d axes: %d have margin > 1 and %d of those "
          "invert; every one of the %d pairs that does inverts with margin "
          "below 1 (largest %.2f)"
          % (summary["n_pairs"], summary["n_axes"], summary["n_guaranteed"],
             summary["n_guaranteed_that_invert"], summary["n_inverting"],
             summary["max_margin_among_inverting"]))


if __name__ == "__main__":
    main()
