#!/usr/bin/env python3
"""
make_figures.py -- the two figures of the letter, drawn from results/ only.

Figure 1  fig_fp32_does_not_transfer.png -- why an FP32 comparison is not
          evidence about the deployed ordering.
Figure 2  fig_damage_probe.png -- the damage probe and the image budget it needs.

Usage: python3 -I make_figures.py <package_root>
"""
import csv, glob as _glob, json, os, pathlib, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size":7, "axes.labelsize":7, "legend.fontsize":6.5, "savefig.dpi":400, "savefig.bbox":"tight", "savefig.pad_inches":0.045, "axes.spines.top":False, "axes.spines.right":False})
def panel_letter(ax, letter):
    ax.set_title("("+letter+") "+ax.get_title(loc="left"),loc="left",fontsize=7.4)
    
ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

MODELS = ["B1", "B2", "GlobalSkip", "Baseline"]
SHOW = {"B1": "B1", "B2": "B2", "GlobalSkip": "GS", "Baseline": "BL"}
PAGE_W, MIN_PT = 6.9, 7
FOCAL, OTHER, GREY = "#17557f", "#c08327", "#6b6b6b"
# the eight dataset-metric blocks, abbreviated; expanded in the caption
SHORT = {("DIV2K100", "PSNR"): "D/P", ("DIV2K100", "SSIM"): "D/S",
         ("Set5", "PSNR"): "S/P", ("Set5", "SSIM"): "S/S", ("Set5", "LPIPS"): "S/L",
         ("Urban100", "PSNR"): "U/P", ("Urban100", "SSIM"): "U/S",
         ("Urban100", "LPIPS"): "U/L"}


def j(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def blk(d):
    return SHORT[(d["dataset"], d["metric"])]


# =====================================================================
def figure_one():
    rank = j("ranking_invariance.json")
    trans = j("invariance_what_transfers.json")

    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 2.35))
    ax_a, ax_b, ax_c = axes

    # (a) how far each criterion's own ordering is the same from block to block
    t = trans["transferability"]
    names, keys = ["FP32", "INT8", "damage"], ["fp32", "int8", "damage"]
    means = [t[k]["mean_tau"] for k in keys]
    lo = [t[k]["min_tau"] for k in keys]
    hi = [t[k]["max_tau"] for k in keys]
    cols = [GREY, GREY, FOCAL]
    x = np.arange(3)
    for i in range(3):
        ax_a.vlines(x[i], lo[i], hi[i], color=cols[i], lw=1.5, alpha=0.55)
        ax_a.plot([x[i]], [means[i]], "o", color=cols[i], ms=7, zorder=3)
        ax_a.annotate(f"{means[i]:.2f}", (x[i], means[i]), textcoords="offset points",
                      xytext=(9, -1), ha="left", va="center", color=cols[i])
    ax_a.axhline(1.0, color=GREY, lw=0.7, ls=":", zorder=1)
    ax_a.set_xticks(x); ax_a.set_xticklabels(names)
    ax_a.set_xlabel("criterion ranked by")
    ax_a.set_ylabel(r"Kendall $\tau$, block to block")
    ax_a.set_ylim(-0.6, 1.3)
    ax_a.set_xlim(-0.45, 2.75)
    ax_a.set_title("Damage ranks alike in\nevery block", loc="left")

    # (b) FP32 -> INT8 rank agreement, block by block
    blocks = rank["ranking_blocks"]
    taus = [b["kendall_tau"] for b in blocks]
    null_sd = trans["aggregate_rank_test"]["null_sd_mean_tau"]
    mean_tau = rank["summary"]["mean_kendall_tau"]
    xb = np.arange(len(blocks))
    ax_b.axhspan(-null_sd, null_sd, color="#e2e8ec", zorder=0)
    ax_b.axhline(0, color="#3f3f3f", lw=0.8, zorder=1)
    ax_b.axhline(mean_tau, color=FOCAL, lw=1.0, ls="--", zorder=2)
    ax_b.plot(xb, taus, "o", color=FOCAL, ms=5.5, zorder=3)
    ax_b.set_xticks(xb); ax_b.set_xticklabels([blk(b) for b in blocks])
    ax_b.set_xlabel("dataset / metric block")
    ax_b.set_ylabel(r"FP32-to-INT8 $\tau$")
    ax_b.set_ylim(-1.3, 1.15)
    ax_b.set_title("FP32 order can change\nafter conversion", loc="left")
    ax_b.annotate(f"mean {mean_tau:.2f}", (len(blocks) - 1, mean_tau),
                  textcoords="offset points", xytext=(2, -11), ha="right", color=FOCAL)

    # (c) the two gaps that decide the deployed ordering
    ratios = np.asarray([g["damage_over_fp32"] for g in trans["gap_detail"]], float)
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    med = float(np.median(ratios))
    # bin edges are placed so that one of them falls exactly on log10(1): no bar
    # may straddle the solid rule, or the count either side of it would be wrong
    lo_e, hi_e = np.log10(ratios.min()), np.log10(ratios.max())
    w_e = (hi_e - lo_e) / 13.0
    edges = np.concatenate([np.arange(0.0, lo_e - w_e, -w_e)[::-1],
                            np.arange(w_e, hi_e + w_e, w_e)])
    ax_c.hist(np.log10(ratios), bins=edges, color="#a8bdcb", edgecolor="white",
              lw=0.6, zorder=2)
    ax_c.axvline(0.0, color="#3f3f3f", lw=0.9, zorder=3)
    ax_c.axvline(np.log10(med), color=FOCAL, lw=1.3, ls="--", zorder=3)
    ax_c.set_xticks([-1, 0, 1, 2]); ax_c.set_xticklabels(["0.1", "1", "10", "100"])
    ax_c.set_xlabel("damage gap / FP32 gap")
    ax_c.set_ylabel("comparisons")
    ax_c.set_title("The FP32 gap is often\nsmaller", loc="left")
    ax_c.annotate(f"median {med:.1f}" + r"$\times$", (np.log10(med), ax_c.get_ylim()[1]),
                  textcoords="offset points", xytext=(4, -8), ha="left", va="top", color=FOCAL)

    for ax, L in zip(axes, "abc"):
        panel_letter(ax, L)
    fig.tight_layout(w_pad=1.1)

    # Methods: fig_fp32_does_not_transfer.png
    # 1. Panel (a): for each ranking criterion, Kendall tau between its own
    #    ordering of the four architectures in every pair of the eight
    #    dataset-metric blocks (28 pairs); dot is the mean, bar spans the
    #    minimum to the maximum. Dotted rule marks identical orderings.
    #    From invariance_what_transfers.py.
    # 2. Panel (b): per block, Kendall tau between the FP32 ordering and the INT8
    #    ordering of the same four architectures, at three-seed means. Grey band
    #    is one standard deviation of the label-permutation null, dashed line the
    #    mean over blocks. From ranking_invariance.py.
    # 3. Panel (c): over the 48 pair-and-BLOCK comparisons (eight dataset-metric
    #    blocks by six architecture pairs, each block averaged over the three
    #    seeds -- NOT the 48 pair-and-set cells of figure 2), the ratio of the
    #    quantization-damage gap to the FP32-quality gap on a logarithmic axis;
    #    dashed line the median. A bin edge is forced onto the rule at 1, so the
    #    five bars-worth left of it are exactly the five comparisons in which the
    #    FP32 gap is the larger, which is where an FP32 comparison decides the
    #    INT8 ordering unaided.
    out = os.path.join(FIG, "fig_fp32_does_not_transfer.png")
    fig.savefig(out)
    return fig, out


# =====================================================================
def figure_two():
    mp = j("matched_pair_decision.json")
    dg = j("deployment_gap_probe.json")

    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W - 0.35, 2.4))
    ax_a, ax_b, ax_c = axes

    # (a) the matched-budget decision, block by block
    per = mp["per_block"]
    y = np.arange(len(per))[::-1]
    for i, b in enumerate(per):
        yy = y[i]
        ax_a.plot([0], [yy], "o", ms=7, color=FOCAL if b["damage_agrees_with_int8"] else "white",
                  mec=FOCAL, mew=1.2, zorder=3)
        ax_a.plot([1], [yy], "o", ms=7, color=OTHER if b["fp32_agrees_with_int8"] else "white",
                  mec=OTHER, mew=1.2, zorder=3)
        ax_a.plot([2], [yy], "x", ms=6, color=GREY, mew=1.2, zorder=3)
    nd = mp["matched_pair_decision"]["n_damage_agrees"]
    nf = mp["matched_pair_decision"]["n_fp32_agrees"]
    ax_a.set_xlim(-0.6, 2.6); ax_a.set_xticks([0, 1, 2])
    ax_a.set_xticklabels([f"damage\n{nd} of 8", f"FP32\n{nf} of 8", "params\nno order"])
    ax_a.set_yticks(y); ax_a.set_yticklabels([blk(b) for b in per])
    ax_a.set_ylabel("dataset / metric block")
    ax_a.set_title("Which term selects the\nbetter deployed model", loc="left")
    ax_a.grid(axis="y", color="#eef2f4", lw=0.7, zorder=0)
    ax_a.set_axisbelow(True)

    # (b) the probe's accuracy against its image budget, matched pair, every set
    with open(os.path.join(RES, "deployment_gap_probe_curves.csv")) as f:
        rows = list(csv.DictReader(f))
    series = {}
    for r in rows:
        key = (r["dataset"], r["metric"], r["seed"])
        series.setdefault(key, {"k": [], "a": [], "ks": int(r["k_star"])})
        series[key]["k"].append(int(r["k"]))
        series[key]["a"].append(float(r["accuracy"]))
    shades = ["#9fb0ba", "#6b8795", FOCAL, "#0f3e5e"]
    for n_, (key, v) in enumerate(sorted(series.items())):
        o = np.argsort(v["k"])
        k = np.asarray(v["k"])[o]; a = np.asarray(v["a"])[o]
        ax_b.plot(k, a, "-", lw=1.0, color=shades[n_ % len(shades)], zorder=3, alpha=0.9)
        # the prescribed budget need not fall on the plotting grid; mark it in
        # every set, interpolating along the curve where it does not, so that
        # the caption's "one dot per set" is true of all eight
        if v["ks"] <= k.max():
            ay = (a[list(k).index(v["ks"])] if v["ks"] in set(k.tolist())
                  else float(np.interp(np.log(v["ks"]), np.log(k), a)))
            ax_b.plot([v["ks"]], [ay], "o", ms=4.2,
                      color=shades[n_ % len(shades)], mec="white", mew=0.6, zorder=4)
    ax_b.axhline(0.95, color=OTHER, lw=1.0, ls="--", zorder=2)
    ax_b.set_xscale("log")
    ax_b.set_xticks([1, 3, 10, 30, 100]); ax_b.set_xticklabels(["1", "3", "10", "30", "100"])
    ax_b.set_xlabel("quantized images measured, $k$")
    ax_b.set_ylabel("P(correct selection)")
    ax_b.set_ylim(0.6, 1.03)
    ax_b.annotate("nominal 0.95", xy=(1.05, 0.955), xytext=(1.05, 0.875),
                  color=OTHER, ha="left", va="bottom")
    ax_b.annotate("dot: budget the rule asks", xy=(1.05, 0.655), color=FOCAL,
                  ha="left", va="bottom")
    ax_b.set_title("The matched pair, eight\nper-image sets", loc="left")

    # (c) calibration: accuracy delivered at the budget the rule asks for
    with open(os.path.join(RES, "deployment_gap_probe.csv")) as f:
        cells = list(csv.DictReader(f))
    xs, ys, mk = [], [], []
    for r in cells:
        if r["k_within_set_probe"] not in ("True", "true", "1"):
            continue
        if not r["accuracy_at_k_probe"]:
            continue
        xs.append(float(r["d_probe"])); ys.append(float(r["accuracy_at_k_probe"]))
        mk.append(r["matched_budget"] in ("True", "true", "1"))
    xs, ys, mk = np.asarray(xs), np.asarray(ys), np.asarray(mk)
    ax_c.plot(xs[~mk], ys[~mk], "o", ms=4.0, color=GREY, mfc="white", mew=1.0,
              zorder=3)
    ax_c.plot(xs[mk], ys[mk], "o", ms=5.0, color=FOCAL, zorder=4)
    ax_c.axhline(0.95, color=OTHER, lw=1.0, ls="--", zorder=2)
    ok = dg["procedure_all_pairs"]
    ax_c.set_xscale("log")
    ax_c.set_xticks([0.2, 0.5, 1, 2, 5])
    ax_c.set_xticklabels(["0.2", "0.5", "1", "2", "5"])
    ax_c.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_c.set_xlabel("separation $d$ of the pair")
    ax_c.set_ylabel("P(correct at prescribed k)")
    # the whole claim of the panel rests on the single point below the rule, so
    # the axis is widened to separate it from the rule and the legend is kept in
    # the lower-right corner, where no pair falls (every pair with d >= 2 sits at
    # the top of the panel)
    ax_c.set_ylim(0.930, 1.016)
    # a legend box large enough to name both series covers the corner the single
    # sub-nominal point sits in, so the two series are named by annotation
    # instead and the caption carries the key
    ax_c.annotate("filled: matched pair", xy=(0.97, 0.03), xycoords="axes fraction",
                  ha="right", va="bottom", color=FOCAL)
    ax_c.set_title("At or above nominal in\n%d of %d" % (ok["n_meets_nominal"],
                                                         ok["n_k_within_set"]), loc="left")

    for ax, L in zip(axes, "abc"):
        panel_letter(ax, L)
    fig.tight_layout(w_pad=1.1)

    # Methods: fig_damage_probe.png
    # 1. Panel (a): the two eight-block variants matched at 143,744 parameters.
    #    For each of the eight dataset-metric blocks a filled dot marks a term
    #    that names the architecture which is in fact the better of the two in
    #    INT8, an open dot one that names the other. Parameter and operator
    #    parameter counts are tied by construction and give no ordering (cross).
    #    From matched_pair_decision.py.
    # 2. Panel (b): the probability that the procedure run on k randomly drawn
    #    images names the better INT8 model of the matched pair, one line per
    #    per-image evaluation set, 20,000 draws per point; the marker is the
    #    budget the sample-size rule asks for in that set and the dashed rule
    #    is the nominal level. From deployment_gap_probe.py.
    # 3. Panel (c): the accuracy the procedure delivers at exactly the budget
    #    the rule asks for, against the separation of the pair, over every
    #    pair-and-set cell whose budget fits inside the evaluation set.
    #    From deployment_gap_probe.py.
    out = os.path.join(FIG, "fig_damage_probe.png")
    fig.savefig(out)
    return fig, out


# =====================================================================
if __name__ == "__main__":
    for fn in (figure_one,figure_two):
        fig,path=fn()
        print(path)
        plt.close(fig)
