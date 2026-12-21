#!/usr/bin/env python3
"""The measurement convention is a context, and it reverses a ranking too.

The letter's invariance margin is stated over contexts in general, and tested
on five axes whose contexts are datasets, metrics and accelerators. Nothing in
the derivation requires a context to be a piece of hardware or a dataset. This
script supplies three axes whose contexts are the same five accelerators but
whose measured quantity is one the architecture comparison is usually assumed
not to depend on, and asks whether the margin still holds there.

1. The vendor's reported inference time. Qualcomm AI Hub reports one
   estimated_inference_time per job beside the 100 individual runs the letter
   uses. It is a biased estimator of the same latency -- it understates the
   run mean in every profile -- and the question is whether that bias moves
   the architecture ranking. It does not: the only pair it reverses is the one
   the measured axis reverses too, which is what the margins require.

2. Run-to-run jitter, as the coefficient of variation of the 100 runs. This
   is the axis a frame deadline is actually exposed to, and it is the one axis
   in the package where the architecture term is a minority of the variance.

3. Warm-load time, the cost of bringing the graph back on device. It is a
   deployment cost no architecture comparison in the field reports.

Two measurement facts fall out of the same 6,000 runs and are recorded here
because any group profiling on this stack will meet them.

4. The first inference of a profile is systematically slower than the rest, so
   a profile of few runs that keeps it is biased high -- and a single-run
   profile reverses an architecture pair against the 100-run mean. The pair it
   reverses is one the margin already places below the threshold.

5. What remains after that first run is a weak trend, much smaller than the
   first-run step, so the warm-up is dominated by a single transient rather
   than by progressive throttling.

Inputs (all inside the project):
    multiseed_evidence/aihub_multiseed_v1/<SOC>/<model_id>/<seed>/
        profiler_raw_<soc>.json

Usage:
    python3 -I measurement_convention_invariance.py <project_root> <output_dir>

Writes measurement_convention_invariance.{csv,json} into <output_dir>.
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
SOCS = ["SM8450", "SM8550", "SM8650", "SM8750", "SM8850"]
HEXAGON = {"SM8450": "v69", "SM8550": "v73", "SM8650": "v75",
           "SM8750": "v79", "SM8850": "v81"}
GENERATION = {"SM8450": 1, "SM8550": 2, "SM8650": 3, "SM8750": 4, "SM8850": 5}
MULTISEED_DIRS = ["seed_0123", "seed_2026"]
PAIRS = list(itertools.combinations(range(len(MODELS)), 2))
PAIR_NAMES = ["%s-%s" % (MODELS[i], MODELS[j]) for i, j in PAIRS]
SMALL_BUDGETS = [1, 2, 3, 5, 10]


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------

def load_profiles(root):
    """The 40 multiseed profiles, each with its 100 individual runs.

    This is the same profile population every other latency analysis in the
    package uses: the multiseed tree's two seeds on all five targets, four
    architectures each. The archived study directories also hold a seed-42
    profile per cell, but those were collected in a separate campaign and are
    not pooled with these anywhere in the paper. Family-proxy duplicates
    (profiler_raw_*_family.json) are excluded, as they re-profile the same
    job on a proxy device and would double-count it.
    """
    found = []
    base = os.path.join(root, "multiseed_evidence", "aihub_multiseed_v1")
    for soc in SOCS:
        for model in MODELS:
            for seed_dir in MULTISEED_DIRS:
                path = os.path.join(base, soc, MODEL_ID[model], seed_dir,
                                    "profiler_raw_%s.json" % soc.lower())
                if os.path.exists(path):
                    found.append((soc, model,
                                  int(seed_dir.split("_")[1]), path))

    profiles = []
    for soc, model, seed, path in found:
        with open(path) as handle:
            raw = json.load(handle)
        summary = raw["execution_summary"]
        times = np.array(summary["all_inference_times"], dtype=float)
        if times.size == 0:
            raise SystemExit("no individual runs in %s" % path)
        profiles.append(dict(
            soc=soc, model=model, seed=seed, n_runs=int(times.size),
            times=times,
            reported=float(summary["estimated_inference_time"]),
            warm_load=float(summary["warm_load_time"]),
            first_load=float(summary["first_load_time"]),
            peak_memory=float(summary["estimated_inference_peak_memory"])))
    expected = len(SOCS) * len(MODELS) * len(MULTISEED_DIRS)
    if len(profiles) != expected:
        raise SystemExit("expected %d profiles, found %d"
                         % (expected, len(profiles)))
    return profiles


def cell_matrix(profiles, getter):
    """A len(SOCS) x len(MODELS) matrix, seeds averaged inside each cell."""
    out = np.zeros((len(SOCS), len(MODELS)))
    for i, soc in enumerate(SOCS):
        for j, model in enumerate(MODELS):
            vals = [getter(p) for p in profiles
                    if p["soc"] == soc and p["model"] == model]
            if not vals:
                raise SystemExit("empty cell %s/%s" % (soc, model))
            out[i, j] = float(np.mean(vals))
    return out


# --------------------------------------------------------------------------
# the margin on an arbitrary axis
# --------------------------------------------------------------------------

def margin_on_axis(name, matrix, log_scale=True):
    """Two-way decomposition and the invariance margin, as invariance_margin.py.

    x_ri = mu + rho_r + alpha_i + e_ri over contexts r and architectures i;
    the margin of a pair is its architecture gap over the largest
    architecture-by-context interaction difference it meets. A positive
    multiplicative quantity is decomposed in logs, so that the interaction is
    the departure from a constant ratio.
    """
    if log_scale and np.any(matrix <= 0):
        raise SystemExit("axis %s has non-positive values" % name)
    x = np.log(matrix) if log_scale else matrix.astype(float)
    grand = x.mean()
    context = x.mean(axis=1) - grand
    arch = x.mean(axis=0) - grand
    inter = x - (grand + context[:, None] + arch[None, :])
    ss_total = float(((x - grand) ** 2).sum())
    _, sv, _ = np.linalg.svd(x, full_matrices=False)

    pairs = []
    for (i, j), pname in zip(PAIRS, PAIR_NAMES):
        gap = float(abs(arch[i] - arch[j]))
        worst = float(np.abs(inter[:, i] - inter[:, j]).max())
        margin = gap / worst if worst > 0 else float("inf")
        sign = np.sign(arch[i] - arch[j])
        reversals = [SOCS[r] for r in range(len(SOCS))
                     if x[r, i] != x[r, j]
                     and np.sign(x[r, i] - x[r, j]) != sign]
        pairs.append(dict(
            axis=name, pair=pname, architecture_gap=gap,
            max_interaction_difference=worst, margin=margin,
            above_derived_threshold=bool(margin > 1.0),
            n_reversals=len(reversals),
            reversal_contexts=[HEXAGON[s] for s in reversals]))
    return dict(
        axis=name, scale="log" if log_scale else "linear",
        n_contexts=len(SOCS), n_architectures=len(MODELS),
        share_context_pct=float(len(MODELS) * (context ** 2).sum()
                                / ss_total * 100),
        share_architecture_pct=float(len(SOCS) * (arch ** 2).sum()
                                     / ss_total * 100),
        share_interaction_pct=float((inter ** 2).sum() / ss_total * 100),
        rank_one_share_pct=float(sv[0] ** 2 / (sv ** 2).sum() * 100),
        architecture_effects={MODELS[i]: float(arch[i])
                              for i in range(len(MODELS))},
        pairs=pairs)


PERM_DRAWS = 200000
PERM_RNG_SEED = 20261205


def _auc_and_permutation(margins, labels, rng):
    """AUC of a low margin as a warning of reversal, with a label-permutation null.

    An infinite margin (a pair no context separates differently) is replaced
    by a value above every finite one, which preserves the ordering AUC uses.
    """
    finite = [m for m in margins if np.isfinite(m)]
    cap = (max(finite) * 10.0) if finite else 1.0
    scores = np.array([m if np.isfinite(m) else cap for m in margins])
    labels = np.array(labels)
    if not (0 < labels.sum() < labels.size):
        return float("nan"), float("nan")

    def auc_of(lab):
        pos, neg = scores[lab == 1], scores[lab == 0]
        u = sum(1.0 if a < b else 0.5 if a == b else 0.0
                for a in pos for b in neg)
        return u / (pos.size * neg.size)

    observed = auc_of(labels)
    shuffled = labels.copy()
    hits = 0
    for _ in range(PERM_DRAWS):
        rng.shuffle(shuffled)
        if auc_of(shuffled) >= observed:
            hits += 1
    return float(observed), float((hits + 1) / (PERM_DRAWS + 1))


def pooled_threshold_test(axes, label="new axes"):
    """Is the derived threshold m > 1 ever wrong on these axes?"""
    pairs = [p for a in axes for p in a["pairs"]]
    above = [p for p in pairs if p["above_derived_threshold"]]
    below = [p for p in pairs if not p["above_derived_threshold"]]
    above_rev = [p for p in above if p["n_reversals"] > 0]
    below_rev = [p for p in below if p["n_reversals"] > 0]
    reversing = [p for p in pairs if p["n_reversals"] > 0]
    labels = [1 if p["n_reversals"] > 0 else 0 for p in pairs]
    margins = [p["margin"] for p in pairs]
    rng = np.random.default_rng(PERM_RNG_SEED)
    auc, perm_p = _auc_and_permutation(margins, labels, rng)
    if above and below:
        table = [[len(above_rev), len(above) - len(above_rev)],
                 [len(below_rev), len(below) - len(below_rev)]]
        fisher_p = float(stats.fisher_exact(table, alternative="less")[1])
    else:
        fisher_p = float("nan")
    return dict(
        label=label,
        n_axes=len(axes), axes=[a["axis"] for a in axes],
        n_pairs=len(pairs),
        n_above_threshold=len(above),
        n_above_threshold_that_reverse=len(above_rev),
        n_below_threshold=len(below),
        n_below_threshold_that_reverse=len(below_rev),
        n_reversing=len(reversing),
        max_margin_among_reversing=(float(max(p["margin"]
                                              for p in reversing))
                                    if reversing else float("nan")),
        threshold_violations=len(above_rev),
        auc_margin_vs_reversal=auc,
        auc_permutation_p=perm_p,
        fisher_p_one_sided=fisher_p,
        violating_pairs=["%s/%s" % (p["axis"], p["pair"]) for p in above_rev])


def existing_axes(root):
    """The five axes invariance_margin.py already holds, in this script's shape.

    Pooling needs the earlier axes in the same record form, so that the eight
    axes are counted once and the derived threshold is tested on all of them
    together rather than on two disjoint tallies.
    """
    path = os.path.join(root, "results", "invariance_margin.json")
    if not os.path.exists(path):
        return []
    with open(path) as handle:
        margin = json.load(handle)
    out = []
    for axis in margin.get("axes", []):
        pairs = [dict(axis=axis["axis"], pair=p["pair"],
                      architecture_gap=p["architecture_gap"],
                      max_interaction_difference=p[
                          "max_interaction_difference"],
                      margin=p["margin"],
                      above_derived_threshold=bool(p["margin"] > 1.0),
                      n_reversals=int(p["n_inversions"]),
                      reversal_contexts=[])
                 for p in axis["pairs"]]
        out.append(dict(axis=axis["axis"], pairs=pairs))
    return out


# --------------------------------------------------------------------------
# what the reporting convention changes
# --------------------------------------------------------------------------

def convention_flips(profiles):
    """Pairs whose order the reported figure reverses against the measured one.

    The measured figure is the mean of the 100 individual runs, which is the
    estimator invariance_margin.py uses for the latency axis, so the margin
    quoted beside a reversal is the one the paper already reports.
    """
    reported = cell_matrix(profiles, lambda p: p["reported"])
    measured = cell_matrix(profiles, lambda p: float(p["times"].mean()))
    rows = []
    for (i, j), pname in zip(PAIRS, PAIR_NAMES):
        flipped = [HEXAGON[SOCS[r]] for r in range(len(SOCS))
                   if np.sign(reported[r, i] - reported[r, j])
                   != np.sign(measured[r, i] - measured[r, j])]
        rows.append(dict(pair=pname, n_flipped=len(flipped),
                         flipped_on=flipped))
    bias = np.array([(p["reported"] - p["times"].mean())
                     / p["times"].mean() * 100 for p in profiles])
    by_hex = {}
    for soc in SOCS:
        sub = [(p["reported"] - p["times"].mean()) / p["times"].mean()
               * 100 for p in profiles if p["soc"] == soc]
        by_hex[HEXAGON[soc]] = float(np.median(sub))
    flipping = [r["pair"] for r in rows if r["n_flipped"] > 0]
    return dict(
        n_profiles=len(profiles),
        median_bias_pct=float(np.median(bias)),
        bias_range_pct=[float(bias.min()), float(bias.max())],
        n_understating=int((bias < 0).sum()),
        sign_test_p_one_sided=float(stats.binomtest(
            int((bias < 0).sum()), len(bias), 0.5,
            alternative="greater").pvalue),
        median_bias_pct_by_hexagon=by_hex,
        per_pair=rows,
        flipping_pairs=flipping,
        n_flipping_pairs=len(flipping),
        all_flips_in_one_pair=bool(len(flipping) == 1))


# --------------------------------------------------------------------------
# the first run, and the absence of drift after it
# --------------------------------------------------------------------------

def warmup_and_drift(profiles):
    rows, drift = [], []
    for p in profiles:
        t = p["times"]
        rest = float(np.median(t[1:]))
        excess = (t[0] - rest) / rest * 100
        idx = np.arange(1, t.size + 1)
        rho, pval = stats.spearmanr(idx[1:], t[1:])     # after the first run
        rho_all, _ = stats.spearmanr(idx, t)
        rows.append(dict(
            soc=p["soc"], hexagon=HEXAGON[p["soc"]], model=p["model"],
            seed=p["seed"],
            first_run_excess_pct=float(excess),
            cv_pct=float(t.std(ddof=1) / t.mean() * 100),
            spearman_index_vs_time_after_first=float(rho),
            spearman_index_vs_time_after_first_p=float(pval),
            spearman_index_vs_time_all=float(rho_all),
            first_decile_vs_last_decile_pct=float(
                (t[1:11].mean() - t[-10:].mean()) / t[-10:].mean() * 100)))
        drift.append((float(rho), float(pval)))
    excess = np.array([r["first_run_excess_pct"] for r in rows])
    rhos = np.array([d[0] for d in drift])
    ps = np.array([d[1] for d in drift])
    by_hex = {}
    for soc in SOCS:
        sub = np.array([r["first_run_excess_pct"] for r in rows
                        if r["soc"] == soc])
        by_hex[HEXAGON[soc]] = dict(
            median_excess_pct=float(np.median(sub)),
            n_slower=int((sub > 0).sum()), n_profiles=int(sub.size))

    budgets = []
    for k in SMALL_BUDGETS:
        keep = [(p["times"][:k].mean() - p["times"].mean())
                / p["times"].mean() * 100 for p in profiles]
        drop = [(p["times"][1:k + 1].mean() - p["times"].mean())
                / p["times"].mean() * 100 for p in profiles]
        budgets.append(dict(
            n_runs=k,
            median_bias_keeping_first_pct=float(np.median(keep)),
            median_bias_dropping_first_pct=float(np.median(drop))))

    # does a single-run profile reverse any architecture pair?
    one = cell_matrix(profiles, lambda p: p["times"][0])
    full = cell_matrix(profiles, lambda p: float(p["times"].mean()))
    flips = []
    for (i, j), pname in zip(PAIRS, PAIR_NAMES):
        where = [HEXAGON[SOCS[r]] for r in range(len(SOCS))
                 if np.sign(one[r, i] - one[r, j])
                 != np.sign(full[r, i] - full[r, j])]
        if where:
            flips.append(dict(pair=pname, flipped_on=where))
    return dict(
        per_profile=rows,
        warmup=dict(
            n_profiles=len(rows),
            median_first_run_excess_pct=float(np.median(excess)),
            mean_first_run_excess_pct=float(excess.mean()),
            excess_range_pct=[float(excess.min()), float(excess.max())],
            n_slower=int((excess > 0).sum()),
            sign_test_p_one_sided=float(stats.binomtest(
                int((excess > 0).sum()), excess.size, 0.5,
                alternative="greater").pvalue),
            by_hexagon=by_hex,
            exception_target=min(by_hex, key=lambda h:
                                 by_hex[h]["median_excess_pct"])),
        drift_after_first_run=dict(
            median_spearman=float(np.median(rhos)),
            n_significant_at_05=int((ps < 0.05).sum()),
            n_negative=int((rhos < 0).sum()),
            n_profiles=int(rhos.size),
            sign_test_p_two_sided=float(stats.binomtest(
                int((rhos > 0).sum()), int(rhos.size), 0.5).pvalue),
            verdict=("a weak positive trend survives the first run, far "
                      "smaller than the first-run step itself, so the "
                      "warm-up is dominated by one transient rather than by "
                      "progressive throttling")),
        small_run_budgets=budgets,
        single_run_pair_flips=flips,
        n_single_run_pair_flips=len(flips))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: measurement_convention_invariance.py "
                 "<project_root> <output_dir>")
    root, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    profiles = load_profiles(root)

    axis_reported = margin_on_axis("reported_latency",
                                   cell_matrix(profiles,
                                               lambda p: p["reported"]))
    axis_measured = margin_on_axis("measured_mean_latency",
                                   cell_matrix(profiles, lambda p: float(
                                       p["times"].mean())))
    axis_jitter = margin_on_axis("jitter_cv", cell_matrix(
        profiles, lambda p: p["times"].std(ddof=1) / p["times"].mean() * 100))
    axis_warm = margin_on_axis("warm_load", cell_matrix(
        profiles, lambda p: p["warm_load"]))

    new_axes = [axis_reported, axis_jitter, axis_warm]
    pooled = pooled_threshold_test(new_axes, "three new measurement axes")
    prior = existing_axes(root)
    pooled_all = (pooled_threshold_test(prior + new_axes, "all eight axes")
                  if prior else None)
    conv = convention_flips(profiles)
    wd = warmup_and_drift(profiles)

    first_load = cell_matrix(profiles, lambda p: p["first_load"])
    first_load_spread = [float((first_load[i].max() - first_load[i].min())
                               / first_load[i].min() * 100)
                         for i in range(len(SOCS))]

    # the measured-latency margin of the pair the convention overturns
    flipping = conv["flipping_pairs"]
    measured_margins = {p["pair"]: p["margin"] for p in axis_measured["pairs"]}
    conv["estimator"] = ("mean of the 100 individual runs, as every other "
                         "latency analysis in the package uses")
    conv["measured_latency_margin_of_flipping_pairs"] = {
        p: measured_margins[p] for p in flipping}
    conv["flipping_pairs_are_all_below_measured_margin"] = bool(
        flipping and all(measured_margins[p] <= 1.0 for p in flipping))
    conv["n_measured_margin_above_one_that_flip"] = sum(
        1 for p in flipping if measured_margins[p] > 1.0)

    payload = dict(
        description=(
            "The measurement convention as a context of the invariance "
            "margin. Three axes over the same five accelerators -- the "
            "vendor's reported inference time, run-to-run jitter and "
            "warm-load time -- decomposed and tested against the derived "
            "threshold, with the reported figure's effect on the "
            "architecture ranking, the first-run warm-up transient and the "
            "absence of drift after it."),
        models=MODELS, socs=SOCS, hexagon=HEXAGON,
        n_profiles=len(profiles),
        n_runs_total=int(sum(p["n_runs"] for p in profiles)),
        axes=dict(reported_latency=axis_reported,
                  measured_mean_latency=axis_measured,
                  jitter_cv=axis_jitter, warm_load=axis_warm),
        pooled_threshold_test=pooled,
        pooled_all_axes=pooled_all,
        reporting_convention=conv,
        warmup_and_drift=wd,
        first_load=dict(
            spread_across_architectures_pct_by_hexagon={
                HEXAGON[SOCS[i]]: first_load_spread[i]
                for i in range(len(SOCS))},
            min_spread_pct=float(min(first_load_spread)),
            max_spread_pct=float(max(first_load_spread))),
        headline=dict(
            n_new_axes=len(new_axes),
            n_new_pairs=pooled["n_pairs"],
            threshold_violations_on_new_axes=pooled["threshold_violations"],
            n_above_threshold=pooled["n_above_threshold"],
            n_below_threshold_that_reverse=pooled[
                "n_below_threshold_that_reverse"],
            reported_bias_median_pct=conv["median_bias_pct"],
            n_profiles_understated=conv["n_understating"],
            convention_flipping_pair=(flipping[0] if len(flipping) == 1
                                      else flipping),
            convention_flipped_on=[r["flipped_on"] for r in conv["per_pair"]
                                   if r["n_flipped"] > 0],
            measured_margin_of_flipping_pair=(
                measured_margins[flipping[0]] if len(flipping) == 1
                else None),
            jitter_share_architecture_pct=axis_jitter[
                "share_architecture_pct"],
            jitter_share_context_pct=axis_jitter["share_context_pct"],
            jitter_rank_one_pct=axis_jitter["rank_one_share_pct"],
            warm_load_rank_one_pct=axis_warm["rank_one_share_pct"],
            first_run_excess_pct=wd["warmup"]["median_first_run_excess_pct"],
            first_run_n_slower=wd["warmup"]["n_slower"],
            single_run_bias_pct=wd["small_run_budgets"][0][
                "median_bias_keeping_first_pct"],
            n_single_run_pair_flips=wd["n_single_run_pair_flips"],
            all_axes_n_axes=(pooled_all["n_axes"] if pooled_all else None),
            all_axes_n_pairs=(pooled_all["n_pairs"] if pooled_all else None),
            all_axes_n_above=(pooled_all["n_above_threshold"]
                              if pooled_all else None),
            all_axes_n_above_that_reverse=(
                pooled_all["n_above_threshold_that_reverse"]
                if pooled_all else None),
            all_axes_n_reversing=(pooled_all["n_reversing"]
                                  if pooled_all else None),
            all_axes_max_margin_among_reversing=(
                pooled_all["max_margin_among_reversing"]
                if pooled_all else None),
            all_axes_auc=(pooled_all["auc_margin_vs_reversal"]
                          if pooled_all else None),
            all_axes_auc_permutation_p=(pooled_all["auc_permutation_p"]
                                        if pooled_all else None)))

    with open(os.path.join(out_dir, "measurement_convention_invariance.json"),
              "w") as handle:
        json.dump(payload, handle, indent=2)

    with open(os.path.join(out_dir, "measurement_convention_invariance.csv"),
              "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["axis", "share_context_pct",
                         "share_architecture_pct", "share_interaction_pct",
                         "rank_one_share_pct", "pair", "architecture_gap",
                         "max_interaction_difference", "margin",
                         "above_derived_threshold", "n_reversals",
                         "reversal_contexts"])
        for axis in [axis_reported, axis_measured, axis_jitter, axis_warm]:
            for p in axis["pairs"]:
                writer.writerow([
                    axis["axis"], "%.1f" % axis["share_context_pct"],
                    "%.1f" % axis["share_architecture_pct"],
                    "%.1f" % axis["share_interaction_pct"],
                    "%.2f" % axis["rank_one_share_pct"], p["pair"],
                    "%.4f" % p["architecture_gap"],
                    "%.4f" % p["max_interaction_difference"],
                    "%.3f" % p["margin"],
                    int(p["above_derived_threshold"]), p["n_reversals"],
                    "|".join(p["reversal_contexts"])])
        writer.writerow([])
        writer.writerow(["first_run_warmup", "hexagon", "median_excess_pct",
                         "n_slower", "n_profiles"])
        for hexname, rec in wd["warmup"]["by_hexagon"].items():
            writer.writerow(["", hexname,
                             "%.2f" % rec["median_excess_pct"],
                             rec["n_slower"], rec["n_profiles"]])
        writer.writerow([])
        writer.writerow(["run_budget", "n_runs", "bias_keeping_first_pct",
                         "bias_dropping_first_pct"])
        for rec in wd["small_run_budgets"]:
            writer.writerow(["", rec["n_runs"],
                             "%.2f" % rec["median_bias_keeping_first_pct"],
                             "%.2f" % rec["median_bias_dropping_first_pct"]])

    h = payload["headline"]
    print("measurement_convention_invariance: %d profiles, %d runs"
          % (len(profiles), payload["n_runs_total"]))
    print("  three new axes, %d pairs: %d above the derived threshold, "
          "%d of them reverse" % (h["n_new_pairs"], h["n_above_threshold"],
                                  h["threshold_violations_on_new_axes"]))
    print("  reported time understates the measured mean by %.2f %% in "
          "%d of %d profiles" % (-h["reported_bias_median_pct"],
                                 h["n_profiles_understated"], len(profiles)))
    if conv["flipping_pairs"]:
        print("  the convention reverses %s; measured-latency margins %s"
              % (", ".join("%s on %s" % (r["pair"], "/".join(r["flipped_on"]))
                           for r in conv["per_pair"] if r["n_flipped"] > 0),
                 {k: round(v, 3) for k, v in
                  conv["measured_latency_margin_of_flipping_pairs"].items()}))
    else:
        print("  the convention reverses no architecture pair")
    print("  jitter: %.1f %% device, %.1f %% architecture, rank one to %.2f %%"
          % (h["jitter_share_context_pct"], h["jitter_share_architecture_pct"],
             h["jitter_rank_one_pct"]))
    print("  first run is %+.2f %% slower in %d of %d profiles; a one-run "
          "profile is biased %+.2f %% and flips %d pairs"
          % (h["first_run_excess_pct"], h["first_run_n_slower"],
             len(profiles), h["single_run_bias_pct"],
             h["n_single_run_pair_flips"]))
    if pooled_all:
        print("  pooled over all %d axes: %d pairs, %d above the threshold "
              "with %d reversing, %d reversing in all, worst reversing "
              "margin %.2f, AUC %.3f (permutation p = %.2g)"
              % (pooled_all["n_axes"], pooled_all["n_pairs"],
                 pooled_all["n_above_threshold"],
                 pooled_all["n_above_threshold_that_reverse"],
                 pooled_all["n_reversing"],
                 pooled_all["max_margin_among_reversing"],
                 pooled_all["auc_margin_vs_reversal"],
                 pooled_all["auc_permutation_p"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
