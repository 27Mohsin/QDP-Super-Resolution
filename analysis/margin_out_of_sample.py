#!/usr/bin/env python3
"""Does the invariance margin predict a reversal it has never seen?

The in-sample statement is an identity, and should be read as one. Write a
measured cost as

    x_{ri} = mu + rho_r + alpha_i + e_{ri},

define a pair's invariance margin over a set of contexts R as

    m_{ij} = |alpha_i - alpha_j| / max_{r in R} |e_{ri} - e_{rj}| ,

and m_{ij} > 1 implies that no context *in R* reverses the pair. That is a
consequence of the definition: the quantity in the denominator is a maximum
over the same contexts in which reversal is then checked, so a pair above the
threshold cannot reverse there and every reversal must lie below it. Counting
how often this holds over the contexts that defined it measures nothing, and
an AUC computed that way is near one by construction.

The question that carries content is whether the margin transfers. This
script asks it in the only form the evidence can answer: leave one context
out. For every axis, every pair and every context r,

    1. fit the two-way model on the other contexts alone,
    2. take alpha and the interactions from that fit, so the margin
       m^(-r) is computed without r in the maximum and without r in alpha,
    3. predict: m^(-r) > 1 says the pair holds its fitted order in r,
    4. score the prediction against what r actually did.

Context r contributes to neither term of the margin, so the threshold can
fail, and the count of failures is an empirical result rather than an
arithmetic one. The same leave-one-out pass also yields an honest AUC: the
margin is a score computed without the label it is scored against.

Eight axes, as elsewhere in this package:

    latency, cycles                 5 accelerators, log scale
    reported_latency, jitter_cv,
    warm_load                       5 accelerators, log scale
    fp32_quality, int8_quality,
    damage                          8 dataset-metric blocks, linear scale

Usage:
    python3 -I margin_out_of_sample.py <project_root> <output_dir>

Writes margin_out_of_sample.csv and margin_out_of_sample.json.
"""

import csv
import itertools
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import invariance_margin as IM                       # noqa: E402
import measurement_convention_invariance as MC       # noqa: E402

MODELS = IM.MODELS
PAIRS = list(itertools.combinations(range(len(MODELS)), 2))
PAIR_NAMES = ["%s-%s" % (MODELS[i], MODELS[j]) for i, j in PAIRS]

PERM_DRAWS = 200000
PERM_RNG_SEED = 20261205


# --------------------------------------------------------------------------
# the eight axes, each as a matrix of contexts by architectures
# --------------------------------------------------------------------------

def build_axes(root):
    """Every ranking axis the package measures, in one list.

    Each entry carries the matrix, its context labels, the scale on which the
    context effect is additive, and whether rows are put in units of their own
    architecture spread. Both choices are taken from the script that owns the
    axis, so the leave-one-out margins are the same quantity as the in-sample
    ones and the two are comparable.
    """
    latency, cycles = IM.load_latency_and_cycles(root)
    blocks, fp32, int8, damage = IM.load_quality_blocks(root)
    devices = ["%s/%s" % (s, IM.HEXAGON[s]) for s in IM.SOCS]

    profiles = MC.load_profiles(root)
    reported = MC.cell_matrix(profiles, lambda p: p["reported"])
    jitter = MC.cell_matrix(
        profiles,
        lambda p: p["times"].std(ddof=1) / p["times"].mean() * 100)
    warm = MC.cell_matrix(profiles, lambda p: p["warm_load"])

    return [
        dict(axis="latency", matrix=latency, contexts=devices,
             scale="log", standardise=True),
        dict(axis="cycles", matrix=cycles, contexts=devices,
             scale="log", standardise=True),
        dict(axis="fp32_quality", matrix=fp32, contexts=blocks,
             scale="linear", standardise=True),
        dict(axis="int8_quality", matrix=int8, contexts=blocks,
             scale="linear", standardise=True),
        dict(axis="damage", matrix=damage, contexts=blocks,
             scale="linear", standardise=True),
        dict(axis="reported_latency", matrix=reported, contexts=devices,
             scale="log", standardise=False),
        dict(axis="jitter_cv", matrix=jitter, contexts=devices,
             scale="log", standardise=False),
        dict(axis="warm_load", matrix=warm, contexts=devices,
             scale="log", standardise=False),
    ]


def prepare(axis):
    """The matrix on the scale the margin is defined on.

    Row standardisation is a per-row operation -- each row is centred and
    divided by its own spread -- so a held-out row is scaled by its own
    numbers and never by the training rows. No information crosses the split.
    """
    matrix = np.asarray(axis["matrix"], float)
    if axis["scale"] == "log":
        if np.any(matrix <= 0):
            raise SystemExit("log scale asked for non-positive values on "
                             "axis %s" % axis["axis"])
        values = np.log(matrix)
    else:
        values = matrix.copy()
    if axis["standardise"]:
        values = IM.standardise_rows(values)
    return values


# --------------------------------------------------------------------------
# leave one context out
# --------------------------------------------------------------------------

def fit_two_way(values):
    """Grand mean, architecture effects and interactions of a two-way fit."""
    grand = values.mean()
    context = values.mean(axis=1) - grand
    arch = values.mean(axis=0) - grand
    inter = values - (grand + context[:, None] + arch[None, :])
    return grand, context, arch, inter


def leave_one_out(axis):
    """Every (pair, held-out context) decision on one axis."""
    values = prepare(axis)
    n_contexts = values.shape[0]
    rows = []
    for held in range(n_contexts):
        train = np.delete(values, held, axis=0)
        _, _, arch, inter = fit_two_way(train)
        for (i, j), name in zip(PAIRS, PAIR_NAMES):
            gap = float(abs(arch[i] - arch[j]))
            worst = float(np.abs(inter[:, i] - inter[:, j]).max())
            margin = gap / worst if worst > 0 else float("inf")
            predicted_sign = float(np.sign(arch[i] - arch[j]))
            observed = float(values[held, i] - values[held, j])
            observed_sign = float(np.sign(observed))
            # A tie in the held-out context cannot reverse an order.
            reversed_here = bool(observed_sign != 0.0
                                 and observed_sign != predicted_sign)
            rows.append(dict(
                axis=axis["axis"],
                pair=name,
                held_out_context=axis["contexts"][held],
                n_training_contexts=int(n_contexts - 1),
                architecture_gap=gap,
                max_interaction_difference=worst,
                margin=margin,
                predicted_invariant=bool(margin > 1.0),
                reversed_in_held_out_context=reversed_here,
                correct=bool(not (margin > 1.0 and reversed_here)),
            ))
    return rows


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def auc_and_permutation(scores, labels, rng):
    """AUC of a low margin as a warning of reversal, and its permutation null.

    Rank-based, so ties in the margin contribute one half as they should. The
    null shuffles the labels across decisions, which is the hypothesis that
    the margin carries nothing about what the held-out context will do.
    """
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None, None
    # Score for reversal is a LOW margin; rank the negated margin.
    ranks = stats.rankdata(-scores)
    observed = (ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (
        n_pos * n_neg)
    idx = np.arange(labels.size)
    hits = 0
    for _ in range(PERM_DRAWS):
        pick = rng.choice(idx, size=n_pos, replace=False)
        stat = (ranks[pick].sum() - n_pos * (n_pos + 1) / 2.0) / (
            n_pos * n_neg)
        if stat >= observed:
            hits += 1
    return float(observed), float((hits + 1.0) / (PERM_DRAWS + 1.0))


def summarise(rows):
    """What the held-out decisions say about the derived threshold."""
    above = [r for r in rows if r["predicted_invariant"]]
    below = [r for r in rows if not r["predicted_invariant"]]
    violations = [r for r in above if r["reversed_in_held_out_context"]]
    caught = [r for r in below if r["reversed_in_held_out_context"]]
    n_rev = len(violations) + len(caught)

    rng = np.random.default_rng(PERM_RNG_SEED)
    finite = [r["margin"] if np.isfinite(r["margin"]) else np.nan
              for r in rows]
    big = np.nanmax([v for v in finite if np.isfinite(v)]) * 10.0
    scores = [v if np.isfinite(v) else big for v in finite]
    labels = [r["reversed_in_held_out_context"] for r in rows]
    auc, perm_p = auc_and_permutation(scores, labels, rng)

    # A one-sided exact bound on the failure rate of the rule where it speaks.
    if above:
        ci = stats.binomtest(len(violations), len(above), 0.5).proportion_ci(
            confidence_level=0.95, method="exact")
        viol_ci = [float(ci.low), float(ci.high)]
    else:
        viol_ci = None

    return dict(
        n_decisions=len(rows),
        n_axes=len(set(r["axis"] for r in rows)),
        n_predicted_invariant=len(above),
        n_predicted_invariant_that_reversed=len(violations),
        violation_rate_where_rule_speaks=(len(violations) / len(above)
                                          if above else None),
        violation_rate_95_ci=viol_ci,
        n_below_threshold=len(below),
        n_below_threshold_that_reversed=len(caught),
        reversal_rate_below_threshold=(len(caught) / len(below)
                                       if below else None),
        n_reversals=n_rev,
        recall_of_reversals=(len(caught) / n_rev) if n_rev else None,
        accuracy=float(np.mean([r["correct"] for r in rows])),
        auc_margin_vs_reversal=auc,
        auc_permutation_p=perm_p,
        violating_decisions=[
            dict(axis=r["axis"], pair=r["pair"],
                 held_out_context=r["held_out_context"],
                 margin=r["margin"])
            for r in violations],
    )


def per_axis(rows):
    out = []
    for axis in sorted(set(r["axis"] for r in rows)):
        sub = [r for r in rows if r["axis"] == axis]
        above = [r for r in sub if r["predicted_invariant"]]
        viol = [r for r in above if r["reversed_in_held_out_context"]]
        rev = [r for r in sub if r["reversed_in_held_out_context"]]
        out.append(dict(
            axis=axis,
            n_decisions=len(sub),
            n_predicted_invariant=len(above),
            n_violations=len(viol),
            n_reversals=len(rev),
            accuracy=float(np.mean([r["correct"] for r in sub])),
            min_margin=float(min(r["margin"] for r in sub)),
            median_margin=float(np.median([r["margin"] for r in sub])),
        ))
    return out


def headline(rows, axis_rows, summary):
    """The few numbers the letter states, computed once and in one place."""
    by_axis = {a["axis"]: a for a in axis_rows}

    not_jitter = [r for r in rows if r["axis"] != "jitter_cv"]
    nj_above = [r for r in not_jitter if r["predicted_invariant"]]
    nj_viol = [r for r in nj_above if r["reversed_in_held_out_context"]]

    jit = by_axis["jitter_cv"]
    dam = by_axis["damage"]
    fp = by_axis["fp32_quality"]

    return dict(
        n_decisions=summary["n_decisions"],
        n_axes=summary["n_axes"],
        n_rule_speaks=summary["n_predicted_invariant"],
        n_violations=summary["n_predicted_invariant_that_reversed"],
        violation_rate_pct=100.0 * summary[
            "violation_rate_where_rule_speaks"],
        violation_rate_ci_pct=[100.0 * summary["violation_rate_95_ci"][0],
                               100.0 * summary["violation_rate_95_ci"][1]],
        auc=summary["auc_margin_vs_reversal"],
        auc_permutation_p=summary["auc_permutation_p"],
        n_reversals=summary["n_reversals"],
        n_reversals_caught=summary["n_reversals"] - summary[
            "n_predicted_invariant_that_reversed"],
        accuracy=summary["accuracy"],
        n_violations_on_jitter=jit["n_violations"],
        n_rule_speaks_excluding_jitter=len(nj_above),
        n_violations_excluding_jitter=len(nj_viol),
        violation_rate_excluding_jitter_pct=(
            100.0 * len(nj_viol) / len(nj_above)) if nj_above else None,
        damage_n_decisions=dam["n_decisions"],
        damage_n_rule_speaks=dam["n_predicted_invariant"],
        damage_n_reversals=dam["n_reversals"],
        fp32_n_decisions=fp["n_decisions"],
        fp32_n_rule_speaks=fp["n_predicted_invariant"],
        fp32_n_reversals=fp["n_reversals"],
        reading=("The threshold is derived, not tuned, and the held-out "
                 "context enters neither term of the margin, so these "
                 "decisions can refute it. Where the rule speaks it is "
                 "wrong on a small and bounded fraction; most of what it "
                 "gets wrong is run-to-run jitter, the one axis included "
                 "because no architecture comparison should rest on it. On "
                 "quantization damage it vouches for every decision and "
                 "none reverses; on FP32 quality it declines to vouch for "
                 "most."),
    )


def threshold_sweep(rows):
    """What a threshold other than the derived one would have bought.

    The derived threshold is 1 and is not tuned. Reporting the sweep beside it
    shows what is given up by refusing to tune: if some other value were far
    better here, the derived one would be the wrong quantity to carry away.
    """
    out = []
    for t in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]:
        above = [r for r in rows if r["margin"] > t]
        viol = [r for r in above if r["reversed_in_held_out_context"]]
        out.append(dict(
            threshold=t,
            n_above=len(above),
            n_violations=len(viol),
            violation_rate=(len(viol) / len(above)) if above else None,
            coverage=len(above) / len(rows),
        ))
    return out


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------

def write_csv(path, rows, summary, axis_rows):
    with open(path, "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["axis", "pair", "held_out_context",
                    "n_training_contexts", "architecture_gap",
                    "max_interaction_difference", "margin",
                    "predicted_invariant", "reversed_in_held_out_context",
                    "correct"])
        for r in rows:
            w.writerow([r["axis"], r["pair"], r["held_out_context"],
                        r["n_training_contexts"],
                        "%.4f" % r["architecture_gap"],
                        "%.4f" % r["max_interaction_difference"],
                        ("inf" if not np.isfinite(r["margin"])
                         else "%.3f" % r["margin"]),
                        int(r["predicted_invariant"]),
                        int(r["reversed_in_held_out_context"]),
                        int(r["correct"])])
        w.writerow([])
        w.writerow(["axis", "n_decisions", "n_predicted_invariant",
                    "n_violations", "n_reversals", "accuracy"])
        for a in axis_rows:
            w.writerow([a["axis"], a["n_decisions"],
                        a["n_predicted_invariant"], a["n_violations"],
                        a["n_reversals"], "%.4f" % a["accuracy"]])
        w.writerow([])
        w.writerow(["summary", "n_decisions", summary["n_decisions"],
                    "n_predicted_invariant",
                    summary["n_predicted_invariant"],
                    "n_violations",
                    summary["n_predicted_invariant_that_reversed"],
                    "n_reversals", summary["n_reversals"],
                    "auc", "%.4f" % summary["auc_margin_vs_reversal"]])


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for axis in build_axes(root):
        rows.extend(leave_one_out(axis))

    summary = summarise(rows)
    axis_rows = per_axis(rows)
    sweep = threshold_sweep(rows)
    head = headline(rows, axis_rows, summary)

    payload = dict(
        description="Leave-one-context-out test of the invariance margin. "
                    "For every axis, pair and context, the margin is fitted "
                    "on the remaining contexts and used to predict whether "
                    "the held-out context reverses the pair. The held-out "
                    "context enters neither the architecture gap nor the "
                    "maximum interaction difference, so the derived "
                    "threshold can fail.",
        why_this_and_not_the_in_sample_count=(
            "In sample, margin > 1 implies no reversal by the definition of "
            "the margin, because the maximum runs over the same contexts in "
            "which reversal is checked. The in-sample tally is therefore an "
            "identity and carries no evidence. These decisions are "
            "out-of-sample and can refute the threshold."),
        models=MODELS,
        decisions=rows,
        per_axis=axis_rows,
        threshold_sweep=sweep,
        summary=summary,
        headline=head,
    )
    with open(os.path.join(out_dir, "margin_out_of_sample.json"),
              "w") as handle:
        json.dump(payload, handle, indent=1, sort_keys=False)
        handle.write("\n")
    write_csv(os.path.join(out_dir, "margin_out_of_sample.csv"),
              rows, summary, axis_rows)

    print("leave-one-context-out over %d axes: %d held-out decisions"
          % (summary["n_axes"], summary["n_decisions"]))
    for a in axis_rows:
        print("  %-17s %3d decisions  %3d predicted invariant  "
              "%d violations  %d reversals  accuracy %.3f"
              % (a["axis"], a["n_decisions"], a["n_predicted_invariant"],
                 a["n_violations"], a["n_reversals"], a["accuracy"]))
    print("rule speaks on %d of %d decisions and is wrong on %d "
          "(%.1f%%, 95%% CI [%.3f, %.3f])"
          % (summary["n_predicted_invariant"], summary["n_decisions"],
             summary["n_predicted_invariant_that_reversed"],
             100.0 * summary["violation_rate_where_rule_speaks"],
             summary["violation_rate_95_ci"][0],
             summary["violation_rate_95_ci"][1]))
    print("%d of %d reversals fall below the threshold; out-of-sample "
          "AUC %.3f (permutation p = %.2g)"
          % (summary["n_reversals"] - summary[
              "n_predicted_invariant_that_reversed"],
             summary["n_reversals"], summary["auc_margin_vs_reversal"],
             summary["auc_permutation_p"]))
    print("jitter carries %d of the %d failures; excluding it the rule "
          "speaks on %d and is wrong on %d (%.1f%%)"
          % (head["n_violations_on_jitter"], head["n_violations"],
             head["n_rule_speaks_excluding_jitter"],
             head["n_violations_excluding_jitter"],
             head["violation_rate_excluding_jitter_pct"]))
    print("damage: rule vouches for %d of %d decisions, %d reverse;  "
          "fp32: vouches for %d of %d, %d reverse"
          % (head["damage_n_rule_speaks"], head["damage_n_decisions"],
             head["damage_n_reversals"], head["fp32_n_rule_speaks"],
             head["fp32_n_decisions"], head["fp32_n_reversals"]))


if __name__ == "__main__":
    main()
