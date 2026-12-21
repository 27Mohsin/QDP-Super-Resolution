#!/usr/bin/env python3
"""The decision at constant parameter count, and what each criterion does there.

Why this analysis exists
------------------------
The four locked architectures span 20,992 to 143,744 parameters. Across that
6.8x range the smallest variant, B1, happens to be the one that is best after
INT8 conversion in most dataset-metric blocks and the fastest on every target.
A practitioner who simply picks the smallest candidate therefore lands on the
right architecture without measuring anything, and any analysis that compares
a damage probe against "parameter count" while scoring parameter count in the
capacity direction (more is better) flatters the probe.

This script reports that fact rather than hiding it, and then isolates the
comparison in which an architecture ranking is actually a question: the pair
matched at exactly 143,744 parameters, GlobalSkip against Baseline. There a
parameter or block count supplies no ordering at all, so the only available
evidence is a measurement, and the question is which measurement to trust.

Outputs
-------
results/matched_pair_decision.json
results/matched_pair_decision.csv

Inputs are the already-computed ranking blocks and the locked three-seed
quality grid, both shipped in this package. No new measurement is introduced.
"""
import csv
import json
import os
import sys
from math import comb

PARAMETERS = {"B1": 20992, "B2": 38528, "GlobalSkip": 143744, "Baseline": 143744}
BLOCKS = {"B1": 1, "B2": 2, "GlobalSkip": 8, "Baseline": 8}
MATCHED = ("GlobalSkip", "Baseline")


def sign_test_p_one_sided(n_success, n_trials):
    """Exact one-sided binomial tail at p=0.5."""
    if n_trials == 0:
        return 1.0
    return sum(comb(n_trials, k) for k in range(n_success, n_trials + 1)) / 2.0 ** n_trials


def load(root):
    with open(os.path.join(root, "results", "ranking_invariance.json")) as fh:
        ranking = json.load(fh)
    with open(os.path.join(root, "results", "invariance_margin.json")) as fh:
        margin = json.load(fh)
    return ranking, margin


def rank_of(order_string, model):
    return order_string.split("|").index(model)


def analyse(root):
    ranking, margin = load(root)
    blocks = ranking["ranking_blocks"]
    a, b = MATCHED

    # --- 1. the across-scale comparison: what the cheap heuristics already do
    smallest = min(PARAMETERS, key=PARAMETERS.get)
    largest = max(PARAMETERS, key=PARAMETERS.get)
    n_blocks = len(blocks)
    smallest_is_int8_best = sum(1 for bl in blocks if bl["int8_best"] == smallest)
    largest_is_int8_best = sum(1 for bl in blocks if bl["int8_best"] == largest)
    fp32_pick_is_int8_best = sum(1 for bl in blocks if bl["fp32_best"] == bl["int8_best"])

    # --- 2. the matched pair: every criterion scored on one honest question
    rows = []
    n_fp32_correct = 0
    n_damage_correct = 0
    for bl in blocks:
        fp32_prefers_a = rank_of(bl["fp32_order"], a) < rank_of(bl["fp32_order"], b)
        int8_prefers_a = rank_of(bl["int8_order"], a) < rank_of(bl["int8_order"], b)
        # The damage ordering is identical in every block in this package and
        # is read from the computed summary rather than assumed.
        damage_order = ranking["summary"]["damage_ordering_modal"]
        damage_prefers_a = rank_of(damage_order, a) < rank_of(damage_order, b)
        fp32_ok = fp32_prefers_a == int8_prefers_a
        damage_ok = damage_prefers_a == int8_prefers_a
        n_fp32_correct += fp32_ok
        n_damage_correct += damage_ok
        rows.append({
            "dataset": bl["dataset"],
            "metric": bl["metric"],
            "int8_winner": a if int8_prefers_a else b,
            "fp32_prefers": a if fp32_prefers_a else b,
            "fp32_agrees_with_int8": fp32_ok,
            "damage_prefers": a if damage_prefers_a else b,
            "damage_agrees_with_int8": damage_ok,
        })

    # parameter and block counts are tied on this pair, so they order nothing;
    # a tied pair is worth a coin flip, which is the convention used in
    # ablation_study.py as well.
    tie_credit = 0.5

    # --- 3. the invariance margin of the matched pair on the quality axes
    matched_name_variants = {"%s-%s" % (a, b), "%s-%s" % (b, a)}
    matched_margins = {}
    for axis in margin["axes"]:
        for pair in axis["pairs"]:
            if pair["pair"] in matched_name_variants:
                matched_margins[axis["axis"]] = {
                    "margin": pair["margin"],
                    "architecture_gap": pair["architecture_gap"],
                    "max_interaction_difference": pair["max_interaction_difference"],
                    "guaranteed_invariant": pair["guaranteed_invariant"],
                    "n_inversions": pair["n_inversions"],
                }

    out = {
        "description": (
            "The architecture decision at constant parameter count. Reports "
            "first that a fewest-parameter heuristic already resolves the "
            "across-scale comparisons on this architecture set, and then "
            "scores every criterion on the one pair matched at identical "
            "parameter count, where no count supplies an ordering."
        ),
        "parameters": PARAMETERS,
        "residual_blocks": BLOCKS,
        "matched_pair": {"model_a": a, "model_b": b,
                         "parameters": PARAMETERS[a],
                         "parameters_identical": PARAMETERS[a] == PARAMETERS[b],
                         "residual_blocks_identical": BLOCKS[a] == BLOCKS[b]},
        "across_scale_context": {
            "n_blocks": n_blocks,
            "parameter_span": [min(PARAMETERS.values()), max(PARAMETERS.values())],
            "parameter_ratio": max(PARAMETERS.values()) / min(PARAMETERS.values()),
            "smallest_model": smallest,
            "n_blocks_smallest_is_int8_best": smallest_is_int8_best,
            "rate_smallest_is_int8_best": smallest_is_int8_best / n_blocks,
            "largest_model": largest,
            "n_blocks_largest_is_int8_best": largest_is_int8_best,
            "n_blocks_fp32_pick_is_int8_best": fp32_pick_is_int8_best,
            "note": (
                "On this architecture set a fewest-parameter heuristic is "
                "right in %d of %d blocks, so the across-scale part of the "
                "decision needs no probe. This is a property of the set, not "
                "a general result, and it is why the matched pair below is "
                "the comparison the letter rests on."
                % (smallest_is_int8_best, n_blocks)),
        },
        "matched_pair_decision": {
            "n_blocks": n_blocks,
            "int8_winner_modal": rows[0]["int8_winner"],
            "int8_winner_unanimous": len({r["int8_winner"] for r in rows}) == 1,
            "n_fp32_agrees": n_fp32_correct,
            "rate_fp32_agrees": n_fp32_correct / n_blocks,
            "n_damage_agrees": n_damage_correct,
            "rate_damage_agrees": n_damage_correct / n_blocks,
            "parameter_count_credit": tie_credit,
            "block_count_credit": tie_credit,
            "parameter_count_note": (
                "tied at %d parameters, so the proxy supplies no ordering and "
                "is credited the value of a coin flip" % PARAMETERS[a]),
            "sign_test_p_damage_one_sided": sign_test_p_one_sided(n_damage_correct, n_blocks),
            "sign_test_p_fp32_one_sided": sign_test_p_one_sided(n_fp32_correct, n_blocks),
            "damage_minus_fp32_blocks": n_damage_correct - n_fp32_correct,
        },
        "matched_pair_margins": matched_margins,
        "per_block": rows,
    }
    return out


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    out = analyse(root)
    res = os.path.join(root, "results")
    with open(os.path.join(res, "matched_pair_decision.json"), "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    with open(os.path.join(res, "matched_pair_decision.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out["per_block"][0]))
        w.writeheader()
        w.writerows(out["per_block"])

    d = out["matched_pair_decision"]
    s = out["across_scale_context"]
    print("across scale  : fewest-parameter heuristic is right in %d of %d blocks"
          % (s["n_blocks_smallest_is_int8_best"], s["n_blocks"]))
    print("matched pair  : %s vs %s at %d parameters"
          % (MATCHED[0], MATCHED[1], out["matched_pair"]["parameters"]))
    print("  INT8 winner : %s (unanimous: %s)"
          % (d["int8_winner_modal"], d["int8_winner_unanimous"]))
    print("  damage right: %d of %d (sign test p=%.4g)"
          % (d["n_damage_agrees"], d["n_blocks"], d["sign_test_p_damage_one_sided"]))
    print("  FP32 right  : %d of %d" % (d["n_fp32_agrees"], d["n_blocks"]))
    for axis, m in out["matched_pair_margins"].items():
        print("  margin on %-22s %.3f (inversions %d)"
              % (axis, m["margin"], m["n_inversions"]))


if __name__ == "__main__":
    main()
