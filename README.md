# QDP: A Quantization-Damage Probe for INT8 Super-Resolution Model Selection

Pairwise model selection from paired quantization damage, pilot-based budgeting and held-out transfer tests.

## Rebuild from the saved measurements

Tested with Python 3.12 on Linux. From this directory, use a fresh environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -I verify_results.py --inputs
sh run_all.sh
```

The runner executes the scripts in list in order. Each run replaces generated results, figures and logs inside this copy. The expected directory contains frozen reference values and is never used as a source for the analysis. To recheck after a run, use `python3 -I verify_results.py`. On failure inspect logs for the named script. No sibling repository, device account, dataset download or model file is needed for analysis.

## Evidence map

| Output | Source in results/ or analysis/ |
|---|---|
| Table I | held_out_per_axis.csv and margin_out_of_sample.json |
| Supplement Table II | matched_pair_decision.csv |
| Supplement Table III | deployment_gap_probe.csv, matched_budget rows |
| Figures 1 and 2 | make_figures.py |

The fixed-separation benchmark meets 95% in 42/43 feasible cases. The five-image pilot meets the target for 18/30 larger-set cases and 5/5 matched cases, conditional on returning a decision. Compare accuracy_when_it_speaks with share_of_draws_the_probe_speaks. The 48 block comparisons and 48 per-image set comparisons have different units. The held-out margin flags 183/294 decisions with six errors. These tests reuse models. The plotting script uses local Matplotlib settings and no external style plug-in.

## Scope and checks

The package contains 78 input CSV and JSON files and 22 reference outputs. SHA256SUMS protects release inputs and scripts. CSV order, JSON structure and strings are checked. Numeric comparison allows relative differences of 1e-8 and absolute differences of 1e-12. Figure presence is checked separately. Rendering varies with fonts and platform. The checks do not validate every sentence of the manuscript.

The 78 rows in SHARED_SHA256.txt identify identical files in the companion TCSVT package. Both studies reuse the same four model variants and measurements. Their results are correlated. The two archives support independent execution, not independent experimental replication. Personal home paths were replaced by RESEARCH_HOME in both copies. Historical paths and provider identifiers are provenance metadata.

The protocol uses three seeds, RGB evaluation, no external padding and a three-pixel shave. Adapted benchmarks use fixed mobile dimensions. Preserve provider labels, including proxy targets. This archive supports reanalysis only. It excludes weights, model binaries, training images and calibration images. It does not rerun training, conversion or profiling.

## Citation and rights

See CITATION.cff for proposed contributor order. Publication identifiers are pending. No reuse license is granted by this draft. Confirm author, institution and third-party permissions before distribution.
