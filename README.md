# QDP: A Quantization-Damage Probe for INT8 Super-Resolution Model Selection

Given two trained super-resolution models and their floating-point quality gap, how many images should be evaluated after INT8 conversion? QDP estimates the difference in quantization damage on paired images. A pilot sets the evaluation budget. A separate margin assesses whether the ranking may transfer to another context.

| Evaluation | Result | Recorded evidence |
|---|---|---|
| Separation estimated from the full set | 42 of 43 feasible comparisons reached 95% accuracy | [Full-set benchmark](expected/deployment_gap_probe.csv) |
| Five-image pilot on sets larger than five images | 18 of 30 comparisons reached 95% accuracy | [Pilot results](expected/deployment_gap_probe_two_stage.csv) |
| Parameter-matched pair in that pilot | All 5 larger sets reached the target. Median budget was 5 images. | [Pair decisions](expected/deployment_gap_probe_two_stage.csv) |
| Transfer to held-out contexts | The margin exceeded one for 183 of 294 decisions. Six of those 183 were wrong. | [Results by axis](expected/held_out_per_axis.csv) |

Pilot accuracy is conditional on returning a decision. Read `accuracy_when_it_speaks` alongside `share_of_draws_the_probe_speaks`. The minimum decision rate was 64.6% across the 30 comparisons. Set5 is excluded from this pilot analysis because the pilot uses all five images.

## Quick start

The repository runs independently from saved measurements. It requires no device account, model download or companion checkout. Training, conversion and device profiling are outside the scope of this release.

Tested with Python 3.12 on Linux. If you downloaded the ZIP, extract it and open the folder containing `run_all.sh`. Skip the first two commands below. For a private checkout, use an account with repository access.

```sh
git clone https://github.com/27Mohsin/QDP-Super-Resolution.git
cd QDP-Super-Resolution
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
sh run_all.sh
```

The [runner](run_all.sh) verifies input hashes, runs the [analysis scripts](analysis/) in the [listed order](list) and checks the results. Reruns replace generated files in `results/`, `figures/` and `logs/`. If a step fails, inspect its log in `logs/`.

**Expected final output**

```text
PASS 22 reference files
Figure files present
```

For a quick integrity check before installing dependencies, run `python3 -I verify_results.py --inputs` from the repository root. After a rebuild, run `python3 -I verify_results.py` to repeat the comparison without rerunning the analysis.

## Find a paper result

Links below open the archived reference files. Regenerated tables use the same filenames under `results/`.

| Paper item | Source |
|---|---|
| Table I | [Counts and intervals by axis](expected/held_out_per_axis.csv) and [held-out decisions](expected/margin_out_of_sample.json) |
| Supplementary Table II | [Parameter-matched comparison](expected/matched_pair_decision.csv) |
| Supplementary Table III | [Budget and accuracy](expected/deployment_gap_probe.csv) filtered to `matched_budget=True` |
| Figures 1–2 | [Plotting script](analysis/make_figures.py) |
| Algorithm 1 | [Paired estimation and pilot simulation](analysis/deployment_gap_probe.py) and [transfer assessment](analysis/margin_out_of_sample.py) |

The two groups of 48 comparisons have different units. One crosses six model pairs with eight dataset–metric blocks averaged over seeds. The other crosses the same pairs with eight sets of per-image measurements. A margin above one is sufficient for agreement in the fitted contexts. Transfer is assessed separately on held-out contexts.

## Data sources and measurement protocol

The primary evaluation uses four residual network variants and training seeds 42, 123 and 2026. The fixed 3× protocol uses 1280 × 720 inputs, 3840 × 2160 targets and RGB quality evaluation with a three-pixel border shave and no external padding. Device labels include representative targets. The hardware transfer analysis uses profiles from seeds 123 and 2026.

The [controlled experiments](reproducibility_package/) and [multi-seed evidence](multiseed_evidence/) contain 78 input files. The [shared manifest](SHARED_SHA256.txt) identifies 78 files also used by the [companion study](https://github.com/27Mohsin/SR-Quantization-Error-Power). Both studies draw on the same experimental series. Their results are correlated. The companion repository may require separate access.

Weights, exported model binaries, source images and calibration images are excluded. Archived paths are provenance metadata. Personal home directories are represented by `RESEARCH_HOME`.

## Verification

[SHA256SUMS](SHA256SUMS) covers the tracked inputs, reference results, scripts and documentation. The [verifier](verify_results.py) compares CSV rows in order and checks JSON structure and values. Numeric tolerances are 1e-8 relative and 1e-12 absolute. It checks the PNG signatures of [the 2 required figures](figures.txt). Fonts and rendering can vary across platforms.

## Citation

Use [CITATION.cff](CITATION.cff) for the software authors. When reporting a reproduction, include the Git commit or archived version you used.

```bibtex
@software{ignatov_qdp,
  author = {Ignatov, Dmitry and Ikram, Mohsin and Timofte, Radu},
  title = {{QDP: A Quantization-Damage Probe for INT8 Super-Resolution Model Selection}},
  year = {2026},
  url = {https://github.com/27Mohsin/QDP-Super-Resolution}
}
```

## License

The authors release the original code in [analysis/](analysis/), [run_all.sh](run_all.sh) and [verify_results.py](verify_results.py) under the [MIT License](LICENSE).

The authors release their original [reference results](expected/) and study measurements under [CC BY 4.0](LICENSE-DATA). Raw provider records and third-party inputs retain their own terms. See [data sources and exclusions](THIRD_PARTY.md) before redistributing any files.
