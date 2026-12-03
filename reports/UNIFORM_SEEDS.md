# Uniform training-seed results

Training seeds: [0, 1, 2]. All 15 fixed conditions per seed; 50,000-step final checkpoints, full-D Heun800 / 1,600 NFE, 10,000 test samples per model. No failures or divergent samples excluded.

Mean ± sample standard deviation across training seeds (ddof=1). Evaluation draws also vary by seed; these are combined training/evaluation replicates, not an isolated estimate of initialization variance. Three seeds offer limited evidence and no universal ranking. Perpendicular RMS is a vector norm; D2 has no perpendicular dimensions.

| D | Width | Target | Projected SWD | Perp RMS | Diverged fraction |
| --- | --- | --- | --- | --- | --- |
| 2 | 256 | x | 0.0760871 ± 0.0434 | 0 ± 0 | 0 ± 0 |
| 2 | 256 | epsilon | 0.0614812 ± 0.00248 | 0 ± 0 | 0 ± 0 |
| 2 | 256 | v | 0.0230612 ± 0.00202 | 0 ± 0 | 0 ± 0 |
| 8 | 256 | x | 0.105421 ± 0.0562 | 0.00487034 ± 0.000782 | 0 ± 0 |
| 8 | 256 | epsilon | 0.231093 ± 0.117 | 0.0968242 ± 0.0128 | 0 ± 0 |
| 8 | 256 | v | 0.0316806 ± 0.0115 | 0.00883668 ± 0.00127 | 0 ± 0 |
| 16 | 256 | x | 0.0945354 ± 0.0502 | 0.00563137 ± 0.000382 | 0 ± 0 |
| 16 | 256 | epsilon | 0.442773 ± 0.0692 | 0.697839 ± 0.22 | 0 ± 0 |
| 16 | 256 | v | 0.0600342 ± 0.00669 | 0.0130186 ± 0.00108 | 0 ± 0 |
| 512 | 256 | x | 0.141391 ± 0.0818 | 0.0253891 ± 0.00246 | 0 ± 0 |
| 512 | 256 | epsilon | 708.977 ± 14.8 | 19666.2 ± 74.9 | 1 ± 0 |
| 512 | 256 | v | 0.115964 ± 0.000644 | 17.8135 ± 0.0333 | 0 ± 0 |
| 512 | 1024 | x | 0.105071 ± 0.067 | 0.0234131 ± 0.000647 | 0 ± 0 |
| 512 | 1024 | epsilon | 956.866 ± 93 | 23952.6 ± 251 | 1 ± 0 |
| 512 | 1024 | v | 0.152489 ± 0.0353 | 1.86099 ± 0.00779 | 0 ± 0 |

All per-seed metrics are in uniform-seed-results.csv; ranges and all aggregate metrics are in uniform-seed-summary.csv. Source result paths, checkpoint/protocol hashes and full provenance are retained in artifacts/experiments-uniform-seeds-20261127/seed-results.json.

The Gaussian start at t=.001 approximates the true marginal; outputs are raw full-D states at t=.999. No final projection or output replacement is applied. Uniform is the selected common recipe, not a claim that it universally outperforms logit-normal.


## Observations and limits

In this fixed recipe, v has the lowest mean projected SWD at D2/8/16. This does not establish a universal winner: at D16 seed0 x has lower SWD than v, while v has lower SWD at seeds1/2. At D2, x SWD ranges from .0269 to .1092; at D8, from .0409 to .1433. Preserve the individual runs rather than presenting seed0 alone.

At D512 width256, mean projected SWD is .1414 for x versus .1160 for v, but mean perpendicular vector RMS is .02539 versus 17.8135. The saved v scatter plots also lack the thin spiral geometry. A projected scalar distribution score alone does not establish faithful generation. At width1024, mean perpendicular RMS is .02341 for x versus 1.86099 for v. Increasing width reduces v's perpendicular RMS in every seed (about 9.57 times on average), without eliminating the residual. Width does not improve x projected SWD in every seed: seed1 changes from .08166 to .17479.

D512 epsilon has 100% divergent samples at both widths in all three seeds (six models, 60,000 generated endpoints). All endpoints remain finite: divergence here means full-state norm >100, not NaN/Inf. The empty fixed-axis panels show samples outside the axes, not missing samples. Widening does not resolve this epsilon failure. The forced 254-dimensional nullspace explanation applies only to D512 width256; it must not be extended to width1024 or low D.

All 30 additional training jobs completed with finite recorded losses; their generation failures remain in the results. All 30 paired training audits and W&B finished/metric readbacks passed. Independent integrity checks cover all 45 result records, seed-specific evaluation protocols, checkpoint step/sample counts, 101 display times, exported scalar metrics, and aggregate statistics. The Python suite passes 67 tests. GPU preflights (30 conditions ×8 steps) are validation runs, not additional statistical replicates.

There are three training replicates, each with its own fixed evaluation draws. No confidence interval or population-level significance claim is made. Historical logit-normal comparisons remain seed0-only; no new logit-normal seeds were trained.

## Saved figures and reproduction

- [All individual seed metrics](uniform-seed-metrics.png) ([PDF](uniform-seed-metrics.pdf)); marker shape identifies the seed. Reproduce with `.venv/bin/python reports/reproduction/plot_seed_metrics.py`.
- Fixed-axis samples: [seed0](uniform-evaluation-scatter.png), [seed1](uniform-seed1-evaluation-scatter.png), [seed2](uniform-seed2-evaluation-scatter.png). Each panel shows the first 1,000 samples; annotations use all 10,000. Reproduce additional panels with `.venv/bin/python reports/reproduction/plot_additional_seed_samples.py 1` (or `2`). PDF versions and input/checkpoint/protocol/script hashes are saved alongside the PNGs.
- [Per-seed CSV](uniform-seed-results.csv), [aggregate CSV](uniform-seed-summary.csv). SD uses ddof=1 across the three training replicates; ranges are retained.

The pipeline and independent integrity statuses are complete at `artifacts/experiments-uniform-seeds-20261127/pipeline-status.json` and `final-integrity-audit.json`. Per-seed checkpoints, source/config snapshots, protocols, histories, full metrics and bounded projected trajectories remain local and gitignored. Existing historical artifacts are preserved. The website was not modified or deployed in this stage.
