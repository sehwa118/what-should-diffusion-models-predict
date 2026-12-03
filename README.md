# What Should Diffusion Models Predict?

An interactive study of clean-data (`x`), noise (`epsilon`), and velocity (`v`) prediction on a thin spiral embedded in higher-dimensional space.

[Open the interactive article](https://sehwa118.github.io/what-should-diffusion-models-predict/)

Sehwa Lim · Department of Electrical and Computer Engineering · Seoul National University  
Course project for Mathematical Principles of Diffusion Models.

## Explore

Start with the manifold motivation and the relationships between prediction targets. Change the observation dimension, network width, and seed in the generation section. Select **Play generation** to load synchronized trajectories for all three targets, then pause or scrub through the 101 saved times. Compare projected samples with the error outside the data subspace and the results across seeds.

The browser displays completed experiments. It performs no model inference. Fixed plot axes are ±4, so the accompanying offscreen counts matter when samples leave the visible area. The animation shows the first 1,000 samples, while endpoint metrics use all 10,000 samples per model.

## Mathematical background

We use the interpolation

$$z_t=t x+(1-t)\epsilon,\qquad \epsilon\sim\mathcal N(0,I_D),\qquad v=x-\epsilon.$$

Noise is at time 0 and data is at time 1. Each network directly predicts one representation. Its output is converted to a velocity field for training and sampling

$$\hat v_x(z_t,t)=\frac{\hat x(z_t,t)-z_t}{1-t},\qquad
\hat v_\epsilon(z_t,t)=\frac{z_t-\hat\epsilon(z_t,t)}{t},\qquad
\hat v_v(z_t,t)=\hat v(z_t,t).$$

Every model minimizes the same coordinate-mean velocity loss

$$\mathcal L_v=\mathbb E\left[\frac1D\|\hat v-v\|^2\right].$$

For the direct `x` and `epsilon` outputs this equals target MSE weighted by $(1-t)^{-2}$ and $t^{-2}$ respectively. Equivalent algebraic representations can produce different learned fields with finite network capacity.

The clean spiral has Gaussian thickness and is embedded by a fixed column-orthonormal matrix. Models receive the full D-dimensional noisy state and time. The embedding matrix and intrinsic coordinates are used for construction and evaluation. Two-dimensional projection alone can hide substantial error perpendicular to the signal plane.

## Experimental setup

| Setting | Value |
| --- | --- |
| Dataset | One thin spiral inspired by paper Figure 2 |
| Main matrix | D = 2, 8, 16, 512 × direct x / epsilon / v, width 256 |
| Capacity comparison | D = 512, width 1,024, all three targets |
| Replicates | Seeds 0, 1, 2, totaling 45 models |
| Training | 50,000 steps per model, FP32, common velocity loss |
| Training time | Uniform[.001, .999] |
| Validation | Fixed held-out logit-normal time probes |
| Final evaluation | 10,000 samples/model, full-D Heun, 800 steps / 1,600 NFE |
| Display | First 1,000 projected samples at 101 actual saved times |

Comparisons within each seed share data/noise/time streams and sampling initial conditions. Evaluation draws vary across seeds, so reported mean and sample SD (ddof=1) describe combined training/evaluation replicates.

Conversions use exact denominators on [.001, .999]. Sampling begins with a Gaussian at .001 as a finite-time approximation and ends at the raw full-D state at .999. Generated states are evaluated before any projection for display. Divergence means full-state norm greater than 100 and is recorded separately from nonfinite values.

## Observations

- `v` has the lowest mean projected sliced Wasserstein distance at D = 2, 8, 16. Individual seed rankings vary.
- At D512, width256, mean perpendicular RMS is 0.02539 for `x` and 17.8135 for `v`. At width1024 these values are 0.02341 and 1.86099. Projected SWD should be read together with full-D errors and sample geometry.
- All six D512 `epsilon` models have 100% of endpoints above the divergence threshold. Their endpoint coordinates remain finite. Every run, including these failures, is retained.

Three seeds provide observations for this recipe. The spiral generator, training schedule, seed count, capacity comparison, and numerical protocol are project choices. The study is inspired by the paper and does not establish universal target rankings.

See [all-seed results](reports/UNIFORM_SEEDS.md), [per-seed metrics](reports/uniform-seed-results.csv), and [aggregate metrics](reports/uniform-seed-summary.csv).

## Run locally

Install Node.js 24. From the repository root

```sh
npm ci --prefix web
npm test --prefix web
npm run build --prefix web
npm run preview --prefix web
```

Open the URL printed by Vite. For development use `npm run dev --prefix web`. On Windows PowerShell, use `npm.cmd` if required by the local execution policy.

The approximately 75 MiB dataset is included. A fresh checkout can build and run the article using Node alone. Endpoint JSON files load first. Playback fetches about 4.6 MiB of Float64 trajectories for the selected three models. See [the data format](web/DATA_FORMAT.md) for layout and provenance.

## Code and reproduction

| Path | Contents |
| --- | --- |
| `web/` | React, TypeScript, Canvas 2D, KaTeX article and public data |
| `src/` | Geometry, model, representation conversions, training, evaluation |
| `configs/uniform.json` | Selected scientific recipe |
| `scripts/` | Training queues, export, packaging and integrity checks |
| `tests/` | Python mathematical and pipeline tests |
| `reports/` | Final uniform results and reproduction utilities |
| `.github/workflows/pages.yml` | Test, build and Pages deployment |

The original compute environment used Python 3.12, PyTorch 2.7.1+cu118, and four V100 32GB GPUs. `requirements.lock` records that environment. To work with the Python implementation in a separate environment

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pytest -q
```

For a short CPU execution check

```sh
.venv/bin/python -m src.train --config configs/uniform.json --out artifacts/local-smoke --device cpu --phase smoke --steps 8 --wandb-mode disabled
```

For fresh training on an appropriate GPU server, run both queues for each seed in 0, 1, 2, using a new output directory per seed

```sh
.venv/bin/python -m scripts.run_matrix --config configs/uniform.json --phase main --seed 0 --out artifacts/reproduction-seed0 --wandb-mode disabled --execute
.venv/bin/python -m scripts.run_matrix --config configs/uniform.json --phase capacity --seed 0 --out artifacts/reproduction-seed0 --wandb-mode disabled --execute
```

These commands start substantial training. Existing checkpoints and full-D evaluation artifacts are stored separately and are required to rerun checkpoint-based evaluation or the source-to-export audit. They are outside this submission. Published data retain checkpoint/protocol hashes and can be checked independently with `npm test --prefix web`, including all 45 trajectory binaries, scalar results and aggregates. Historical orchestration utilities retain their original artifact paths and source-hash resume checks.

Optional Playwright/axe browser checks are in `web/tests/browser-check.mjs`. Set `PLAYWRIGHT_MODULE` and `AXE_MODULE` to installed QA packages and pass the site URL as the first argument.

## Deployment

GitHub Pages uses GitHub Actions as its publishing source. Run **Verify and deploy website** manually from Actions on `main`. It installs locked dependencies, tests public data, builds the article, and deploys `web/dist`. Assets use relative paths for repository hosting.

## References and attribution

- [Back to Basics — Let Denoising Generative Models Denoise](https://arxiv.org/abs/2511.13720), especially §3 and Figures 1–2.
- [Authors' JiT implementation](https://github.com/LTH14/JiT).
- The article reproduces paper Figure 1 with its authors, paper link and CC BY 4.0 attribution. [Image provenance](web/public/images/back-to-basics-figure-1.source.json) records the source and rendering hashes. Third-party attribution applies to that figure.
