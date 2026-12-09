# What Should Diffusion Models Predict?

An interactive study of clean-data (`x`), noise (`epsilon`), and velocity (`v`) prediction on a thin spiral embedded in higher-dimensional space.

[Open the interactive article](https://sehwa118.github.io/what-should-diffusion-models-predict/)

[Open the github repository](https://github.com/sehwa118/what-should-diffusion-models-predict/)

Sehwa Lim · Department of Electrical and Computer Engineering · Seoul National University  
Course project for Mathematical Principles of Diffusion Models.

## Why does the prediction target matter?

**Motivation.** [*Back to Basics: Let Denoising Generative Models Denoise*](https://arxiv.org/abs/2511.13720) revisits what a diffusion network should directly predict. Under the manifold assumption, clean data have low-dimensional structure, while noise and noise-containing velocity occupy the full observation space. These targets can therefore place different demands on a network with limited capacity.

**How the targets are related.** For our convention,

$$
z_t=tx+(1-t)\epsilon,\qquad \epsilon\sim\mathcal N(0,I_D),\qquad v=x-\epsilon,
$$

noise is at time 0 and data is at time 1. The three representations are algebraically connected:

$$
x=z_t+(1-t)v,\qquad \epsilon=z_t-tv.
$$

Each direct prediction can be converted into a velocity field and trained using the same velocity loss, with the corresponding time-dependent weighting of target errors. However, these identities do not make the learning problems identical for a finite network.

**Why x-prediction may help.** Predicting clean data lets the network focus on low-dimensional signal structure. Direct noise or velocity prediction also requires retaining noise information across the observation space, which can be difficult through a narrow bottleneck. With x-prediction, the known input term in the velocity conversion carries those components outside the network. This motivates a potential advantage for x-prediction when observation dimension is high relative to network capacity; it does not guarantee superiority in every setting.

**What our toy experiment shows.** We embed the same thin spiral in progressively larger observation spaces and compare all three targets under a common velocity loss across three seeds.

- At low observation dimensions, v-prediction achieves better average projected distribution scores than x-prediction.
- At high dimension, x-prediction keeps generated samples much closer to the data subspace. A 2D projection can hide the substantial off-subspace error of v-prediction.
- Widening the network substantially reduces v-prediction's off-subspace error, while epsilon-prediction still diverges at both tested widths at D = 512. These endpoints remain finite, and every run is retained.

These observations support the importance of target, dimension, and capacity together, without establishing a universal winner.

**Takeaway.** **The prediction target is part of the model.** Algebraic equivalence does not imply equal learnability. Evaluate the projected distribution, sample geometry, and full-dimensional error together.

The paper also points toward a broader possibility: directly predicting clean data may enable effective diffusion on native high-dimensional data with fewer dependencies on pretrained tokenizers or auxiliary losses. Our spiral study illustrates the capacity question; it does not establish that broader promise.

## Explore

Start with the manifold motivation and the relationships between prediction targets. Change the observation dimension, network width, and seed in the generation section. Select **Play generation** to load synchronized trajectories for all three targets, then pause or scrub through the 101 saved times. Compare projected samples with the error outside the data subspace and the results across seeds.

The browser displays completed experiments. It performs no model inference. Fixed plot axes are ±4, so the accompanying offscreen counts matter when samples leave the visible area. The animation shows the first 1,000 samples, while endpoint metrics use all 10,000 samples per model.

## Mathematical background

Using the interpolation above, each network's direct output is converted to a velocity field for training and sampling:

$$\hat v_x(z_t,t)=\frac{\hat x(z_t,t)-z_t}{1-t},\qquad
\hat v_\epsilon(z_t,t)=\frac{z_t-\hat\epsilon(z_t,t)}{t},\qquad
\hat v_v(z_t,t)=\hat v(z_t,t).$$

Every model minimizes the same coordinate-mean velocity loss

$$\mathcal L_v=\mathbb E\left[\frac1D\|\hat v-v\|^2\right].$$

For the direct `x` and `epsilon` outputs this equals target MSE weighted by $(1-t)^{-2}$ and $t^{-2}$ respectively.

The clean spiral has Gaussian thickness and is embedded by a fixed column-orthonormal matrix. It is not an exact 1D manifold, and the conditional mean of clean data need not lie on the spiral curve. Models receive the full D-dimensional noisy state and time. The embedding matrix and intrinsic coordinates are used for construction and evaluation.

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

The spiral generator, training schedule, seed count, capacity comparison, and numerical protocol are project choices inspired by the paper. Individual seed rankings vary; the three-seed results describe this recipe.

For quantitative details, see [all-seed results](reports/UNIFORM_SEEDS.md), [per-seed metrics](reports/uniform-seed-results.csv), and [aggregate metrics](reports/uniform-seed-summary.csv).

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
