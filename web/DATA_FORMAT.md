# Published uniform results

The site uses the completed uniform training recipe only: seeds 0, 1, 2, 15
conditions each. No model runs in the browser. No historical training cohort is
included in the public manifest.

## Delivery

All URLs resolve relative to Vite's `BASE_URL` (`./`), including repository subpaths.

- `manifest.json`: schema version 1, 45 `{run_id,D,width,target,seed,url}` entries.
- `catalog.json`: all 45 scalar result records and 15 original aggregate rows.
- `<run_id>.json`: first and final projected frames, references, scalar metrics,
  checkpoint/protocol hashes, and a trajectory descriptor.
- `<run_id>.bin`: exactly 101 × 1,000 × 2 Float64 values in little-endian order,
  laid out as `[time][sample][coordinate]`. No headers, rounding, or interpolation.
  Null coordinates are represented as NaN and restored to null after decoding.
- `provenance.json`: original evaluation export paths and hashes, endpoint hashes,
  binary hashes. No checkpoints or credentials are shipped.
- `uniform-seed-results.csv`, `uniform-seed-summary.csv`: the original report CSVs.

The complete bundle is approximately 75 MiB. Initial loading downloads the manifest,
scalar catalog, and the three selected endpoint files; it does not download any
binary trajectory. `Play generation` or `Start` fetches only the selected three
trajectories (about 4.6 MiB total). Browser HTTP caching may reuse downloads.

## Run JSON

The existing schema-version-1 endpoint contract is retained:

```json
{
  "schema_version": 1,
  "run_id": "uniform-main-D2-w256-x-s0",
  "D": 2,
  "width": 256,
  "target": "x",
  "seed": 0,
  "times": [0.001, 0.999],
  "frames": [[[0.3, 0.2]], [[0.4, 0.5]]],
  "off_subspace_rms": [0, 0],
  "reference": [[0.4, 0.5]],
  "metrics": {"sliced_wasserstein_2d": 0.1},
  "metadata": {"delta": 0.001, "steps": 800, "nfe": 1600},
  "trajectory": {
    "url": "uniform-main-D2-w256-x-s0.bin",
    "format": "float64-le-xy",
    "sample_count": 1000,
    "times": ["101 original numeric timestamps"],
    "off_subspace_rms": ["101 original RMS values"],
    "sha256": "binary file hash"
  }
}
```

This is a shortened structural example, not served research data. Actual times are
the original FP32 solver timestamps, near .001 and .999, not rounded replacements.
After binary decoding, `Run.times/frames/off_subspace_rms` use all 101 stored states.
Endpoint-aligned metadata count arrays are only attached to the small endpoint
payload; they are not consumed as full trajectory arrays by the UI.

Every comparison requires exactly the same D, width, seed, numerical settings,
starting projected samples, reference samples, and stored times across targets.
The browser verifies binary byte count, endpoint agreement, and SHA-256 when
Web Crypto is available. Independent release checks verify every binary hash.
New condition requests abort stale endpoint and trajectory requests.

## Scientific display rules

Generation and residual evaluation occurred in D dimensions. Projection is for
display and projected metrics only; it never corrects model samples. Fixed axes
are [-4,4]. Offscreen and nonfinite counts below the scatter use the displayed
first 1,000 samples; final metrics and residuals use all 10,000. Final divergence
uses full-state norm >100 or nonfinite coordinates. All 45 endpoints are finite,
including all six D512 epsilon models with 100% divergent samples.

D2 vector perpendicular RMS is zero; per-coordinate perpendicular MSE is null.
Aggregate SD uses ddof=1 across three training/evaluation replicates. Evaluation
draws vary by seed, so this is not initialization-only variability. Means, SDs,
ranges, every seed, and failures are preserved. No seed-averaged trajectories.

## Build and verify

From the repository root:

```bash
python3 scripts/package_web.py       # requires the frozen local artifacts; no inference
python3 scripts/verify_web_release.py
npm test --prefix web                # includes all 45 public binaries and aggregates
npm run build --prefix web
npm run dev --prefix web
```

A fresh Git checkout already contains the public data; packaging is unnecessary
for building or deploying. Local checkpoints and environments remain gitignored.

Optional real-browser checks use Playwright and @axe-core/playwright installed in
a separate QA environment. Serve `web/dist` at a repository-style subpath, then run:

```bash
PLAYWRIGHT_MODULE=/absolute/path/to/playwright \
AXE_MODULE=/absolute/path/to/@axe-core/playwright \
node web/tests/browser-check.mjs http://127.0.0.1:4173/repository/
```

Screenshots and browser/source audit receipts go to gitignored
`artifacts/web-verification/`. The GitHub Pages workflow remains manually triggered
and builds from the public data, without model artifacts or GPU access.
