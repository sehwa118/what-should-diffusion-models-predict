import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import {
  parseCatalog,
  parseManifest,
  parseRun,
  parseTrajectory,
  decodeTrajectory,
  validateComparison,
} from "../src/data.ts";
import { toVelocity, scale, center } from "../src/math.ts";
const root = new URL("../public/data/", import.meta.url);
const json = (name) => JSON.parse(readFileSync(new URL(name, root), "utf8"));
const entries = parseManifest(json("manifest.json"));
const catalog = parseCatalog(json("catalog.json"));
test("complete 45-model release preserves all scalar metrics and all-seed aggregates", () => {
  assert.equal(entries.length, 45);
  for (const e of entries) {
    const run = parseRun(json(e.url), e);
    const record = catalog.runs.find((r) => r.run_id === e.run_id);
    assert.deepEqual(run.metrics, record.metrics);
    assert.equal(run.metadata.checkpoint_step, 50000);
    assert.equal(run.metadata.steps, 800);
    assert.equal(run.metadata.nfe, 1600);
    assert.equal(run.metadata.sample_count, 10000);
    assert.equal(run.frames[0].length, 1000);
  }
  for (const row of catalog.summary) {
    const runs = catalog.runs.filter(
      (r) => r.D === row.D && r.width === row.width && r.target === row.target,
    );
    assert.equal(runs.length, 3);
    for (const [metric, s] of Object.entries(row)) {
      if (!s || typeof s !== "object" || !("mean" in s)) continue;
      const values = runs.map((r) => r.metrics[metric]);
      const mean = values.reduce((a, b) => a + b, 0) / 3;
      const sd = Math.sqrt(values.reduce((a, v) => a + (v - mean) ** 2, 0) / 2);
      for (const [key, value] of Object.entries({
        mean,
        sd,
        min: Math.min(...values),
        max: Math.max(...values),
      }))
        assert.ok(
          Math.abs(value - s[key]) < 1e-10 * Math.max(1, Math.abs(value)),
          `${metric} ${key}`,
        );
    }
  }
});
test("all 45 binary trajectories are intact, synchronized, and endpoint-identical", () => {
  const groups = new Map();
  for (const e of entries) {
    const run = parseRun(json(e.url), e);
    const descriptor = parseTrajectory(run.trajectory, run);
    const bytes = readFileSync(new URL(descriptor.url, root));
    assert.equal(
      createHash("sha256").update(bytes).digest("hex"),
      descriptor.sha256,
    );
    const full = decodeTrajectory(
      bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
      descriptor,
      run,
    );
    assert.equal(full.times.length, 101);
    assert.equal(full.frames.length, 101);
    assert.ok(Math.abs(full.times[0] - 0.001) < 1e-7);
    assert.ok(Math.abs(full.times.at(-1) - 0.999) < 1e-7);
    const key = `${e.D}/${e.width}/${e.seed}`;
    const group = groups.get(key) || [];
    group.push(full);
    groups.set(key, group);
  }
  assert.equal(groups.size, 15);
  for (const runs of groups.values()) {
    assert.equal(runs.length, 3);
    validateComparison(runs);
  }
});
test("all D512 epsilon failures and D2 perpendicular semantics survive export", () => {
  const eps = catalog.runs.filter((r) => r.D === 512 && r.target === "epsilon");
  assert.equal(eps.length, 6);
  for (const r of eps) {
    assert.equal(r.metrics.diverged_fraction, 1);
    assert.equal(r.metrics.nonfinite_fraction, 0);
  }
  for (const r of catalog.runs.filter((r) => r.D === 2)) {
    assert.equal(r.metrics.off_subspace_rms, 0);
    assert.equal(r.metrics.perpendicular_mse_per_coordinate, null);
  }
});
test("catalog rejects duplicate conditions, trajectories reject truncation and unsafe paths", () => {
  assert.throws(() =>
    parseCatalog({
      ...catalog,
      runs: [...catalog.runs.slice(1), catalog.runs[1]],
    }),
  );
  const e = entries[0],
    r = parseRun(json(e.url), e),
    d = parseTrajectory(r.trajectory, r);
  assert.throws(() => parseTrajectory({ ...d, url: "../secret.bin" }, r));
  assert.throws(() => decodeTrajectory(new ArrayBuffer(16), d, r));
});
test("ideal targets recover the same pair velocity near both finite endpoints", () => {
  for (const t of [0.001, 0.2, 0.8, 0.999])
    for (const [x, epsilon] of [
      [1.2, -0.4],
      [-2, 3.1],
    ]) {
      const z = t * x + (1 - t) * epsilon,
        v = x - epsilon;
      for (const [target, f] of [
        ["x", x],
        ["epsilon", epsilon],
        ["v", v],
      ])
        assert.ok(Math.abs(toVelocity(f, z, t, target) - v) < 1e-10);
    }
});
test("browser spiral uses the fixed analytic population normalization", () => {
  assert.deepEqual(center, [0, -0.15]);
  const hi = 4 * Math.PI;
  const expected = Math.sqrt(
    (0.2 ** 2 +
      0.2 * 0.15 * hi +
      (0.15 ** 2 * hi ** 2) / 3 -
      0.15 ** 2 +
      2 * 0.02 ** 2) /
      2,
  );
  assert.equal(scale, expected);
});
