import { test } from "node:test";
import assert from "node:assert/strict";
import {
  parseManifest,
  parseRun,
  pointStats,
  matchingTimes,
  validateComparison,
} from "../src/data.ts";
const entry = {
  run_id: "verification",
  D: 2,
  width: 256,
  target: "x",
  seed: 0,
  url: "verification.json",
};
const run = {
  ...entry,
  schema_version: 1,
  times: [0.001, 0.999],
  frames: [[[1, 2]], [[3, 4]]],
  off_subspace_rms: [0, 0],
  reference: [[1, 2]],
  metrics: { swd: 0.1 },
  metadata: { delta: 0.001, steps: 1, nfe: 2, kind: "smoke" },
};
test("parses manifest and preserves Python sample/frame order", () => {
  assert.deepEqual(parseManifest({ schema_version: 1, runs: [entry] }), [
    entry,
  ]);
  assert.deepEqual(parseRun(run, entry).frames, run.frames);
});
test("rejects mismatched provenance and unsynchronized times", () => {
  assert.throws(() => parseRun({ ...run, seed: 1 }, entry), /provenance/);
  assert.equal(matchingTimes([run, { ...run, times: [0.002, 0.999] }]), false);
});
test("rejects corrupt frames and invalid time ordering", () => {
  assert.throws(
    () => parseRun({ ...run, frames: [[[1, 2]], []] }, entry),
    /frames/,
  );
  assert.throws(
    () => parseRun({ ...run, times: [0.999, 0.001] }, entry),
    /times/,
  );
});
test("reports failures and viewport clipping without hiding them", () => {
  assert.deepEqual(
    pointStats([
      [1, 2],
      [5, 1],
      [null, null],
    ]),
    { failed: 1, outside: 1, total: 3 },
  );
  assert.doesNotThrow(() =>
    parseRun({ ...run, frames: [[[null, null]], [[3, 4]]] }, entry),
  );
});
test("refuses manifest path traversal and duplicate runs", () => {
  assert.throws(() =>
    parseManifest({
      schema_version: 1,
      runs: [{ ...entry, url: "../secret" }],
    }),
  );
  assert.throws(() =>
    parseManifest({ schema_version: 1, runs: [entry, entry] }),
  );
});

test("refuses unmatched initial noise, references and numerical settings", () => {
  assert.doesNotThrow(() => validateComparison([run, { ...run, target: "v" }]));
  assert.throws(
    () =>
      validateComparison([
        run,
        { ...run, target: "v", frames: [[[9, 9]], [[3, 4]]] },
      ]),
    /Initial/,
  );
  assert.throws(
    () =>
      validateComparison([
        run,
        { ...run, target: "v", metadata: { ...run.metadata, delta: 0.01 } },
      ]),
    /settings/,
  );
});
