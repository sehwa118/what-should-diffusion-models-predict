export type Target = "x" | "epsilon" | "v";
export type Point = [number | null, number | null];
export interface RunEntry {
  run_id: string;
  D: number;
  width: number;
  target: Target;
  seed: number;
  url: string;
}
export interface Run extends RunEntry {
  schema_version: 1;
  times: number[];
  frames: Point[][];
  off_subspace_rms: (number | null)[];
  reference: Point[];
  metrics: Record<string, unknown>;
  metadata: {
    delta: number;
    steps: number;
    nfe: number;
    kind?: string;
    [key: string]: unknown;
  };
}
function object(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}
function entry(v: unknown): v is RunEntry {
  return (
    object(v) &&
    typeof v.run_id === "string" &&
    [2, 8, 16, 512].includes(v.D as number) &&
    [256, 1024].includes(v.width as number) &&
    ["x", "epsilon", "v"].includes(v.target as string) &&
    Number.isInteger(v.seed)
  );
}
export function parseManifest(v: unknown): RunEntry[] {
  if (!object(v) || v.schema_version !== 1 || !Array.isArray(v.runs))
    throw Error("Unsupported experiment manifest.");
  if (
    !v.runs.every(
      (r) =>
        entry(r) &&
        typeof r.url === "string" &&
        !r.url.includes("..") &&
        !/^(\/|https?:)/.test(r.url),
    )
  )
    throw Error("Invalid manifest run.");
  if (new Set(v.runs.map((r) => r.run_id)).size !== v.runs.length)
    throw Error("Duplicate run IDs.");
  return v.runs as RunEntry[];
}
export function parseRun(v: unknown, expected: RunEntry): Run {
  if (
    !entry(v) ||
    !object(v) ||
    v.schema_version !== 1 ||
    ["run_id", "D", "width", "target", "seed"].some(
      (k) => v[k] !== expected[k as keyof RunEntry],
    )
  )
    throw Error("Run provenance does not match manifest.");
  const point = (p: unknown) =>
    Array.isArray(p) &&
    p.length === 2 &&
    p.every((c) => c === null || (typeof c === "number" && Number.isFinite(c)));
  if (
    !Array.isArray(v.times) ||
    v.times.length < 2 ||
    !v.times.every(
      (t, i, a) =>
        typeof t === "number" &&
        Number.isFinite(t) &&
        t > 0 &&
        t < 1 &&
        (i === 0 || t > a[i - 1]),
    )
  )
    throw Error("Invalid stored times.");
  if (
    !Array.isArray(v.frames) ||
    v.frames.length !== v.times.length ||
    !v.frames.every(
      (f, _, a) =>
        Array.isArray(f) &&
        f.length > 0 &&
        f.length === a[0].length &&
        f.every(point),
    )
  )
    throw Error("Invalid trajectory frames.");
  if (
    !Array.isArray(v.reference) ||
    !v.reference.every(point) ||
    !Array.isArray(v.off_subspace_rms) ||
    v.off_subspace_rms.length !== v.times.length ||
    !v.off_subspace_rms.every(
      (x) =>
        x === null || (typeof x === "number" && Number.isFinite(x) && x >= 0),
    )
  )
    throw Error("Invalid reference or residuals.");
  if (
    !object(v.metrics) ||
    !object(v.metadata) ||
    typeof v.metadata.delta !== "number" ||
    v.metadata.delta <= 0 ||
    v.metadata.delta >= 0.5 ||
    !Number.isInteger(v.metadata.steps) ||
    !Number.isInteger(v.metadata.nfe)
  )
    throw Error("Missing numerical-method metadata.");
  return v as unknown as Run;
}
export function pointStats(points: Point[], limit = 4) {
  let failed = 0,
    outside = 0;
  for (const p of points) {
    if (p.some((c) => c === null || !Number.isFinite(c))) failed++;
    else if (p.some((c) => Math.abs(c!) > limit)) outside++;
  }
  return { failed, outside, total: points.length };
}
export function matchingTimes(runs: Run[]): boolean {
  return runs.every(
    (r) =>
      r.times.length === runs[0].times.length &&
      r.times.every((t, i) => Math.abs(t - runs[0].times[i]) < 1e-10),
  );
}
export function validateComparison(runs: Run[]): void {
  if (!runs.length) return;
  const first = runs[0];
  if (!matchingTimes(runs))
    throw Error(
      "Stored timestamps differ; synchronized comparison is unavailable.",
    );
  if (new Set(runs.map((r) => r.target)).size !== runs.length)
    throw Error("More than one export for a prediction target.");
  if (
    !runs.every(
      (r) =>
        r.D === first.D &&
        r.width === first.width &&
        r.seed === first.seed &&
        r.metadata.delta === first.metadata.delta &&
        r.metadata.steps === first.metadata.steps &&
        r.metadata.nfe === first.metadata.nfe,
    )
  )
    throw Error("Comparison settings do not match.");
  if (
    !runs.every(
      (r) =>
        JSON.stringify(r.frames[0]) === JSON.stringify(first.frames[0]) &&
        JSON.stringify(r.reference) === JSON.stringify(first.reference),
    )
  )
    throw Error("Initial samples or reference samples do not match.");
}

export interface Trajectory {
  url: string;
  format: "float64-le-xy";
  sample_count: number;
  times: number[];
  off_subspace_rms: (number | null)[];
  sha256: string;
}
export interface ResultRecord {
  run_id: string;
  D: number;
  width: number;
  target: Target;
  seed: number;
  metrics: Record<string, number | null>;
}
export interface SummaryRow {
  D: number;
  width: number;
  target: Target;
  n: number;
  [key: string]: unknown;
}
export interface Catalog {
  schema_version: 1;
  runs: ResultRecord[];
  summary: SummaryRow[];
}
export function parseCatalog(v: unknown): Catalog {
  if (
    !object(v) ||
    v.schema_version !== 1 ||
    !Array.isArray(v.runs) ||
    v.runs.length !== 45 ||
    !Array.isArray(v.summary) ||
    v.summary.length !== 15
  )
    throw Error("The complete uniform results could not be loaded.");
  const expected = new Set(
    [0, 1, 2].flatMap((s) =>
      [
        [2, 256],
        [8, 256],
        [16, 256],
        [512, 256],
        [512, 1024],
      ].flatMap(([d, w]) =>
        ["x", "epsilon", "v"].map((t) => `${s}/${d}/${w}/${t}`),
      ),
    ),
  );
  for (const r of v.runs) {
    if (
      !object(r) ||
      !object(r.metrics) ||
      !entry(r) ||
      !expected.delete(`${r.seed}/${r.D}/${r.width}/${r.target}`)
    )
      throw Error("Invalid or duplicate result condition.");
    for (const val of Object.values(r.metrics))
      if (val !== null && (typeof val !== "number" || !Number.isFinite(val)))
        throw Error("Invalid metric.");
  }
  if (expected.size) throw Error("Missing result conditions.");
  return v as unknown as Catalog;
}
export function parseTrajectory(v: unknown, run: Run): Trajectory {
  if (
    !object(v) ||
    v.format !== "float64-le-xy" ||
    typeof v.url !== "string" ||
    !/^uniform-[A-Za-z0-9_.-]+\.bin$/.test(v.url) ||
    v.sample_count !== run.frames[0].length ||
    !Array.isArray(v.times) ||
    v.times.length !== 101 ||
    v.times.some(
      (t, i, a) =>
        typeof t !== "number" ||
        !Number.isFinite(t) ||
        t <= 0 ||
        t >= 1 ||
        (i > 0 && t <= a[i - 1]),
    ) ||
    !Array.isArray(v.off_subspace_rms) ||
    v.off_subspace_rms.length !== 101 ||
    !v.off_subspace_rms.every(
      (x) =>
        x === null || (typeof x === "number" && Number.isFinite(x) && x >= 0),
    ) ||
    typeof v.sha256 !== "string" ||
    !/^[0-9a-f]{64}$/.test(v.sha256)
  )
    throw Error("Invalid stored trajectory.");
  if (v.times[0] !== run.times[0] || v.times[100] !== run.times.at(-1))
    throw Error("Trajectory endpoints differ.");
  return v as unknown as Trajectory;
}
export function decodeTrajectory(
  buffer: ArrayBuffer,
  descriptor: Trajectory,
  run: Run,
): Run {
  const total = descriptor.times.length * descriptor.sample_count * 2;
  if (buffer.byteLength !== total * 8)
    throw Error("Incomplete trajectory download.");
  const view = new DataView(buffer);
  let offset = 0;
  const frames = descriptor.times.map(() =>
    Array.from({ length: descriptor.sample_count }, () => {
      const p: Point = [
        view.getFloat64(offset, true),
        view.getFloat64(offset + 8, true),
      ];
      offset += 16;
      return p.map((c) =>
        c !== null && Number.isFinite(c) ? c : null,
      ) as Point;
    }),
  );
  if (
    JSON.stringify(frames[0]) !== JSON.stringify(run.frames[0]) ||
    JSON.stringify(frames.at(-1)) !== JSON.stringify(run.frames.at(-1))
  )
    throw Error("Trajectory does not match displayed endpoints.");
  return {
    ...run,
    times: descriptor.times,
    frames,
    off_subspace_rms: descriptor.off_subspace_rms,
  };
}
