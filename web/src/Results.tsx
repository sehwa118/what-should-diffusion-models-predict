import { useState } from "react";
import type { Catalog, SummaryRow } from "./data";
import { colors, names, symbols, targets, fmt } from "./math";
type Stats = { mean: number; sd: number; min: number; max: number };
const metrics = {
  sliced_wasserstein_2d: {
    name: "Projected SWD",
    description:
      "Sliced Wasserstein-1 distance in the 2D projection. A distribution score, not a guarantee of spiral geometry or full-D fidelity.",
  },
  off_subspace_rms: {
    name: "Perpendicular RMS",
    description:
      "RMS length of the full-D residual outside the data subspace. This is a vector distance, not an error per coordinate. D = 2 has no perpendicular dimensions.",
  },
  curve_distance_mean: {
    name: "Mean curve distance",
    description:
      "Mean projected distance to the discretized spiral curve. Does not measure whether all parts of the spiral receive the right probability mass.",
  },
  diverged_fraction: {
    name: "Diverged fraction",
    description:
      "Fraction with full-state norm > 100 or a nonfinite coordinate, over all 10,000 endpoints. All endpoints here are finite; the ε failures are large finite states.",
  },
};
type Metric = keyof typeof metrics;
function stats(row: SummaryRow, key: Metric) {
  return row[key] as Stats;
}
function SeedMark({
  x,
  y,
  seed,
  color,
}: {
  x: number;
  y: number;
  seed: number;
  color: string;
}) {
  return seed === 0 ? (
    <circle cx={x} cy={y} r="4.4" fill={color} stroke="white" strokeWidth="1" />
  ) : seed === 1 ? (
    <rect
      x={x - 4}
      y={y - 4}
      width="8"
      height="8"
      fill={color}
      stroke="white"
    />
  ) : (
    <path d={`M${x},${y - 5.5} l5,9 h-10 Z`} fill={color} stroke="white" />
  );
}
function MetricChart({
  catalog,
  metric,
}: {
  catalog: Catalog;
  metric: Metric;
}) {
  const rows = catalog.summary.filter((r) => r.width === 256);
  const percent = metric === "diverged_fraction";
  const all = rows.map((r) => stats(r, metric));
  const upper = percent
    ? 1
    : Math.max(...all.map((s) => Math.max(s.max, s.mean + s.sd))) * 1.14;
  const tr = (v: number) => (percent ? v : Math.log10(1 + v / 0.001));
  const y = (v: number) => 255 - (tr(Math.max(0, v)) / tr(upper)) * 215;
  const ticks = percent
    ? [0, 0.25, 0.5, 0.75, 1]
    : [0, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 100000].filter(
        (v) => v <= upper,
      );
  return (
    <figure
      className="metric-chart"
      tabIndex={0}
      aria-label="Metric chart, horizontally scrollable on small screens"
    >
      <svg
        viewBox="0 0 960 320"
        role="img"
        aria-label={`${metrics[metric].name} across dimensions. Individual shapes identify seeds; black diamonds and whiskers show mean and sample standard deviation.`}
      >
        {ticks.map((v) => (
          <g key={v}>
            <line x1="88" x2="936" y1={y(v)} y2={y(v)} stroke="#e1e8ed" />
            <text x="74" y={y(v) + 4} textAnchor="end">
              {fmt(v, percent)}
            </text>
          </g>
        ))}
        {[2, 8, 16, 512].map((D, i) => (
          <g key={D}>
            <text
              x={186 + i * 217}
              y="293"
              textAnchor="middle"
              className="axis-dimension"
            >
              D = {D}
            </text>
            {targets.map((t, j) => {
              const row = rows.find((r) => r.D === D && r.target === t)!;
              const s = stats(row, metric),
                x = 136 + i * 217 + j * 50;
              const records = catalog.runs.filter(
                (r) => r.D === D && r.width === 256 && r.target === t,
              );
              return (
                <g key={t}>
                  <line
                    x1={x + 12}
                    x2={x + 12}
                    y1={y(Math.max(0, s.mean - s.sd))}
                    y2={y(s.mean + s.sd)}
                    stroke="#253c52"
                    strokeWidth="1.5"
                  />
                  <path
                    d={`M${x + 7},${y(Math.max(0, s.mean - s.sd))}h10 M${x + 7},${y(s.mean + s.sd)}h10`}
                    stroke="#253c52"
                    fill="none"
                  />
                  <path
                    d={`M${x + 12},${y(s.mean) - 4}l4,4 -4,4 -4,-4Z`}
                    fill="#253c52"
                  />
                  {records.map((r, k) => (
                    <g key={r.seed}>
                      <title>{`${symbols[t]}, D${D}, seed${r.seed}: ${fmt(r.metrics[metric], percent)}`}</title>
                      <SeedMark
                        x={x - 7 + k * 7}
                        y={y(Number(r.metrics[metric]))}
                        seed={r.seed}
                        color={colors[t]}
                      />
                    </g>
                  ))}
                  <text x={x} y="274" textAnchor="middle" fill={colors[t]}>
                    {symbols[t]}
                  </text>
                </g>
              );
            })}
          </g>
        ))}
      </svg>
      <figcaption>
        <span>
          ● Seed 0 &nbsp; ■ Seed 1 &nbsp; ▲ Seed 2 &nbsp; ◆ Mean ± sample SD
        </span>
        <span>
          {percent
            ? "Linear percentage axis."
            : "Vertical axis: log₁₀(1 + value / .001), including zero."}
        </span>
      </figcaption>
    </figure>
  );
}
function RecordTable({
  catalog,
  metric,
  D,
  width,
}: {
  catalog: Catalog;
  metric: Metric;
  D: number;
  width: number;
}) {
  const pct = metric === "diverged_fraction";
  return (
    <div
      className="table-scroll"
      tabIndex={0}
      role="region"
      aria-label="Result values, horizontally scrollable"
    >
      <table>
        <caption>
          {metrics[metric].name} · D = {D} · width {width.toLocaleString()}
        </caption>
        <thead>
          <tr>
            <th scope="col">Direct output</th>
            <th scope="col">Seed 0</th>
            <th scope="col">Seed 1</th>
            <th scope="col">Seed 2</th>
            <th scope="col">Mean ± SD</th>
            <th scope="col">Range</th>
          </tr>
        </thead>
        <tbody>
          {targets.map((t) => {
            const row = catalog.summary.find(
              (r) => r.D === D && r.width === width && r.target === t,
            )!;
            const s = stats(row, metric);
            return (
              <tr key={t}>
                <th scope="row" style={{ color: colors[t] }}>
                  {symbols[t]} · {names[t]}
                </th>
                {[0, 1, 2].map((seed) => (
                  <td key={seed}>
                    {fmt(
                      catalog.runs.find(
                        (r) =>
                          r.D === D &&
                          r.width === width &&
                          r.target === t &&
                          r.seed === seed,
                      )!.metrics[metric],
                      pct,
                    )}
                  </td>
                ))}
                <td>
                  {fmt(s.mean, pct)} ± {fmt(s.sd, pct)}
                </td>
                <td>
                  {fmt(s.min, pct)}–{fmt(s.max, pct)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
export function Results({ catalog }: { catalog: Catalog }) {
  const [metric, setMetric] = useState<Metric>("sliced_wasserstein_2d"),
    [D, setD] = useState(512),
    [tableWidth, setTableWidth] = useState(256);
  return (
    <section id="results">
      <div className="reading">
        <p className="eyebrow">Across all three seeds</p>
        <h2>
          A score is only
          <br />
          one view of a sample.
        </h2>
        <p>
          At D = 2, 8, and 16, v has the lowest mean projected SWD in this
          recipe. At D = 512, a small projected score can coexist with a large
          error outside the data plane. Read both together.
        </p>
      </div>
      <div className="results-workbench interactive">
        <div className="toolbar">
          <label htmlFor="result-metric">
            Compare a final metric
            <select
              id="result-metric"
              value={metric}
              onChange={(e) => setMetric(e.target.value as Metric)}
            >
              {Object.entries(metrics).map(([key, m]) => (
                <option key={key} value={key}>
                  {m.name}
                </option>
              ))}
            </select>
          </label>
          <p className="small metric-explainer">
            {metrics[metric].description} Lower is better for all four metrics.
          </p>
        </div>
        <MetricChart catalog={catalog} metric={metric} />
        <div className="toolbar table-toolbar">
          <label htmlFor="table-dimension">
            Inspect exact values
            <select
              id="table-dimension"
              value={D}
              onChange={(e) => {
                const d = Number(e.target.value);
                setD(d);
                if (d !== 512) setTableWidth(256);
              }}
            >
              {[2, 8, 16, 512].map((d) => (
                <option key={d} value={d}>
                  D = {d}
                </option>
              ))}
            </select>
          </label>
          <label htmlFor="table-width">
            Hidden width
            <select
              id="table-width"
              value={tableWidth}
              onChange={(e) => setTableWidth(Number(e.target.value))}
            >
              <option value="256">256 · main</option>
              {D === 512 && <option value="1024">1,024 · capacity</option>}
            </select>
          </label>
          <span className="small">
            Every seed retained · chart above: width 256
          </span>
        </div>
        <RecordTable
          catalog={catalog}
          metric={metric}
          D={D}
          width={tableWidth}
        />
        <p className="small">
          SD is the sample standard deviation across three training/evaluation
          replicates (ddof = 1), not a confidence interval. Evaluation draws
          also differ by seed; this is not initialization-only variability.
          Failures are retained.
        </p>
      </div>
      <div className="reading after">
        <h3>Does a wider network close the gap?</h3>
        <p>
          At D = 512, increasing the hidden width from 256 to 1,024 reduces v’s
          mean perpendicular RMS from <strong>17.81 to 1.861</strong>—about
          9.57×. The residual remains, and ε diverges in all three seeds at both
          widths.
        </p>
      </div>
      <div className="capacity-comparison">
        <div className="capacity-head">
          <h3>D = 512 · perpendicular RMS</h3>
          <span className="small">Mean ± sample SD, n = 3</span>
        </div>
        <div
          className="table-scroll"
          tabIndex={0}
          role="region"
          aria-label="Capacity comparison, horizontally scrollable"
        >
          <table>
            <thead>
              <tr>
                <th scope="col">Direct output</th>
                <th scope="col">Width 256</th>
                <th scope="col">Width 1,024</th>
              </tr>
            </thead>
            <tbody>
              {targets.map((t) => {
                const get = (w: number) =>
                  stats(
                    catalog.summary.find(
                      (r) => r.D === 512 && r.width === w && r.target === t,
                    )!,
                    "off_subspace_rms",
                  );
                return (
                  <tr key={t}>
                    <th scope="row" style={{ color: colors[t] }}>
                      {symbols[t]} · {names[t]}
                    </th>
                    {[256, 1024].map((w) => (
                      <td key={w}>
                        {fmt(get(w).mean)} ± {fmt(get(w).sd)}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="small">
          The generation controls above include both widths and every seed.
          Width does not improve every metric in every seed.
        </p>
      </div>
    </section>
  );
}
