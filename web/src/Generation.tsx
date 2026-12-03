import { useEffect, useRef, useState } from "react";
import {
  decodeTrajectory,
  parseRun,
  parseTrajectory,
  validateComparison,
  type Run,
  type RunEntry,
} from "./data";
import { Plot } from "./Plot";
import { ExperimentSetup } from "./ExperimentSetup";
import { colors, names, symbols, targets, fmt } from "./math";
import { MathText, Status } from "./components";
const base = import.meta.env.BASE_URL;
type Dataset = { key: string; runs: Run[]; full: boolean };
function ResidualChart({ runs, frame }: { runs: Run[]; frame: number }) {
  const ds = runs.map((r) => ({
    r,
    d: parseTrajectory((r as Run & { trajectory: unknown }).trajectory, r),
  }));
  const vals = ds.flatMap(({ d }) =>
    d.off_subspace_rms.filter((v): v is number => v !== null),
  );
  const top = Math.max(1, ...vals);
  const tr = (v: number) => Math.log10(1 + v / 0.001);
  const max = tr(top) * 1.05;
  const y = (v: number) => 150 - (tr(v) / max) * 125;
  const ticks = [0, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 100000].filter(
    (v) => v <= top * 1.3,
  );
  return (
    <div className="residual-chart">
      <div>
        <h3>What the projection leaves out</h3>
        <p className="small">
          Full-D perpendicular vector RMS, across all 10,000 samples. Zero at D
          = 2: there are no perpendicular dimensions.
        </p>
      </div>
      <svg
        viewBox="0 0 760 190"
        role="img"
        aria-label="Perpendicular RMS over generation time. All three targets use the same logarithmic-like vertical scale, including zero."
      >
        {ticks.map((v) => (
          <g key={v}>
            <line x1="62" x2="735" y1={y(v)} y2={y(v)} stroke="#e4ebef" />
            <text x="53" y={y(v) + 4} textAnchor="end">
              {fmt(v)}
            </text>
          </g>
        ))}
        {ds.map(({ r, d }) => (
          <path
            key={r.target}
            fill="none"
            stroke={colors[r.target]}
            strokeWidth="2.3"
            strokeDasharray={
              r.target === "epsilon"
                ? "6 4"
                : r.target === "v"
                  ? "2 3"
                  : undefined
            }
            d={d.off_subspace_rms
              .map((v, i) =>
                v === null
                  ? ""
                  : `${i === 0 ? "M" : "L"}${62 + (i / 100) * 673},${y(v)}`,
              )
              .join(" ")}
          />
        ))}
        <line
          x1={62 + (frame / 100) * 673}
          x2={62 + (frame / 100) * 673}
          y1="16"
          y2="150"
          stroke="#273d52"
          strokeDasharray="3 4"
        />
        <text x="62" y="178">
          t = .001
        </text>
        <text x="735" y="178" textAnchor="end">
          t = .999
        </text>
      </svg>
      <p className="small scale-note">
        Vertical scale: log₁₀(1 + RMS / .001). Solid: x · dashed: ε · dotted: v.
      </p>
    </div>
  );
}
export function Generation({ entries }: { entries: RunEntry[] }) {
  const [D, setD] = useState(2),
    [width, setWidth] = useState(256),
    [seed, setSeed] = useState(0),
    [data, setData] = useState<Dataset | null>(null),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [frame, setFrame] = useState(100),
    [playing, setPlaying] = useState(false),
    [attempt, setAttempt] = useState(0);
  const key = `${D}/${width}/${seed}`,
    currentKey = useRef(key);
  currentKey.current = key;
  const trajectoryController = useRef<AbortController | null>(null);
  useEffect(() => {
    setData(null);
    setError("");
    setBusy(false);
    setFrame(100);
    setPlaying(false);
    trajectoryController.current?.abort();
    if (!entries.length) return;
    const controller = new AbortController();
    const selected = entries.filter(
      (e) => e.D === D && e.width === width && e.seed === seed,
    );
    if (selected.length !== 3) {
      setError(
        "This comparison is incomplete. All three prediction targets are required.",
      );
      return;
    }
    Promise.all(
      selected.map(async (e) => {
        const response = await fetch(`${base}data/${e.url}`, {
          signal: controller.signal,
        });
        if (!response.ok)
          throw Error(`Result download failed (${response.status}).`);
        const r = parseRun(await response.json(), e);
        parseTrajectory((r as Run & { trajectory: unknown }).trajectory, r);
        return r;
      }),
    )
      .then((runs) => {
        validateComparison(runs);
        if (!controller.signal.aborted) setData({ key, runs, full: false });
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => {
      controller.abort();
      trajectoryController.current?.abort();
    };
  }, [entries, D, width, seed, key, attempt]);
  const selected = data?.key === key ? data : null;
  useEffect(() => {
    if (!playing || !selected?.full) return;
    const timer = setInterval(() => setFrame((f) => Math.min(100, f + 1)), 100);
    return () => clearInterval(timer);
  }, [playing, selected]);
  useEffect(() => {
    if (frame === 100) setPlaying(false);
  }, [frame]);
  const loadAnimation = async (play: boolean) => {
    if (!selected || busy) return;
    if (selected.full) {
      setFrame(0);
      setPlaying(play);
      return;
    }
    const controller = new AbortController();
    trajectoryController.current = controller;
    setBusy(true);
    setError("");
    try {
      const runs = await Promise.all(
        selected.runs.map(async (r) => {
          const d = parseTrajectory(
            (r as Run & { trajectory: unknown }).trajectory,
            r,
          );
          const response = await fetch(`${base}data/${d.url}`, {
            signal: controller.signal,
          });
          if (!response.ok)
            throw Error(`Animation download failed (${response.status}).`);
          const buffer = await response.arrayBuffer();
          if (globalThis.crypto?.subtle) {
            const digest = await crypto.subtle.digest("SHA-256", buffer);
            const hash = Array.from(new Uint8Array(digest), (b) =>
              b.toString(16).padStart(2, "0"),
            ).join("");
            if (hash !== d.sha256)
              throw Error("Trajectory integrity check failed.");
          }
          return decodeTrajectory(buffer, d, r);
        }),
      );
      validateComparison(runs);
      if (!controller.signal.aborted && currentKey.current === key) {
        setData({ key, runs, full: true });
        setFrame(0);
        setPlaying(play);
      }
    } catch (e) {
      if (!controller.signal.aborted)
        setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (!controller.signal.aborted && currentKey.current === key)
        setBusy(false);
    }
  };
  const index = selected?.full ? frame : 1;
  const shown = selected?.runs || [];
  return (
    <section id="generation">
      <div className="reading">
        <p className="eyebrow">The experiment</p>
        <h2>
          Keep the spiral.
          <br />
          Change the observation space.
        </h2>
        <p>
          We embed the same thin 2D spiral into <MathText value="\mathbb R^D" />
          . The models see only the D-dimensional noisy state and time. Compare
          x-, ε-, and v-prediction with matched training streams and the same
          starting noise within each seed.
        </p>
      </div>
      <ExperimentSetup />
      <div className="experiment-strip">
        <span>
          <strong>Uniform</strong> training times
        </span>
        <span>
          <strong>50,000</strong> training steps
        </span>
        <span>
          <strong>Common v-loss</strong> for every target
        </span>
        <span>
          <strong>3 seeds</strong> · 45 models
        </span>
      </div>
      <div className="generation-workbench interactive">
        <div className="toolbar">
          <div className="dimension-control">
            <span className="control-label">Observation dimension</span>
            <div
              className="segmented"
              role="group"
              aria-label="Observation dimension"
            >
              {[2, 8, 16, 512].map((d) => (
                <button
                  key={d}
                  aria-pressed={D === d}
                  onClick={() => {
                    setD(d);
                    if (d !== 512) setWidth(256);
                  }}
                >
                  {d}
                </button>
              ))}
            </div>
          </div>
          <label htmlFor="width">
            Hidden width
            <select
              id="width"
              value={width}
              onChange={(e) => setWidth(Number(e.target.value))}
            >
              <option value="256">256 · main</option>
              {D === 512 && <option value="1024">1,024 · capacity</option>}
            </select>
          </label>
          <label htmlFor="seed">
            Training seed
            <select
              id="seed"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value))}
            >
              {[0, 1, 2].map((s) => (
                <option key={s} value={s}>
                  Seed {s}
                </option>
              ))}
            </select>
          </label>
        </div>
        {!selected && !error && (
          <Status>Loading the matched comparison…</Status>
        )}
        {error && (
          <Status error>
            {error}
            <button
              className="secondary"
              onClick={() => setAttempt((n) => n + 1)}
            >
              Retry comparison
            </button>
          </Status>
        )}
        {selected && (
          <>
            <div className="playback">
              <button
                className="primary"
                disabled={busy}
                onClick={() => {
                  if (playing) {
                    setPlaying(false);
                    return;
                  }
                  if (selected.full && frame < 100) {
                    setPlaying(true);
                    return;
                  }
                  void loadAnimation(true);
                }}
              >
                {busy
                  ? "Loading animation…"
                  : playing
                    ? "Pause"
                    : "Play generation"}
              </button>
              <button
                className="secondary"
                disabled={busy}
                onClick={() => void loadAnimation(false)}
              >
                Start
              </button>
              <label htmlFor="generation-time">
                t = {shown[0].times[index].toFixed(3)}
              </label>
              <input
                id="generation-time"
                aria-label="Stored generation time"
                type="range"
                min="0"
                max="100"
                step="1"
                value={frame}
                disabled={!selected.full || busy}
                onChange={(e) => {
                  setPlaying(false);
                  setFrame(Number(e.target.value));
                }}
              />
              <span className="frame-count">{frame + 1} / 101</span>
            </div>
            <div className="comparison">
              {targets.map((target) => {
                const r = shown.find((r) => r.target === target)!;
                return (
                  <article
                    className={`sample-panel target-${target}`}
                    key={target}
                  >
                    <div className="panel-heading">
                      <span className="symbol">{symbols[target]}</span>
                      <h3>{names[target]} prediction</h3>
                    </div>
                    <Plot
                      points={r.frames[index]}
                      color={colors[target]}
                      label={`2D projection · seed ${seed}`}
                    />
                    <div className="panel-metric">
                      <span>Perpendicular RMS</span>
                      <strong>{fmt(r.off_subspace_rms[index])}</strong>
                    </div>
                    <div className="endpoint-metrics">
                      <span>
                        Final SWD{" "}
                        <strong>{fmt(r.metrics.sliced_wasserstein_2d)}</strong>
                      </span>
                      <span
                        className={
                          Number(r.metrics.diverged_fraction) > 0
                            ? "failure"
                            : ""
                        }
                      >
                        Final diverged{" "}
                        <strong>
                          {fmt(r.metrics.diverged_fraction, true)}
                        </strong>
                      </span>
                    </div>
                  </article>
                );
              })}
              <article className="sample-panel reference-panel">
                <div className="panel-heading">
                  <span className="symbol">◎</span>
                  <h3>Clean reference</h3>
                </div>
                <Plot
                  points={shown[0].reference}
                  color="#4f6475"
                  label="Clean data · t = 1"
                />
                <p className="small">
                  The same reference for all three targets in this comparison.
                </p>
              </article>
            </div>
            <p className="small playback-note">
              First 1,000 samples shown on fixed axes. Final metrics use all
              10,000 samples. Play loads 101 exact saved states; no interpolated
              model outputs. Empty panels can mean samples left the axes.
            </p>
            <ResidualChart runs={shown} frame={frame} />
            <div className="condition-observation">
              <span className="eyebrow">Read this comparison</span>
              <p>
                {D === 2
                  ? "At D = 2, there is no hidden perpendicular space. Across three seeds, v has the lowest mean projected SWD; the x results vary substantially between seeds."
                  : D === 512
                    ? width === 256
                      ? "A projection can conceal large errors: v has a slightly lower mean projected SWD than x, yet much larger full-D perpendicular error. Inspect the spiral geometry and residual together."
                      : "Increasing width reduces v’s perpendicular error in every seed, but leaves a residual. The ε model still diverges in every seed. More capacity does not resolve every failure."
                    : "The data still live in a 2D subspace. Increasing D adds noise directions without adding signal energy. The projected distribution and the perpendicular residual measure different aspects of generation."}
              </p>
            </div>
            <p className="small endpoint-note">
              Full-D Heun: 800 steps / 1,600 field evaluations, .001 → .999. The
              Gaussian start approximates the true marginal; the endpoint is a
              raw finite-time state, with no final denoising or projection.
              Clean reference is at t = 1. Diverged means full-state norm &gt;
              100 or nonfinite; all recorded final states are finite.
            </p>
          </>
        )}
      </div>
    </section>
  );
}
