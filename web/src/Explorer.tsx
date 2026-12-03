import { useState } from "react";
import { Plot } from "./Plot";
import { PredictionTable } from "./PredictionTable";
import { MathText } from "./components";
import {
  colors,
  names,
  symbols,
  targets,
  samplePair,
  spiralPoint,
  toVelocity,
} from "./math";
import type { Point, Target } from "./data";
const empty: Point[] = [];
const curve = Array.from({ length: 501 }, (_, i) =>
  spiralPoint((i / 500) * 4 * Math.PI),
);
const conversions: Record<Target, string> = {
  x: "\\widehat v=\\frac{\\widehat x-z_t}{1-t}",
  epsilon: "\\widehat v=\\frac{z_t-\\widehat\\epsilon}{t}",
  v: "\\widehat v=f_\\theta(z_t,t)",
};
const losses: Record<Target, string> = {
  x: "\\|\\widehat v-v\\|^2=\\frac{\\|\\widehat x-x\\|^2}{(1-t)^2}",
  epsilon:
    "\\|\\widehat v-v\\|^2=\\frac{\\|\\widehat\\epsilon-\\epsilon\\|^2}{t^2}",
  v: "\\|\\widehat v-v\\|^2=\\|f_\\theta-v\\|^2",
};
export function Explorer() {
  const [t, setT] = useState(0.4),
    [target, setTarget] = useState<Target>("x"),
    [sample, setSample] = useState(samplePair);
  const z = sample.x.map((x, i) => t * x! + (1 - t) * sample.e[i]!) as Point;
  const v = sample.x.map((x, i) => x! - sample.e[i]!) as Point;
  const direct =
    target === "x" ? sample.x : target === "epsilon" ? sample.e : v;
  const recovered = direct.map((f, i) => toVelocity(f!, z[i]!, t, target));
  return (
    <section id="representations">
      <div className="reading">
        <p className="eyebrow">The relationship</p>
        <h2>
          Three targets.
          <br />
          One velocity field.
        </h2>
        <p>
          Start with clean data <MathText value="x" /> and Gaussian noise{" "}
          <MathText value="\epsilon" />. Their linear interpolation has velocity{" "}
          <MathText value="v=x-\epsilon" />. Any one of the three targets
          determines that velocity when the noisy state and time are known.
        </p>
      </div>
      <PredictionTable />
      <div className="explorer interactive">
        <div className="explorer-visual">
          <Plot
            points={empty}
            label="A single training pair in intrinsic 2D coordinates"
            line={[sample.e, sample.x]}
            background={curve}
            markers={[
              { p: sample.x, label: "x", shape: "square", color: colors.x },
              {
                p: sample.e,
                label: "ε",
                shape: "cross",
                color: colors.epsilon,
              },
              { p: z, label: "zₜ", shape: "circle", color: "#253c52" },
            ]}
          />
          <div className="legend">
            <span>■ clean data</span>
            <span>× diffusion noise</span>
            <span>● noisy state</span>
          </div>
          <p className="small">
            A training-pair illustration. Learned generation follows an
            estimated field, rather than this fixed straight line.
          </p>
        </div>
        <div className="explorer-controls">
          <div className="control-title">
            <label htmlFor="interpolation-time">
              Move along the interpolation
            </label>
            <output htmlFor="interpolation-time">t = {t.toFixed(3)}</output>
          </div>
          <input
            id="interpolation-time"
            type="range"
            min=".001"
            max=".999"
            step=".001"
            value={t}
            onChange={(e) => setT(Number(e.target.value))}
          />
          <div className="range-ends">
            <span>Noise · 0</span>
            <span>Data · 1</span>
          </div>
          <div className="main-equation">
            <MathText value="z_t=tx+(1-t)\epsilon" />
          </div>
          <p className="control-label">
            Choose what the network directly predicts
          </p>
          <div
            className="target-tabs"
            role="group"
            aria-label="Direct prediction target"
          >
            {targets.map((k) => (
              <button
                key={k}
                aria-pressed={k === target}
                className={`target-${k}`}
                onClick={() => setTarget(k)}
              >
                <strong>{symbols[k]}</strong>
                <span>{names[k]}</span>
              </button>
            ))}
          </div>
          <div className={`conversion target-${target}`}>
            <div className="pipeline-labels">
              <span>Direct network output</span>
              <span>Sampling velocity</span>
            </div>
            <MathText value={conversions[target]} />
            <div className="pair-values">
              <span>
                Ideal target: ({direct.map((c) => c!.toFixed(2)).join(", ")})
              </span>
              <span>
                Recovered v: ({recovered.map((c) => c.toFixed(2)).join(", ")})
              </span>
            </div>
          </div>
          <div className="loss-identity">
            <span className="control-label">
              The same velocity error, expressed in this target
            </span>
            <MathText value={losses[target]} />
          </div>
          <div className="resample">
            <button
              className="secondary"
              onClick={() => setSample(samplePair())}
            >
              New data–noise pair
            </button>
            <span>Changing the target preserves the pair.</span>
          </div>
        </div>
      </div>
      <div className="reading after">
        <h3>Equivalent formulas do not imply equivalent learning.</h3>
        <p>
          Each network directly outputs a different quantity. We convert its
          output to velocity and train every model with the same velocity MSE.
          The conversion changes how direct prediction errors enter that loss.
        </p>
        <div className="shared-loss">
          <MathText value="\mathcal L_v=\mathbb E\!\left[\frac{1}{D}\|\widehat v_\theta(z_t,t)-(x-\epsilon)\|_2^2\right]" />
        </div>
        <p className="small">
          A trained model estimates a conditional mean; it cannot recover the
          hidden target of every individual pair. Here v denotes linear-flow
          velocity. Exact conversions are used for .001 ≤ t ≤ .999, with no
          denominator clipping.
        </p>
      </div>
    </section>
  );
}
