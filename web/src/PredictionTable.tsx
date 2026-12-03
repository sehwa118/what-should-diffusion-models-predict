import { MathText } from "./components";
import { symbols, targets } from "./math";
import type { Target } from "./data";

const columns: Record<
  Target,
  { target: string; output: string; velocity: string; loss: string }
> = {
  x: {
    target: "x",
    output: "f_\\theta^{(x)}=\\widehat x",
    velocity: "\\widehat v=(\\widehat x-z_t)/(1-t)",
    loss: "\\frac{\\|\\widehat x-x\\|_2^2}{D(1-t)^2}",
  },
  epsilon: {
    target: "\\epsilon",
    output: "f_\\theta^{(\\epsilon)}=\\widehat\\epsilon",
    velocity: "\\widehat v=(z_t-\\widehat\\epsilon)/t",
    loss: "\\frac{\\|\\widehat\\epsilon-\\epsilon\\|_2^2}{Dt^2}",
  },
  v: {
    target: "v=x-\\epsilon",
    output: "f_\\theta^{(v)}=\\widehat v",
    velocity: "\\widehat v=f_\\theta^{(v)}",
    loss: "\\frac{\\|\\widehat v-v\\|_2^2}{D}",
  },
};

export function PredictionTable() {
  return (
    <div className="prediction-overview">
      <p className="small table-scroll-hint">
        Scroll horizontally to compare x, ε and v.
      </p>
      <div
        className="table-scroll prediction-scroll"
        tabIndex={0}
        role="region"
        aria-label="All three prediction parameterizations, horizontally scrollable"
      >
        <table>
          <caption>Three direct outputs, one common velocity loss</caption>
          <thead>
            <tr>
              <th scope="col">What changes?</th>
              {targets.map((t) => (
                <th key={t} scope="col" className={`target-${t}`}>
                  {symbols[t]}-prediction
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Supervised target</th>
              {targets.map((t) => (
                <td key={t}>
                  <MathText value={columns[t].target} />
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row">Direct network output</th>
              {targets.map((t) => (
                <td key={t}>
                  <MathText value={columns[t].output} />
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row">Velocity used by the ODE</th>
              {targets.map((t) => (
                <td key={t}>
                  <MathText value={columns[t].velocity} />
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row">
                Same per-pair loss <MathText value="\ell_v" />
              </th>
              {targets.map((t) => (
                <td key={t}>
                  <MathText value={`\\displaystyle ${columns[t].loss}`} />
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      <p className="small">
        Every column uses{" "}
        <MathText value="\ell_v=D^{-1}\|\widehat v-(x-\epsilon)\|_2^2" />;
        training averages it over pairs and times. The x and ε columns are
        weighted target errors, not plain unweighted target MSEs. Each column is
        a separately trained network with the same architecture and input (zₜ,
        t).
      </p>
      <p className="small table-source">
        Our three common-v-loss choices, using the conversion identities in{" "}
        <a href="https://arxiv.org/html/2511.13720v2#S3.SS2">
          the paper’s §3.2 and Table 1
        </a>
        . All expressions apply inside .001 ≤ t ≤ .999. Explore a single column
        below.
      </p>
    </div>
  );
}
