import { MathText } from "./components";
export function ExperimentSetup() {
  return (
    <div className="experiment-setup">
      <div className="paper-connection">
        <p className="eyebrow">From the paper to this experiment</p>
        <p>
          In{" "}
          <a href="https://arxiv.org/html/2511.13720v2#S3.SS3">
            §3.3 and Figure 2
          </a>
          , Li and He hide 2D data in a larger space using a fixed random
          embedding, then compare three prediction targets at fixed MLP width.
          We follow that design to ask how the direct output interacts with
          dimension and capacity.
        </p>
      </div>
      <h3>How we ran the spiral comparison</h3>
      <ol className="setup-steps">
        <li>
          <h4>Embed one thin spiral</h4>
          <p>
            Sample a two-turn spiral with small 2D Gaussian thickness; center
            and scale it once. For each D ∈ {"{2, 8, 16, 512}"}, use a fixed
            random matrix with orthonormal columns:
          </p>
          <div className="setup-equation">
            <MathText value="x=P_Du,\quad P_D^\top P_D=I_2" />
          </div>
          <p>
            The model receives neither u nor <MathText value="P_D" />. The
            spiral distribution and embedding stay fixed across targets and
            seeds.
          </p>
        </li>
        <li>
          <h4>Change only the direct target</h4>
          <p>
            Train separate five-linear-layer ReLU MLPs of width 256 to predict
            x, ε, or v, all through the common v-loss. Inputs are the
            D-dimensional noisy state and a time embedding, with no input
            bypass.
          </p>
          <p>
            Use <MathText value="t\sim\mathcal U[.001,.999]" />, Adam (learning
            rate .0005), batch 1,024, and 50,000 steps. Match initialization and
            data/noise/time streams across targets within each D/width/seed.
          </p>
        </li>
        <li>
          <h4>Generate in D dimensions</h4>
          <p>
            Start all three models from the same Gaussian noise within each
            comparison. Integrate the converted velocity field with 800 Heun
            steps from .001 to .999.
          </p>
          <p>
            Evaluate all 10,000 final states in full D, and show their 2D
            projections <MathText value="P_D^\top z_t" />. Run seeds 0, 1, 2; at
            D = 512, repeat with width 1,024 as a capacity control: 45 models in
            total.
          </p>
        </li>
      </ol>
      <p className="small setup-qualification">
        <strong>Our implementation choices:</strong> the exact spiral generator,
        uniform training times, optimizer, training budget, extra seeds,
        capacity control and numerical solver are this project’s settings, not a
        claim to reproduce every setting in the paper. The clean signal energy
        stays fixed while Gaussian noise energy grows with D; increasing D
        changes the full-space signal-to-noise ratio too.
      </p>
    </div>
  );
}
