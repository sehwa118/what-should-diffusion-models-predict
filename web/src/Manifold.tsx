import { MathText } from "./components";
import { spiralPoint } from "./math";

function ManifoldDrawing() {
  const project = (u: number, w: number) => [
    300 + 58 * u + 26 * w,
    245 - 30 * w,
  ];
  const path = Array.from({ length: 501 }, (_, i) => {
    const p = spiralPoint((i / 500) * 4 * Math.PI),
      q = project(p[0]!, p[1]!);
    return `${i ? "L" : "M"}${q[0]},${q[1]}`;
  }).join(" ");
  const p = spiralPoint(3.65 * Math.PI),
    clean = project(p[0]!, p[1]!);
  const plane = [
    [-2.7, -2.7],
    [2.7, -2.7],
    [2.7, 2.7],
    [-2.7, 2.7],
  ]
    .map(([u, w]) => project(u, w).join(","))
    .join(" ");
  return (
    <figure className="manifold-drawing">
      <svg
        viewBox="0 0 620 390"
        role="img"
        aria-label="Schematic: a clean spiral lies in a two-dimensional plane. The clean x vector lies within that plane; a noise vector epsilon leaves it. The velocity vector x minus epsilon points from the noise endpoint to the clean point and also has an out-of-plane component."
      >
        <defs>
          <marker
            id="manifold-x-arrow"
            markerWidth="8"
            markerHeight="8"
            refX="7"
            refY="4"
            orient="auto"
          >
            <path d="M0 0L8 4L0 8Z" fill="#087e80" />
          </marker>
          <marker
            id="manifold-e-arrow"
            markerWidth="8"
            markerHeight="8"
            refX="7"
            refY="4"
            orient="auto"
          >
            <path d="M0 0L8 4L0 8Z" fill="#bd4e28" />
          </marker>
          <marker
            id="manifold-v-arrow"
            markerWidth="8"
            markerHeight="8"
            refX="7"
            refY="4"
            orient="auto"
          >
            <path d="M0 0L8 4L0 8Z" fill="#7051b8" />
          </marker>
        </defs>
        <polygon points={plane} fill="#edf7f6" stroke="#b4d6d4" />
        {[-2, -1, 0, 1, 2].map((w) => {
          const a = project(-2.7, w),
            b = project(2.7, w);
          return (
            <line
              key={w}
              x1={a[0]}
              y1={a[1]}
              x2={b[0]}
              y2={b[1]}
              stroke="#d5e7e5"
            />
          );
        })}
        <path d={path} fill="none" stroke="#087e80" strokeWidth="3" />
        <line
          x1="384"
          y1="215"
          x2="384"
          y2="73"
          stroke="#7e8e9b"
          strokeDasharray="4 5"
        />
        <circle cx="384" cy="215" r="3" fill="#7e8e9b" />
        <line
          x1="300"
          y1="245"
          x2="384"
          y2="73"
          stroke="#bd4e28"
          strokeWidth="2.3"
          markerEnd="url(#manifold-e-arrow)"
        />
        <line
          x1="300"
          y1="245"
          x2={clean[0]}
          y2={clean[1]}
          stroke="#087e80"
          strokeWidth="2.3"
          markerEnd="url(#manifold-x-arrow)"
        />
        <line
          x1="384"
          y1="73"
          x2={clean[0]}
          y2={clean[1]}
          stroke="#7051b8"
          strokeWidth="2.3"
          strokeDasharray="7 4"
          markerEnd="url(#manifold-v-arrow)"
        />
        <circle cx="300" cy="245" r="4" fill="#22394c" />
        <circle cx={clean[0]} cy={clean[1]} r="5" fill="#087e80" />
        <text x="285" y="268">
          0
        </text>
        <text x="392" y="59" className="diagram-e">
          ε · noise
        </text>
        <text
          x={clean[0] - 12}
          y={clean[1] + 26}
          textAnchor="end"
          className="diagram-x"
        >
          x · clean data
        </text>
        <text x="441" y="170" className="diagram-v">
          v = x − ε
        </text>
        <text x="81" y="354" className="diagram-plane">
          2D signal plane inside a larger space
        </text>
      </svg>
      <p className="mobile-plane-label small">
        2D signal plane inside a larger space.
      </p>
      <figcaption className="small">
        A schematic 3D view of the toy geometry, showing one data–noise pair.
        These arrows are target vectors, not learned predictions or generation
        paths.
      </figcaption>
    </figure>
  );
}
function PaperFigure() {
  const source = `${import.meta.env.BASE_URL}images/back-to-basics-figure-1.png`;
  return (
    <figure className="paper-manifold-figure">
      <a
        href={source}
        target="_blank"
        rel="noreferrer"
        aria-label="Open the paper’s Figure 1 at full resolution"
      >
        <img
          src={source}
          width={1134}
          height={834}
          loading="lazy"
          decoding="async"
          alt="Figure 1 from Back to Basics: a noisy bird-image input branches into x-prediction, illustrated by a clean bird on a curved image manifold, and v-prediction, illustrated by a noise-containing bird image off the manifold. A dashed segment is labeled epsilon."
        />
      </a>
      <figcaption className="small">
        From <a href="https://arxiv.org/html/2511.13720v2#S1.F1">Figure 1</a> of{" "}
        <em>Back to Basics: Let Denoising Generative Models Denoise</em>,
        Tianhong Li and Kaiming He,{" "}
        <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.
        Figure region rendered from the paper’s PDF, with original labels and
        photographs retained. Select the image for full resolution.
      </figcaption>
    </figure>
  );
}
export function Manifold() {
  return (
    <section id="manifold">
      <div className="reading">
        <p className="eyebrow">The manifold assumption</p>
        <h2>
          Many coordinates.
          <br />A smaller set of possibilities.
        </h2>
        <p>
          The <strong>manifold assumption</strong> says that natural data
          concentrate near a structure with far fewer degrees of freedom than
          their observation space. An image may have millions of pixel values,
          while plausible images occupy only a small part of that space. This is
          a modeling assumption, not a universal theorem.
        </p>
        <p>
          <a href="https://arxiv.org/html/2511.13720v2#S1">
            The paper’s intuition
          </a>
          : a network predicting clean data can focus on the signal structure.
          Predicting ε or <MathText value="v=x-\epsilon" /> also requires
          representing noise directions outside it. A limited hidden width can
          make that distinction matter.
        </p>
      </div>
      <div className="manifold-explanation paper-manifold">
        <PaperFigure />
        <div className="manifold-copy">
          <h3>Picture the space of possible images.</h3>
          <p>
            Each image is one point in pixel space. The curved surface sketches
            where natural images concentrate; it is not a literal surface inside
            the bird photograph.
          </p>
          <h3>Now look at the direct output.</h3>
          <p>
            The clean bird illustrates x. The noisy input and noise-containing v
            occupy different points in that large space. Both ε and v include
            noise components beyond the clean-data structure.
          </p>
          <p className="small">
            The arrows illustrate the network’s prediction tasks, not ODE
            sampling paths. This motivates a capacity question, rather than
            proving that x-prediction always wins. Next, we compare the three
            targets algebraically and test them on a controlled spiral.
          </p>
        </div>
      </div>
      <details className="spiral-connection">
        <summary>Connect the image intuition to our spiral experiment</summary>
        <div className="manifold-explanation">
          <ManifoldDrawing />
          <div className="manifold-copy">
            <h3>A spiral makes the idea visible.</h3>
            <p>
              Our data concentrate near a curve in a 2D plane. We place that
              same plane in larger observation spaces. Clean x stays in the
              plane; Gaussian noise extends beyond it when D &gt; 2. Velocity
              contains those extra directions too.
            </p>
            <h3>What must the network retain?</h3>
            <p>
              For clean-data prediction, the useful output structure fits inside
              that plane. Noise and velocity targets carry additional
              components. This motivates testing the target at fixed width, then
              increasing capacity.
            </p>
            <p className="small">
              The spiral has a small 2D thickness, so it is not an exact 1D
              manifold. Also, the conditional mean of clean data need not lie on
              the spiral curve. The intuition motivates the comparison; it does
              not guarantee a winning target.
            </p>
          </div>
        </div>
      </details>
    </section>
  );
}
