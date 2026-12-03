import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "katex/dist/katex.min.css";
import "./style.css";
import { Explorer } from "./Explorer";
import { Manifold } from "./Manifold";
import { Generation } from "./Generation";
import { Results } from "./Results";
import { MathText, Status } from "./components";
import {
  parseCatalog,
  parseManifest,
  type Catalog,
  type RunEntry,
} from "./data";
import { spiralPoint } from "./math";
const base = import.meta.env.BASE_URL;
const repo =
  "https://github.com/sehwa118/what-should-diffusion-models-predict";
function HeroDrawing() {
  const path = Array.from({ length: 501 }, (_, i) => {
    const p = spiralPoint((i / 500) * 4 * Math.PI);
    return `${i ? "L" : "M"}${200 + p[0]! * 66},${194 - p[1]! * 66}`;
  }).join(" ");
  return (
    <div className="hero-art" aria-hidden="true">
      <svg viewBox="0 0 400 420">
        <defs>
          <pattern
            id="dots"
            x="0"
            y="0"
            width="22"
            height="22"
            patternUnits="userSpaceOnUse"
          >
            <circle cx="1" cy="1" r="1" fill="#d4dfe5" />
          </pattern>
        </defs>
        <rect x="0" y="0" width="400" height="380" fill="url(#dots)" />
        <path d={path} fill="none" stroke="#087e80" strokeWidth="3" />
        <circle
          cx="200"
          cy="194"
          r="133"
          fill="none"
          stroke="#7051b8"
          strokeDasharray="3 7"
          opacity=".25"
        />
        <text x="200" y="405" textAnchor="middle">
          One spiral. Four observation dimensions.
        </text>
      </svg>
      <span className="art-symbol art-x">x</span>
      <span className="art-symbol art-e">ε</span>
      <span className="art-symbol art-v">v</span>
    </div>
  );
}
function App() {
  const [entries, setEntries] = useState<RunEntry[]>([]),
    [catalog, setCatalog] = useState<Catalog | null>(null),
    [error, setError] = useState(""),
    [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    Promise.all(
      ["manifest.json", "catalog.json"].map(async (name) => {
        const r = await fetch(`${base}data/${name}`, {
          signal: controller.signal,
        });
        if (!r.ok)
          throw Error(`Experiment data could not be loaded (${r.status}).`);
        return r.json();
      }),
    )
      .then(([m, c]) => {
        const entries = parseManifest(m);
        if (entries.length !== 45)
          throw Error("The complete 45-model manifest is required.");
        const catalog = parseCatalog(c);
        if (
          entries.some(
            (e) =>
              !catalog.runs.some(
                (r) =>
                  r.run_id === e.run_id &&
                  r.D === e.D &&
                  r.width === e.width &&
                  r.target === e.target &&
                  r.seed === e.seed,
              ),
          )
        )
          throw Error("Catalog and manifest disagree.");
        setEntries(entries);
        setCatalog(catalog);
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, [retry]);
  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header>
        <a className="brand" href="#main">
          <span className="brand-mark">∿</span> Diffusion, in perspective
        </a>
        <nav aria-label="Main navigation">
          <a href="#manifold">Motivation</a>
          <a href="#representations">Relationships</a>
          <a href="#generation">Generation</a>
          <a href="#results">Results</a>
        </nav>
      </header>
      <main id="main">
        <div className="hero">
          <div>
            <p className="eyebrow">An interactive study</p>
            <h1>
              What should
              <br />
              diffusion models
              <br />
              <em>predict?</em>
            </h1>
            <p className="hero-author">
              <strong>Sehwa Lim</strong>
              <br />
              Department of Electrical and Computer Engineering
              <br />
              Seoul National University
            </p>
            <p className="intro">
              Clean data, noise, or velocity.
              <br />
              The same process, three different learning problems.
            </p>
            <div className="hero-equation">
              <MathText value="z_t=tx+(1-t)\epsilon" />
              <span>Noise at t = 0 · data at t = 1</span>
            </div>
            <a className="primary hero-link" href="#manifold">
              Start with the intuition
            </a>
          </div>
          <HeroDrawing />
        </div>
        <Manifold />
        <Explorer />
        {error ? (
          <Status error>
            {error}{" "}
            <button
              className="secondary"
              onClick={() => setRetry((n) => n + 1)}
            >
              Retry loading results
            </button>
          </Status>
        ) : (
          <>
            <Generation entries={entries} />
            {catalog ? (
              <Results catalog={catalog} />
            ) : (
              <Status>Loading all-seed summaries…</Status>
            )}
          </>
        )}
        <section className="closing">
          <div className="reading">
            <p className="eyebrow">What to take away</p>
            <h2>
              The prediction target
              <br />
              is part of the model.
            </h2>
            <p>
              Algebraic equivalence gives us a common velocity field and loss.
              It does not give a finite network the same learning problem. In
              these experiments, the target, observation dimension, and
              available capacity all matter.
            </p>
            <p>
              Compare the projected distribution, its geometry, and the error
              outside the data subspace. Three seeds support these observations
              for this recipe—not a universal winner.
            </p>
            <h3>Why a self-contained design matters</h3>
            <p>
              By predicting clean data directly, the paper’s JiT model works on
              raw pixels without a separately pretrained latent tokenizer or
              auxiliary losses. Reducing these domain-specific dependencies could
              make diffusion easier to apply to high-dimensional scientific data,
              where suitable tokenizers are difficult to build. This is a future
              research direction, not a result established by our spiral study.
              See the{" "}
              <a href="https://arxiv.org/html/2511.13720v2#S6">
                paper’s Discussion and Conclusion
              </a>
              .
            </p>
          </div>
          <div className="source-line">
            <p>
              Figure 2–inspired thin spiral, motivated by{" "}
              <a href="https://arxiv.org/abs/2511.13720">
                <em>Back to Basics: Let Denoising Generative Models Denoise</em>
              </a>
              . The generator and toy settings are our implementation choices.
            </p>
            <div className="source-links">
              <a href={repo}>Source &amp; reproduction</a>
            </div>
          </div>
        </section>
      </main>
      <footer>
        <div>
          <strong>Sehwa Lim</strong>
          <br />
          Department of Electrical and Computer Engineering
          <br />
          Seoul National University
        </div>
        <span>Mathematical Principles of Diffusion Models</span>
      </footer>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
