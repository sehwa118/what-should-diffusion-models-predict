/** Optional real-browser QA. Dependencies live outside the application runtime.
 * PLAYWRIGHT_MODULE=/path/to/playwright AXE_MODULE=/path/to/@axe-core/playwright
 * node web/tests/browser-check.mjs http://127.0.0.1:4173/repository/
 */
import { createRequire } from "node:module";
import { mkdirSync, writeFileSync, readFileSync } from "node:fs";
import assert from "node:assert/strict";
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const AxeBuilder = require(
  process.env.AXE_MODULE || "@axe-core/playwright",
).default;
const url =
  process.argv[2] ||
  "http://127.0.0.1:4173/Mathematical-Principles-of-Diffusion-Models/";
const out = process.env.WEB_QA_OUTPUT || "artifacts/web-verification";
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({
  headless: true,
  args: ["--no-sandbox"],
});
const context = await browser.newContext({
  viewport: { width: 1440, height: 1000 },
  deviceScaleFactor: 1,
});
const page = await context.newPage();
const errors = [],
  binaryRequests = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("request", (r) => {
  if (r.url().endsWith(".bin")) binaryRequests.push(r.url());
});
const catalog = JSON.parse(
  readFileSync(new URL("../public/data/catalog.json", import.meta.url), "utf8"),
);
const fmt = (v) =>
  v === 0
    ? "0"
    : Math.abs(v) >= 1000 || Math.abs(v) < 0.001
      ? v.toExponential(2)
      : v.toPrecision(3);
const checkNoOverflow = async () =>
  assert.equal(
    await page.evaluate(
      () => document.documentElement.scrollWidth > innerWidth,
    ),
    false,
    "page horizontal overflow",
  );
const snap = async (name) => {
  await page.screenshot({ path: `${out}/${name}.png` });
};
try {
  await page.goto(url);
  await page.locator(".sample-panel").first().waitFor();
  assert.ok(
    await page.evaluate(() =>
      Boolean(
        document
          .querySelector("#manifold")
          .compareDocumentPosition(document.querySelector("#representations")) &
        Node.DOCUMENT_POSITION_FOLLOWING,
      ),
    ),
    "motivation precedes relationships",
  );
  assert.equal(
    await page.locator(".hero-link").getAttribute("href"),
    "#manifold",
  );
  assert.deepEqual(
    await page
      .locator("nav a")
      .evaluateAll((links) => links.map((a) => a.getAttribute("href"))),
    ["#manifold", "#representations", "#generation", "#results"],
  );
  await page.locator(".paper-manifold-figure img").scrollIntoViewIfNeeded();
  await page.waitForFunction(() => {
    const image = document.querySelector(".paper-manifold-figure img");
    return (
      image.complete &&
      image.naturalWidth === 1134 &&
      image.naturalHeight === 834
    );
  });
  assert.equal(
    await page
      .locator(
        '.paper-manifold-figure a[href="https://creativecommons.org/licenses/by/4.0/"]',
      )
      .count(),
    1,
  );
  await page
    .locator(".paper-manifold")
    .screenshot({ path: `${out}/desktop-paper-figure.png` });
  await page.locator(".spiral-connection summary").focus();
  await page.keyboard.press("Enter");
  assert.equal(
    await page.locator(".spiral-connection").getAttribute("open"),
    "",
  );
  const disclosureAxe = await new AxeBuilder({ page })
    .include("#manifold")
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  assert.deepEqual(disclosureAxe.violations, []);
  await page.keyboard.press("Enter");
  assert.equal(
    await page.locator(".spiral-connection").getAttribute("open"),
    null,
  );
  await page.locator("#main").scrollIntoViewIfNeeded();

  assert.equal(
    binaryRequests.length,
    0,
    "trajectories must not load on first visit",
  );
  assert.equal(await page.locator(".katex-error").count(), 0);
  const annotations = await page
    .locator('annotation[encoding="application/x-tex"]')
    .allTextContents();
  assert.ok(
    annotations.every((s) => !s.includes("\\\\")),
    "Unexpected KaTeX line-break escape",
  );
  assert.ok(annotations.includes("z_t=tx+(1-t)\\epsilon"));
  await checkNoOverflow();
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: "instant" }));
  await snap("desktop-top");
  await page.locator("#representations").scrollIntoViewIfNeeded();
  await snap("desktop-relationships");
  assert.equal(await page.locator(".prediction-overview tbody tr").count(), 4);
  assert.equal(await page.locator(".prediction-overview td").count(), 12);
  assert.equal(
    await page
      .locator(".prediction-scroll")
      .evaluate((el) => el.scrollWidth > el.clientWidth),
    false,
    "all three columns fit on desktop",
  );
  assert.ok(
    (await page.locator(".prediction-overview").boundingBox()).height < 900,
  );
  await page.locator(".prediction-overview").scrollIntoViewIfNeeded();
  await snap("desktop-prediction-table");
  await page.locator("#manifold").scrollIntoViewIfNeeded();
  await snap("desktop-manifold");
  await page.locator(".experiment-setup").scrollIntoViewIfNeeded();
  await snap("desktop-experiment-setup");
  assert.equal(await page.locator(".setup-steps li").count(), 3);

  for (const name of ["Noise", "Velocity", "Clean data"]) {
    await page
      .getByRole("group", { name: "Direct prediction target" })
      .getByRole("button", { name: new RegExp(name) })
      .click();
    assert.equal(
      await page
        .getByRole("group", { name: "Direct prediction target" })
        .getByRole("button", { pressed: true })
        .count(),
      1,
    );
  }
  for (const name of ["Noise", "Velocity", "Clean data"]) {
    await page
      .getByRole("group", { name: "Direct prediction target" })
      .getByRole("button", { name: new RegExp(name) })
      .click();
    const audit = await new AxeBuilder({ page })
      .include(".explorer")
      .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
      .analyze();
    assert.deepEqual(audit.violations, [], `Target accessibility: ${name}`);
  }
  await page.locator("#interpolation-time").focus();
  await page.keyboard.press("End");
  assert.match(await page.locator("output").innerText(), /.999/);
  await page.keyboard.press("Home");
  assert.match(await page.locator("output").innerText(), /.001/);
  await page.getByRole("button", { name: "New data–noise pair" }).click();
  let conditions = 0;
  for (const [D, width] of [
    [2, 256],
    [8, 256],
    [16, 256],
    [512, 256],
    [512, 1024],
  ])
    for (const seed of [0, 1, 2]) {
      await page
        .getByRole("group", { name: "Observation dimension", exact: true })
        .getByRole("button", { name: String(D), exact: true })
        .click();
      await page.locator("#width").selectOption(String(width));
      await page.locator("#seed").selectOption(String(seed));
      const records = ["x", "epsilon", "v"].map((target) =>
        catalog.runs.find(
          (r) =>
            r.D === D &&
            r.width === width &&
            r.seed === seed &&
            r.target === target,
        ),
      );
      await page.waitForFunction(
        (expected) =>
          document.querySelector(
            ".sample-panel.target-x .endpoint-metrics strong",
          )?.textContent === expected,
        fmt(records[0].metrics.sliced_wasserstein_2d),
      );
      for (const r of records)
        assert.equal(
          await page
            .locator(`.sample-panel.target-${r.target} .panel-metric strong`)
            .innerText(),
          fmt(r.metrics.off_subspace_rms),
        );
      await page.getByRole("button", { name: "Start", exact: true }).click();
      await page.waitForFunction(
        () => !document.querySelector("#generation-time").disabled,
      );
      await page.locator("#generation-time").focus();
      await page.keyboard.press("End");
      await page.waitForFunction(
        () =>
          document.querySelector(".frame-count")?.textContent === "101 / 101",
      );
      for (const r of records)
        assert.equal(
          await page
            .locator(`.sample-panel.target-${r.target} .panel-metric strong`)
            .innerText(),
          fmt(r.metrics.off_subspace_rms),
        );
      if (D === 512 && width === 256 && seed === 0) {
        assert.match(
          await page.locator(".target-epsilon .endpoint-metrics").innerText(),
          /100%/,
        );
        assert.match(
          await page
            .locator(".sample-panel.target-epsilon figcaption")
            .innerText(),
          /1,000 \/ 1,000 outside axes/,
        );
        await page.locator(".generation-workbench").scrollIntoViewIfNeeded();
        await snap("desktop-D512");
      }
      conditions++;
    }
  assert.equal(conditions, 15);
  assert.equal(binaryRequests.length, 45);
  await page
    .getByRole("button", { name: "Play generation", exact: true })
    .click();
  await page.getByRole("button", { name: "Pause", exact: true }).waitFor();
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await page.locator("#generation-time").focus();
  await page.keyboard.press("End");
  // D changes reset an unsupported capacity selection.
  await page
    .getByRole("group", { name: "Observation dimension", exact: true })
    .getByRole("button", { name: "8", exact: true })
    .click();
  assert.equal(await page.locator("#width").inputValue(), "256");
  for (const metric of [
    "off_subspace_rms",
    "curve_distance_mean",
    "diverged_fraction",
    "sliced_wasserstein_2d",
  ])
    await page.locator("#result-metric").selectOption(metric);
  await page.locator("#table-width").selectOption("1024");
  assert.match(
    await page.locator(".results-workbench caption").innerText(),
    /1,024|1024/,
  );
  await page.locator("#table-dimension").selectOption("2");
  assert.equal(await page.locator("#table-width").inputValue(), "256");
  await page.locator("#results").scrollIntoViewIfNeeded();
  await snap("desktop-results");
  const axe = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  writeFileSync(
    `${out}/accessibility.json`,
    JSON.stringify(axe.violations, null, 2),
  );
  let mobileAxe;
  for (const width of [375, 768, 1024, 1920]) {
    await page.setViewportSize({ width, height: 900 });
    await checkNoOverflow();
    if (width === 375) {
      await page.goto(url);
      await page.locator(".sample-panel").first().waitFor();
      await snap("mobile-top");
      await page.locator("#representations").scrollIntoViewIfNeeded();
      await snap("mobile-relationships");
      await page.locator(".generation-workbench").scrollIntoViewIfNeeded();
      await snap("mobile-generation");
      await page.locator(".prediction-scroll").focus();
      await page.keyboard.press("ArrowRight");
      await page.waitForFunction(
        () => document.querySelector(".prediction-scroll").scrollLeft > 0,
      );
      await page.locator(".prediction-overview").scrollIntoViewIfNeeded();
      await snap("mobile-prediction-table");
      await page.locator("#manifold").scrollIntoViewIfNeeded();
      await snap("mobile-manifold");
      await page
        .locator(".paper-manifold")
        .screenshot({ path: `${out}/mobile-paper-figure.png` });
      await page.locator(".experiment-setup").scrollIntoViewIfNeeded();
      await snap("mobile-experiment-setup");

      for (const name of ["Noise", "Velocity", "Clean data"]) {
        await page
          .getByRole("group", { name: "Direct prediction target" })
          .getByRole("button", { name: new RegExp(name) })
          .click();
        const audit = await new AxeBuilder({ page })
          .include(".explorer")
          .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
          .analyze();
        assert.deepEqual(
          audit.violations,
          [],
          `Mobile target accessibility: ${name}`,
        );
      }
      await page.locator(".metric-chart").focus();
      await page.keyboard.press("ArrowRight");
      await page.waitForFunction(
        () => document.querySelector(".metric-chart").scrollLeft > 0,
      );
      mobileAxe = await new AxeBuilder({ page })
        .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
        .analyze();
    }
  }

  // Simulate slow aborted loads while selecting a new seed/dimension.
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.route("**/data/uniform-*.json", async (route) => {
    await new Promise((r) => setTimeout(r, 150));
    try {
      await route.continue();
    } catch {}
  });
  await page.locator("#seed").selectOption("1");
  await page.locator("#seed").selectOption("2");
  await page
    .getByRole("group", { name: "Observation dimension", exact: true })
    .getByRole("button", { name: "512", exact: true })
    .click();
  await page.locator("#seed").selectOption("0");
  const expected = catalog.runs.find(
    (r) => r.D === 512 && r.width === 256 && r.seed === 0 && r.target === "x",
  );
  await page.waitForFunction(
    (expected) =>
      document.querySelector(".sample-panel.target-x .endpoint-metrics strong")
        ?.textContent === expected,
    fmt(expected.metrics.sliced_wasserstein_2d),
  );
  assert.ok(
    (
      await page.locator(".sample-panel.target-x figcaption").innerText()
    ).includes("seed 0"),
  );
  await page.unrouteAll({ behavior: "wait" });
  // Loading failure is actionable and the retry recovers the complete article.
  const failure = await context.newPage();
  await failure.route("**/data/catalog.json", (r) =>
    r.fulfill({ status: 503, body: "Unavailable" }),
  );
  await failure.goto(url);
  await failure.getByRole("alert").waitFor();
  await failure.unrouteAll();
  await failure.getByRole("button", { name: "Retry loading results" }).click();
  await failure.locator(".sample-panel").first().waitFor();
  await failure.route("**/uniform-main-D2-w256-x-s0.json", (r) =>
    r.fulfill({ status: 503, body: "Unavailable" }),
  );
  await failure.reload();
  await failure.getByRole("alert").waitFor();
  await failure.unrouteAll();
  await failure.getByRole("button", { name: "Retry comparison" }).click();
  await failure.locator(".sample-panel").first().waitFor();
  await failure.route("**/*.bin", (r) =>
    r.fulfill({ status: 503, body: "Unavailable" }),
  );
  await failure.getByRole("button", { name: "Start", exact: true }).click();
  await failure.getByRole("alert").waitFor();
  await failure.unrouteAll();
  await failure.getByRole("button", { name: "Retry comparison" }).click();
  await failure.locator(".sample-panel").first().waitFor();
  await failure.getByRole("button", { name: "Start", exact: true }).click();
  await failure.waitForFunction(
    () => !document.querySelector("#generation-time").disabled,
  );
  await failure.close();
  assert.deepEqual(errors, []);
  assert.deepEqual(
    axe.violations,
    [],
    `Accessibility violations: ${axe.violations.map((v) => v.id)}`,
  );
  assert.deepEqual(mobileAxe.violations, []);
  const result = {
    status: "passed",
    conditions,
    models: 45,
    initial_binary_requests: 0,
    trajectory_downloads: 45,
    viewports: [375, 768, 1024, 1440, 1920],
    subpath: new URL(url).pathname,
    page_errors: errors,
    accessibility_violations: axe.violations.length,
    checks: [
      "formulas",
      "keyboard",
      "all endpoints",
      "all trajectories",
      "play/pause/seek",
      "capacity reset",
      "all metrics",
      "race cancellation",
      "failure/retry",
      "responsive overflow",
      "accessibility",
    ],
  };
  writeFileSync(`${out}/browser-check.json`, JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result));
} finally {
  await browser.close();
}
