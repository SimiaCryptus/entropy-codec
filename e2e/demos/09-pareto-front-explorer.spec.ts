import { expect, test } from "@playwright/test";
import {
  demoClick,
  demoSelect,
  installDemoCursor,
  setupEpisode,
  showIntroSplash,
  showOutroSplash,
  type EpisodeContext,
} from "../fixtures/demoHarness";

const NARRATION = {
  openPareto:
    "The Model Pareto Front Explorer plots every codec for a chosen domain by compression ratio on the X axis, encode throughput on a log Y axis, and model size as point area.",
  inspectFrontier:
    "The dashed step curve marks the exact 2D Pareto frontier and shades the dominated region. Clicking any point reveals its full metrics and dominance relationships.",
  switchDomain:
    "Switching to Rust Source or JSON API Logs recalculates the frontier immediately, highlighting how BPE, range coding, and neural models trade speed for ratio.",
  configure3D:
    "Axes, scales, color groupings, and Pareto objectives are fully configurable. Switching to 3D Pareto mode with Bits per Byte versus Decode Throughput also rewards compact model size.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "09-pareto-front-explorer",
    title: "Episode 9 — Model Pareto Front Explorer",
    narrationLines: Object.values(NARRATION),
  });
});

test.beforeEach(({}, testInfo) => {
  ep?.demo.startSection(testInfo.title);
});

test.afterEach(async ({ page }, testInfo) => {
  const video = page.video();
  if (video) {
    rawVideoPath = await video.path();
  }
  passed = testInfo.status === "passed";
  ep?.demo.endSection(passed ? "passed" : "failed", testInfo.duration);
});

test.afterAll(async () => {
  await ep?.stopAll(passed, rawVideoPath);
});

test("Episode 9: Explore domain Pareto frontiers across compression, throughput, and model size", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 9",
    title: "Model Pareto Front Explorer",
    subtitle:
      "Visualize Compression × Throughput × Model Size trade-offs and inspect non-dominated codecs per domain.",
    commands: ["Compression × Speed", "Point Size = .ecdc", "2D / 3D Pareto", "Export SVG"],
  });

  await page.goto(`${appUrl}/library/pareto.html`);
  await expect(page.locator("#pf-badge")).toContainText("Models");
  await expect(page.locator("#pf-svg .pf-point").first()).toBeVisible();
  await expect(page.locator("#pf-svg .pf-frontier-line")).toBeVisible();
  await expect(page.locator("#pf-svg .pf-dominated-area")).toBeVisible();

  await narrator.speakDuring(page, NARRATION.openPareto, async () => {
    await page.waitForTimeout(paced ? 400 : 100);
  });
  await demo.capture(
    page,
    "01-english-pareto-default",
    "Default English Prose Pareto front: Compression Ratio (X) vs Encode Throughput MB/s (log Y), point size = .ecdc bytes.",
  );

  await narrator.speakDuring(page, NARRATION.inspectFrontier, async () => {
    await demoClick(page, page.locator("#pf-tbody tr").first(), paced, 400);
  });
  await expect(page.locator("#pf-inspector")).toBeVisible();
  await expect(page.locator("#pf-insp-dom")).toContainText("Pareto-Optimal");
  await demo.capture(
    page,
    "02-frontier-model-inspector",
    "Inspecting a Pareto-optimal codec with full metrics, dominated count, and Studio link.",
  );

  await narrator.speakDuring(page, NARRATION.switchDomain, async () => {
    await demoClick(page, page.locator("#pf-insp-close"), paced, 250);
    await demoSelect(page, page.locator("#pf-domain"), "rust.rs", paced, 400);
  });
  await expect(page.locator("#pf-chart-title")).toContainText("Rust Source");
  await demo.capture(
    page,
    "03-rust-pareto-front",
    "Rust Source Pareto front comparing Huffman, Range, BPE-512, and Neural codecs.",
  );

  await narrator.speakDuring(page, NARRATION.configure3D, async () => {
    await demoSelect(page, page.locator("#pf-domain"), "logs.jsonl", paced, 300);
    await demoSelect(page, page.locator("#pf-x-metric"), "bits_per_byte", paced, 300);
    await demoSelect(page, page.locator("#pf-y-metric"), "decode_mb_s", paced, 300);
    await demoSelect(page, page.locator("#pf-pareto-mode"), "3d", paced, 300);
    await demoSelect(page, page.locator("#pf-color-by"), "encoding", paced, 300);
  });
  await expect(page.locator("#pf-chart-title")).toContainText("JSON API Logs");
  await demo.capture(
    page,
    "04-json-3d-pareto-configured",
    "JSON API Logs 3D Pareto front (Bits/Byte × Decode MB/s × .ecdc Size), colored by encoding.",
  );

  await showOutroSplash(page, narrator);
});
