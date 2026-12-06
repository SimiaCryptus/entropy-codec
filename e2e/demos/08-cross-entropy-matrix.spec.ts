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
  openMatrix:
    "At the end of every library build, ecdc evaluates every model against every domain corpus to produce a cross-entropy JSON report in bits per byte.",
  inspectModel:
    "In the Model by Corpus heatmap, glowing cyan cells mark each model's in-domain training corpus. Clicking any row opens its full cross-corpus profile.",
  switchMetric:
    "Switching to Excess Bits displays the empirical KL-divergence gap above the best model on each corpus, making domain specialization immediately clear.",
  domainMatrix:
    "The Domain by Domain matrix aggregates across filtered models to reveal structural similarity between related languages, codebases, and telemetry formats.",
  leaderboard:
    "Finally, the Corpus Leaderboard ranks every model on any target domain by cross-entropy, showing compression ratio and direct Studio links.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "08-cross-entropy-matrix",
    title: "Episode 8 — Model Cross-Entropy Matrix",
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

test("Episode 8: Explore the Cross-Entropy Report Viewer (Matrix, Domain Heatmap, Leaderboard)", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 8",
    title: "Model Cross-Entropy Matrix",
    subtitle:
      "Inspect 2,158 cross-corpus evaluations H(Corpus, Model) across all 166 codecs and 13 domains.",
    commands: ["166 × 13 Matrix", "100% Domain ID", "KL Excess Bits", "Leaderboard"],
  });

  await page.goto(`${appUrl}/library/cross-entropy.html`);
  await expect(page.locator("#ce-badge")).toContainText("Matrix");
  await expect(page.locator("#ce-drop-overlay")).toBeHidden();
  await expect(page.locator("#ce-matrix-tbody tr").first()).toBeVisible();

  await narrator.speakDuring(page, NARRATION.openMatrix, async () => {
    await page.waitForTimeout(paced ? 400 : 100);
  });
  await demo.capture(
    page,
    "01-model-corpus-matrix",
    "Model × Corpus cross-entropy heatmap showing in-domain cells and summary KPIs.",
  );

  await narrator.speakDuring(page, NARRATION.inspectModel, async () => {
    await demoClick(page, page.locator("#ce-matrix-tbody tr").first(), paced, 400);
  });
  await expect(page.locator("#ce-inspector")).toBeVisible();
  await expect(page.locator("#ce-insp-bars .ce-bar-card")).toHaveCount(13);
  await demo.capture(
    page,
    "02-model-profile-inspector",
    "Per-model cross-corpus profile inspector showing bits/byte across all 13 domains.",
  );

  await narrator.speakDuring(page, NARRATION.switchMetric, async () => {
    await demoClick(page, page.locator("#ce-insp-close"), paced, 250);
    await demoSelect(page, page.locator("#ce-metric"), "excess", paced, 350);
    await demoSelect(page, page.locator("#ce-encoding"), "bpe-tokens", paced, 350);
  });
  await expect(page.locator("#ce-visible-count")).toContainText("Showing");
  await demo.capture(
    page,
    "03-excess-bits-bpe",
    "Excess Bits (Δ vs Best) heatmap filtered to BPE-token codecs.",
  );

  await narrator.speakDuring(page, NARRATION.domainMatrix, async () => {
    await demoClick(page, page.locator("#ce-reset"), paced, 300);
    await demoClick(page, page.locator('button[data-view="domain"]'), paced, 400);
  });
  await expect(page.locator("#view-domain")).toBeVisible();
  await expect(page.locator("#ce-domain-tbody tr")).toHaveCount(13);
  await demo.capture(
    page,
    "04-domain-domain-matrix",
    "13 × 13 Domain × Domain aggregated cross-entropy heatmap showing strong diagonal separation.",
  );

  await narrator.speakDuring(page, NARRATION.leaderboard, async () => {
    await demoClick(page, page.locator('button[data-view="leaderboard"]'), paced, 400);
    await demoSelect(page, page.locator("#ce-lb-corpus"), "rust.rs", paced, 400);
  });
  await expect(page.locator("#view-leaderboard")).toBeVisible();
  await expect(page.locator("#ce-lb-tbody tr").first()).toBeVisible();
  await demo.capture(
    page,
    "05-corpus-leaderboard",
    "Corpus Leaderboard ranking all models on Rust source code by cross-entropy.",
  );

  await showOutroSplash(page, narrator);
});
