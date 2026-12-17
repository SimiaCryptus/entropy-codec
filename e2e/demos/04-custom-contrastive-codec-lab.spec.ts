import { expect, test } from "@playwright/test";
import {
  demoClick,
  demoFill,
  demoSelect,
  installDemoCursor,
  setupEpisode,
  showIntroSplash,
  showOutroSplash,
  type EpisodeContext,
} from "../fixtures/demoHarness";

const NARRATION = {
  intro:
    "Next, let's build a specialist custom codec directly from the Wikipedia hierarchy using the Custom Codec Lab.",
  seed:
    "Selecting a cluster in the entropy tree and clicking Seed from Tree Node loads its exemplars into our positive training basket, while Seed Sibling Node fills the contrastive negative basket.",
  train:
    "We configure our codec strategy, Markov order, and optional LZ77 sliding window, then compile both the positive and contrastive negative codecs inside WebAssembly in a fraction of a second.",
  scan:
    "Now the Streaming Article Benefit Scanner evaluates articles across the archive, surfacing every page that compresses better under our positive model than the negative model or archive codec.",
  activate:
    "Because the newly trained codec is synced to the Studio's Active Codec Pill, we can immediately download it as a portable ECDC file or open it directly in the Test Bench.",
} as const;

let ep: EpisodeContext;
let rawVideoPath: string | undefined;
let testPassed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "04-custom-contrastive-codec-lab",
    title: "Episode 4: Custom Contrastive Codec Lab",
    subtitle: "Seed Pos/Neg baskets from tree clusters, train custom WASM codecs, and stream-scan Wikipedia.",
    narrationLines: Object.values(NARRATION),
  });
});

test.afterEach(async ({ page }, testInfo) => {
  testPassed = testInfo.status === "passed";
  ep.demo.endSection(testPassed ? "passed" : "failed");
  rawVideoPath = await page.video()?.path();
});

test.afterAll(async () => {
  await ep?.stopAll(testPassed, rawVideoPath);
});

test("Episode 4: Seed baskets from tree nodes, train positive & negative codecs, and stream-scan Wikipedia", async ({
  page,
}) => {
  const { narrator, demo, appUrl } = ep;
  const paced = narrator.enabled;
  narrator.start();

  await showIntroSplash(page, narrator, {
    badge: "EPISODE 04 · CODEC LAB",
    title: "Custom Contrastive Codec Lab",
    subtitle: "Tree-seeded Pos/Neg baskets, LZ77 + Markov training in WASM, and contrastive benefit scanning.",
    commands: ["ecdc train corpus.txt -o specialist.ecdc --order 3 --strategy range --lz77"],
  });

  ep.demo.startSection(
    "Contrastive Custom Codec Training & Scanning",
    "Seed positive and negative baskets from tree clusters, train in WASM, and scan the archive.",
  );

  await page.goto(appUrl);
  await installDemoCursor(page, paced);
  await expect(page.locator("#tree-container .tree-row").first()).toBeVisible({ timeout: 15_000 });

  await narrator.say(page, NARRATION.intro);

  // Pick a non-root node, switch to Codec Lab, and seed Pos + Sibling Neg
  await narrator.speakDuring(page, NARRATION.seed, async () => {
    const rows = page.locator("#tree-container .tree-row");
    const count = await rows.count();
    await demoClick(page, rows.nth(Math.min(1, count - 1)), paced);
    await demoClick(page, "#nav-ws-lab", paced);
    await expect(page.locator("#cc-seed-node-pos")).toBeVisible();
    await demoClick(page, "#cc-seed-node-pos", paced);
    await demoClick(page, "#cc-seed-node-neg", paced);
    await expect(page.locator("#cc-basket-list li").first()).toBeVisible();
    await expect(page.locator("#cc-neg-basket-list li").first()).toBeVisible();
  });
  await demo.capture(page, "01-seeded-baskets", "Positive and Negative Wikipedia sample baskets seeded directly from sibling tree clusters.");

  // Configure and train Positive + Negative codecs
  await narrator.speakDuring(page, NARRATION.train, async () => {
    await demoFill(page, "#cc-name", "Wiki Specialist Codec", paced);
    await demoSelect(page, "#cc-strategy", "range", paced);
    await demoSelect(page, "#cc-order", "3", paced);
    await demoClick(page, "#cc-train-btn", paced);
    await expect(page.locator("#cc-status-pill")).toContainText("Active", { timeout: 20_000 });
    await expect(page.locator("#cc-neg-status-pill")).toContainText("Neg: Active", { timeout: 20_000 });
  });
  await demo.capture(page, "02-trained-codecs", "Compiled positive and contrastive negative .ecdc models synced to the top-bar Active Codec Pill.");

  // Run Streaming Benefit Scanner
  await narrator.speakDuring(page, NARRATION.scan, async () => {
    await demoSelect(page, "#cc-scan-limit", "25", paced);
    await demoSelect(page, "#cc-match-rule", "beats-negative", paced);
    await demoClick(page, "#cc-scan-btn", paced);
    await expect(page.locator("#cc-scan-tbody tr").first()).toBeVisible({ timeout: 20_000 });
    await page.waitForTimeout(paced ? 1200 : 400);
  });
  await demo.capture(page, "03-benefit-scanner", "Streaming Article Benefit Scanner ranking archive articles by contrastive positive-vs-negative compression gain.");

  // Jump to Test Bench via button
  await narrator.speakDuring(page, NARRATION.activate, async () => {
    await expect(page.locator("#cc-test-bench-btn")).toBeEnabled();
    await demoClick(page, "#cc-test-bench-btn", paced);
    await expect(page.locator("#bench-codec-status")).toContainText("Wiki Specialist Codec");
  });
  await demo.capture(page, "04-ready-in-bench", "Active custom codec handed directly into the integrated Codec Test Bench.");

  await showOutroSplash(page, narrator);
});
