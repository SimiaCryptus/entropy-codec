import { expect, test } from "@playwright/test";
import {
  demoClick,
  demoSelect,
  demoType,
  installDemoCursor,
  setupEpisode,
  showIntroSplash,
  showOutroSplash,
  type EpisodeContext,
} from "../fixtures/demoHarness";

const NARRATION = {
  intro:
    "Welcome to the unified Entropy Codec Studio. Instead of hand-labeled categories, Wikipedia articles are organized automatically into an entropy tree using variable-order Markov compression models.",
  tree:
    "On the left, each branch and leaf represents a learned PPM Markov codec. Selecting a cluster reveals its discriminative vocabulary, average bits per byte, and member articles without loading raw wikitext into memory.",
  icicle:
    "Switching to the Icicle chart shows the entire hierarchy at a glance, sized by article count or byte volume and colored from low-entropy emerald to high-entropy amber.",
  exemplars:
    "Inside any cluster, we can inspect prototypical exemplars with the lowest bits per byte, or switch to outliers to spot unusual articles that surprise the cluster's model.",
  search:
    "Global search indexes every title and redirect, tagging each hit with its home leaf cluster so you can jump straight to either the article or its neighborhood in the tree.",
} as const;

let ep: EpisodeContext;
let rawVideoPath: string | undefined;
let testPassed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "01-wiki-entropy-tree",
    title: "Episode 1: Unsupervised Wikipedia Entropy Tree",
    subtitle: "Explore Wikipedia articles organized automatically by PPM Markov compression models.",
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

test("Episode 1: Browse the unsupervised Wikipedia entropy tree, icicle chart, and exemplars", async ({
  page,
}) => {
  const { narrator, demo, appUrl } = ep;
  const paced = narrator.enabled;
  narrator.start();

  await showIntroSplash(page, narrator, {
    badge: "EPISODE 01 · EXPLORER",
    title: "Unsupervised Wikipedia Entropy Tree",
    subtitle: "Hierarchical PPM Markov clustering, Icicle partition charts, and discriminative vocabulary.",
    commands: ["ecdc line-tree build wiki.txt --models-dir models/"],
  });

  ep.demo.startSection(
    "Wikipedia Entropy Tree & Icicle Explorer",
    "Browse clusters, discriminative words, exemplars, outliers, and cluster-tagged search.",
  );

  await page.goto(appUrl);
  await installDemoCursor(page, paced);

  await expect(page.locator("#backend-badge")).toContainText("WASM", { timeout: 15_000 });
  await expect(page.locator("#tree-container .tree-row").first()).toBeVisible({ timeout: 15_000 });
  await expect(page.locator("#exp-article-list .exp-art-row").first()).toBeVisible({ timeout: 15_000 });

  await narrator.say(page, NARRATION.intro);
  await demo.capture(page, "01-studio-root", "Unified Studio loaded with the Wikipedia Entropy Tree sidebar and Explorer.");

  // Select a child cluster in the tree
  await narrator.speakDuring(page, NARRATION.tree, async () => {
    const rows = page.locator("#tree-container .tree-row");
    const count = await rows.count();
    const targetIdx = Math.min(2, Math.max(0, count - 1));
    await demoClick(page, rows.nth(targetIdx), paced);
    await expect(page.locator("#node-stats-row .stat-pill").first()).toBeVisible();
  });
  await demo.capture(page, "02-cluster-selected", "Selected cluster showing discriminative word chips, stats, and member articles.");

  // Switch to Icicle view and toggle sizing
  await narrator.speakDuring(page, NARRATION.icicle, async () => {
    await demoClick(page, "#btn-viz-icicle", paced);
    await expect(page.locator("#tree-container svg")).toBeVisible();
    await demoSelect(page, "#icicle-size-select", "bytes", paced);
  });
  await demo.capture(page, "03-icicle-view", "Interactive Icicle partition chart sized by byte volume and colored by BPB.");

  // Return to tree view and inspect Exemplars & Outliers
  await narrator.speakDuring(page, NARRATION.exemplars, async () => {
    await demoClick(page, "#btn-viz-tree", paced);
    await demoClick(page, '[data-exp-tab="exemplars"]', paced);
    await expect(page.locator("#exp-article-list .exp-art-row").first()).toBeVisible();
    await demoClick(page, '[data-exp-tab="outliers"]', paced);
    await expect(page.locator("#exp-article-list .exp-art-row").first()).toBeVisible();
  });
  await demo.capture(page, "04-outliers", "Inspecting highest-BPB outlier articles inside the selected cluster.");

  // Search with cluster pill
  await narrator.speakDuring(page, NARRATION.search, async () => {
    await demoClick(page, '[data-exp-tab="articles"]', paced);
    await demoType(page, "#search-input", "Shannon", paced);
    await expect(page.locator("#search-results .search-item").first()).toBeVisible();
  });
  await demo.capture(page, "05-search-cluster-badge", "Global article search showing matching Wikipedia titles with their leaf cluster badges.");

  await showOutroSplash(page, narrator);
});
