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
    "In our final episode, we use compression itself as a zero-training classifier, optimize multi-regime interleaved codecs, and pack self-contained ECAR archives in WebAssembly.",
  hier:
    "In the Classify tab, pasting unseen astrophysics text and running Hierarchical Top-Down Tree Routing scores child codecs level by level, routing the passage straight to its matching Wikipedia topic leaf.",
  flat:
    "Switching to Flat Leaf Ranking evaluates every leaf codec globally, rendering Winner versus Runner-Up bit-length histograms and letting us jump directly to the winning cluster.",
  multicodec:
    "In the Multi-Codec tab, we load a bank of specialist models, run cross-codec streaming PCA to inspect regime dimensionality, and optimize cyclic interleaving with orthogonal LZ77.",
  ecar:
    "Finally, the Archive tab lets us pack curated Wikipedia articles or local files into compact ECAR archives with entropy-coded filenames and zero 512-byte tar padding.",
} as const;

let ep: EpisodeContext;
let rawVideoPath: string | undefined;
let testPassed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "06-tree-classification-multicodec-and-ecar",
    title: "Episode 6: Tree Classification, Multi-Codec & .ecar Archives",
    subtitle: "Hierarchical & flat Wikipedia tree classification, cross-codec PCA, .ecic interleaving, and .ecar packing.",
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

test("Episode 6: Run Hierarchical & Flat Tree Classification, Multi-Codec PCA/Interleave, and .ecar Packing", async ({
  page,
}) => {
  const { narrator, demo, appUrl } = ep;
  const paced = narrator.enabled;
  narrator.start();

  await showIntroSplash(page, narrator, {
    badge: "EPISODE 06 · CLASSIFY & PACK",
    title: "Tree Classification, Multi-Codec & .ecar",
    subtitle: "Top-down & flat cross-entropy routing, cross-codec PCA, cyclic .ecic interleaving, and .ecar archives.",
    commands: ["ecar pack articles/ -o wiki-subset.ecar"],
  });

  ep.demo.startSection(
    "Tree Classification, Multi-Codec & Archive Packing",
    "Classify unseen text against Wikipedia tree codecs, optimize .ecic interleaving, and pack .ecar archives.",
  );

  await page.goto(appUrl);
  await installDemoCursor(page, paced);
  await expect(page.locator("#tree-container .tree-row").first()).toBeVisible({ timeout: 15_000 });

  await narrator.say(page, NARRATION.intro);

  // Seed a few articles into the positive basket for the .ecar step later
  await demoClick(page, "#btn-node-seed-pos", paced);
  await demoClick(page, "#nav-ws-bench", paced);
  await demoClick(page, '[data-bench-tab="classify"]', paced);

  // 1. Hierarchical Top-Down Tree Classification
  await narrator.speakDuring(page, NARRATION.hier, async () => {
    await demoSelect(page, "#b-cls-mode", "tree-hier", paced);
    await demoFill(
      page,
      "#b-cls-input",
      "A supermassive black hole warps spacetime near its event horizon, powering relativistic jets and high-redshift quasar emission.",
      paced,
    );
    await demoClick(page, "#b-btn-classify", paced);
    await expect(page.locator("#b-cls-banner .banner")).toBeVisible({ timeout: 20_000 });
    await expect(page.locator("#b-cls-path .stat-pill").first()).toBeVisible();
  });
  await demo.capture(page, "01-tree-hierarchical", "Hierarchical top-down tree routing tracing unseen astrophysics text down the entropy tree.");

  // 2. Flat Leaf Ranking
  await narrator.speakDuring(page, NARRATION.flat, async () => {
    await demoSelect(page, "#b-cls-mode", "tree-flat", paced);
    await demoClick(page, "#b-btn-classify", paced);
    await expect(page.locator("#b-cls-body tr").first()).toBeVisible({ timeout: 25_000 });
    await expect(page.locator("#b-cls-win-hist svg")).toBeVisible({ timeout: 15_000 });
  });
  await demo.capture(page, "02-tree-flat-ranking", "Flat global leaf ranking with Winner vs. Runner-Up bit-length histograms.");

  // 3. Multi-Codec Lab (.ecic)
  await narrator.speakDuring(page, NARRATION.multicodec, async () => {
    await demoClick(page, '[data-bench-tab="multicodec"]', paced);
    await demoClick(page, "#b-mc-demo", paced);
    await expect(page.locator("#b-mc-opt")).toBeEnabled({ timeout: 15_000 });
    await demoClick(page, "#b-mc-opt", paced);
    await expect(page.locator("#b-mc-metrics .metric").first()).toBeVisible({ timeout: 20_000 });
  });
  await demo.capture(page, "03-multicodec-interleave", "Cross-codec streaming PCA spectrum and cyclic .ecic interleaving with orthogonal LZ77.");

  // 4. Archive (.ecar) packing from Positive Basket
  await narrator.speakDuring(page, NARRATION.ecar, async () => {
    await demoClick(page, '[data-bench-tab="archive"]', paced);
    await demoClick(page, "#b-ecar-add-basket", paced);
    await expect(page.locator("#b-ecar-pack")).toBeEnabled({ timeout: 15_000 });
    await demoClick(page, "#b-ecar-pack", paced);
    await expect(page.locator("#b-ecar-entries tr").first()).toBeVisible({ timeout: 15_000 });
  });
  await demo.capture(page, "04-ecar-packed", "Self-contained .ecar archive packed from curated Wikipedia articles with Markov filename coding.");

  await showOutroSplash(page, narrator);
});
