import { expect, test } from "@playwright/test";
import {
  demoClick,
  demoType,
  installDemoCursor,
  setupEpisode,
  showIntroSplash,
  showOutroSplash,
  type EpisodeContext,
} from "../fixtures/demoHarness";

const NARRATION = {
  intro:
    "The Entropy and Surprisal tab reveals how closely a compiled codec approaches Shannon's theoretical limits.",
  analyze:
    "Here we evaluate a familiar sentence followed by an unexpected ZZZ999 burst, computing empirical entropy, coding redundancy, and compression ratio.",
  heatmap:
    "In the surprisal heatmap, predictable symbols glow cool teal at a few bits, while surprising characters flare warm amber and crimson.",
  orderZero:
    "Let's compare against an order-zero unigram model to see how conditional context lowers bits per symbol.",
  reanalyze:
    "Without two-character context, bits per symbol rises and fewer characters stay cool in the heatmap.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "03-entropy-and-surprisal",
    title: "Episode 3 — Entropy Analysis & Surprisal Heatmaps",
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

test("Episode 3: Information-theoretic analysis and surprisal heatmap", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 3",
    title: "Entropy Analysis & Surprisal Heatmaps",
    subtitle:
      "Measure empirical H0 and conditional Hk entropy, coding redundancy, and per-symbol bit costs.",
    commands: ["Empirical H0", "Conditional Hk", "Redundancy", "Surprisal Map"],
  });

  await page.goto(`${appUrl}/?mode=workbench`);
  await expect(page.locator("#backend-badge")).toContainText("Native Server");
  await expect(page.locator("#codec-status")).toContainText("Active Codec #1");

  await narrator.speakDuring(page, NARRATION.intro, async () => {
    await demoClick(
      page,
      page.locator('.tab-btn[data-tab="analyze"]'),
      paced,
      450,
    );
  });
  await expect(page.locator("#tab-analyze")).toHaveClass(/active/);

  await narrator.speakDuring(page, NARRATION.analyze, async () => {
    await demoClick(page, page.locator("#btn-analyze"), paced, 500);
  });
  await expect(page.locator("#analyze-metrics .metric")).toHaveCount(6);
  await expect(page.locator("#surprisal-heatmap .hm-tok").first()).toBeVisible();
  await demo.capture(
    page,
    "01-order2-surprisal-heatmap",
    "Order-2 entropy metrics and per-symbol surprisal heatmap highlighting the ZZZ999 burst.",
  );

  await narrator.speakDuring(page, NARRATION.heatmap, async () => {
    // Hover over a high-surprisal token ('Z') to emphasize the heatmap
    const zTok = page.locator("#surprisal-heatmap .hm-tok", { hasText: "Z" }).first();
    if (await zTok.isVisible()) {
      await zTok.hover();
    }
  });

  await narrator.speakDuring(page, NARRATION.orderZero, async () => {
    await demoClick(page, page.locator('.tab-btn[data-tab="train"]'), paced, 400);
    await demoType(page, page.locator("#opt-order"), "0", paced, 300);
    await demoClick(page, page.locator("#btn-train"), paced, 450);
  });
  await expect(page.locator("#codec-status")).toContainText("Order: 0");

  await narrator.speakDuring(page, NARRATION.reanalyze, async () => {
    await demoClick(
      page,
      page.locator('.tab-btn[data-tab="analyze"]'),
      paced,
      400,
    );
    await demoClick(page, page.locator("#btn-analyze"), paced, 500);
  });
  await expect(page.locator("#analyze-metrics")).toContainText("Empirical H0");
  await demo.capture(
    page,
    "02-order0-surprisal-comparison",
    "Order-0 unigram baseline showing higher bits per symbol without Markov context.",
  );

  await showOutroSplash(page, narrator);
});
