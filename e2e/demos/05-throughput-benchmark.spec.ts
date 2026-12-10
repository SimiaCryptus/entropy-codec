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
    "Finally, let's benchmark the table-driven 64-bit codec on the native Rust backend.",
  englishBench:
    "Running five hundred iterations over the English corpus measures both encode and decode throughput in megabytes per second.",
  jsonSwitch:
    "Structured logs compress even further. Let's retrain on the JSON preset with Canonical Huffman and benchmark again.",
  jsonBench:
    "Higher compression ratios shrink the encoded payload dramatically while sustaining fast table-driven encode and decode speeds.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "05-throughput-benchmark",
    title: "Episode 5 — Native Rust Throughput Benchmark",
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

test("Episode 5: Benchmark native Rust encode and decode throughput", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 5",
    title: "Native Rust Throughput Benchmark",
    subtitle:
      "Measure 64-bit table-driven encode and decode throughput across English prose and JSON logs.",
    commands: ["Native Rust", "64-bit Bit I/O", "Lookup Tables", "MB/s"],
  });

  await page.goto(`${appUrl}/?mode=workbench`);
  await expect(page.locator("#backend-badge")).toContainText("Native Server");
  await expect(page.locator("#codec-status")).toContainText("Active Codec #1");

  await narrator.speakDuring(page, NARRATION.intro, async () => {
    await demoClick(page, page.locator('.tab-btn[data-tab="bench"]'), paced, 450);
  });
  await expect(page.locator("#tab-bench")).toHaveClass(/active/);

  await narrator.speakDuring(page, NARRATION.englishBench, async () => {
    await demoType(page, page.locator("#bench-iters"), "500", paced, 300);
    await demoClick(page, page.locator("#btn-bench"), paced, 500);
  });
  await expect(page.locator("#bench-metrics .metric")).toHaveCount(5);
  await expect(page.locator("#bench-metrics")).toContainText("Native Rust");
  await demo.capture(
    page,
    "01-english-benchmark",
    "Native Rust throughput benchmark on English prose with order-2 Garsia-Wachs.",
  );

  await narrator.speakDuring(page, NARRATION.jsonSwitch, async () => {
    await demoClick(page, page.locator('.tab-btn[data-tab="train"]'), paced, 350);
    await demoClick(page, page.locator('button[data-preset="json"]'), paced, 350);
    await demoSelect(page, page.locator("#opt-strategy"), "huffman", paced, 350);
    await demoClick(page, page.locator("#btn-train"), paced, 450);
  });
  await expect(page.locator("#codec-status")).toContainText("huffman");

  await narrator.speakDuring(page, NARRATION.jsonBench, async () => {
    await demoClick(page, page.locator('.tab-btn[data-tab="bench"]'), paced, 400);
    await demoClick(page, page.locator("#btn-bench"), paced, 500);
  });
  await expect(page.locator("#bench-metrics .metric")).toHaveCount(5);
  await demo.capture(
    page,
    "02-json-benchmark",
    "Native Rust throughput benchmark on structured JSON logs with Canonical Huffman.",
  );

  await showOutroSplash(page, narrator);
});
