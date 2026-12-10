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
  intro:
    "Sort-preserving compression lets databases and indexes compare compressed keys directly without decoding them first.",
  garsiaPass:
    "With Garsia-Wachs and EOS-delimited framing, every key's encoded rank matches its original rank, even for variable-length prefix pairs.",
  huffmanFail:
    "Watch what happens when we switch to Canonical Huffman, which optimizes bit length without preserving alphabet order.",
  huffmanResult:
    "The verifier immediately flags a failure: compressed byte order no longer matches the original key order.",
  gilbertPass:
    "Switching to Gilbert-Moore restores exact lexicographical order across all keys while keeping fast linear-time tree construction.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "04-sort-preserving-keys",
    title: "Episode 4 — Sort-Preserving Compression",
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

test("Episode 4: Verify sort-preserving order across strategies", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 4",
    title: "Sort-Preserving Compression",
    subtitle:
      "Compare Garsia-Wachs, Canonical Huffman, and Gilbert-Moore on lexicographical key order.",
    commands: ["Garsia-Wachs", "EOS-Delimited", "x < y ⇔ enc(x) < enc(y)"],
  });

  await page.goto(`${appUrl}/?mode=workbench`);
  await expect(page.locator("#backend-badge")).toContainText("Native Server");
  await expect(page.locator("#codec-status")).toContainText("Active Codec #1");

  await narrator.speakDuring(page, NARRATION.intro, async () => {
    await demoClick(page, page.locator('.tab-btn[data-tab="sort"]'), paced, 450);
  });
  await expect(page.locator("#tab-sort")).toHaveClass(/active/);

  await narrator.speakDuring(page, NARRATION.garsiaPass, async () => {
    await demoClick(page, page.locator("#btn-sort-check"), paced, 500);
  });
  await expect(page.locator("#sort-banner .banner.ok")).toContainText("PASS");
  await demo.capture(
    page,
    "01-garsia-wachs-pass",
    "Garsia-Wachs with EOS-delimited framing preserves exact lexicographical order across all 10 keys.",
  );

  await narrator.speakDuring(page, NARRATION.huffmanFail, async () => {
    await demoClick(page, page.locator('.tab-btn[data-tab="train"]'), paced, 400);
    await demoSelect(page, page.locator("#opt-strategy"), "huffman", paced, 400);
    await demoClick(page, page.locator("#btn-train"), paced, 450);
  });
  await expect(page.locator("#codec-status")).toContainText("huffman");

  await narrator.speakDuring(page, NARRATION.huffmanResult, async () => {
    await demoClick(page, page.locator('.tab-btn[data-tab="sort"]'), paced, 400);
    await demoClick(page, page.locator("#btn-sort-check"), paced, 500);
  });
  await expect(page.locator("#sort-banner .banner.fail")).toContainText("FAIL");
  await demo.capture(
    page,
    "02-huffman-fail",
    "Canonical Huffman breaks lexicographical rank order, caught by the sort verifier.",
  );

  await narrator.speakDuring(page, NARRATION.gilbertPass, async () => {
    await demoClick(page, page.locator('.tab-btn[data-tab="train"]'), paced, 350);
    await demoSelect(
      page,
      page.locator("#opt-strategy"),
      "gilbert_moore",
      paced,
      400,
    );
    await demoClick(page, page.locator("#btn-train"), paced, 450);
    await demoClick(page, page.locator('.tab-btn[data-tab="sort"]'), paced, 400);
    await demoClick(page, page.locator("#btn-sort-check"), paced, 500);
  });
  await expect(page.locator("#sort-banner .banner.ok")).toContainText("PASS");
  await demo.capture(
    page,
    "03-gilbert-moore-pass",
    "Gilbert-Moore restores exact lexicographical order across every encoded key.",
  );

  await showOutroSplash(page, narrator);
});
