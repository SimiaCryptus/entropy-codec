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
    "Welcome to Entropy Codec Studio, powered by a zero-dependency Rust engine for Markov prefix-free coding.",
  initial:
    "On launch, Studio connects to the native server and compiles an order-two Garsia-Wachs codec over the English preset.",
  jsonPreset:
    "Let's switch to the structured JSON preset and compile a Canonical Huffman codec for maximum compression.",
  utf8Preset:
    "Next, select the Multilingual UTF-8 preset, which automatically switches the alphabet to Unicode scalar values.",
  closing:
    "Each compiled codec shows its state count, maximum code length, serialized file size, and runtime memory footprint.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "01-train-and-inspect",
    title: "Episode 1 — Training & Inspecting Markov Codecs",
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

test("Episode 1: Train and inspect Markov prefix-free codecs", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 1",
    title: "Training & Inspecting Markov Codecs",
    subtitle:
      "Configure n-gram order, prefix-code strategy, and Unicode alphabets in Entropy Codec Studio.",
    commands: ["Order-k Markov", "Garsia-Wachs", "Canonical Huffman", "UTF-8"],
  });

  await page.goto(`${appUrl}/?mode=workbench`);
  await expect(page.locator("#backend-badge")).toContainText("Native Server");
  await expect(page.locator("#codec-status")).toContainText("Active Codec #1");

  await narrator.say(page, NARRATION.intro);
  await narrator.say(page, NARRATION.initial);
  await demo.capture(
    page,
    "01-english-garsia-wachs",
    "Initial studio view with compiled order-2 Garsia-Wachs codec on English prose.",
  );

  await narrator.speakDuring(page, NARRATION.jsonPreset, async () => {
    await demoClick(page, page.locator('button[data-preset="json"]'), paced, 400);
    await demoSelect(page, page.locator("#opt-strategy"), "huffman", paced, 400);
    await demoClick(page, page.locator("#btn-train"), paced, 500);
  });
  await expect(page.locator("#codec-status")).toContainText("Active Codec #2");
  await expect(page.locator("#codec-status")).toContainText("huffman");
  await demo.capture(
    page,
    "02-json-huffman",
    "Order-2 Canonical Huffman codec compiled on structured JSON logs.",
  );

  await narrator.speakDuring(page, NARRATION.utf8Preset, async () => {
    await demoClick(page, page.locator('button[data-preset="utf8"]'), paced, 400);
    await demoSelect(
      page,
      page.locator("#opt-strategy"),
      "garsia_wachs",
      paced,
      400,
    );
    await demoClick(page, page.locator("#btn-train"), paced, 500);
  });
  await expect(page.locator("#codec-status")).toContainText("Active Codec #3");
  await expect(page.locator("#codec-status")).toContainText("utf8");
  await demo.capture(
    page,
    "03-utf8-garsia-wachs",
    "Sort-preserving UTF-8 codec trained on multilingual Unicode text.",
  );

  await narrator.say(page, NARRATION.closing);
  await showOutroSplash(page, narrator);
});
