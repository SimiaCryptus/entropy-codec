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
    "Once a Markov codec is compiled, switch to the Encode and Decode tab to compress payloads into compact bitstreams.",
  encode:
    "Clicking Encode compresses the plaintext into a hex bitstream and reports the exact input size, encoded bytes, ratio, and latency.",
  decode:
    "Clicking Decode Back reconstructs the exact original string from the self-delimiting EOS bitstream.",
  custom:
    "Let's enter a custom sentence and run Verify Round-Trip to encode and decode in one step.",
  exportModel:
    "You can also export any compiled model as a portable .ecdc binary file for the CLI, C library, or WebAssembly.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "02-encode-decode-roundtrip",
    title: "Episode 2 — Encoding, Decoding & .ecdc Portability",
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

test("Episode 2: Encode, decode round-trip, and export .ecdc", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 2",
    title: "Encoding, Decoding & .ecdc Portability",
    subtitle:
      "Compress text to hex bitstreams, verify lossless round-trips, and export portable binary models.",
    commands: ["Encode", "Decode", "Round-Trip", "Export .ecdc"],
  });

  await page.goto(`${appUrl}/?mode=workbench`);
  await expect(page.locator("#backend-badge")).toContainText("Native Server");
  await expect(page.locator("#codec-status")).toContainText("Active Codec #1");

  await narrator.speakDuring(page, NARRATION.intro, async () => {
    await demoClick(page, page.locator('.tab-btn[data-tab="codec"]'), paced, 450);
  });
  await expect(page.locator("#tab-codec")).toHaveClass(/active/);

  await narrator.speakDuring(page, NARRATION.encode, async () => {
    await demoClick(page, page.locator("#btn-encode"), paced, 500);
  });
  await expect(page.locator("#encoded-hex")).not.toHaveText("—");
  await demo.capture(
    page,
    "01-encoded-bitstream",
    "Plaintext encoded to a compact hex bitstream with compression ratio and latency.",
  );

  await narrator.speakDuring(page, NARRATION.decode, async () => {
    await demoClick(page, page.locator("#btn-decode"), paced, 500);
  });
  await expect(page.locator("#decoded-output")).toContainText(
    "The quick brown fox jumps over the lazy dog.",
  );
  await demo.capture(
    page,
    "02-decoded-output",
    "Lossless decoding back to the original plaintext.",
  );

  const customText =
    "Higher-order Markov models capture local statistical structure.";
  await narrator.speakDuring(page, NARRATION.custom, async () => {
    await demoType(page, page.locator("#codec-plaintext"), customText, paced, 300);
    await demoClick(page, page.locator("#btn-roundtrip"), paced, 500);
  });
  await expect(page.locator("#decoded-output")).toHaveText(customText);
  await demo.capture(
    page,
    "03-custom-roundtrip",
    "Custom payload verified with one-click round-trip encoding and decoding.",
  );

  await narrator.speakDuring(page, NARRATION.exportModel, async () => {
    const downloadPromise = page.waitForEvent("download");
    await demoClick(page, page.locator("#btn-export-ecdc"), paced, 500);
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toMatch(/\.ecdc$/);
  });
  await demo.capture(
    page,
    "04-export-ecdc",
    "Portable .ecdc binary model exported directly from the Studio header.",
  );

  await showOutroSplash(page, narrator);
});
