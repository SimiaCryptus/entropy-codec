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
    "Every tool from the original Utility Workbench now lives inside the integrated Test Bench, bound directly to your active custom codec or any Wikipedia tree-node codec.",
  encode:
    "Let's load a tree-node codec into the Studio, pull text from an active Wikipedia article, and verify exact lossless round-trip encoding in both Hex and order-preserving Sorted Base64.",
  sort:
    "In the Sort-Preservation tab, we populate real Wikipedia article titles from our selected cluster. Because Range, Arithmetic, and Garsia-Wachs codes are order-preserving, the compressed bitstreams maintain exact alphabetical rank.",
  bench:
    "The Benchmark tab measures live encode and decode throughput in megabytes per second directly inside WebAssembly.",
  generate:
    "Finally, the Generate tab feeds a uniform random bitstream straight into our Markov decoder, sampling synthetic Wikipedia-style prose from the model's learned conditional distribution.",
} as const;

let ep: EpisodeContext;
let rawVideoPath: string | undefined;
let testPassed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "05-test-bench-coding-sort-and-generate",
    title: "Episode 5: Test Bench — Encode, Sort-Preservation & Generate",
    subtitle: "Round-trip Sorted Base64 coding, lexicographical key verification on Wiki titles, benchmarks, and generative sampling.",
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

test("Episode 5: Test Encode/Decode, Sort-Preservation on Wiki titles, Benchmark, and Generative Sampling", async ({
  page,
}) => {
  const { narrator, demo, appUrl } = ep;
  const paced = narrator.enabled;
  narrator.start();

  await showIntroSplash(page, narrator, {
    badge: "EPISODE 05 · TEST BENCH",
    title: "Encode, Sort-Preservation & Generate",
    subtitle: "Round-trip Sorted Base64, lexicographical Wikipedia title sorting, throughput, and random-bitstream generation.",
    commands: ["ecdc encode --codec node-1.ecdc -f sorted-base64"],
  });

  ep.demo.startSection(
    "Codec Test Bench — Coding, Sorting & Generation",
    "Verify round-trip coding, sort-preservation on real Wikipedia titles, throughput, and generative sampling.",
  );

  await page.goto(appUrl);
  await installDemoCursor(page, paced);
  await expect(page.locator("#tree-container .tree-row").first()).toBeVisible({ timeout: 15_000 });

  await narrator.say(page, NARRATION.intro);

  // Load a Tree Node codec, open an article for context, then jump to Test Bench
  await narrator.speakDuring(page, NARRATION.encode, async () => {
    const rows = page.locator("#tree-container .tree-row");
    const count = await rows.count();
    await demoClick(page, rows.nth(Math.min(1, count - 1)), paced);
    await expect(page.locator("#btn-node-load-codec")).toBeEnabled({ timeout: 10_000 });
    await demoClick(page, "#btn-node-load-codec", paced);
    await expect(page.locator("#active-codec-pill")).not.toHaveText("No codec", { timeout: 10_000 });

    await demoClick(page, "#nav-ws-bench", paced);
    await demoSelect(page, "#b-enc-fmt", "sorted-base64", paced);
    await demoClick(page, "#b-btn-encode", paced);
    await demoClick(page, "#b-btn-roundtrip", paced);
    await demoClick(page, "#b-btn-hist", paced);
    await expect(page.locator("#b-hist-out svg")).toBeVisible({ timeout: 10_000 });
  });
  await demo.capture(page, "01-encode-roundtrip-hist", "Lossless Sorted Base64 encode/decode round-trip with SVG bit-length histogram.");

  // Sort-Preservation on real Wikipedia titles
  await narrator.speakDuring(page, NARRATION.sort, async () => {
    await demoClick(page, '[data-bench-tab="sort"]', paced);
    await demoClick(page, "#b-sort-fill-node", paced);
    await demoClick(page, "#b-btn-sort", paced);
    await expect(page.locator("#b-sort-banner .banner")).toBeVisible({ timeout: 10_000 });
    await expect(page.locator("#b-sort-body tr").first()).toBeVisible();
  });
  await demo.capture(page, "02-sort-preservation", "Exact lexicographical sort-order verification across real Wikipedia article titles.");

  // Throughput Benchmark
  await narrator.speakDuring(page, NARRATION.bench, async () => {
    await demoClick(page, '[data-bench-tab="bench"]', paced);
    await demoClick(page, "#b-btn-bench", paced);
    await expect(page.locator("#b-bench-metrics .metric").first()).toBeVisible({ timeout: 15_000 });
  });
  await demo.capture(page, "03-benchmark", "Live WebAssembly encode and decode throughput benchmark.");

  // Generative Random-Bitstream Decoding
  await narrator.speakDuring(page, NARRATION.generate, async () => {
    await demoClick(page, '[data-bench-tab="generate"]', paced);
    await demoClick(page, "#b-btn-gen", paced);
    await expect(page.locator("#b-gen-out")).not.toHaveText("—", { timeout: 10_000 });
  });
  await demo.capture(page, "04-generate", "Synthetic Wikipedia-style prose sampled by feeding a uniform random bitstream into the Markov decoder.");

  await showOutroSplash(page, narrator);
});
