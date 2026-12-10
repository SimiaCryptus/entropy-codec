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
    "Because entropy-codec emits sub-byte bitstreams, post-compressing output with byte-aligned tools like deflate is ineffective.",
  enableLz77:
    "Let's enable integrated LZ77 sliding-window compression on the JSON preset with a 32 kilobyte window and lazy matching.",
  smallPayload:
    "First, let's encode a small 256-byte structured JSON payload. Cost-aware matching keeps overhead near zero while capturing internal field repeats.",
  largePayload:
    "Now let's switch to the Benchmark tab and test a large repetitive payload, where LZ77 backreferences combine with Markov literal coding for dramatic compression gains.",
  closing:
    "Integrated LZ77 brings sliding-window compression directly into sub-byte Markov codecs across Bytes, UTF-8, BPE tokens, and Words.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "10-lz77-sliding-window",
    title: "Episode 10 — Integrated LZ77 Sliding-Window Compression",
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

test("Episode 10: Integrated LZ77 sliding-window compression on small and large payloads", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 10",
    title: "Integrated LZ77 Sliding-Window Compression",
    subtitle:
      "Combine cost-aware LZ77 backreferences with sub-byte Markov entropy coding on small and large payloads.",
    commands: ["--lz77", "--lz77-window 32768", "Lazy Matching", "Small & Large Payloads"],
  });

  await page.goto(`${appUrl}/?mode=workbench`);
  await expect(page.locator("#backend-badge")).toContainText("Native Server");
  await expect(page.locator("#codec-status")).toContainText("Active Codec #1");

  await narrator.say(page, NARRATION.intro);

  await narrator.speakDuring(page, NARRATION.enableLz77, async () => {
    await demoClick(page, page.locator('button[data-preset="json"]'), paced, 350);
    await demoSelect(page, page.locator("#opt-strategy"), "huffman", paced, 350);
    await demoSelect(page, page.locator("#opt-lz77"), "on", paced, 350);
    await demoClick(page, page.locator('button[data-lz77-preset="default"]'), paced, 350);
    await demoClick(page, page.locator("#btn-train"), paced, 500);
  });

  await expect(page.locator("#codec-status")).toContainText("LZ77: win=32768, min=4");
  await expect(page.locator("#codec-status")).toContainText("Sort-Preserving: No");
  await demo.capture(
    page,
    "01-lz77-trained",
    "Order-2 Canonical Huffman + LZ77 (32 KiB window, lazy matching) compiled on structured JSON.",
  );

  // Small 256-byte JSON payload round-trip
  const smallPayload =
    '{"event":"http.request","service":"edge-gateway","region":"us-east-1","req_id":"req_a1b2c3",' +
    '"upstream":{"service":"edge-gateway","region":"us-east-1","path":"/api/v1/items","status":200},' +
    '"audit":{"service":"edge-gateway","path":"/api/v1/items"}}';

  await narrator.speakDuring(page, NARRATION.smallPayload, async () => {
    await demoClick(page, page.locator('button.tab-btn[data-tab="codec"]'), paced, 350);
    await demoFill(page, page.locator("#codec-plaintext"), smallPayload, paced, 400);
    await demoClick(page, page.locator("#btn-roundtrip"), paced, 500);
  });
  await expect(page.locator("#decoded-output")).toContainText("edge-gateway");
  await demo.capture(
    page,
    "02-small-payload-roundtrip",
    "Lossless encode/decode round-trip on a 256-byte structured JSON payload with LZ77 enabled.",
  );

  // Large payload benchmark
  await narrator.speakDuring(page, NARRATION.largePayload, async () => {
    await demoClick(page, page.locator('button.tab-btn[data-tab="bench"]'), paced, 350);
    await demoClick(page, page.locator("#btn-bench"), paced, 600);
  });
  await demo.capture(
    page,
    "03-large-payload-benchmark",
    "Throughput and compression ratio benchmark with integrated LZ77 + Markov coding.",
  );

  await narrator.say(page, NARRATION.closing);
  await showOutroSplash(page, narrator);
});
