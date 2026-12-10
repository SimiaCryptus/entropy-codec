import { expect, test } from "@playwright/test";
import http from "node:http";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import {
  DEMO_ROOT,
  demoClick,
  demoSelect,
  demoType,
  installDemoCursor,
  setupEpisode,
  showIntroSplash,
  showOutroSplash,
  type EpisodeContext,
} from "../fixtures/demoHarness";
import { TEST_SAMPLES, TRAIN_CORPORA } from "../../experiments/language-detection/dataset.mjs";

const REPORT_FILE = path.join(DEMO_ROOT, "language-detection-report.html");

const EN_SAMPLE =
  TEST_SAMPLES.find((s) => s.id === "en-2")?.text ??
  "Software engineers debug performance bottlenecks by profiling memory allocations and verifying latency distributions.";
const DE_SAMPLE =
  TEST_SAMPLES.find((s) => s.id === "de-2")?.text ??
  "Die Ingenieure untersuchten die Leistungsengpaesse der Anwendung und prueften die Antwortzeiten unter realistischer Last.";

const NARRATION = {
  intro:
    "Because Markov arithmetic coders score every transition by its exact fractional cross-entropy rather than dyadic integer bits, their bit-length histograms act as a sharp, zero-dependency language classifier.",
  enTrain:
    "First, we train an Order-2 Arithmetic codec on our English training corpus and switch to the Encode and Decode tab.",
  enMatch:
    "Encoding an unseen English sentence produces a tight, left-skewed fractional SVG histogram with low average bits per token.",
  formats:
    "The histogram panel supports three live formats: SVG charts, ASCII text bar charts, and machine-readable JSON.",
  enMismatch:
    "Now watch what happens when we encode a German sentence using the same English arithmetic codec. The distribution shifts sharply to the right.",
  labOverview:
    "Next, we open the interactive Language Lab tab, which trains six European language codecs on demand and ranks any input by minimum mean bits per token.",
  labFrench:
    "Switching to a French sample and toggling from Arithmetic to the byte-renormalizing Range Coder classifies French instantaneously with side-by-side winner and runner-up SVG histograms.",
  reportOverview:
    "To benchmark this systematically, we ran a CLI experiment comparing Canonical Huffman, Garsia-Wachs, Arithmetic, and Range coders across six languages and thirty held-out documents.",
  reportAblation:
    "Eliminating Huffman's dyadic rounding noise lifts unigram accuracy from eighty percent to ninety-three point three percent, while Order-2 Arithmetic and Range achieve one hundred percent accuracy with the widest separation margin.",
  reportMatrix:
    "Finally, the four-strategy comparison, six-by-six mean bit-length matrix, and CLI-generated SVG histograms confirm crisp diagonal separation across all six languages.",
} as const;

async function startStaticReportServer(): Promise<{
  reportUrl: string;
  stop: () => Promise<void>;
}> {
  if (!existsSync(REPORT_FILE)) {
    throw new Error(
      `Research report not found at ${REPORT_FILE}. Run: node experiments/language-detection/run_experiment.mjs`,
    );
  }
  const html = readFileSync(REPORT_FILE, "utf8");
  const server = http.createServer((req, res) => {
    if (req.url === "/" || req.url?.startsWith("/language-detection-report.html")) {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(html);
      return;
    }
    res.writeHead(404, { "Content-Type": "text/plain" });
    res.end("Not Found");
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (!addr || typeof addr === "string") {
    throw new Error("Failed to bind static report server");
  }
  return {
    reportUrl: `http://127.0.0.1:${addr.port}/language-detection-report.html`,
    stop: async () => {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

let ep: EpisodeContext | undefined;
let reportServer: { reportUrl: string; stop: () => Promise<void> } | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  reportServer = await startStaticReportServer();
  ep = await setupEpisode({
    slug: "06-language-detection",
    title: "Episode 6 — Language Classification Lab & Arithmetic Entropy Histograms",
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
  await reportServer?.stop();
  await ep?.stopAll(passed, rawVideoPath);
});

test("Episode 6: Language Classification Lab & Arithmetic vs Huffman CLI benchmark", async ({
  page,
}) => {
  if (!ep || !reportServer) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const { reportUrl } = reportServer;
  const paced = narrator.enabled;

  demo.log(
    "Showcases the interactive 6-language Studio Language Lab (`Arithmetic` & `Range` fractional coders) interleaved with the 4-strategy CLI benchmark report (`demo/language-detection-report.html`).",
  );
  demo.logCommand(
    "node experiments/language-detection/run_experiment.mjs",
    "k=0: Huffman 80.0% -> Arithmetic 93.3% (+46% margin) | k=2: Arithmetic & Range 100.0% (30/30), 3.949 b/tok, margin +0.221 b/tok",
  );

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 6",
    title: "Language Classification Lab & Arithmetic Histograms",
    subtitle:
      "Classify natural languages with exact fractional cross-entropy in the interactive Language Lab and 4-strategy CLI benchmark.",
    commands: ["--arithmetic", "--range", "--histogram svg", "6-Language Lab"],
  });

  // 1. Studio UI: Train English Order-2 Arithmetic codec
  await page.goto(`${appUrl}/?mode=workbench`);
  await expect(page.locator("#backend-badge")).toContainText("Native Server");
  await expect(page.locator("#codec-status")).toContainText("Active Codec #1");
  await installDemoCursor(page, paced);

  await narrator.say(page, NARRATION.intro);

  await narrator.speakDuring(page, NARRATION.enTrain, async () => {
    await demoSelect(page, page.locator("#opt-strategy"), "arithmetic", paced);
    await page.locator("#train-corpus").fill(TRAIN_CORPORA.en);
    await demoClick(page, page.locator("#btn-train"), paced, 400);
    await expect(page.locator("#codec-status")).toContainText("Active Codec #2");
    await demoClick(page, page.locator('.tab-btn[data-tab="codec"]'), paced, 450);
  });
  await expect(page.locator("#tab-codec")).toHaveClass(/active/);

  // 2. Encode matched English sample -> left-skewed fractional SVG histogram
  await narrator.speakDuring(page, NARRATION.enMatch, async () => {
    await demoType(page, page.locator("#codec-plaintext"), EN_SAMPLE, paced, 250);
    await demoClick(page, page.locator("#btn-encode"), paced, 500);
  });
  await expect(page.locator("#histogram-output svg")).toBeVisible();
  await demo.capture(
    page,
    "01-english-arithmetic-matched-svg",
    "English sample encoded with the English Order-2 Arithmetic codec: tight left-skewed fractional SVG histogram.",
  );

  // 3. Showcase TXT and JSON histogram formats in the UI
  await narrator.speakDuring(page, NARRATION.formats, async () => {
    await demoSelect(page, page.locator("#histogram-format"), "txt", paced);
    await expect(page.locator("#histogram-output .histogram-pre")).toContainText(
      "Bit-Length Histogram",
    );
    await page.waitForTimeout(paced ? 800 : 100);
    await demoSelect(page, page.locator("#histogram-format"), "json", paced);
    await expect(page.locator("#histogram-output .histogram-pre")).toContainText(
      '"total_tokens"',
    );
    await page.waitForTimeout(paced ? 800 : 100);
    await demoSelect(page, page.locator("#histogram-format"), "svg", paced);
    await expect(page.locator("#histogram-output svg")).toBeVisible();
  });
  await demo.capture(
    page,
    "02-histogram-formats",
    "Switching live between SVG, TXT, and JSON fractional bit-length histogram outputs in the Studio UI.",
  );

  // 4. Encode mismatched German sample with the English Arithmetic codec -> rightward shift
  await narrator.speakDuring(page, NARRATION.enMismatch, async () => {
    await page.locator("#codec-plaintext").fill(DE_SAMPLE);
    await demoClick(page, page.locator("#btn-encode-histogram"), paced, 500);
  });
  await expect(page.locator("#histogram-output svg")).toBeVisible();
  await demo.capture(
    page,
    "03-german-on-english-arithmetic",
    "German sample encoded under the English Arithmetic codec: sharp rightward shift and heavier high-bit tail.",
  );

  // 5. Interactive Language Lab tab (6 languages, Arithmetic & Range coders)
  await narrator.speakDuring(page, NARRATION.labOverview, async () => {
    await demoClick(page, page.locator('.tab-btn[data-tab="classify"]'), paced, 450);
    await expect(page.locator("#tab-classify")).toHaveClass(/active/);
    await demoClick(page, page.locator("#btn-lab-classify"), paced, 500);
  });
  await expect(page.locator("#lab-banner")).toContainText("German");
  await expect(page.locator("#lab-hist-winner svg")).toBeVisible();
  await expect(page.locator("#lab-hist-runnerup svg")).toBeVisible();
  await demo.capture(
    page,
    "04-language-lab-german-arithmetic",
    "Interactive Language Lab classifying German across 6 Arithmetic codecs with ranked scores and winner vs runner-up SVGs.",
  );

  await narrator.speakDuring(page, NARRATION.labFrench, async () => {
    await demoClick(page, page.locator('[data-lab-sample="fr"]'), paced, 350);
    await demoSelect(page, page.locator("#lab-strategy"), "range", paced);
    await expect(page.locator("#lab-banner")).toContainText("French");
    await page.waitForTimeout(paced ? 700 : 100);
  });
  await demo.capture(
    page,
    "05-language-lab-french-range",
    "Language Lab classifying French with the fast byte-renormalizing Range Coder.",
  );

  // 6. INTERLEAVE: Navigate to CLI Research Report (Overview, Order x Strategy Ablation, 4-Strategy Table, Matrix & SVGs)
  await page.goto(reportUrl);
  await expect(page.locator("h1")).toContainText("Language Detection");
  await installDemoCursor(page, paced);

  await narrator.say(page, NARRATION.reportOverview);
  await demo.capture(
    page,
    "06-research-report-overview",
    "CLI Research Report: 6-language benchmark KPIs using Arithmetic and Range fractional entropy histograms.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.reportAblation, async () => {
    await page.locator("#ablation").scrollIntoViewIfNeeded();
    await page.waitForTimeout(paced ? 900 : 100);
    await page.locator("#strategies").scrollIntoViewIfNeeded();
    await page.waitForTimeout(paced ? 900 : 100);
  });
  await demo.capture(
    page,
    "07-research-report-ablation-and-strategies",
    "Order x Strategy Ablation (k=0 accuracy jumps 80.0% -> 93.3% with Arithmetic) and 4-Strategy Comparison.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.reportMatrix, async () => {
    await page.locator("#matrix").scrollIntoViewIfNeeded();
    await page.waitForTimeout(paced ? 1100 : 100);
    await page.locator("#histograms").scrollIntoViewIfNeeded();
    await page.waitForTimeout(paced ? 1100 : 100);
  });
  await demo.capture(
    page,
    "08-research-report-histograms",
    "Side-by-side CLI-generated SVG histograms comparing Arithmetic vs Huffman and matched vs mismatched codecs.",
    { fullPage: false },
  );

  await showOutroSplash(page, narrator);
});
