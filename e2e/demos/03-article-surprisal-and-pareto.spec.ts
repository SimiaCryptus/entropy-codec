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
    "Every Wikipedia article in the archive is stored as a compact self-extracting stream decoded on demand inside WebAssembly. Let's open Claude Shannon and inspect it under an information-theoretic microscope.",
  reader:
    "The Article Reader renders wikitext, infoboxes, categories, and internal wikilinks, while the breadcrumb bar at the top links straight back to the article's home cluster in the entropy tree.",
  surprisal:
    "Opening the new Surprisal tab computes exact per-symbol bit costs in WebAssembly. Predictable English phrases glow cool emerald, while rare proper nouns and wikitext markup spike into amber and red.",
  pareto:
    "The Pareto Plot benchmarks prebuilt library codecs alongside the archive codec directly on this article, mapping the trade-off between compression ratio, throughput, and model size.",
  histogram:
    "Finally, the Token Histogram overlays encoded bit-length distributions across strategies, showing how arithmetic and range coders concentrate probability mass below integer Huffman bounds.",
} as const;

let ep: EpisodeContext;
let rawVideoPath: string | undefined;
let testPassed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "03-article-surprisal-and-pareto",
    title: "Episode 3: Article Reader, Surprisal Heatmap & Pareto",
    subtitle: "Decode Wikipedia articles in WASM and inspect surprisal, Pareto frontiers, and bit-length histograms.",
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

test("Episode 3: Read a decoded Wikipedia article and run Surprisal, Pareto, and Histogram views", async ({
  page,
}) => {
  const { narrator, demo, appUrl } = ep;
  const paced = narrator.enabled;
  narrator.start();

  await showIntroSplash(page, narrator, {
    badge: "EPISODE 03 · ARTICLE READER",
    title: "Surprisal Heatmap & Pareto Analysis",
    subtitle: "WASM .sfx decoding, tree breadcrumbs, per-symbol surprisal shading, and live codec benchmarks.",
    commands: ["ecdc analyze --codec model.ecdc article.txt --surprisal"],
  });

  ep.demo.startSection(
    "Article Decoding & Information-Theoretic Inspection",
    "Inspect Rendered wikitext, Tree Breadcrumb, WASM Surprisal Heatmap, Pareto Plot, and Token Histogram.",
  );

  await page.goto(appUrl);
  await installDemoCursor(page, paced);
  await expect(page.locator("#search-input")).toBeEnabled({ timeout: 15_000 });

  // Open Claude Shannon via Search
  await narrator.speakDuring(page, NARRATION.intro, async () => {
    await demoType(page, "#search-input", "Claude Shannon", paced);
    await expect(page.locator("#search-results .search-item").first()).toBeVisible();
    await demoClick(page, "#search-results .search-item >> nth=0", paced);
    await expect(page.locator("#article-title")).toHaveText("Claude Shannon", { timeout: 10_000 });
  });

  await narrator.say(page, NARRATION.reader);
  await demo.capture(page, "01-rendered-article", "Decoded Claude Shannon Wikipedia article with Infobox, Tree Breadcrumb, and compression telemetry.");

  // Open Surprisal Heatmap tab
  await narrator.speakDuring(page, NARRATION.surprisal, async () => {
    await demoClick(page, "#btn-view-surprisal", paced);
    await expect(page.locator("#article-surprisal-panel")).toBeVisible();
    await expect(page.locator("#as-heatmap .hm-tok").first()).toBeVisible({ timeout: 15_000 });
    await demoSelect(page, "#as-codec-select", "leaf", paced);
    await expect(page.locator("#as-metrics .metric").first()).toBeVisible({ timeout: 10_000 });
  });
  await demo.capture(page, "02-surprisal-heatmap", "WASM per-symbol surprisal heatmap computed under the article's Tree Leaf codec.");

  // Open Pareto Plot tab
  await narrator.speakDuring(page, NARRATION.pareto, async () => {
    await demoClick(page, "#btn-view-pareto", paced);
    await expect(page.locator("#article-pareto-panel")).toBeVisible();
    const runBtn = page.locator("#article-pareto-panel button.primary").first();
    if (await runBtn.isVisible()) {
      await demoClick(page, runBtn, paced);
    }
    await page.waitForTimeout(paced ? 1500 : 600);
  });
  await demo.capture(page, "03-pareto-plot", "Interactive Pareto frontier comparing prebuilt library codecs on Claude Shannon.");

  // Open Token Histogram tab
  await narrator.speakDuring(page, NARRATION.histogram, async () => {
    await demoClick(page, "#btn-view-histogram", paced);
    await expect(page.locator("#article-histogram-panel")).toBeVisible();
    await page.waitForTimeout(paced ? 1200 : 500);
  });
  await demo.capture(page, "04-token-histogram", "Overlaid token bit-length histogram comparing entropy coding strategies on the article.");

  await showOutroSplash(page, narrator);
});
