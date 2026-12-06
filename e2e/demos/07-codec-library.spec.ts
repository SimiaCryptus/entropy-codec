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
  openLibrary:
    "The Prebuilt Codec Library hosts over one hundred and sixty models specified by individual JSON files and trained on more than five megabytes of data per domain.",
  filterModels:
    "Every filter dropdown is populated dynamically from catalog.json. Let's narrow the view to sort-preserving BPE-token codecs across human languages, code, and structured data.",
  configureColumns:
    "The table supports live column presets, drag-to-reorder headers, and custom visibility. Switching to the Benchmarks preset highlights encode and decode throughput alongside runtime RAM.",
  openInStudio:
    "Any prebuilt codec can be loaded directly into the Studio with one click, automatically attaching its BPE merge table when needed.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "07-codec-library",
    title: "Episode 7 — Prebuilt Codec Library",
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

test("Episode 7: Explore, filter, configure, and load models from the Prebuilt Codec Library", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 7",
    title: "Prebuilt Codec Library",
    subtitle:
      "Browse 166 JSON-specified codecs across 13 domains (>5 MB each), filter by strategy & encoding, and launch directly in Studio.",
    commands: ["166 Models", "68+ MB Corpora", "bytes · utf8 · bpe · words"],
  });

  await page.goto(appUrl);
  await expect(page.locator("#backend-badge")).toContainText("Native Server");

  await narrator.speakDuring(page, NARRATION.openLibrary, async () => {
    await demoClick(page, page.locator("#btn-library"), paced, 450);
  });
  await expect(page.locator("#lib-count-badge")).toContainText("Prebuilt Models");
  await expect(page.locator("#lib-summary .metric")).toHaveCount(6);
  await expect(page.locator("#lib-tbody tr").first()).toBeVisible();
  await demo.capture(
    page,
    "01-library-overview",
    "Prebuilt Codec Library overview showing all 166 models, summary KPIs, and >68 MB total training corpora.",
  );

  await narrator.speakDuring(page, NARRATION.filterModels, async () => {
    await demoSelect(page, page.locator("#filter-encoding"), "bpe-tokens", paced, 350);
    await demoClick(page, page.locator("#filter-sort-only"), paced, 350);
    await demoType(page, page.locator("#filter-search"), "rust", paced, 350);
  });
  await expect(page.locator("#visible-count")).toContainText("Showing");
  await expect(page.locator("#lib-tbody tr")).not.toHaveCount(0);
  await demo.capture(
    page,
    "02-filtered-bpe-models",
    "Library filtered to sort-preserving BPE-token Rust codecs.",
  );

  await narrator.speakDuring(page, NARRATION.configureColumns, async () => {
    await demoClick(page, page.locator("#btn-reset-filters"), paced, 300);
    await demoClick(page, page.locator("#btn-columns"), paced, 350);
    await demoClick(
      page,
      page.locator('button[data-col-preset="benchmarks"]'),
      paced,
      400,
    );
    await demoClick(page, page.locator("#btn-close-cols"), paced, 300);
  });
  await expect(page.locator("#lib-thead-row")).toContainText("Runtime RAM");
  await demo.capture(
    page,
    "03-benchmarks-columns",
    "Benchmarks column preset showing throughput, encoded sizes, and runtime memory.",
  );

  await narrator.speakDuring(page, NARRATION.openInStudio, async () => {
    await demoSelect(page, page.locator("#filter-strategy"), "range", paced, 300);
    await demoClick(
      page,
      page.locator('#lib-tbody a.btn.primary').first(),
      paced,
      450,
    );
  });
  await expect(page.locator("#codec-status")).toContainText("Active Codec");
  await demo.capture(
    page,
    "04-loaded-in-studio",
    "Prebuilt .ecdc codec loaded directly into the Studio from the library.",
  );

  await showOutroSplash(page, narrator);
});
