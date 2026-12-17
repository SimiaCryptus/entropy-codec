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
    "Every Wikipedia article can be embedded into a geometric space by measuring its compression rate, in bits per byte, under every leaf codec in the entropy tree.",
  pca:
    "Opening the 3D Embeddings tab streams sampled rows from the binary LTEMB matrix via HTTP Range requests, computes a 3D PCA projection in the browser, and reports a live 5-fold cross-validation split-predictability score.",
  modes:
    "We can color points by child splits, leaf clusters, or raw BPB entropy, and switch between row-centered and z-score normalization to highlight relative codec specialization.",
  tsne:
    "Switching to streaming 3D t-SNE unfolds nonlinear neighborhood structure live on the WebGL canvas, while codec loading vectors show which specialist models pull each cluster apart.",
  inspect:
    "Hovering or clicking any article point opens an inline inspector with its top matching codecs, letting us jump straight into reading the Wikipedia article or seeding a custom codec basket.",
} as const;

let ep: EpisodeContext;
let rawVideoPath: string | undefined;
let testPassed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "02-3d-article-embeddings",
    title: "Episode 2: 3D BPB Article Embeddings (PCA & t-SNE)",
    subtitle: "Project Wikipedia articles into 3D compression-rate space with live 5-fold CV probes.",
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

test("Episode 2: Explore 3D PCA and t-SNE BPB article embeddings in Three.js", async ({
  page,
}) => {
  const { narrator, demo, appUrl } = ep;
  const paced = narrator.enabled;
  narrator.start();

  await showIntroSplash(page, narrator, {
    badge: "EPISODE 02 · 3D EMBEDDINGS",
    title: "3D BPB Article Embeddings",
    subtitle: "Range-sliced .ltemb matrices, Jacobi 3D PCA, streaming t-SNE, and live 5-fold CV probes.",
    commands: ["ecdc line-tree embed wiki.txt --codec-dir collections/leaves -o leaves.ltemb"],
  });

  ep.demo.startSection(
    "3D BPB Embedding Projection",
    "Inspect Wikipedia article clusters in 3D PCA and t-SNE compression-rate space.",
  );

  await page.goto(appUrl);
  await installDemoCursor(page, paced);

  await expect(page.locator("#tree-container .tree-row").first()).toBeVisible({ timeout: 15_000 });
  await narrator.say(page, NARRATION.intro);

  // Switch to 3D Embeddings tab
  await narrator.speakDuring(page, NARRATION.pca, async () => {
    await demoClick(page, '[data-exp-tab="embeddings"]', paced);
    await expect(page.locator("#exp-embeddings-panel")).toBeVisible();
    await expect(page.locator("#emb-canvas")).toBeVisible();
    await expect(page.locator("#emb-status")).toContainText("pts", { timeout: 15_000 });
  });
  await demo.capture(page, "01-3d-pca", "3D PCA projection of Wikipedia BPB embeddings with codec loading vectors and 5-fold CV probe.");

  // Switch color & preprocessing modes
  await narrator.speakDuring(page, NARRATION.modes, async () => {
    await demoSelect(page, "#emb-color-select", "leaf", paced);
    await demoSelect(page, "#emb-preprocess-select", "zscore", paced);
    await demoSelect(page, "#emb-color-select", "bpb", paced);
  });
  await demo.capture(page, "02-bpb-coloring", "3D PCA colored by per-article BPB entropy under z-score preprocessing.");

  // Switch to 3D t-SNE + auto-rotate
  await narrator.speakDuring(page, NARRATION.tsne, async () => {
    await demoSelect(page, "#emb-color-select", "leaf", paced);
    await demoClick(page, "#btn-emb-tsne", paced);
    await expect(page.locator("#emb-perp-select")).toBeVisible();
    await demoClick(page, "#btn-emb-rotate", paced);
    await page.waitForTimeout(paced ? 1400 : 400);
  });
  await demo.capture(page, "03-3d-tsne", "Live streaming 3D t-SNE layout separating Wikipedia topic clusters.");

  // Jump from Explorer to an article to complete the narrative loop
  await narrator.speakDuring(page, NARRATION.inspect, async () => {
    await demoClick(page, "#btn-emb-rotate", paced);
    await demoClick(page, '[data-exp-tab="articles"]', paced);
    await demoClick(page, "#exp-article-list .exp-art-title >> nth=0", paced);
    await expect(page.locator("#article-view")).toBeVisible({ timeout: 10_000 });
  });
  await demo.capture(page, "04-opened-article", "Seamless navigation from the cluster and embedding explorer into the decoded Wikipedia article.");

  await showOutroSplash(page, narrator);
});
