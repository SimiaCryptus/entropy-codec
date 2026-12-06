import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import http from "node:http";
import path from "node:path";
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

const REPO_ROOT = path.resolve(import.meta.dirname, "..", "..");
const ECDC_BIN = path.join(REPO_ROOT, "target", "release", "ecdc");
const ARCHIVE_CODEC_ID = "markov-english-o6-range";
const ARCHIVE_CODEC_PATH = path.join(
  REPO_ROOT,
  "library",
  ARCHIVE_CODEC_ID,
  `${ARCHIVE_CODEC_ID}.ecdc`,
);

interface DemoArticle {
  title: string;
  slug: string;
  wikitext: string;
}

const DEMO_ARTICLES: DemoArticle[] = [
  {
    title: "Claude Shannon",
    slug: "Claude_Shannon",
    wikitext: `{{Infobox scientist
| name = Claude Elwood Shannon
| birth_date = April 30, 1916
| death_date = February 24, 2001
| field = Mathematics, Electrical Engineering, Information Theory
| known_for = Information theory, Shannon entropy, Source coding theorem
}}
'''Claude Elwood Shannon''' (April 30, 1916 – February 24, 2001) was an American mathematician, electrical engineer, computer scientist, and cryptographer known as the "father of [[Information theory]]".

== Source coding theorem ==
In 1948, Shannon published ''A Mathematical Theory of Communication'' in the Bell System Technical Journal. In this landmark paper, he defined [[Information theory|Shannon entropy]] as the fundamental lower bound on the average number of bits required per symbol to losslessly represent a message drawn from a probabilistic source.

Modern prefix-free and arithmetic entropy coders—including [[Huffman coding]], [[Arithmetic coding]], range coders, Garsia-Wachs alphabetic trees, and neural probability estimators—directly operationalize Shannon's framework by assigning shorter codewords to predictable tokens and longer codewords to surprising ones.

== Legacy in compression ==
Shannon's separation of ''modeling'' (estimating symbol probabilities given context) from ''coding'' (turning probabilities into bitstreams) underpins every modern compressor, from order-6 Markov models to LLM-based text compressors.

[[Category:Information theorists]]
[[Category:American mathematicians]]
[[Category:Data compression]]`,
  },
  {
    title: "Huffman coding",
    slug: "Huffman_coding",
    wikitext: `{{Infobox algorithm
| name = Huffman coding
| inventor = David A. Huffman
| year = 1952
| class = Entropy coding, Prefix-free code
}}
'''Huffman coding''' is an optimal symbol-by-symbol prefix-free entropy code developed by David A. Huffman in 1952 while a PhD student at MIT.

== Algorithm ==
Given a table of symbol frequencies, Huffman's algorithm builds a binary tree bottom-up by repeatedly merging the two lowest-probability nodes. Frequent symbols sit near the root with short bit lengths, while rare symbols sit deeper in the tree.

Because every codeword has an integer number of bits, Huffman coding incurs up to 1 bit of redundancy per symbol compared to [[Information theory|Shannon entropy]], motivating fractional-bit methods such as [[Arithmetic coding]].

== Canonical and alphabetic variants ==
Canonical Huffman codes standardize bit assignments from codeword lengths alone for compact headers and fast table-driven decoding, while Garsia-Wachs and Gilbert-Moore codes preserve lexicographic sort order across encoded keys.

[[Category:Data compression]]
[[Category:Information theory]]`,
  },
  {
    title: "Arithmetic coding",
    slug: "Arithmetic_coding",
    wikitext: `{{Infobox algorithm
| name = Arithmetic coding
| class = Entropy coding, Sort-preserving range coding
| optimality = Approaches Shannon entropy asymptotically
}}
'''Arithmetic coding''' encodes an entire message into a single fractional interval within [0, 1), recursively subdividing the active interval in proportion to each symbol's conditional probability.

== Fractional bit weights ==
Unlike [[Huffman coding]], which restricts each token to an integer bit length, arithmetic and range coders effectively spend -log2(P) fractional bits per symbol. When paired with higher-order Markov contexts or neural predictors, arithmetic coding approaches the [[Claude Shannon|Shannon]] entropy limit closely.

== Sort preservation ==
Because sub-intervals are laid out in lexicographic symbol order, arithmetic and range bitstreams naturally preserve the sort order of the original strings, enabling compressed database indexes and prefix scans without decoding.

[[Category:Data compression]]
[[Category:Entropy coding]]`,
  },
  {
    title: "Information theory",
    slug: "Information_theory",
    wikitext: `{{Infobox academic discipline
| name = Information theory
| founder = [[Claude Shannon]]
| year = 1948
| core_concepts = Entropy, Cross-entropy, Mutual information, Channel capacity
}}
'''Information theory''' is the mathematical study of the quantification, storage, and communication of information, founded by [[Claude Shannon]] in 1948.

== Entropy and cross-entropy ==
The self-information (or surprisal) of a token occurring with probability P is -log2(P) bits. The expected surprisal under the true distribution is the Shannon entropy H, while the expected bit length produced by an approximate model Q is the cross-entropy H(P, Q).

Comparing codecs on the same Wikipedia article exposes cross-entropy directly: in-domain English Markov and BPE codecs concentrate token weights at low bit lengths, while out-of-domain models shift the distribution rightward.

[[Category:Information theory]]
[[Category:Mathematics]]`,
  },
];

function buildEncodedDemoArchive() {
  const codecBytes = readFileSync(ARCHIVE_CODEC_PATH);
  const sfxMap = new Map<string, Buffer>();
  const indexRows: Array<[string, string, number, number, string]> = [];
  let totalRaw = 0;
  let totalSfx = 0;

  for (const art of DEMO_ARTICLES) {
    const raw = Buffer.from(art.wikitext, "utf8");
    const encoded = execFileSync(
      ECDC_BIN,
      ["encode", "--codec", ARCHIVE_CODEC_PATH],
      { input: raw },
    );
    const header = Buffer.from(
      `#!/usr/bin/env -S ecdc decode --codec codecs/${ARCHIVE_CODEC_ID}.ecdc --skip-shebang\n`,
      "utf8",
    );
    const sfx = Buffer.concat([header, encoded]);
    const relPath = `articles/${art.slug}.sfx`;
    sfxMap.set(relPath, sfx);
    indexRows.push([art.title, relPath, raw.length, sfx.length, ARCHIVE_CODEC_ID]);
    totalRaw += raw.length;
    totalSfx += sfx.length;
  }

  const manifest = {
    payload_ratio: totalRaw / Math.max(1, totalSfx),
    codecs: [ARCHIVE_CODEC_ID],
  };

  return { codecBytes, sfxMap, indexRows, manifest };
}

const NARRATION = {
  openWiki:
    "The WebAssembly Wiki Reader decodes compressed self-extracting Wikipedia articles directly in the browser using ecdc.wasm, displaying live compression telemetry, infoboxes, and wikilinks.",
  navigateAndRaw:
    "Clicking any wikilink or searching the index decodes the target article on demand. Switching to Raw Source reveals the underlying wikitext restored bit-for-bit from the compressed stream.",
  livePareto:
    "Opening the Pareto Plot tab runs a live cross-product benchmark in the browser, encoding and decoding this exact article across the Codec Library plus the archive's own codec.",
  inspectPareto:
    "As results stream in, the interactive chart traces the live Pareto frontier between compression ratio and throughput. Clicking any codec inspects its dominance metrics and lets us compare axes like Bits per Byte versus Decode Speed.",
  paretoToHistogram:
    "One click sends the Pareto-optimal codecs straight into the Token Histogram tab, plotting each codec's encoded token bit-length distribution with vertical dashed mean-bit markers.",
  compareTokenizers:
    "Switching to the Tokenizers preset compares Bytes, BPE, and Words codecs side by side across Overlay, Grouped Bars, and native ecdc.wasm SVG histogram cards.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "11-wiki-reader-and-analysis",
    title: "Episode 11 — Wiki Reader, Live Pareto Plot & Token Histogram",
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

async function startDemoArchiveServer(archive: ReturnType<typeof buildEncodedDemoArchive>) {
  const server = http.createServer((req, res) => {
    const urlPath = decodeURIComponent((req.url || "/").split("?")[0]).replace(/^\/+/, "");
    const headers: Record<string, string> = {
      "Access-Control-Allow-Origin": "*",
      "Cache-Control": "no-store",
    };
    if (urlPath === "index.json") {
      res.writeHead(200, { ...headers, "Content-Type": "application/json; charset=utf-8" });
      return res.end(JSON.stringify(archive.indexRows));
    }
    if (urlPath === "manifest.json") {
      res.writeHead(200, { ...headers, "Content-Type": "application/json; charset=utf-8" });
      return res.end(JSON.stringify(archive.manifest));
    }
    if (urlPath === `codecs/${ARCHIVE_CODEC_ID}.ecdc`) {
      res.writeHead(200, { ...headers, "Content-Type": "application/octet-stream" });
      return res.end(archive.codecBytes);
    }
    const sfx = archive.sfxMap.get(urlPath);
    if (sfx) {
      res.writeHead(200, { ...headers, "Content-Type": "application/octet-stream" });
      return res.end(sfx);
    }
    res.writeHead(404, headers);
    return res.end(`Not found: ${urlPath}`);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  const port = typeof addr === "object" && addr ? addr.port : 0;
  return {
    url: `http://127.0.0.1:${port}`,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

test("Episode 11: Browse compressed Wikipedia articles and run live Pareto & Token Histogram plots in WASM", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  const archive = buildEncodedDemoArchive();
  const dataServer = await startDemoArchiveServer(archive);
  try {
  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 11",
    title: "Wiki Reader × Codec Library",
    subtitle:
      "Decode compressed Wikipedia articles in WebAssembly and run live in-browser Pareto benchmarks & Token Weight Histograms per article.",
    commands: ["ecdc.wasm Wiki", "Live Pareto Plot", "Token Histogram", "Bytes / BPE / Words"],
  });

  await page.goto(`${appUrl}/wiki/?src=${encodeURIComponent(dataServer.url)}`);
  await expect(page.locator("#wasm-badge")).toContainText("Ready");
  await expect(page.locator("#article-title")).toContainText("Claude Shannon");
  await expect(page.locator("#article-telemetry")).toContainText(ARCHIVE_CODEC_ID);

  await narrator.speakDuring(page, NARRATION.openWiki, async () => {
    await page.waitForTimeout(paced ? 500 : 150);
  });
  await demo.capture(
    page,
    "01-wiki-rendered-article",
    "Rendered Wikipedia article decoded live in WebAssembly with .sfx compression ratio, codec ID, and decode latency.",
  );

  await narrator.speakDuring(page, NARRATION.navigateAndRaw, async () => {
    await demoType(page, page.locator("#search-input"), "Huffman", paced);
    await page.waitForSelector("#search-results .search-item");
    await page.locator("#search-input").press("Enter");
    await expect(page.locator("#article-title")).toContainText("Huffman coding");
    await demoClick(page, page.locator("#btn-view-raw"), paced, 400);
    await expect(page.locator("#article-raw")).toBeVisible();
    // Navigate back to Claude Shannon for the deep cross-product analysis
    await demoClick(page, page.locator("#btn-back"), paced, 300);
    await expect(page.locator("#article-title")).toContainText("Claude Shannon");
  });
  await demo.capture(
    page,
    "02-wiki-raw-source",
    "Search navigation and Raw Source tab displaying bit-exact decoded wikitext.",
  );

  // Switch to Pareto Plot tab and run live in-browser WASM benchmark
  await narrator.speakDuring(page, NARRATION.livePareto, async () => {
    await demoClick(page, page.locator("#btn-view-pareto"), paced, 300);
    await expect(page.locator("#article-pareto-panel")).toBeVisible();
    await page.waitForFunction(
      () => {
        const btn = document.querySelector("#ap-run-btn") as HTMLButtonElement | null;
        const rows = document.querySelectorAll("#ap-tbody tr[data-id]");
        return !!btn && !btn.disabled && rows.length >= 12;
      },
      { timeout: 60_000 },
    );
  });
  await expect(page.locator("#ap-svg .pf-point").first()).toBeVisible();
  await demo.capture(
    page,
    "03-article-pareto-plot",
    "Live in-browser Pareto Plot benchmarking Codec Library models + Archive Codec on the Claude Shannon article.",
  );

  await narrator.speakDuring(page, NARRATION.inspectPareto, async () => {
    await demoClick(page, page.locator("#ap-tbody tr[data-id]").first(), paced, 350);
    await expect(page.locator("#ap-detail-bar")).toBeVisible();
    await demoSelect(page, page.locator("#ap-x-metric"), "bits_per_byte", paced, 300);
    await demoSelect(page, page.locator("#ap-y-metric"), "decode_mb_s", paced, 300);
  });
  await demo.capture(
    page,
    "04-article-pareto-bits-vs-decode",
    "Reconfigured Pareto Plot: Bits/Byte vs Decode Throughput (MB/s) with selected Pareto-optimal codec inspector.",
  );

  // Jump straight from Pareto frontier into Token Histogram tab
  await narrator.speakDuring(page, NARRATION.paretoToHistogram, async () => {
    await demoClick(page, page.locator("#ap-compare-hist-btn"), paced, 350);
    await expect(page.locator("#article-histogram-panel")).toBeVisible();
    await page.waitForFunction(
      () => {
        const rows = document.querySelectorAll("#ah-tbody tr");
        return rows.length >= 2 && !rows[0].textContent?.includes("No histograms");
      },
      { timeout: 30_000 },
    );
  });
  await expect(page.locator("#ah-svg path").first()).toBeVisible();
  await demo.capture(
    page,
    "05-token-histogram-pareto-overlay",
    "Token Weight Histogram comparing Pareto-optimal codecs on the article (% of tokens per bit-length bin with mean-bit markers).",
  );

  // Compare Bytes vs BPE vs Words tokenizers across Grouped Bars and Individual WASM SVG Cards
  await narrator.speakDuring(page, NARRATION.compareTokenizers, async () => {
    await demoSelect(page, page.locator("#ah-preset"), "tokenizers", paced, 350);
    await page.waitForFunction(
      () => document.querySelectorAll("#ah-tbody tr").length >= 4,
      { timeout: 30_000 },
    );
    await demoSelect(page, page.locator("#ah-mode"), "grouped", paced, 450);
  });
  await demo.capture(
    page,
    "06-token-histogram-tokenizers-grouped",
    "Grouped Bars comparison of Bytes, BPE, and Words tokenizers showing how larger tokens shift bit-weight distributions.",
  );

  await demoSelect(page, page.locator("#ah-mode"), "cards", paced, 350);
  await page.waitForFunction(
    () => document.querySelectorAll("#ah-cards-grid .hist-card-svg svg").length >= 4,
    { timeout: 30_000 },
  );
  await demo.capture(
    page,
    "07-token-histogram-wasm-svg-cards",
    "Individual native ecdc.wasm SVG histogram cards rendered side by side for each selected codec.",
  );

  await showOutroSplash(page, narrator);
  } finally {
    await dataServer.close();
  }
});
