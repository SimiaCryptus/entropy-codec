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

const ARCHIVE_CODEC_FAST = "markov-english-o1-gw";
const ARCHIVE_CODEC_STRONG = "markov-english-o6-range";

const CODEC_PATHS: Record<string, string> = {
  [ARCHIVE_CODEC_FAST]: path.join(
    REPO_ROOT,
    "library",
    ARCHIVE_CODEC_FAST,
    `${ARCHIVE_CODEC_FAST}.ecdc`,
  ),
  [ARCHIVE_CODEC_STRONG]: path.join(
    REPO_ROOT,
    "library",
    ARCHIVE_CODEC_STRONG,
    `${ARCHIVE_CODEC_STRONG}.ecdc`,
  ),
};

interface DemoArticle {
  title: string;
  slug: string;
  codecId: string;
  wikitext: string;
}

const DEMO_ARTICLES: DemoArticle[] = [
  {
    title: "Claude Shannon",
    slug: "Claude_Shannon",
    codecId: ARCHIVE_CODEC_FAST,
    wikitext: `{{Infobox scientist
| name = Claude Elwood Shannon
| birth_date = April 30, 1916
| field = Information Theory, Entropy Coding, Data Compression
}}
'''Claude Elwood Shannon''' founded [[Information theory]] and proved the source coding theorem for lossless [[Entropy coding]] and data compression.

== Entropy and source coding ==
In his 1948 paper on information theory, Shannon proved that the minimum expected codeword bit length per symbol is bounded below by the Shannon entropy H(X) = -sum P(x) log2 P(x). Prefix-free codes such as [[Huffman coding]] and fractional-interval codes such as [[Arithmetic coding]] approach this entropy bound by assigning shorter bitstreams to probable symbols and longer bitstreams to surprising symbols.

Shannon's separation of probability modeling from entropy coding enables adaptive Markov models, range coders, and alphabetic trees to achieve high compression ratios across structured prose.

[[Category:Information theory]]
[[Category:Data compression]]`,
  },
  {
    title: "Huffman coding",
    slug: "Huffman_coding",
    codecId: ARCHIVE_CODEC_FAST,
    wikitext: `{{Infobox algorithm
| name = Huffman coding
| inventor = David A. Huffman
| year = 1952
| class = Prefix-free entropy coding
}}
'''Huffman coding''' is an optimal symbol-by-symbol prefix-free [[Entropy coding]] algorithm grounded in [[Claude Shannon|Shannon's]] [[Information theory]].

== Prefix-free codewords and entropy ==
Huffman coding assigns shorter bit lengths to high-probability symbols and longer bit lengths to rare symbols by merging lowest-probability nodes into a binary code tree. Because every codeword has an integer bit length, Huffman coding incurs up to one bit of redundancy per symbol relative to Shannon entropy H(X), motivating fractional-bit [[Arithmetic coding]] and range coding.

Canonical Huffman coding and alphabetic Garsia-Wachs trees standardize codeword assignment for compact headers and sort-preserving bitstreams.

[[Category:Data compression]]
[[Category:Information theory]]`,
  },
  {
    title: "Arithmetic coding",
    slug: "Arithmetic_coding",
    codecId: ARCHIVE_CODEC_FAST,
    wikitext: `{{Infobox algorithm
| name = Arithmetic coding
| class = Fractional-bit entropy coding
}}
'''Arithmetic coding''' is a lossless [[Entropy coding]] method in [[Information theory]] that encodes an entire symbol sequence into a single fractional sub-interval of [0, 1).

== Approaching Shannon entropy ==
Unlike [[Huffman coding]], which constrains each codeword to an integer bit length, arithmetic coding and range coding spend -log2 P(x) fractional bits per symbol, approaching [[Claude Shannon|Shannon's]] source coding theorem entropy bound H(X) asymptotically. When paired with higher-order Markov probability models, arithmetic coding produces compact sort-preserving bitstreams with minimal redundancy.

[[Category:Data compression]]
[[Category:Information theory]]`,
  },
  {
    title: "Information theory",
    slug: "Information_theory",
    codecId: ARCHIVE_CODEC_FAST,
    wikitext: `{{Infobox academic discipline
| name = Information theory
| founder = [[Claude Shannon]]
| year = 1948
}}
'''Information theory''' studies the quantification, lossless compression, and reliable communication of information, founded by [[Claude Shannon]] in 1948.

== Entropy, cross-entropy, and coding ==
The surprisal of a symbol with probability P(x) is -log2 P(x) bits. The expected surprisal is the Shannon entropy H(X), while encoding symbols with an approximate model Q yields the cross-entropy H(P, Q). Lossless compressors like [[Huffman coding]], [[Arithmetic coding]], and [[Entropy coding]] range coders minimize average codeword bit lengths toward Shannon entropy.

[[Category:Information theory]]
[[Category:Data compression]]`,
  },
  {
    title: "Entropy coding",
    slug: "Entropy_coding",
    codecId: ARCHIVE_CODEC_FAST,
    wikitext: `{{Infobox algorithm
| name = Entropy coding
| class = Lossless data compression
}}
'''Entropy coding''' is the lossless compression stage of [[Information theory]] that maps symbols and their conditional probabilities into minimal-length bitstreams.

== Family of entropy coders ==
Major entropy coding families include prefix-free [[Huffman coding]], sort-preserving Garsia-Wachs alphabetic trees, bit-renormalizing [[Arithmetic coding]], and byte-renormalizing range coding. Guided by [[Claude Shannon|Shannon's]] source coding theorem, each entropy coder trades coding throughput against proximity to Shannon entropy H(X).

[[Category:Data compression]]
[[Category:Information theory]]`,
  },
  {
    title: "DNA sequencing",
    slug: "DNA_sequencing",
    codecId: ARCHIVE_CODEC_STRONG,
    wikitext: `{{Infobox biology
| name = DNA sequencing
| subject = Genomics and nucleotide polymers
}}
'''DNA sequencing''' determines the nucleic acid sequence of adenine (A), guanine (G), cytosine (C), and thymine (T) bases in a DNA molecule.

== Sample genomic motifs ==
Polymerase chain reaction amplification produces reads such as ACGTACGTATGCTTAGGCTAGCGATCGATGCTAGCATCGATCGTTAGCGTACGATCGATGCTAGCATCGATCGATCGTTAGCGA. High-throughput Illumina sequencing-by-synthesis and Oxford Nanopore nanopore translocation measure fluorescent dNTP incorporation or ionic current shifts across lipid bilayers.

[[Category:Molecular biology]]`,
  },
  {
    title: "Rust programming language",
    slug: "Rust_programming_language",
    codecId: ARCHIVE_CODEC_STRONG,
    wikitext: `{{Infobox programming language
| name = Rust
| paradigm = Multi-paradigm, systems programming
}}
'''Rust''' is a general-purpose systems programming language emphasizing memory safety, zero-cost abstractions, and fearless concurrency through compile-time ownership and borrow checking.

== Ownership example ==
fn main() { let mut vec: Vec<u32> = vec![10, 20, 30]; for x in &mut vec { *x *= 2; } println!("{:?}", vec); }
Traits, algebraic enums, pattern matching, and Cargo workspaces enable compiling safe native binaries and compact WebAssembly modules.

[[Category:Systems programming languages]]`,
  },
  {
    title: "French cuisine",
    slug: "French_cuisine",
    codecId: ARCHIVE_CODEC_STRONG,
    wikitext: `{{Infobox cuisine
| name = French cuisine
| region = France
}}
'''French cuisine''' encompasses regional cooking traditions celebrated for sauces, patisserie, fromage, and viniculture across Burgundy, Provence, Normandy, and Lyon.

== Classic preparations ==
Boeuf bourguignon, coq au vin, ratatouille, bouillabaisse, croissant feuillete, creme brulee, and veloute mother sauces rely on mirepoix aromatics, beurre noisette, shallots, tarragon, and slow braising in enameled cast-iron cocottes.

[[Category:Culinary arts]]`,
  },
];

function buildEncodedDemoArchive() {
  const codecsMap = new Map<string, Buffer>();
  for (const [id, p] of Object.entries(CODEC_PATHS)) {
    codecsMap.set(id, readFileSync(p));
  }

  const sfxMap = new Map<string, Buffer>();
  const indexRows: Array<[string, string, number, number, string]> = [];
  let totalRaw = 0;
  let totalSfx = 0;

  for (const art of DEMO_ARTICLES) {
    const raw = Buffer.from(art.wikitext, "utf8");
    const codecPath = CODEC_PATHS[art.codecId];
    const encoded = execFileSync(ECDC_BIN, ["encode", "--codec", codecPath], {
      input: raw,
    });
    const header = Buffer.from(
      `#!/usr/bin/env -S ecdc decode --codec codecs/${art.codecId}.ecdc --skip-shebang\n`,
      "utf8",
    );
    const sfx = Buffer.concat([header, encoded]);
    const relPath = `articles/${art.slug}.sfx`;
    sfxMap.set(relPath, sfx);
    indexRows.push([art.title, relPath, raw.length, sfx.length, art.codecId]);
    totalRaw += raw.length;
    totalSfx += sfx.length;
  }

  const manifest = {
    payload_ratio: totalRaw / Math.max(1, totalSfx),
    codecs: [ARCHIVE_CODEC_FAST, ARCHIVE_CODEC_STRONG],
  };

  return { codecsMap, sfxMap, indexRows, manifest };
}

async function startDemoArchiveServer(
  archive: ReturnType<typeof buildEncodedDemoArchive>,
) {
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
    if (urlPath.startsWith("codecs/") && urlPath.endsWith(".ecdc")) {
      const id = urlPath.slice("codecs/".length, -".ecdc".length);
      const bytes = archive.codecsMap.get(id);
      if (bytes) {
        res.writeHead(200, { ...headers, "Content-Type": "application/octet-stream" });
        return res.end(bytes);
      }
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

const NARRATION = {
  buildBasket:
    "As you browse Wikipedia articles, you can add seed articles to a codec shopping list right from the article header or sidebar.",
  trainPrototype:
    "Inside the Custom Codec Workshop, we configure a single browser-trained prototype codec and train it directly in WebAssembly on our shopping list.",
  streamingScan:
    "Once trained, the streaming benefit scanner evaluates unseen archive articles live in ecdc.wasm, surfacing related Information Theory articles that compress better with our custom codec while ranking unrelated topics lower.",
  retrainCluster:
    "With one click, we re-train the custom codec on the discovered matching articles, upgrading it to version two on the expanded topic cluster.",
  paretoWithCustom:
    "Opening a matched article and switching to the Pareto Plot now plots our custom codec in gold alongside all archive-specific codecs and the prebuilt Codec Library.",
  histogramWithCustom:
    "And in the Token Histogram tab, our custom codec and archive-specific codecs appear right alongside library models so we can compare their token bit-weight distributions directly.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "12-custom-wiki-codec-workshop",
    title: "Episode 12 — Custom Wiki Codec Workshop & Streaming Discovery",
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

test("Episode 12: Build an article shopping list, train a custom codec, stream-scan for matches, re-train, and compare in Pareto & Histogram", async ({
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
      badge: "Episode 12",
      title: "Custom Wiki Codec Workshop",
      subtitle:
        "Curate an article shopping list, train a custom WASM codec, stream-scan for matching articles, re-train on the cluster, and compare in Pareto & Histogram plots.",
      commands: ["Article Basket", "Train in WASM", "Streaming Scan", "Re-train + Plots"],
    });

    await page.goto(`${appUrl}/wiki/?src=${encodeURIComponent(dataServer.url)}`);
    await expect(page.locator("#wasm-badge")).toContainText("Ready");
    await expect(page.locator("#article-title")).toContainText("Claude Shannon");

    // 1. Add 2 seed articles to the shopping list (one via article header, one via search dropdown + button)
    await narrator.speakDuring(page, NARRATION.buildBasket, async () => {
      await demoClick(page, page.locator("#btn-article-basket"), paced, 350);
      await expect(page.locator("#btn-article-basket")).toContainText("In Basket");
      await demoType(page, page.locator("#search-input"), "Huffman", paced, 250);
      const huffmanBtn = page
        .locator("#search-results .search-item", { hasText: "Huffman coding" })
        .locator(".li-basket-btn")
        .first();
      await expect(huffmanBtn).toBeVisible();
      await demoClick(page, huffmanBtn, paced, 350);
      await expect(page.locator("#topbar-basket-badge")).toContainText("2");
    });
    await demo.capture(
      page,
      "01-article-shopping-list-selection",
      "Adding seed Wikipedia articles (Claude Shannon & Huffman coding) to the custom codec shopping list.",
    );

    // 2. Open Custom Codec Workshop and train prototype codec (v1)
    await narrator.speakDuring(page, NARRATION.trainPrototype, async () => {
      await demoClick(page, page.locator("#btn-custom-codec"), paced, 350);
      await expect(page.locator("#custom-codec-view")).toBeVisible();
      await demoType(page, page.locator("#cc-name"), "InfoTheory Custom", paced);
      await demoSelect(page, page.locator("#cc-strategy"), "range", paced, 250);
      await demoSelect(page, page.locator("#cc-order"), "3", paced, 250);
      await demoClick(page, page.locator("#cc-train-btn"), paced, 400);
      await expect(page.locator("#cc-status-pill")).toContainText("v1");
    });
    await demo.capture(
      page,
      "02-prototype-codec-trained",
      "Prototype custom order-3 Range codec trained in WebAssembly on the 2-article shopping list.",
    );

    // 3. Run Streaming Benefit Scanner to discover matching articles
    await narrator.speakDuring(page, NARRATION.streamingScan, async () => {
      await demoClick(page, page.locator("#cc-scan-btn"), paced, 350);
      await page.waitForFunction(
        () => {
          const rows = document.querySelectorAll("#cc-scan-tbody tr .scan-art-link");
          const stopHidden = (document.querySelector("#cc-stop-scan-btn") as HTMLElement | null)?.hidden;
          return rows.length >= 6 && stopHidden === true;
        },
        { timeout: 30_000 },
      );
    });
    await expect(page.locator("#cc-scan-kpis")).toBeVisible();
    await demo.capture(
      page,
      "03-streaming-benefit-scan-results",
      "Streaming scan results ranking unseen archive articles by compression gain against the archive baseline.",
    );

    // 4. Re-train on Matching Articles (v1 -> v2)
    await narrator.speakDuring(page, NARRATION.retrainCluster, async () => {
      await demoClick(page, page.locator("#cc-retrain-matches-btn"), paced, 450);
      await expect(page.locator("#cc-status-pill")).toContainText("v2");
    });
    await demo.capture(
      page,
      "04-retrained-on-matching-cluster",
      "Custom codec re-trained (v2) on the expanded cluster of discovered matching articles.",
    );

    // 5. Browse a matched article from scan results and view Pareto Plot with Custom + Archive codecs
    await narrator.speakDuring(page, NARRATION.paretoWithCustom, async () => {
      const arithLink = page.locator("#cc-scan-tbody .scan-art-link", { hasText: "Arithmetic coding" }).first();
      await demoClick(page, arithLink, paced, 300);
      await expect(page.locator("#article-view")).toBeVisible();
      await demoClick(page, page.locator("#btn-view-pareto"), paced, 300);
      await page.waitForFunction(
        () => {
          const btn = document.querySelector("#ap-run-btn") as HTMLButtonElement | null;
          const rows = document.querySelectorAll("#ap-tbody tr[data-id]");
          return !!btn && !btn.disabled && rows.length >= 14;
        },
        { timeout: 60_000 },
      );
    });
    await expect(page.locator("#ap-tbody")).toContainText("InfoTheory Custom");
    await expect(page.locator("#ap-tbody")).toContainText(ARCHIVE_CODEC_STRONG);
    await demo.capture(
      page,
      "05-pareto-with-custom-and-archive-codecs",
      "Article Pareto Plot showing the custom v2 codec (gold) alongside both archive-specific codecs and the Codec Library.",
    );

    // 6. Switch to Token Histogram tab showing Custom + Archive + Library codecs
    await narrator.speakDuring(page, NARRATION.histogramWithCustom, async () => {
      await demoClick(page, page.locator("#btn-view-histogram"), paced, 350);
      await page.waitForFunction(
        () => {
          const tbody = document.querySelector("#ah-tbody");
          return !!tbody && tbody.textContent?.includes("InfoTheory Custom") && tbody.querySelectorAll("tr").length >= 4;
        },
        { timeout: 30_000 },
      );
    });
    await expect(page.locator("#ah-svg path").first()).toBeVisible();
    await demo.capture(
      page,
      "06-histogram-with-custom-and-archive-codecs",
      "Token Weight Histogram comparing the custom-trained v2 codec, archive-specific codecs, and library codecs.",
    );

    await showOutroSplash(page, narrator);
  } finally {
    await dataServer.close();
  }
});
