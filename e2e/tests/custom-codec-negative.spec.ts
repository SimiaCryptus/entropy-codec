import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import http from "node:http";
import path from "node:path";
import { expect, test } from "@playwright/test";

const REPO_ROOT = path.resolve(import.meta.dirname, "..", "..");
const WEB_ROOT = path.join(REPO_ROOT, "web");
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

const ARTICLES = [
  {
    title: "Claude Shannon",
    slug: "Claude_Shannon",
    codecId: ARCHIVE_CODEC_FAST,
    wikitext: `'''Claude Elwood Shannon''' founded [[Information theory]] and proved the source coding theorem for lossless [[Entropy coding]] and data compression. Shannon entropy H(X) = -sum P(x) log2 P(x) bounds expected codeword bit length for Huffman coding and arithmetic coding.`,
  },
  {
    title: "Huffman coding",
    slug: "Huffman_coding",
    codecId: ARCHIVE_CODEC_FAST,
    wikitext: `'''Huffman coding''' is an optimal symbol-by-symbol prefix-free [[Entropy coding]] algorithm grounded in [[Claude Shannon|Shannon's]] [[Information theory]]. Shorter bit lengths are assigned to high-probability symbols and longer bit lengths to rare symbols.`,
  },
  {
    title: "Arithmetic coding",
    slug: "Arithmetic_coding",
    codecId: ARCHIVE_CODEC_FAST,
    wikitext: `'''Arithmetic coding''' is a lossless [[Entropy coding]] method in [[Information theory]] that encodes a symbol sequence into a fractional sub-interval of [0, 1), approaching Shannon entropy H(X) asymptotically.`,
  },
  {
    title: "Information theory",
    slug: "Information_theory",
    codecId: ARCHIVE_CODEC_FAST,
    wikitext: `'''Information theory''' studies lossless compression, Shannon entropy H(X), cross-entropy H(P, Q), and reliable communication, using Huffman coding and arithmetic coding range coders.`,
  },
  {
    title: "DNA sequencing",
    slug: "DNA_sequencing",
    codecId: ARCHIVE_CODEC_STRONG,
    wikitext: `'''DNA sequencing''' determines nucleotide bases adenine (A), guanine (G), cytosine (C), and thymine (T). Genomic motifs: ACGTACGTATGCTTAGGCTAGCGATCGATGCTAGCATCGATCGTTAGCGTACGATCGATGCTAGCATCGATCGATCGTTAGCGA. Illumina sequencing-by-synthesis measures fluorescent dNTP incorporation.`,
  },
  {
    title: "Genomic PCR",
    slug: "Genomic_PCR",
    codecId: ARCHIVE_CODEC_STRONG,
    wikitext: `'''Genomic PCR''' amplifies nucleotide DNA sequences of adenine (A), guanine (G), cytosine (C), and thymine (T): ACGTACGTATGCTTAGGCTAGCGATCGATGCTAGCATCGATCGTTAGCGTACGATCGATGCTAGCATCGATCGATCGTTAGCGA using polymerase chain reaction primers.`,
  },
  {
    title: "French cuisine",
    slug: "French_cuisine",
    codecId: ARCHIVE_CODEC_STRONG,
    wikitext: `'''French cuisine''' celebrates sauces, patisserie, fromage, and viniculture across Burgundy, Provence, Normandy, and Lyon. Boeuf bourguignon, coq au vin, ratatouille, bouillabaisse, and creme brulee rely on mirepoix aromatics and slow braising.`,
  },
];

function buildArchive() {
  const codecsMap = new Map<string, Buffer>();
  for (const [id, p] of Object.entries(CODEC_PATHS)) {
    codecsMap.set(id, readFileSync(p));
  }
  const sfxMap = new Map<string, Buffer>();
  const indexRows: Array<[string, string, number, number, string]> = [];
  let totalRaw = 0;
  let totalSfx = 0;

  for (const art of ARTICLES) {
    const raw = Buffer.from(art.wikitext, "utf8");
    const encoded = execFileSync(ECDC_BIN, ["encode", "--codec", CODEC_PATHS[art.codecId]], {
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

  return {
    codecsMap,
    sfxMap,
    indexRows,
    manifest: {
      payload_ratio: totalRaw / Math.max(1, totalSfx),
      codecs: [ARCHIVE_CODEC_FAST, ARCHIVE_CODEC_STRONG],
    },
  };
}

const MIME: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json; charset=utf-8",
  ".webmanifest": "application/manifest+json",
};

async function startStaticServer(rootDir: string) {
  const server = http.createServer((req, res) => {
    let urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
    if (urlPath.endsWith("/")) urlPath += "index.html";
    const full = path.resolve(rootDir, "." + urlPath);
    if (!full.startsWith(rootDir)) {
      res.writeHead(403);
      return res.end("Forbidden");
    }
    try {
      const data = readFileSync(full);
      const ext = path.extname(full).toLowerCase();
      res.writeHead(200, {
        "Content-Type": MIME[ext] || "application/octet-stream",
        "Cache-Control": "no-store",
      });
      res.end(data);
    } catch {
      res.writeHead(404);
      res.end("Not found");
    }
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  const port = typeof addr === "object" && addr ? addr.port : 0;
  return {
    url: `http://127.0.0.1:${port}`,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

async function startArchiveServer(archive: ReturnType<typeof buildArchive>) {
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

test("Custom codec workshop: negative sample collection, negative codec training, contrastive scan, and routing results to pos/neg", async ({
  page,
}) => {
  const webServer = await startStaticServer(WEB_ROOT);
  const dataServer = await startArchiveServer(buildArchive());

  try {
    await page.goto(`${webServer.url}/wiki/?src=${encodeURIComponent(dataServer.url)}`);
    await expect(page.locator("#wasm-badge")).toContainText("Ready");
    await expect(page.locator("#article-title")).toContainText("Claude Shannon");

    // 1. Add positive seed articles (Claude Shannon via header, Huffman coding via sidebar)
    await page.locator("#btn-article-basket").click();
    await expect(page.locator("#btn-article-basket")).toContainText("In Basket");
    await page.locator('#article-list li[title="Huffman coding"] .li-basket-btn').click();

    // 2. Add negative seed article (DNA sequencing) via sidebar "-" button
    await page.locator('#article-list li[title="DNA sequencing"] .li-neg-btn').click();
    await expect(page.locator("#topbar-basket-badge")).toContainText("+2 / -1");

    // 3. Open workshop and verify both Positive and Negative sample lists
    await page.locator("#btn-custom-codec").click();
    await expect(page.locator("#custom-codec-view")).toBeVisible();
    await expect(page.locator("#cc-basket-list")).toContainText("Claude Shannon");
    await expect(page.locator("#cc-basket-list")).toContainText("Huffman coding");
    await expect(page.locator("#cc-neg-basket-list")).toContainText("DNA sequencing");
    await expect(page.locator("#cc-neg-status-pill")).toContainText("1 Queued");

    // 4. Train custom codec (should train both Positive v1 and Negative v1, and switch match rule to beats-negative)
    await page.locator("#cc-train-btn").click();
    await expect(page.locator("#cc-status-pill")).toContainText("v1");
    await expect(page.locator("#cc-neg-status-pill")).toContainText("Neg: Active · v1");
    await expect(page.locator("#cc-match-rule")).toHaveValue("beats-negative");
    await expect(page.locator("#cc-neg-codec-summary")).toBeVisible();

    // 5. Run streaming scan — should use negative codec, show Neg Size & Pos vs Neg columns,
    //    and exclude both positive & negative training articles (leaving 4 unseen articles).
    await page.locator("#cc-scan-btn").click();
    await page.waitForFunction(
      () => {
        const rows = document.querySelectorAll("#cc-scan-tbody tr .scan-art-link");
        const stopHidden = (document.querySelector("#cc-stop-scan-btn") as HTMLElement | null)?.hidden;
        return rows.length === 4 && stopHidden === true;
      },
      { timeout: 30_000 },
    );

    await expect(page.locator("#cc-col-neg-size")).toBeVisible();
    await expect(page.locator("#cc-col-neg-gain")).toBeVisible();

    // Verify Genomic PCR is scored as negative (Neg Match) while Arithmetic coding / Information theory are Pos Match
    const genomicRow = page.locator("#cc-scan-tbody tr", { hasText: "Genomic PCR" });
    await expect(genomicRow).toContainText("Neg Match");
    const arithRow = page.locator("#cc-scan-tbody tr", { hasText: "Arithmetic coding" });
    await expect(arithRow).toContainText("Pos Match");

    // 6. Send a scan result to Negative collection via per-row "+ Neg" button
    await genomicRow.locator(".scan-neg-btn").click();
    await expect(page.locator("#cc-neg-basket-list")).toContainText("Genomic PCR");
    await expect(genomicRow.locator(".scan-neg-btn")).toContainText("✓ Neg");
    await expect(page.locator("#cc-neg-status-pill")).toContainText("Stale");

    // 7. Send a scan result to Positive collection via per-row "+ Pos" button
    await arithRow.locator(".scan-basket-btn").click();
    await expect(page.locator("#cc-basket-list")).toContainText("Arithmetic coding");
    await expect(arithRow.locator(".scan-basket-btn")).toContainText("✓ Pos");

    // Mutual exclusivity: clicking "+ Neg" on Arithmetic coding moves it from Positive to Negative
    await arithRow.locator(".scan-neg-btn").click();
    await expect(page.locator("#cc-neg-basket-list")).toContainText("Arithmetic coding");
    await expect(page.locator("#cc-basket-list")).not.toContainText("Arithmetic coding");
    // Move it back to Positive
    await arithRow.locator(".scan-basket-btn").click();
    await expect(page.locator("#cc-basket-list")).toContainText("Arithmetic coding");
    await expect(page.locator("#cc-neg-basket-list")).not.toContainText("Arithmetic coding");

    // 8. Select only French cuisine via checkbox and use bulk "Re-train Neg" button
    const selectAll = page.locator("#cc-select-all-matches");
    await selectAll.check();
    await selectAll.uncheck();
    const frenchRow = page.locator("#cc-scan-tbody tr", { hasText: "French cuisine" });
    await frenchRow.locator(".scan-chk").check();
    await page.locator("#cc-retrain-negatives-btn").click();
    await expect(page.locator("#cc-neg-basket-list")).toContainText("French cuisine");
    await expect(page.locator("#cc-neg-status-pill")).toContainText("Neg: Active · v2");

    // 9. Discard negative codec and verify clean fallback
    await page.locator("#cc-discard-neg-btn").click();
    await expect(page.locator("#cc-neg-status-pill")).toContainText("3 Queued");
    await expect(page.locator("#cc-match-rule")).toHaveValue("beats-archive");
    await expect(page.locator("#cc-col-neg-size")).toBeHidden();
  } finally {
    await dataServer.close();
    await webServer.close();
  }
});
