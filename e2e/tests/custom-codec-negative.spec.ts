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

test("Main landing mode selector, nav bar button styling, and wide layout", async ({ page }) => {
  const webServer = await startStaticServer(WEB_ROOT);
  try {
    await page.goto(webServer.url);
    await expect(page.locator("#mode-selector")).toBeVisible();
    await expect(page.locator("#workbench-view")).toBeHidden();
    await expect(page.locator("#card-library")).toBeVisible();
    await expect(page.locator("#card-wiki")).toBeVisible();
    await expect(page.locator("#card-workbench")).toBeVisible();

    // Verify nav bar links render as buttons (not underlined HTML links)
    const linkStyle = await page.locator("#btn-wiki").evaluate((el) => {
      const cs = getComputedStyle(el);
      return {
        textDecorationLine: cs.textDecorationLine,
        borderRadius: parseFloat(cs.borderRadius),
        backgroundColor: cs.backgroundColor,
      };
    });
    expect(linkStyle.textDecorationLine).toBe("none");
    expect(linkStyle.borderRadius).toBeGreaterThan(0);
    expect(linkStyle.backgroundColor).not.toBe("rgba(0, 0, 0, 0)");

    // Verify widened main view area
    const mainWidth = await page.locator("main").evaluate((el) => el.getBoundingClientRect().width);
    expect(mainWidth).toBeGreaterThan(1300);

    // Clicking Utility Workbench opens workbench and sets #workbench
    await page.locator("#card-workbench").click();
    await expect(page.locator("#workbench-view")).toBeVisible();
    await expect(page.locator("#mode-selector")).toBeHidden();
    expect(page.url()).toContain("#workbench");

    // Clicking Home returns to mode selector
    await page.locator("#nav-home").click();
    await expect(page.locator("#mode-selector")).toBeVisible();
    await expect(page.locator("#workbench-view")).toBeHidden();
  } finally {
    await webServer.close();
  }
});

test("Custom codec workshop: sidebar removed, URL routing, order=6, wide scanner table, hover & Show popup previews, and contrastive workflow", async ({
  page,
}) => {
  const webServer = await startStaticServer(WEB_ROOT);
  const dataServer = await startArchiveServer(buildArchive());

  try {
    await page.goto(`${webServer.url}/wiki/?src=${encodeURIComponent(dataServer.url)}`);
    await expect(page.locator("#wasm-badge")).toContainText("Ready");
    await expect(page.locator("#article-title")).toContainText("Claude Shannon");

    // Verify sidebar is removed and article view is wide
    await expect(page.locator("aside.sidebar")).toHaveCount(0);
    const articleWidth = await page.locator("#article-view").evaluate((el) => el.getBoundingClientRect().width);
    expect(articleWidth).toBeGreaterThan(1200);

    // Verify current article is shown in the URL
    expect(page.url()).toContain("#article/Claude_Shannon");

    // Verify wikilink uses #article/... and updates URL on navigation
    const infoLink = page.locator('#article-body a[href="#article/Information_theory"]').first();
    await expect(infoLink).toBeVisible();
    await infoLink.click();
    await expect(page.locator("#article-title")).toContainText("Information theory");
    expect(page.url()).toContain("#article/Information_theory");

    // Go back to Claude Shannon
    await page.locator("#btn-back").click();
    await expect(page.locator("#article-title")).toContainText("Claude Shannon");
    expect(page.url()).toContain("#article/Claude_Shannon");

    // 1. Add positive seed articles (Claude Shannon via header, Huffman coding via topbar search dropdown)
    await page.locator("#btn-article-basket").click();
    await expect(page.locator("#btn-article-basket")).toContainText("In Basket");

    await page.locator("#search-input").fill("Huffman");
    await expect(page.locator('#search-results a.search-item-main[href="#article/Huffman_coding"]')).toBeVisible();
    await page.locator("#search-results .li-basket-btn").first().dispatchEvent("mousedown");

    // 2. Add negative seed article (DNA sequencing) via topbar search dropdown "-" button
    await page.locator("#search-input").fill("DNA");
    await expect(page.locator('#search-results a.search-item-main[href="#article/DNA_sequencing"]')).toBeVisible();
    await page.locator("#search-results .li-neg-btn").first().dispatchEvent("mousedown");
    await page.locator("#search-input").fill("");
    await expect(page.locator("#topbar-basket-badge")).toContainText("+2 / -1");

    // 3. Open workshop and verify default order is 6, and basket links use #article/...
    await page.locator("#btn-custom-codec").click();
    await expect(page.locator("#custom-codec-view")).toBeVisible();
    await expect(page.locator("#cc-order")).toHaveValue("6");
    await expect(page.locator('#cc-basket-list a[href="#article/Claude_Shannon"]')).toBeVisible();
    await expect(page.locator('#cc-basket-list a[href="#article/Huffman_coding"]')).toBeVisible();
    await expect(page.locator('#cc-neg-basket-list a[href="#article/DNA_sequencing"]')).toBeVisible();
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

    // Verify scanner table fits without horizontal scrolling at 1440px viewport
    const overflowPx = await page.locator("#custom-codec-view .table-scroll").evaluate((el) => el.scrollWidth - el.clientWidth);
    expect(overflowPx).toBeLessThanOrEqual(2);

    // Verify scanner links use #article/...
    await expect(page.locator('#cc-scan-tbody a.scan-art-link[href="#article/Genomic_PCR"]')).toBeVisible();

    // Verify mouseover preview popover works
    const genomicRow = page.locator("#cc-scan-tbody tr", { hasText: "Genomic PCR" });
    await genomicRow.locator(".scan-art-link").hover();
    await expect(page.locator("#cc-hover-preview")).toBeVisible();
    await expect(page.locator("#cc-hover-preview")).toContainText("polymerase chain reaction");

    // Verify 'Show' button opens popup div with rendered & raw views and article URL link
    await genomicRow.locator(".scan-show-btn").click();
    await expect(page.locator("#cc-article-popup")).toBeVisible();
    await expect(page.locator("#cc-popup-title")).toContainText("Genomic PCR");
    await expect(page.locator("#cc-popup-body")).toContainText("polymerase chain reaction");
    await expect(page.locator("#cc-popup-open-link")).toHaveAttribute("href", "#article/Genomic_PCR");
    await page.locator("#cc-popup-tab-raw").click();
    await expect(page.locator("#cc-popup-raw")).toBeVisible();
    await page.locator("#cc-popup-close").click();
    await expect(page.locator("#cc-article-popup")).toBeHidden();

    // Verify Genomic PCR is scored as negative (Neg Match) while Arithmetic coding / Information theory are Pos Match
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
