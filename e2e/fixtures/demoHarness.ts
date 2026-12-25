import { createReadStream, existsSync, statSync } from "node:fs";
import http from "node:http";
import path from "node:path";
import type { Locator, Page } from "@playwright/test";
import {
  createDemoHarness,
  demoClick as rawDemoClick,
  demoFill as rawDemoFill,
  demoSelect as rawDemoSelect,
  demoType as rawDemoType,
  installDemoCursor,
  type EpisodeContext,
  type StaticServer,
} from "@cognotik/e2e-demo-kit";
import { ensureWikiDemoFixture } from "./wikiDemoFixture.ts";

function toLocator(page: Page, target: Locator | string): Locator {
  return typeof target === "string" ? page.locator(target) : target;
}

export function demoClick(page: Page, target: Locator | string, paced = false) {
  return rawDemoClick(page, toLocator(page, target), paced);
}

export function demoFill(page: Page, target: Locator | string, value: string, paced = false) {
  return rawDemoFill(page, toLocator(page, target), value, paced);
}

export function demoSelect(page: Page, target: Locator | string, value: string, paced = false) {
  return rawDemoSelect(page, toLocator(page, target), value, paced);
}

export function demoType(page: Page, target: Locator | string, value: string, paced = false) {
  return rawDemoType(page, toLocator(page, target), value, paced);
}

export {
  installDemoCursor,
  type EpisodeContext,
};

const REPO_ROOT = path.resolve(import.meta.dirname, "..", "..");
const WEB_DIR = path.join(REPO_ROOT, "web");
const LIBRARY_DIR = path.join(REPO_ROOT, "library");

const MIME_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".webp": "image/webp",
  ".wasm": "application/wasm",
  ".webmanifest": "application/manifest+json",
  ".txt": "text/plain; charset=utf-8",
  ".ecdc": "application/octet-stream",
  ".ecic": "application/octet-stream",
  ".sfx": "application/octet-stream",
  ".ltmap": "application/octet-stream",
  ".ltemb": "application/octet-stream",
};

function resolveMountedFile(urlPath: string, wikiFixtureDir: string): string | null {
  const clean = decodeURIComponent(urlPath.split("?")[0]);
  let baseDir = WEB_DIR;
  let rel = clean.replace(/^\/+/, "");

  if (clean === "/wiki/data" || clean.startsWith("/wiki/data/")) {
    baseDir = wikiFixtureDir;
    rel = clean.slice("/wiki/data".length).replace(/^\/+/, "");
  } else if (clean === "/library" || clean.startsWith("/library/")) {
    baseDir = LIBRARY_DIR;
    rel = clean.slice("/library".length).replace(/^\/+/, "");
  }

  if (!rel || rel.endsWith("/")) rel += "index.html";
  const resolved = path.resolve(baseDir, rel);
  if (!resolved.startsWith(path.resolve(baseDir))) return null;
  if (!existsSync(resolved)) return null;
  const st = statSync(resolved);
  if (st.isDirectory()) {
    const idx = path.join(resolved, "index.html");
    return existsSync(idx) ? idx : null;
  }
  return resolved;
}

async function startStudioServer(): Promise<StaticServer> {
  const wikiFixtureDir = ensureWikiDemoFixture();

  const server = http.createServer((req, res) => {
    const urlPath = req.url || "/";
    if (urlPath === "/api/health") {
      // Static-mode simulation: return 404 so the UI boots cleanly on ecdc.wasm
      res.writeHead(404, { "Content-Type": "text/plain" });
      res.end("WASM mode");
      return;
    }

    const filePath = resolveMountedFile(urlPath, wikiFixtureDir);
    if (!filePath) {
      res.writeHead(404, { "Content-Type": "text/plain" });
      res.end("Not found");
      return;
    }

    const st = statSync(filePath);
    const ext = path.extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] || "application/octet-stream";
    const range = req.headers.range;

    if (range) {
      const m = /^bytes=(\d*)-(\d*)$/.exec(range);
      if (m) {
        const start = m[1] ? parseInt(m[1], 10) : 0;
        const end = m[2] ? Math.min(st.size - 1, parseInt(m[2], 10)) : st.size - 1;
        if (start <= end && start < st.size) {
          res.writeHead(206, {
            "Content-Type": contentType,
            "Content-Range": `bytes ${start}-${end}/${st.size}`,
            "Accept-Ranges": "bytes",
            "Content-Length": String(end - start + 1),
          });
          createReadStream(filePath, { start, end }).pipe(res);
          return;
        }
      }
    }

    res.writeHead(200, {
      "Content-Type": contentType,
      "Accept-Ranges": "bytes",
      "Content-Length": String(st.size),
    });
    createReadStream(filePath).pipe(res);
  });

  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => resolve());
  });

  const addr = server.address();
  if (!addr || typeof addr === "string") {
    throw new Error("Failed to bind studio demo server");
  }

  return {
    // Open the Explorer workspace directly so the lazy-loaded Wikipedia
    // reference demo (tree + article index) boots immediately.
    url: `http://127.0.0.1:${addr.port}/#view=explorer`,
    port: addr.port,
    stop: async () => {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

export const harness = createDemoHarness({
  projectName: "entropy-codec",
  brandLabel: "ecdc · Wikipedia Entropy Codec Studio",
  repoRoot: REPO_ROOT,
  repoUrl: "https://github.com/acharneski/entropy-codec",
  installCmd: "curl -fsSL https://ecdc.cognotik.com/install.sh | sh",
  startServer: startStudioServer,
});

export const {
  DEMO_ROOT,
  SERIES_DIR,
  setupEpisode,
  defineEpisode,
  showIntroSplash,
  showOutroSplash,
  buildSeriesIndex,
} = harness;
