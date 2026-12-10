import { spawn, type ChildProcess } from "node:child_process";
import { existsSync } from "node:fs";
import net from "node:net";
import path from "node:path";
import {
  createDemoHarness,
  demoClick,
  demoFill,
  demoSelect,
  demoType,
  installDemoCursor,
  type EpisodeContext,
  type StaticServer,
} from "@cognotik/e2e-demo-kit";

export {
  demoClick,
  demoFill,
  demoSelect,
  demoType,
  installDemoCursor,
  type EpisodeContext,
};

const REPO_ROOT = path.resolve(import.meta.dirname, "..", "..");

function findEcdcBinary(): string {
  const candidates = [
    path.join(REPO_ROOT, "target", "release", "ecdc"),
    path.join(REPO_ROOT, "target", "debug", "ecdc"),
  ];
  for (const bin of candidates) {
    if (existsSync(bin)) return bin;
  }
  throw new Error(
    `ecdc binary not found in target/release or target/debug. Run: cargo build --release -p entropy-codec-cli`,
  );
}

async function getFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (!addr || typeof addr === "string") {
        srv.close(() => reject(new Error("Failed to allocate ephemeral port")));
        return;
      }
      const { port } = addr;
      srv.close(() => resolve(port));
    });
  });
}

async function waitForHealth(url: string, timeoutMs = 10_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${url}/api/health`);
      if (res.ok) return;
    } catch {
      // server not ready yet
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error(`Timed out waiting for ecdc server at ${url}/api/health`);
}

async function startLocalAppServer(): Promise<StaticServer> {
  const bin = findEcdcBinary();
  const port = await getFreePort();
  const url = `http://127.0.0.1:${port}`;

  const child: ChildProcess = spawn(
    bin,
    ["ui", "--host", "127.0.0.1", "--port", String(port)],
    {
      cwd: REPO_ROOT,
      stdio: ["ignore", "pipe", "pipe"],
    },
  );

  let stderrBuf = "";
  child.stderr?.on("data", (chunk: Buffer) => {
    stderrBuf += chunk.toString("utf8");
  });

  const exitedEarly = new Promise<never>((_, reject) => {
    child.once("exit", (code, signal) => {
      reject(
        new Error(
          `ecdc ui exited prematurely (code=${code}, signal=${signal}): ${stderrBuf.trim()}`,
        ),
      );
    });
  });

  await Promise.race([waitForHealth(url), exitedEarly]);

  return {
    url,
    port,
    stop: async () => {
      if (child.exitCode !== null || child.killed) return;
      child.kill("SIGTERM");
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          if (child.exitCode === null) child.kill("SIGKILL");
          resolve();
        }, 2000);
        child.once("exit", () => {
          clearTimeout(timer);
          resolve();
        });
      });
    },
  };
}

export const harness = createDemoHarness({
  projectName: "entropy-codec",
  brandLabel: "entropy-codec · Studio",
  repoRoot: REPO_ROOT,
  repoUrl: "https://github.com/acharneski/entropy-codec",
  installCmd: "cargo build --release && ./target/release/ecdc ui",
  startServer: startLocalAppServer,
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
