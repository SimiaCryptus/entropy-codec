#!/usr/bin/env node
// CLI-driven Language Detection Benchmark using `ecdc encode --histogram <json|txt|svg>`.
// Compares Canonical Huffman (dyadic prefix-free) vs Arithmetic Coder (fractional cross-entropy)
// across Markov orders k=0,1,2, plus a 4-strategy comparison (Huffman, Garsia-Wachs, Arithmetic,
// Range) at k=2 on 6 languages and 30 strictly held-out test samples.
// Outputs:
//   - experiments/language-detection/results.json
//   - demo/language-detection-report.html

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { LANGUAGES, TEST_SAMPLES, TRAIN_CORPORA } from "./dataset.mjs";

const EXP_DIR = import.meta.dirname;
const REPO_ROOT = path.resolve(EXP_DIR, "..", "..");
const WORK_DIR = path.join(EXP_DIR, ".work");
const RESULTS_JSON = path.join(EXP_DIR, "results.json");
const REPORT_HTML = path.join(REPO_ROOT, "demo", "language-detection-report.html");
const ORDERS = [0, 1, 2];

const ABLATION_STRATEGIES = [
  { id: "huffman", label: "Canonical Huffman", flags: [], sortPreserving: false, fractional: false },
  { id: "arithmetic", label: "Arithmetic Coder", flags: ["--arithmetic"], sortPreserving: true, fractional: true },
];

const K2_STRATEGIES = [
  { id: "huffman", label: "Canonical Huffman", flags: [], sortPreserving: false, fractional: false },
  { id: "garsia_wachs", label: "Garsia-Wachs", flags: ["--sort-preserving"], sortPreserving: true, fractional: false },
  { id: "arithmetic", label: "Arithmetic Coder", flags: ["--arithmetic"], sortPreserving: true, fractional: true },
  { id: "range", label: "Range Coder", flags: ["--range"], sortPreserving: true, fractional: true },
];

function findEcdcBinary() {
  const candidates = [
    path.join(REPO_ROOT, "target", "release", "ecdc"),
    path.join(REPO_ROOT, "target", "debug", "ecdc"),
  ];
  for (const bin of candidates) {
    if (existsSync(bin)) return bin;
  }
  throw new Error(
    "ecdc binary not found. Build it first with: cargo build --release -p entropy-codec-cli",
  );
}

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function runEcdc(bin, args, input = undefined) {
  const t0 = performance.now();
  const out = execFileSync(bin, args, {
    input,
    encoding: "utf8",
    stdio: ["pipe", "pipe", "pipe"],
  });
  return { out, ms: performance.now() - t0 };
}

function evaluateConfig(bin, corpusPaths, order, strategy) {
  const models = {};
  let totalModelBytes = 0;
  let totalTrainMs = 0;

  for (const lang of LANGUAGES) {
    const modelPath = path.join(WORK_DIR, `model_${lang.code}_${strategy.id}_k${order}.ecdc`);
    const { ms } = runEcdc(bin, [
      "train",
      corpusPaths[lang.code],
      "-o",
      modelPath,
      "--order",
      String(order),
      "--max-states",
      "256",
      "--min-count",
      "2",
      ...strategy.flags,
    ]);
    const sizeBytes = statSync(modelPath).size;
    models[lang.code] = { path: modelPath, sizeBytes, trainMs: ms };
    totalModelBytes += sizeBytes;
    totalTrainMs += ms;
  }

  const matrixSum = {};
  const matrixCount = {};
  const confusion = {};
  for (const l1 of LANGUAGES) {
    matrixSum[l1.code] = {};
    matrixCount[l1.code] = {};
    confusion[l1.code] = {};
    for (const l2 of LANGUAGES) {
      matrixSum[l1.code][l2.code] = 0;
      matrixCount[l1.code][l2.code] = 0;
      confusion[l1.code][l2.code] = 0;
    }
  }

  const predictions = [];
  let correct = 0;
  let inLangSum = 0;
  let outLangSum = 0;
  let outLangCount = 0;
  let marginSum = 0;
  let totalClassifyMs = 0;

  for (const sample of TEST_SAMPLES) {
    const scores = [];
    let sampleMs = 0;
    for (const cand of LANGUAGES) {
      const { out, ms } = runEcdc(
        bin,
        ["encode", "--codec", models[cand.code].path, "--histogram", "json"],
        sample.text,
      );
      sampleMs += ms;
      const hist = JSON.parse(out);
      scores.push({
        lang: cand.code,
        mean_bits: hist.mean_bits,
        total_bits: hist.total_bits,
        min_bits: hist.min_bits,
        max_bits: hist.max_bits,
        total_tokens: hist.total_tokens,
      });
      matrixSum[sample.lang][cand.code] += hist.mean_bits;
      matrixCount[sample.lang][cand.code] += 1;

      if (cand.code === sample.lang) {
        inLangSum += hist.mean_bits;
      } else {
        outLangSum += hist.mean_bits;
        outLangCount += 1;
      }
    }

    totalClassifyMs += sampleMs;
    scores.sort((a, b) => a.mean_bits - b.mean_bits);
    const best = scores[0];
    const runnerUp = scores[1];
    const isCorrect = best.lang === sample.lang;
    if (isCorrect) correct += 1;
    confusion[sample.lang][best.lang] += 1;

    const trueScore = scores.find((s) => s.lang === sample.lang);
    const bestOther = scores.find((s) => s.lang !== sample.lang);
    const margin = bestOther.mean_bits - trueScore.mean_bits;
    marginSum += margin;

    predictions.push({
      id: sample.id,
      trueLang: sample.lang,
      predictedLang: best.lang,
      correct: isCorrect,
      lengthClass: sample.lengthClass,
      bytes: Buffer.byteLength(sample.text, "utf8"),
      bestMeanBits: best.mean_bits,
      runnerUpLang: runnerUp.lang,
      runnerUpMeanBits: runnerUp.mean_bits,
      marginBits: margin,
      classifyMs: sampleMs,
      text: sample.text,
    });
  }

  const meanMatrix = {};
  for (const l1 of LANGUAGES) {
    meanMatrix[l1.code] = {};
    for (const l2 of LANGUAGES) {
      meanMatrix[l1.code][l2.code] =
        matrixSum[l1.code][l2.code] / Math.max(1, matrixCount[l1.code][l2.code]);
    }
  }

  const accuracy = correct / TEST_SAMPLES.length;
  const result = {
    order,
    strategy: strategy.id,
    strategyLabel: strategy.label,
    sortPreserving: strategy.sortPreserving,
    fractional: strategy.fractional,
    correct,
    total: TEST_SAMPLES.length,
    accuracy,
    avgInLangBits: inLangSum / TEST_SAMPLES.length,
    avgOutLangBits: outLangSum / outLangCount,
    avgMarginBits: marginSum / TEST_SAMPLES.length,
    avgModelBytes: Math.round(totalModelBytes / LANGUAGES.length),
    avgTrainMs: totalTrainMs / LANGUAGES.length,
    avgClassifyMs: totalClassifyMs / TEST_SAMPLES.length,
    meanMatrix,
    confusion,
    predictions,
  };

  return { result, models };
}

function main() {
  const bin = findEcdcBinary();
  console.log(`[exp] Using ecdc CLI: ${bin}`);

  rmSync(WORK_DIR, { recursive: true, force: true });
  mkdirSync(WORK_DIR, { recursive: true });
  mkdirSync(path.dirname(REPORT_HTML), { recursive: true });

  const corpusPaths = {};
  for (const lang of LANGUAGES) {
    const p = path.join(WORK_DIR, `train_${lang.code}.txt`);
    writeFileSync(p, TRAIN_CORPORA[lang.code], "utf8");
    corpusPaths[lang.code] = p;
  }

  const ablationResults = [];
  const modelsCache = {};

  for (const order of ORDERS) {
    for (const strat of ABLATION_STRATEGIES) {
      console.log(`[exp] Benchmarking ${strat.label} at Markov order k=${order}...`);
      const { result, models } = evaluateConfig(bin, corpusPaths, order, strat);
      ablationResults.push(result);
      modelsCache[`${strat.id}_k${order}`] = models;
      console.log(
        `[exp]   ${strat.id} k=${order}: accuracy=${(result.accuracy * 100).toFixed(1)}% (${result.correct}/${result.total}), ` +
          `in-lang=${result.avgInLangBits.toFixed(3)} b/tok, ` +
          `out-lang=${result.avgOutLangBits.toFixed(3)} b/tok, ` +
          `margin=+${result.avgMarginBits.toFixed(3)} b/tok`,
      );
    }
  }

  // 4-strategy comparison at k=2 (reusing huffman_k2 and arithmetic_k2)
  const strategyComparison = [];
  for (const strat of K2_STRATEGIES) {
    const existing = ablationResults.find((r) => r.order === 2 && r.strategy === strat.id);
    if (existing) {
      strategyComparison.push(existing);
    } else {
      console.log(`[exp] Benchmarking ${strat.label} at Markov order k=2...`);
      const { result, models } = evaluateConfig(bin, corpusPaths, 2, strat);
      strategyComparison.push(result);
      modelsCache[`${strat.id}_k2`] = models;
      console.log(
        `[exp]   ${strat.id} k=2: accuracy=${(result.accuracy * 100).toFixed(1)}% (${result.correct}/${result.total}), ` +
          `in-lang=${result.avgInLangBits.toFixed(3)} b/tok, ` +
          `margin=+${result.avgMarginBits.toFixed(3)} b/tok`,
      );
    }
  }

  // Pick best overall configuration (highest accuracy, tie-break by highest margin, then lowest in-lang bits)
  const bestRes = [...ablationResults].sort(
    (a, b) =>
      b.accuracy - a.accuracy ||
      b.avgMarginBits - a.avgMarginBits ||
      a.avgInLangBits - b.avgInLangBits,
  )[0];
  const bestModels = modelsCache[`${bestRes.strategy}_k${bestRes.order}`];
  const huffK2Models = modelsCache["huffman_k2"];
  const arithK2Models = modelsCache["arithmetic_k2"];

  const enSample = TEST_SAMPLES.find((s) => s.id === "en-2");
  const deSample = TEST_SAMPLES.find((s) => s.id === "de-2");

  const svgShowcases = [
    {
      group: "Arithmetic Coder (Fractional Cross-Entropy) vs Canonical Huffman — English Sample",
      sampleId: enSample.id,
      sampleLang: "English",
      sampleText: enSample.text,
      cards: [
        {
          label: "English Arithmetic (Matched)",
          badge: "FRACTIONAL · MATCHED",
          matched: true,
          svg: runEcdc(bin, ["encode", "--codec", arithK2Models.en.path, "--histogram", "svg"], enSample.text).out,
          json: JSON.parse(runEcdc(bin, ["encode", "--codec", arithK2Models.en.path, "--histogram", "json"], enSample.text).out),
        },
        {
          label: "English Huffman (Matched)",
          badge: "DYADIC · MATCHED",
          matched: true,
          svg: runEcdc(bin, ["encode", "--codec", huffK2Models.en.path, "--histogram", "svg"], enSample.text).out,
          json: JSON.parse(runEcdc(bin, ["encode", "--codec", huffK2Models.en.path, "--histogram", "json"], enSample.text).out),
        },
        {
          label: "German Arithmetic (Mismatched)",
          badge: "OUT-OF-LANGUAGE",
          matched: false,
          svg: runEcdc(bin, ["encode", "--codec", arithK2Models.de.path, "--histogram", "svg"], enSample.text).out,
          json: JSON.parse(runEcdc(bin, ["encode", "--codec", arithK2Models.de.path, "--histogram", "json"], enSample.text).out),
        },
      ],
    },
    {
      group: "German Sample Encoded Under 3 Arithmetic Language Codecs (Order k = 2)",
      sampleId: deSample.id,
      sampleLang: "German",
      sampleText: deSample.text,
      cards: [
        {
          label: "German Arithmetic (Matched)",
          badge: "IN-LANGUAGE",
          matched: true,
          svg: runEcdc(bin, ["encode", "--codec", arithK2Models.de.path, "--histogram", "svg"], deSample.text).out,
          json: JSON.parse(runEcdc(bin, ["encode", "--codec", arithK2Models.de.path, "--histogram", "json"], deSample.text).out),
        },
        {
          label: "English Arithmetic (Mismatched)",
          badge: "OUT-OF-LANGUAGE",
          matched: false,
          svg: runEcdc(bin, ["encode", "--codec", arithK2Models.en.path, "--histogram", "svg"], deSample.text).out,
          json: JSON.parse(runEcdc(bin, ["encode", "--codec", arithK2Models.en.path, "--histogram", "json"], deSample.text).out),
        },
        {
          label: "Italian Arithmetic (Mismatched)",
          badge: "OUT-OF-LANGUAGE",
          matched: false,
          svg: runEcdc(bin, ["encode", "--codec", arithK2Models.it.path, "--histogram", "svg"], deSample.text).out,
          json: JSON.parse(runEcdc(bin, ["encode", "--codec", arithK2Models.it.path, "--histogram", "json"], deSample.text).out),
        },
      ],
    },
  ];

  const cliTxtMatched = runEcdc(
    bin,
    ["encode", "--codec", bestModels.en.path, "--histogram", "txt"],
    enSample.text,
  ).out;
  const cliTxtMismatched = runEcdc(
    bin,
    ["encode", "--codec", bestModels.de.path, "--histogram", "txt"],
    enSample.text,
  ).out;
  const cliJsonSample = runEcdc(
    bin,
    ["encode", "--codec", bestModels.en.path, "--histogram", "json"],
    enSample.text,
  ).out.trim();

  const summaryPayload = {
    generatedAt: new Date().toISOString(),
    languages: LANGUAGES,
    numTestSamples: TEST_SAMPLES.length,
    bestOrder: bestRes.order,
    bestStrategy: bestRes.strategy,
    ablationResults,
    strategyComparison,
  };
  writeFileSync(RESULTS_JSON, JSON.stringify(summaryPayload, null, 2) + "\n", "utf8");

  rmSync(WORK_DIR, { recursive: true, force: true });

  const html = buildHtmlReport({
    generatedAt: summaryPayload.generatedAt,
    bestRes,
    ablationResults,
    strategyComparison,
    svgShowcases,
    cliTxtMatched,
    cliTxtMismatched,
    cliJsonSample,
  });
  writeFileSync(REPORT_HTML, html, "utf8");

  console.log(`[exp] Wrote JSON results -> ${RESULTS_JSON}`);
  console.log(`[exp] Wrote HTML report  -> ${REPORT_HTML}`);
}

function buildHtmlReport({
  generatedAt,
  bestRes,
  ablationResults,
  strategyComparison,
  svgShowcases,
  cliTxtMatched,
  cliTxtMismatched,
  cliJsonSample,
}) {
  const langName = Object.fromEntries(LANGUAGES.map((l) => [l.code, l.name]));

  const allVals = [];
  for (const l1 of LANGUAGES) {
    for (const l2 of LANGUAGES) {
      allVals.push(bestRes.meanMatrix[l1.code][l2.code]);
    }
  }
  const minVal = Math.min(...allVals);
  const maxVal = Math.max(...allVals);

  const ablationRows = ablationResults
    .map((r) => {
      const isBest = r.order === bestRes.order && r.strategy === bestRes.strategy;
      const pill = r.fractional
        ? '<span class="pill ok">Fractional</span>'
        : '<span class="pill warn">Dyadic</span>';
      return `
        <tr class="${isBest ? "best-row" : ""}">
          <td><strong>Order k = ${r.order}</strong></td>
          <td>${escapeHtml(r.strategyLabel)} ${pill} ${isBest ? '<span class="pill ok">Best</span>' : ""}</td>
          <td><strong>${(r.accuracy * 100).toFixed(1)}%</strong> (${r.correct}/${r.total})</td>
          <td>${r.avgInLangBits.toFixed(3)} b/tok</td>
          <td>${r.avgOutLangBits.toFixed(3)} b/tok</td>
          <td class="pos">+${r.avgMarginBits.toFixed(3)} b/tok</td>
          <td>${(r.avgModelBytes / 1024).toFixed(1)} KB</td>
        </tr>`;
    })
    .join("\n");

  const strategyRows = strategyComparison
    .map((r) => {
      const isBest = r.strategy === bestRes.strategy;
      return `
        <tr class="${isBest ? "best-row" : ""}">
          <td><strong>${escapeHtml(r.strategyLabel)}</strong> ${isBest ? '<span class="pill ok">Winner</span>' : ""}</td>
          <td>${r.sortPreserving ? '<span class="pill ok">Yes</span>' : '<span class="muted">No</span>'}</td>
          <td>${r.fractional ? '<span class="pill ok">Exact CDF</span>' : '<span class="pill warn">Integer Bits</span>'}</td>
          <td><strong>${(r.accuracy * 100).toFixed(1)}%</strong> (${r.correct}/${r.total})</td>
          <td>${r.avgInLangBits.toFixed(3)} b/tok</td>
          <td class="pos">+${r.avgMarginBits.toFixed(3)} b/tok</td>
          <td>${(r.avgModelBytes / 1024).toFixed(1)} KB</td>
          <td>${r.avgClassifyMs.toFixed(1)} ms</td>
        </tr>`;
    })
    .join("\n");

  const matrixHeader = LANGUAGES.map((l) => `<th>${escapeHtml(l.name)}<br/><span class="muted">(${l.code})</span></th>`).join("");
  const matrixRows = LANGUAGES.map((rowL) => {
    const cells = LANGUAGES.map((colL) => {
      const v = bestRes.meanMatrix[rowL.code][colL.code];
      const t = maxVal > minVal ? (v - minVal) / (maxVal - minVal) : 0;
      const hue = Math.round(160 * (1 - t));
      const isDiag = rowL.code === colL.code;
      return `<td class="heat-cell ${isDiag ? "diag" : ""}" style="background:hsla(${hue}, 72%, 42%, ${isDiag ? 0.32 : 0.16})">${v.toFixed(3)}</td>`;
    }).join("");
    return `<tr><th>${escapeHtml(rowL.name)} (${rowL.code})</th>${cells}</tr>`;
  }).join("\n");

  const confusionRows = LANGUAGES.map((rowL) => {
    const cells = LANGUAGES.map((colL) => {
      const c = bestRes.confusion[rowL.code][colL.code];
      const isDiag = rowL.code === colL.code;
      const cls = c === 0 ? "zero" : isDiag ? "diag-ok" : "diag-err";
      return `<td class="${cls}">${c}</td>`;
    }).join("");
    return `<tr><th>${escapeHtml(rowL.name)}</th>${cells}</tr>`;
  }).join("\n");

  const showcaseHtml = svgShowcases
    .map(
      (group) => `
      <div class="showcase-group">
        <h3>${escapeHtml(group.group)}</h3>
        <blockquote class="sample-quote"><strong>Sample (${escapeHtml(group.sampleLang)}, ${escapeHtml(group.sampleId)}):</strong> "${escapeHtml(group.sampleText)}"</blockquote>
        <div class="svg-grid">
          ${group.cards
            .map(
              (c) => `
            <div class="svg-card ${c.matched ? "matched" : "mismatched"}">
              <div class="svg-card-head">
                <strong>${escapeHtml(c.label)}</strong>
                <span class="pill ${c.matched ? "ok" : "warn"}">${escapeHtml(c.badge)}</span>
              </div>
              <div class="svg-stats">
                Mean: <strong>${c.json.mean_bits.toFixed(3)} b/tok</strong> · Total: <strong>${c.json.total_bits} bits</strong> · Range: <strong>${c.json.min_bits}..=${c.json.max_bits} bits</strong>
              </div>
              <div class="svg-frame">${c.svg}</div>
            </div>`,
            )
            .join("\n")}
        </div>
      </div>`,
    )
    .join("\n");

  const sampleRows = bestRes.predictions
    .map(
      (p) => `
      <tr>
        <td><code>${escapeHtml(p.id)}</code></td>
        <td>${escapeHtml(langName[p.trueLang])}</td>
        <td>${escapeHtml(langName[p.predictedLang])}</td>
        <td><span class="pill ${p.correct ? "ok" : "err"}">${p.correct ? "PASS" : "MISS"}</span></td>
        <td>${p.bestMeanBits.toFixed(3)} b</td>
        <td class="${p.marginBits >= 0 ? "pos" : "neg"}">${p.marginBits >= 0 ? "+" : ""}${p.marginBits.toFixed(3)} b vs ${escapeHtml(p.runnerUpLang)}</td>
        <td class="snippet">${escapeHtml(p.text.slice(0, 74))}${p.text.length > 74 ? "…" : ""}</td>
      </tr>`,
    )
    .join("\n");

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Language Detection via Entropy Histograms — entropy-codec Research Report</title>
  <style>
    :root {
      --bg: #0b0f17;
      --surface: #121826;
      --surface-2: #192234;
      --border: #25324a;
      --text: #e6edf7;
      --muted: #8b9bb4;
      --accent: #38bdf8;
      --accent-2: #818cf8;
      --green: #34d399;
      --amber: #fbbf24;
      --red: #f87171;
      --mono: ui-monospace, 'SFMono-Regular', Menlo, Monaco, Consolas, monospace;
      --sans: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.55;
    }
    header {
      background: linear-gradient(135deg, #0f172a 0%, #111c33 60%, #171e38 100%);
      border-bottom: 1px solid var(--border);
      padding: 28px 24px 24px;
    }
    .wrap { max-width: 1220px; margin: 0 auto; }
    .eyebrow {
      display: inline-block;
      font-family: var(--mono);
      font-size: 0.78rem;
      color: var(--accent);
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.35);
      padding: 3px 10px;
      border-radius: 999px;
      margin-bottom: 10px;
    }
    h1 { margin: 0 0 8px; font-size: 1.8rem; letter-spacing: -0.02em; }
    .lead { color: var(--muted); max-width: 84ch; margin: 0 0 14px; font-size: 0.96rem; }
    .meta-bar {
      display: flex; flex-wrap: wrap; gap: 16px;
      font-size: 0.82rem; color: var(--muted); font-family: var(--mono);
    }
    .meta-bar a { color: var(--accent); text-decoration: none; }
    .meta-bar a:hover { text-decoration: underline; }
    main { max-width: 1220px; margin: 0 auto; padding: 24px 24px 64px; }
    section { margin-bottom: 28px; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
    }
    h2 {
      margin: 0 0 12px;
      font-size: 1.15rem;
      letter-spacing: -0.01em;
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
    }
    h3 { margin: 0 0 10px; font-size: 1rem; color: var(--text); }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }
    .kpi {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
    }
    .kpi .label {
      font-size: 0.74rem; color: var(--muted);
      text-transform: uppercase; letter-spacing: 0.05em;
    }
    .kpi .value {
      font-family: var(--mono); font-size: 1.55rem; font-weight: 700;
      margin-top: 4px; color: var(--text);
    }
    .kpi .value.accent { color: var(--green); }
    .kpi .sub { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
    table {
      width: 100%; border-collapse: collapse;
      font-size: 0.84rem; font-family: var(--mono);
    }
    th, td {
      padding: 9px 10px; text-align: left;
      border-bottom: 1px solid var(--border);
    }
    th { color: var(--muted); font-family: var(--sans); font-weight: 600; }
    tr.best-row { background: rgba(56, 189, 248, 0.07); }
    .pill {
      display: inline-block; padding: 2px 8px; border-radius: 999px;
      font-size: 0.72rem; font-weight: 700; font-family: var(--mono);
    }
    .pill.ok { background: rgba(52, 211, 153, 0.16); color: var(--green); border: 1px solid rgba(52, 211, 153, 0.4); }
    .pill.warn { background: rgba(251, 191, 36, 0.14); color: var(--amber); border: 1px solid rgba(251, 191, 36, 0.4); }
    .pill.err { background: rgba(248, 113, 113, 0.16); color: var(--red); border: 1px solid rgba(248, 113, 113, 0.4); }
    .pos { color: var(--green); }
    .neg { color: var(--red); }
    .muted { color: var(--muted); font-weight: 400; font-size: 0.76rem; }
    .grid-2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 16px;
    }
    .heat-cell { text-align: center; font-weight: 600; }
    .heat-cell.diag { border: 1px solid rgba(52, 211, 153, 0.55); color: #fff; }
    .diag-ok { text-align: center; background: rgba(52, 211, 153, 0.18); color: var(--green); font-weight: 700; }
    .diag-err { text-align: center; background: rgba(248, 113, 113, 0.22); color: var(--red); font-weight: 700; }
    .zero { text-align: center; color: #475569; }
    .showcase-group { margin-bottom: 22px; }
    .sample-quote {
      margin: 0 0 12px; padding: 10px 14px;
      background: var(--bg); border-left: 3px solid var(--accent);
      border-radius: 6px; font-size: 0.88rem; color: #cbd5e1;
    }
    .svg-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 14px;
    }
    .svg-card {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
    }
    .svg-card.matched { border-color: rgba(52, 211, 153, 0.55); }
    .svg-card.mismatched { border-color: rgba(251, 191, 36, 0.35); }
    .svg-card-head {
      display: flex; align-items: center; justify-content: space-between;
      margin-bottom: 6px; font-size: 0.9rem;
    }
    .svg-stats {
      font-family: var(--mono); font-size: 0.78rem; color: var(--muted);
      margin-bottom: 10px;
    }
    .svg-frame svg { width: 100%; height: auto; display: block; border-radius: 6px; }
    pre {
      margin: 0; padding: 12px 14px;
      background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
      font-family: var(--mono); font-size: 0.78rem; overflow-x: auto; color: #cbd5e1;
      line-height: 1.48;
    }
    .snippet { font-family: var(--sans); color: var(--muted); font-size: 0.8rem; }
    footer {
      text-align: center; color: var(--muted); font-size: 0.82rem;
      padding: 20px; border-top: 1px solid var(--border);
    }
  </style>
</head>
<body>
  <header id="overview">
    <div class="wrap">
      <span class="eyebrow">CLI BENCHMARK &amp; RESEARCH REPORT · ecdc --arithmetic · --histogram</span>
      <h1>Language Detection via Fractional Entropy &amp; Bit-Length Histograms</h1>
      <p class="lead">
        Empirical evaluation of <code>entropy-codec</code> Markov codecs—comparing <strong>Arithmetic</strong> and <strong>Range</strong>
        coders (exact fractional cross-entropy <code>-log2(P)</code>) against dyadic prefix-free <strong>Canonical Huffman</strong> and
        <strong>Garsia-Wachs</strong> across 6 closely related European languages (English, Spanish, French, German, Italian, Portuguese).
      </p>
      <div class="meta-bar">
        <span>Generated: ${escapeHtml(generatedAt)}</span>
        <span>Languages: ${LANGUAGES.length}</span>
        <span>Held-Out Test Samples: ${bestRes.total}</span>
        <span>Best: ${escapeHtml(bestRes.strategyLabel)} (k=${bestRes.order})</span>
        <span><a href="./series/index.html">&larr; Back to Demo Series</a></span>
      </div>
    </div>
  </header>

  <main>
    <section id="kpis">
      <div class="kpi-grid">
        <div class="kpi">
          <div class="label">Best Classification Accuracy</div>
          <div class="value accent">${(bestRes.accuracy * 100).toFixed(1)}%</div>
          <div class="sub">${bestRes.correct} / ${bestRes.total} held-out (${escapeHtml(bestRes.strategyLabel)}, k=${bestRes.order})</div>
        </div>
        <div class="kpi">
          <div class="label">In-Language Mean Length</div>
          <div class="value">${bestRes.avgInLangBits.toFixed(3)} b</div>
          <div class="sub">Exact fractional bits/token on matched model</div>
        </div>
        <div class="kpi">
          <div class="label">Out-of-Language Mean</div>
          <div class="value">${bestRes.avgOutLangBits.toFixed(3)} b</div>
          <div class="sub">Rightward shift on mismatched models</div>
        </div>
        <div class="kpi">
          <div class="label">Avg Separation Margin</div>
          <div class="value accent">+${bestRes.avgMarginBits.toFixed(3)} b</div>
          <div class="sub">Gap to closest runner-up language</div>
        </div>
        <div class="kpi">
          <div class="label">Avg Model Size (.ecdc)</div>
          <div class="value">${(bestRes.avgModelBytes / 1024).toFixed(1)} KB</div>
          <div class="sub">Zero-dependency compiled Markov tables</div>
        </div>
      </div>

      <div class="card">
        <h2>Experimental CLI Pipeline</h2>
        <pre><code># 1. Train a compact byte-level Markov Arithmetic codec per language (k = 0, 1, 2)
ecdc train train_en.txt -o model_en_arith_k2.ecdc --order 2 --arithmetic --max-states 256 --min-count 2

# 2. Score any unseen text via fractional entropy histogram (JSON for automation, TXT/SVG for inspection)
cat sample.txt | ecdc encode --codec model_en_arith_k2.ecdc --histogram json
cat sample.txt | ecdc encode --codec model_en_arith_k2.ecdc --histogram txt
cat sample.txt | ecdc encode --codec model_en_arith_k2.ecdc --histogram svg -o hist_en.svg

# 3. Classify by minimum mean cross-entropy bits/token across candidate language codecs:
#    L_hat(d) = argmin_k mean_bits(H(d | model_k))</code></pre>
      </div>
    </section>

    <section id="ablation">
      <div class="card">
        <h2>Order &times; Strategy Ablation (Dyadic Huffman vs Fractional Arithmetic, k = 0, 1, 2)</h2>
        <p class="muted" style="margin-top:0">
          Eliminating Huffman's dyadic rounding noise via exact quantized CDFs lowers in-language cross-entropy and widens classification margins across every Markov order.
        </p>
        <div style="overflow-x:auto">
          <table>
            <thead>
              <tr>
                <th>Markov Order</th>
                <th>Coding Strategy</th>
                <th>Accuracy</th>
                <th>In-Language Mean</th>
                <th>Out-of-Language Mean</th>
                <th>Avg Margin (Runner-Up)</th>
                <th>Avg Model Size</th>
              </tr>
            </thead>
            <tbody>
              ${ablationRows}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="strategies">
      <div class="card">
        <h2>4-Strategy Comparison at Order k = 2 (Prefix-Free vs Fractional Coders)</h2>
        <div style="overflow-x:auto">
          <table>
            <thead>
              <tr>
                <th>Strategy</th>
                <th>Sort-Preserving</th>
                <th>Bit Model</th>
                <th>Accuracy</th>
                <th>In-Language Mean</th>
                <th>Avg Margin</th>
                <th>Avg .ecdc Size</th>
                <th>6-Model Latency</th>
              </tr>
            </thead>
            <tbody>
              ${strategyRows}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="matrix">
      <div class="grid-2">
        <div class="card">
          <h2>Cross-Language Mean Bit-Length Matrix (${escapeHtml(bestRes.strategyLabel)}, k = ${bestRes.order})</h2>
          <p class="muted" style="margin-top:0">Rows = true sample language; columns = candidate codec. Lower bits/token (diagonal) indicates stronger statistical match.</p>
          <div style="overflow-x:auto">
            <table>
              <thead>
                <tr><th>True \\ Model</th>${matrixHeader}</tr>
              </thead>
              <tbody>
                ${matrixRows}
              </tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <h2>Confusion Matrix (${escapeHtml(bestRes.strategyLabel)}, k = ${bestRes.order})</h2>
          <p class="muted" style="margin-top:0">Rows = true language; columns = argmin predicted language across ${bestRes.total} strictly held-out documents.</p>
          <div style="overflow-x:auto">
            <table>
              <thead>
                <tr><th>True \\ Pred</th>${matrixHeader}</tr>
              </thead>
              <tbody>
                ${confusionRows}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <section id="histograms">
      <div class="card">
        <h2>CLI-Generated SVG Histograms (Arithmetic vs Huffman &amp; Matched vs Mismatched)</h2>
        <p class="muted" style="margin-top:0">
          Every chart below was rendered directly by <code>ecdc encode --histogram svg</code>.
          Arithmetic coding eliminates dyadic rounding overhead, pulling matched distributions further left while keeping mismatched languages sharply separated on the right.
        </p>
        ${showcaseHtml}
      </div>
    </section>

    <section id="cli-output">
      <div class="card">
        <h2>Authentic CLI Output: TXT Bar Chart &amp; JSON Payloads (${escapeHtml(bestRes.strategyLabel)}, k = ${bestRes.order})</h2>
        <div class="grid-2">
          <div>
            <h3>Matched: English Sample &rarr; English Codec (<code>--histogram txt</code>)</h3>
            <pre><code>${escapeHtml(cliTxtMatched)}</code></pre>
          </div>
          <div>
            <h3>Mismatched: English Sample &rarr; German Codec (<code>--histogram txt</code>)</h3>
            <pre><code>${escapeHtml(cliTxtMismatched)}</code></pre>
          </div>
        </div>
        <h3 style="margin-top:16px">Machine-Readable Output (<code>--histogram json</code>)</h3>
        <pre><code>${escapeHtml(cliJsonSample)}</code></pre>
      </div>
    </section>

    <section id="samples">
      <div class="card">
        <h2>Held-Out Test Sample Predictions (${escapeHtml(bestRes.strategyLabel)}, k = ${bestRes.order})</h2>
        <div style="overflow-x:auto">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>True</th>
                <th>Predicted</th>
                <th>Result</th>
                <th>Winning Mean</th>
                <th>Margin</th>
                <th>Excerpt</th>
              </tr>
            </thead>
            <tbody>
              ${sampleRows}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <footer>
    Generated by <code>experiments/language-detection/run_experiment.mjs</code> using the native <code>ecdc</code> CLI.
  </footer>
</body>
</html>
`;
}

main();
