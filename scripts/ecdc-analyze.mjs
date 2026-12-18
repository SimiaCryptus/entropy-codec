#!/usr/bin/env node
/**
 * ecdc-analyze.mjs — Zero-dependency Node.js Agent & Human Kit for entropy-codec (`ecdc`).
 *
 * Turns any JSONL stream, log file, CSV/TSV, or directory of documents into:
 *   - an unsupervised PPM Markov entropy tree (`tree.ltree.json` + `tree.ltmap`)
 *   - per-cluster compiled `.ecdc` codecs (`models/node-*.ecdc`)
 *   - BPB embedding matrices (`embeddings/*.ltemb`)
 *   - a unified Studio dataset manifest (`manifest.json`) & agent summary (`summary.json`)
 *   - an interactive local Studio UI (`ecdc ui --dataset <out>`)
 *
 * Requires Node.js 18+ and the `ecdc` CLI (installed via https://ecdc.cognotik.com/install.sh).
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';

const INSTALL_SCRIPT_URL = 'https://ecdc.cognotik.com/install.sh';

const PRESETS = {
  jsonl: {
    extractor: 'jsonl',
    order: 4,
    maxStates: 512,
    targetNodes: 128,
    minLeafRecords: 32,
    normalizeDigits: false,
    recordFormat: 'jsonl',
  },
  logs: {
    extractor: 'ascii-word',
    order: 4,
    maxStates: 512,
    targetNodes: 128,
    minLeafRecords: 32,
    normalizeDigits: true,
    recordFormat: 'text',
  },
  docs: {
    extractor: 'unicode-word',
    order: 4,
    maxStates: 512,
    targetNodes: 128,
    minLeafRecords: 8,
    normalizeDigits: false,
    recordFormat: 'text',
  },
  text: {
    extractor: 'unicode-word',
    order: 4,
    maxStates: 512,
    targetNodes: 128,
    minLeafRecords: 32,
    normalizeDigits: false,
    recordFormat: 'text',
  },
  fast: {
    extractor: 'unicode-word',
    order: 3,
    maxStates: 256,
    targetNodes: 64,
    minLeafRecords: 16,
    normalizeDigits: false,
    recordFormat: 'text',
  },
};

function printUsage() {
  process.stdout.write(`ecdc-analyze.mjs — Build an entropy tree + codec bank and launch Entropy Codec Studio

USAGE:
  node ecdc-analyze.mjs <input...> [OPTIONS]
  node ecdc-analyze.mjs serve <analysis-dir> [--source-dir <dir>] [--host 127.0.0.1] [--port 7878]
  node ecdc-analyze.mjs prompt

OPTIONS:
  -o, --out <dir>              Output analysis directory (default: ./ecdc-analysis)
  --name <title>               Dataset display name in Studio UI
  --description <text>         Dataset description in manifest.json
  --preset <name>              Preset: jsonl | logs | docs | text | fast (auto-detected by default)
  --mode <lines|docs>          'lines' (each line = 1 record) or 'docs' (each file in dir = 1 record)
  --ext <ext>                  Extension filter when input is a directory (e.g. jsonl, log, md)
  --extractor <spec>           Word extractor: jsonl | ascii-word | unicode-word | delim:<c> | shingle:<n>
  --target-nodes <M>           Target total tree nodes (default: preset value, e.g. 128)
  --order <k>                  PPM Markov order for node codecs (default: 4)
  --max-states <S>             Max Markov states per node codec (default: 512)
  --min-leaf-records <N>       Minimum records per leaf cluster (default: 32; 8 for docs)
  --merge-threshold <bpb>      Bottom-up leaf merge threshold in bpb (optional)
  --embed-max-line-bytes <B>   Max bytes per record for .ltemb embeddings (default: 4096)
  --max-doc-bytes <B>          Max bytes per file in --mode docs (default: 32768)
  --normalize-digits           Fold ASCII digits ('0'-'9' -> '0') during clustering/training
  --threads <T>                Worker threads (default: CPU count)
  --no-embed                   Skip computing .ltemb BPB embedding matrices
  --export-static <dir>        Also export a static self-contained Studio bundle via 'line-tree export --copy-ui'
  --no-serve                   Build artifacts and exit without starting the local UI server
  --json                       Print machine-readable summary.json to stdout (implies quiet logs to stderr)
  --host <addr>                UI server bind host (default: 127.0.0.1)
  --port <port>                UI server bind port (default: 7878)
  --ecdc <path>                Explicit path to ecdc binary
  --auto-install               Automatically run install.sh if ecdc is not found on PATH
  -h, --help                   Show this help
`);
}

function printAgentPrompt() {
  process.stdout.write(`# entropy-codec (ecdc) — Agent Cheatsheet

## 1. Install CLI (once)
curl -fsSL https://ecdc.cognotik.com/install.sh | sh

## 2. Analyze Any Dataset (Headless Agent Mode)
node ecdc-analyze.mjs <input.jsonl|logs.txt|docs-dir> -o ./analysis --no-serve --json

Presets:
- --preset jsonl   (JSONL event streams / telemetry)
- --preset logs    (server logs, digit-normalized)
- --preset docs --mode docs  (directory of markdown/code/text files; 1 file = 1 record)
- --preset fast    (quick exploratory clustering)

## 3. Read Results
- ./analysis/summary.json      -> record count, root/leaf bpb, probe accuracy, top clusters & words
- ./analysis/manifest.json     -> unified Studio dataset manifest
- ./analysis/tree.ltree.json   -> full tree hierarchy, exemplars, outliers
- ./analysis/models/node-*.ecdc -> pre-trained PPM codecs for every tree node
- ./analysis/embeddings/*.ltemb -> N x K bits-per-byte embedding matrices

## 4. Downstream CLI Actions
- Inspect tree:       ecdc line-tree inspect ./analysis/tree.ltree.json --depth 4
- Extract a cluster:  ecdc line-tree extract <input> --index ./analysis/corpus.ltidx --tree ./analysis/tree.ltree.json --node <ID> -o cluster.jsonl
- Score new data:     ecdc analyze --codec ./analysis/models/node-<ID>.ecdc sample.txt --json --surprisal
- Compare all codecs: ecdc bank-analyze --codec-dir ./analysis/models sample.txt --json
- Compress / decode:  ecdc encode --codec ./analysis/models/node-<ID>.ecdc in.txt -o out.ecdc

## 5. Hand Off Interactive UI to a Human
node ecdc-analyze.mjs serve ./analysis --port 7878
# or directly:
ecdc ui --dataset ./analysis --port 7878
`);
}

function findEcdcBinary(explicitPath) {
  const candidates = [];
  if (explicitPath) candidates.push(explicitPath);
  if (process.env.ECDC_BIN) candidates.push(process.env.ECDC_BIN);

  // Check PATH
  const pathDirs = (process.env.PATH || '').split(path.delimiter).filter(Boolean);
  const binName = process.platform === 'win32' ? 'ecdc.exe' : 'ecdc';
  for (const dir of pathDirs) {
    candidates.push(path.join(dir, binName));
  }

  // Standard install.sh location + cargo bin + local repo build
  const home = os.homedir();
  candidates.push(path.join(home, '.local', 'bin', binName));
  candidates.push(path.join(home, '.cargo', 'bin', binName));
  candidates.push(path.resolve('target', 'release', binName));
  candidates.push(path.resolve('target', 'debug', binName));

  for (const c of candidates) {
    if (c && fs.existsSync(c) && fs.statSync(c).isFile()) {
      return c;
    }
  }
  return null;
}

function ensureEcdcBinary(explicitPath, autoInstall, log) {
  const found = findEcdcBinary(explicitPath);
  if (found) return found;

  if (autoInstall && process.platform !== 'win32') {
    log(`ecdc not found; installing via ${INSTALL_SCRIPT_URL}...`);
    const res = spawnSync('sh', ['-c', `curl -fsSL ${INSTALL_SCRIPT_URL} | sh`], {
      stdio: 'inherit',
    });
    if (res.status === 0) {
      const after = findEcdcBinary(explicitPath);
      if (after) return after;
    }
  }

  throw new Error(
    `Could not find the 'ecdc' binary on PATH or in ~/.local/bin.\n` +
      `Install it first with:\n  curl -fsSL ${INSTALL_SCRIPT_URL} | sh\n` +
      `Or pass --ecdc /path/to/ecdc (or --auto-install).`
  );
}

function runEcdc(ecdcBin, args, { capture = false, log } = {}) {
  log?.(`$ ${path.basename(ecdcBin)} ${args.join(' ')}`);
  const res = spawnSync(ecdcBin, args, {
    encoding: 'utf8',
    stdio: capture ? ['ignore', 'pipe', 'pipe'] : ['ignore', 'pipe', 'inherit'],
    maxBuffer: 64 * 1024 * 1024,
  });
  if (res.error) throw res.error;
  if (res.status !== 0) {
    const detail = (res.stderr || res.stdout || '').trim();
    throw new Error(`ecdc ${args[0]} failed (exit ${res.status})${detail ? `:\n${detail}` : ''}`);
  }
  return res.stdout || '';
}

function walkFiles(dir, extFilter, out = []) {
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const ent of entries) {
    if (ent.name.startsWith('.') || ent.name === 'node_modules' || ent.name === 'target') continue;
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) {
      walkFiles(full, extFilter, out);
    } else if (ent.isFile()) {
      if (extFilter) {
        const cleanExt = extFilter.startsWith('.') ? extFilter.toLowerCase() : `.${extFilter.toLowerCase()}`;
        if (!ent.name.toLowerCase().endsWith(cleanExt)) continue;
      }
      out.push(full);
    }
  }
  return out;
}

/**
 * Pack a list of document files into a single-line-per-file corpus (`corpus.lines`)
 * plus `records.meta.json` so any folder of markdown/code/text files can be clustered.
 */
function packDocumentsToLines(inputs, extFilter, outDir, maxDocBytes, log) {
  const files = [];
  for (const inp of inputs) {
    const abs = path.resolve(inp);
    const st = fs.statSync(abs);
    if (st.isDirectory()) {
      walkFiles(abs, extFilter, files);
    } else if (st.isFile()) {
      files.push(abs);
    }
  }
  if (!files.length) {
    throw new Error('No input documents found to pack in --mode docs');
  }

  const baseRoot = fs.statSync(path.resolve(inputs[0])).isDirectory()
    ? path.resolve(inputs[0])
    : path.dirname(path.resolve(inputs[0]));

  const linesPath = path.join(outDir, 'corpus.lines');
  const metaPath = path.join(outDir, 'records.meta.json');
  const fd = fs.openSync(linesPath, 'w');
  const meta = [];
  let mdCount = 0;

  try {
    for (const f of files) {
      const rel = path.relative(baseRoot, f).split(path.sep).join('/');
      const buf = fs.readFileSync(f);
      const sliced = buf.length > maxDocBytes ? buf.subarray(0, maxDocBytes) : buf;
      // Escape newlines/carriage returns so every document is strictly one line
      const text = sliced
        .toString('utf8')
        .replace(/\r\n/g, ' \\n ')
        .replace(/[\r\n]/g, ' \\n ');
      fs.writeSync(fd, text + '\n', null, 'utf8');
      if (/\.md$/i.test(rel)) mdCount++;
      meta.push({
        title: rel,
        path: rel,
        rawBytes: buf.length,
      });
    }
  } finally {
    fs.closeSync(fd);
  }
  fs.writeFileSync(metaPath, JSON.stringify(meta, null, 2) + '\n', 'utf8');
  log(`Packed ${files.length.toLocaleString()} documents -> ${linesPath}`);

  return {
    linesPath,
    metaFile: 'records.meta.json',
    recordFormat: mdCount > files.length / 2 ? 'markdown' : 'text',
  };
}

function inferDefaults(inputs, opts) {
  const first = path.resolve(inputs[0]);
  const st = fs.statSync(first);
  let mode = opts.mode || 'lines';
  let presetName = opts.preset || null;

  if (!presetName) {
    if (mode === 'docs') {
      presetName = 'docs';
    } else if (st.isFile()) {
      const lower = first.toLowerCase();
      if (lower.endsWith('.jsonl') || lower.endsWith('.ndjson')) presetName = 'jsonl';
      else if (lower.endsWith('.log')) presetName = 'logs';
      else presetName = 'text';
    } else {
      // Directory: check if it contains jsonl/log files or documents
      const sample = walkFiles(first, opts.ext || null, []).slice(0, 20);
      const jsonlCount = sample.filter((f) => /\.(jsonl|ndjson)$/i.test(f)).length;
      const logCount = sample.filter((f) => /\.log$/i.test(f)).length;
      if (jsonlCount > 0) presetName = 'jsonl';
      else if (logCount > 0) presetName = 'logs';
      else presetName = 'text';
    }
  }

  const preset = PRESETS[presetName] || PRESETS.text;
  let recordFormat = preset.recordFormat;
  if (st.isFile()) {
    const lower = first.toLowerCase();
    if (lower.endsWith('.jsonl') || lower.endsWith('.ndjson')) recordFormat = 'jsonl';
    else if (lower.endsWith('.csv')) recordFormat = 'csv';
    else if (lower.endsWith('.tsv')) recordFormat = 'tsv';
    else if (lower.endsWith('.md')) recordFormat = 'markdown';
  }
  return { mode, presetName, preset, recordFormat };
}

function parseProbeSummary(probeOutput) {
  const lines = probeOutput.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const summaryLines = lines.slice(-6);
  const accMatch = probeOutput.match(/accuracy[:\s]+([0-9.]+%?)/i);
  return {
    accuracy: accMatch ? accMatch[1] : null,
    lines: summaryLines,
  };
}

function buildSummary(tree, manifest, probeInfo, outDir, serveCmd) {
  const nodes = Array.isArray(tree.nodes) ? tree.nodes : [];
  const root = nodes.find((n) => n.id === 0) || nodes[0] || null;
  const leaves = nodes.filter((n) => n.is_leaf || !n.children || n.children.length === 0);

  let leafBytes = 0;
  let leafBits = 0;
  for (const lf of leaves) {
    const b = Number(lf.total_bytes ?? 0);
    const bpb = Number(lf.bpb ?? lf.data_bpb ?? 0);
    leafBytes += b;
    leafBits += b * bpb;
  }
  const weightedLeafBpb = leafBytes > 0 ? Number((leafBits / leafBytes).toFixed(4)) : null;

  const topClusters = [...leaves]
    .sort((a, b) => (b.record_count ?? 0) - (a.record_count ?? 0))
    .slice(0, 15)
    .map((n) => ({
      id: n.id,
      records: n.record_count ?? 0,
      bytes: n.total_bytes ?? 0,
      bpb: Number((n.bpb ?? n.data_bpb ?? 0).toFixed(3)),
      words: (n.top_words || []).slice(0, 6).map((w) => (typeof w === 'string' ? w : w.word)),
    }));

  return {
    name: manifest.name,
    record_format: manifest.record_format,
    record_count: manifest.record_count,
    total_bytes: root?.total_bytes ?? leafBytes,
    node_count: nodes.length,
    leaf_count: leaves.length,
    root_bpb: root ? Number((root.bpb ?? root.data_bpb ?? 0).toFixed(4)) : null,
    weighted_leaf_bpb: weightedLeafBpb,
    model_count: Object.keys(manifest.models || {}).length,
    embeddings: manifest.embeddings || [],
    probe: probeInfo,
    top_clusters: topClusters,
    output_dir: path.resolve(outDir),
    serve_command: serveCmd,
  };
}

function launchServe(ecdcBin, datasetDir, sourceDir, host, port) {
  const args = ['ui', '--dataset', path.resolve(datasetDir), '--host', host, '--port', String(port)];
  if (sourceDir) {
    args.push('--source-dir', path.resolve(sourceDir));
  }
  process.stderr.write(`\nLaunching Entropy Codec Studio at http://${host}:${port}\n`);
  const child = spawn(ecdcBin, args, { stdio: 'inherit' });
  child.on('exit', (code) => process.exit(code ?? 0));
}

function parseArgs(argv) {
  const opts = {
    subcommand: 'analyze',
    inputs: [],
    outDir: null,
    name: null,
    description: null,
    preset: null,
    mode: null,
    ext: null,
    extractor: null,
    targetNodes: null,
    order: null,
    maxStates: null,
    minLeafRecords: null,
    mergeThreshold: null,
    embedMaxLineBytes: 4096,
    maxDocBytes: 32768,
    normalizeDigits: null,
    threads: Math.max(1, os.cpus().length),
    noEmbed: false,
    exportStatic: null,
    noServe: false,
    json: false,
    host: '127.0.0.1',
    port: 7878,
    sourceDir: null,
    ecdc: null,
    autoInstall: false,
  };

  let i = 0;
  if (argv[0] === 'prompt') {
    opts.subcommand = 'prompt';
    return opts;
  }
  if (argv[0] === 'serve') {
    opts.subcommand = 'serve';
    i = 1;
  }

  const next = (flag) => {
    i++;
    if (i >= argv.length) throw new Error(`Missing value for ${flag}`);
    return argv[i];
  };

  while (i < argv.length) {
    const a = argv[i];
    switch (a) {
      case '-h':
      case '--help':
        opts.subcommand = 'help';
        return opts;
      case '-o':
      case '--out':
      case '--out-dir':
        opts.outDir = next(a);
        break;
      case '--name':
        opts.name = next(a);
        break;
      case '--description':
        opts.description = next(a);
        break;
      case '--preset':
        opts.preset = next(a).toLowerCase();
        break;
      case '--mode':
        opts.mode = next(a).toLowerCase();
        break;
      case '--ext':
        opts.ext = next(a);
        break;
      case '--extractor':
        opts.extractor = next(a);
        break;
      case '--target-nodes':
        opts.targetNodes = Number(next(a));
        break;
      case '--order':
        opts.order = Number(next(a));
        break;
      case '--max-states':
        opts.maxStates = Number(next(a));
        break;
      case '--min-leaf-records':
        opts.minLeafRecords = Number(next(a));
        break;
      case '--merge-threshold':
        opts.mergeThreshold = next(a);
        break;
      case '--embed-max-line-bytes':
        opts.embedMaxLineBytes = Number(next(a));
        break;
      case '--max-doc-bytes':
        opts.maxDocBytes = Number(next(a));
        break;
      case '--normalize-digits':
        opts.normalizeDigits = true;
        break;
      case '--threads':
        opts.threads = Number(next(a));
        break;
      case '--no-embed':
        opts.noEmbed = true;
        break;
      case '--export-static':
        opts.exportStatic = next(a);
        break;
      case '--no-serve':
        opts.noServe = true;
        break;
      case '--json':
        opts.json = true;
        break;
      case '--host':
        opts.host = next(a);
        break;
      case '--port':
      case '-p':
        opts.port = Number(next(a));
        break;
      case '--source-dir':
        opts.sourceDir = next(a);
        break;
      case '--ecdc':
        opts.ecdc = next(a);
        break;
      case '--auto-install':
        opts.autoInstall = true;
        break;
      default:
        if (a.startsWith('-')) throw new Error(`Unknown option: ${a}`);
        opts.inputs.push(a);
        break;
    }
    i++;
  }
  return opts;
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.subcommand === 'help') {
    printUsage();
    return;
  }
  if (opts.subcommand === 'prompt') {
    printAgentPrompt();
    return;
  }

  const log = (msg) => {
    process.stderr.write(`[ecdc-analyze] ${msg}\n`);
  };

  const ecdcBin = ensureEcdcBinary(opts.ecdc, opts.autoInstall, log);

  if (opts.subcommand === 'serve') {
    const dir = opts.inputs[0] || opts.outDir || './ecdc-analysis';
    let sourceDir = opts.sourceDir;
    if (!sourceDir) {
      const mfPath = path.join(dir, 'manifest.json');
      if (fs.existsSync(mfPath)) {
        try {
          const mf = JSON.parse(fs.readFileSync(mfPath, 'utf8'));
          if (mf.source?.source_dir && fs.existsSync(mf.source.source_dir)) {
            sourceDir = mf.source.source_dir;
          }
        } catch {
          // Ignore
        }
      }
    }
    launchServe(ecdcBin, dir, sourceDir, opts.host, opts.port);
    return;
  }

  if (!opts.inputs.length) {
    printUsage();
    process.exit(1);
  }

  const { mode, presetName, preset, recordFormat: inferredFormat } = inferDefaults(opts.inputs, opts);
  const outDir = path.resolve(opts.outDir || './ecdc-analysis');
  fs.mkdirSync(path.join(outDir, 'models'), { recursive: true });
  fs.mkdirSync(path.join(outDir, 'embeddings'), { recursive: true });

  let lineInputs = opts.inputs.map((p) => path.resolve(p));
  let sourceDir = null;
  let metaFile = null;
  let recordFormat = inferredFormat;

  if (mode === 'docs') {
    const packed = packDocumentsToLines(lineInputs, opts.ext, outDir, opts.maxDocBytes, log);
    lineInputs = [packed.linesPath];
    sourceDir = outDir;
    metaFile = packed.metaFile;
    recordFormat = packed.recordFormat;
  } else {
    const firstAbs = lineInputs[0];
    sourceDir = fs.statSync(firstAbs).isDirectory() ? firstAbs : path.dirname(firstAbs);
  }

  const idxPath = path.join(outDir, 'corpus.ltidx');
  const treePath = path.join(outDir, 'tree.ltree.json');
  const mapPath = path.join(outDir, 'tree.ltmap');
  const modelsDir = path.join(outDir, 'models');
  const collDir = path.join(outDir, 'collections');
  const leavesEmbPath = path.join(outDir, 'embeddings', 'leaves.ltemb');

  // 1. Index
  log(`[1/4] Indexing input corpus (${presetName} preset, mode=${mode})...`);
  const indexArgs = ['line-tree', 'index', ...lineInputs, '-o', idxPath];
  if (mode === 'lines' && opts.ext) indexArgs.push('--ext', opts.ext);
  runEcdc(ecdcBin, indexArgs, { log });

  // 2. Build entropy tree + per-node codecs + leaf embeddings
  log('[2/4] Building entropy tree & per-node Markov codecs...');
  const extractor = opts.extractor || preset.extractor;
  const order = opts.order ?? preset.order;
  const maxStates = opts.maxStates ?? preset.maxStates;
  const targetNodes = opts.targetNodes ?? preset.targetNodes;
  const minLeafRecords = opts.minLeafRecords ?? preset.minLeafRecords;
  const normalizeDigits = opts.normalizeDigits ?? preset.normalizeDigits;

  const buildArgs = [
    'line-tree',
    'build',
    ...lineInputs,
    '--index', idxPath,
    '-o', treePath,
    '--map-out', mapPath,
    '--models-dir', modelsDir,
    '--collections-dir', collDir,
    '--extractor', extractor,
    '--order', String(order),
    '--max-states', String(maxStates),
    '--min-leaf-records', String(minLeafRecords),
    '--threads', String(opts.threads),
  ];
  if (mode === 'lines' && opts.ext) buildArgs.push('--ext', opts.ext);
  if (targetNodes > 0) buildArgs.push('--target-nodes', String(targetNodes));
  if (opts.mergeThreshold != null) buildArgs.push('--merge-threshold', String(opts.mergeThreshold));
  if (normalizeDigits) buildArgs.push('--normalize-digits');
  if (!opts.noEmbed) {
    buildArgs.push('--embeddings-out', leavesEmbPath);
    buildArgs.push('--embed-max-line-bytes', String(opts.embedMaxLineBytes));
  }
  runEcdc(ecdcBin, buildArgs, { log });

  // 3. Optional coarse basis embeddings + split-predictability probe
  const embeddings = [];
  if (!opts.noEmbed && fs.existsSync(leavesEmbPath)) {
    embeddings.push({ name: 'Leaf Codecs', file: 'embeddings/leaves.ltemb' });
    const coarseDir = path.join(collDir, 'above-leaf-1');
    if (fs.existsSync(coarseDir) && fs.statSync(coarseDir).isDirectory()) {
      const coarseOut = path.join(outDir, 'embeddings', 'above-leaf-1.ltemb');
      log('[3/4] Computing coarse basis embeddings (above-leaf-1)...');
      const embArgs = [
        'line-tree',
        'embed',
        ...lineInputs,
        '--index', idxPath,
        '--codec-dir', coarseDir,
        '-o', coarseOut,
        '--embed-max-line-bytes', String(opts.embedMaxLineBytes),
        '--threads', String(opts.threads),
      ];
      if (mode === 'lines' && opts.ext) embArgs.push('--ext', opts.ext);
      if (normalizeDigits) embArgs.push('--normalize-digits');
      runEcdc(ecdcBin, embArgs, { log });
      if (fs.existsSync(coarseOut)) {
        embeddings.push({ name: 'Coarse Basis (above-leaf-1)', file: 'embeddings/above-leaf-1.ltemb' });
      }
    }
  }

  let probeInfo = null;
  if (!opts.noEmbed && fs.existsSync(leavesEmbPath)) {
    try {
      const probeArgs = ['line-tree', 'probe', '--tree', treePath, '--embeddings', leavesEmbPath];
      if (fs.existsSync(mapPath)) probeArgs.push('--map', mapPath);
      const probeOut = runEcdc(ecdcBin, probeArgs, { capture: true });
      probeInfo = parseProbeSummary(probeOut);
    } catch {
      probeInfo = null;
    }
  }

  // 4. Write unified manifest.json & agent-readable summary.json
  log('[4/4] Writing manifest.json & summary.json...');
  const tree = JSON.parse(fs.readFileSync(treePath, 'utf8'));
  const recordCount = Number(tree?.source?.line_count ?? 0);

  const models = {};
  if (fs.existsSync(modelsDir)) {
    for (const f of fs.readdirSync(modelsDir).sort()) {
      const m = f.match(/^node-(\d+)\.ecdc$/);
      if (m) models[m[1]] = `models/${f}`;
    }
  }

  const datasetName =
    opts.name ||
    path.basename(opts.inputs[0]).replace(/\.[^.]+$/, '') ||
    'Entropy Dataset';

  const sourceFiles =
    Array.isArray(tree?.source?.files) && tree.source.files.length
      ? tree.source.files.map((sf) => ({
          file: path.basename(sf.file || sf.filename || ''),
          offset_start: sf.offset_start ?? 0,
          file_size: sf.file_size ?? 0,
        }))
      : [path.basename(lineInputs[0])];

  const manifest = {
    format: 'ecdc-dataset',
    version: 1,
    name: datasetName,
    description:
      opts.description ||
      `${recordCount.toLocaleString()} records organized by unsupervised PPM Markov entropy codecs`,
    record_format: recordFormat,
    record_count: recordCount,
    tree: 'tree.ltree.json',
    map: fs.existsSync(mapPath) ? 'tree.ltmap' : null,
    source: {
      kind: 'indexed-lines',
      index: 'corpus.ltidx',
      files: sourceFiles,
      source_dir: sourceDir,
      meta: metaFile,
    },
    embeddings,
    models,
    summary: 'summary.json',
  };
  fs.writeFileSync(path.join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n', 'utf8');

  const serveCmd =
    sourceDir && sourceDir !== outDir
      ? `ecdc ui --dataset "${outDir}" --source-dir "${sourceDir}" --port ${opts.port}`
      : `ecdc ui --dataset "${outDir}" --port ${opts.port}`;

  const summary = buildSummary(tree, manifest, probeInfo, outDir, serveCmd);
  fs.writeFileSync(path.join(outDir, 'summary.json'), JSON.stringify(summary, null, 2) + '\n', 'utf8');

  // Optional static export bundle (`--export-static <dir>`)
  if (opts.exportStatic) {
    const expDir = path.resolve(opts.exportStatic);
    log(`Exporting static Studio bundle -> ${expDir}`);
    const expArgs = [
      'line-tree',
      'export',
      ...lineInputs,
      '--index', idxPath,
      '--tree', treePath,
      '-o', expDir,
      '--name', datasetName,
      '--models-dir', modelsDir,
      '--copy-ui',
    ];
    if (fs.existsSync(mapPath)) expArgs.push('--map', mapPath);
    if (mode === 'lines' && opts.ext) expArgs.push('--ext', opts.ext);
    runEcdc(ecdcBin, expArgs, { log });
  }

  if (opts.json) {
    process.stdout.write(JSON.stringify(summary, null, 2) + '\n');
  } else {
    log(
      `Done: ${summary.record_count.toLocaleString()} records -> ${summary.leaf_count} leaf clusters ` +
        `(root ${summary.root_bpb} bpb -> leaves ${summary.weighted_leaf_bpb} bpb, ${summary.model_count} node codecs)`
    );
    log(`Output: ${outDir}`);
  }

  if (!opts.noServe) {
    launchServe(ecdcBin, outDir, sourceDir, opts.host, opts.port);
  }
}

try {
  main();
} catch (err) {
  process.stderr.write(`ecdc-analyze error: ${err.message}\n`);
  process.exit(1);
}
