// Live in-browser Pareto Plot tab for benchmarking Codec Library codecs
// against the currently open Wikipedia article using ecdc.wasm.

import {
  CORPUS_LABELS,
  ENCODING_COLORS,
  SERIES_PALETTE,
  STRATEGY_COLORS,
  escHtml,
  fmtBytes,
  fmtNum,
  titleCaseSlug,
} from './codec-library.js';

const METRICS = {
  compression_ratio: {
    id: 'compression_ratio',
    label: 'Compression Ratio (×)',
    short: 'Ratio',
    dir: 1,
    defaultScale: 'linear',
    get: (r) => r.compression_ratio,
    fmt: (v) => (v != null && Number.isFinite(v) ? `${fmtNum(v, 2)}×` : '—'),
  },
  bits_per_byte: {
    id: 'bits_per_byte',
    label: 'Bits / Byte (lower = better)',
    short: 'Bits/B',
    dir: -1,
    defaultScale: 'linear',
    get: (r) => r.bits_per_byte,
    fmt: (v) => (v != null && Number.isFinite(v) ? `${v.toFixed(3)} b/B` : '—'),
  },
  encoded_bytes: {
    id: 'encoded_bytes',
    label: 'Encoded Size (bytes)',
    short: 'Encoded B',
    dir: -1,
    defaultScale: 'linear',
    get: (r) => r.encoded_bytes,
    fmt: (v) => fmtBytes(v),
  },
  encode_mb_s: {
    id: 'encode_mb_s',
    label: 'Encode Throughput (MB/s)',
    short: 'Encode MB/s',
    dir: 1,
    defaultScale: 'log',
    get: (r) => r.encode_mb_s,
    fmt: (v) => (v != null && Number.isFinite(v) ? `${fmtNum(v, 2)} MB/s` : '—'),
  },
  decode_mb_s: {
    id: 'decode_mb_s',
    label: 'Decode Throughput (MB/s)',
    short: 'Decode MB/s',
    dir: 1,
    defaultScale: 'log',
    get: (r) => r.decode_mb_s,
    fmt: (v) => (v != null && Number.isFinite(v) ? `${fmtNum(v, 2)} MB/s` : '—'),
  },
  combined_mb_s: {
    id: 'combined_mb_s',
    label: 'Harmonic Mean Throughput (MB/s)',
    short: 'Enc+Dec MB/s',
    dir: 1,
    defaultScale: 'log',
    get: (r) => r.combined_mb_s,
    fmt: (v) => (v != null && Number.isFinite(v) ? `${fmtNum(v, 2)} MB/s` : '—'),
  },
  encode_ms: {
    id: 'encode_ms',
    label: 'Encode Latency (ms)',
    short: 'Encode ms',
    dir: -1,
    defaultScale: 'log',
    get: (r) => r.encode_ms,
    fmt: (v) => (v != null && Number.isFinite(v) ? `${fmtNum(v, 2)} ms` : '—'),
  },
  decode_ms: {
    id: 'decode_ms',
    label: 'Decode Latency (ms)',
    short: 'Decode ms',
    dir: -1,
    defaultScale: 'log',
    get: (r) => r.decode_ms,
    fmt: (v) => (v != null && Number.isFinite(v) ? `${fmtNum(v, 2)} ms` : '—'),
  },
  codec_bytes: {
    id: 'codec_bytes',
    label: '.ecdc Model Size (bytes)',
    short: '.ecdc Size',
    dir: -1,
    defaultScale: 'log',
    get: (r) => r.codec_bytes,
    fmt: (v) => fmtBytes(v),
  },
};

const SIZE_METRICS = {
  codec_bytes: METRICS.codec_bytes,
  encoded_bytes: METRICS.encoded_bytes,
  depth: {
    id: 'depth',
    label: 'Context Order (n)',
    short: 'Order',
    dir: -1,
    get: (r) => r.depth ?? 0,
    fmt: (v) => `n=${v}`,
  },
  uniform: {
    id: 'uniform',
    label: 'Uniform',
    short: 'Uniform',
    dir: 0,
    get: () => 1,
    fmt: () => '—',
  },
};

function computePareto(rows, objectives) {
  const paretoIds = new Set();
  const dominatedBy = new Map();

  for (const a of rows) {
    const doms = [];
    for (const b of rows) {
      if (a.id === b.id) continue;
      let bBetterOrEqAll = true;
      let bStrictlyBetterAny = false;
      for (const obj of objectives) {
        const va = obj.get(a);
        const vb = obj.get(b);
        if (va == null || vb == null || !Number.isFinite(va) || !Number.isFinite(vb)) {
          bBetterOrEqAll = false;
          break;
        }
        const diff = (vb - va) * obj.dir;
        if (diff < -1e-9) {
          bBetterOrEqAll = false;
          break;
        }
        if (diff > 1e-9) {
          bStrictlyBetterAny = true;
        }
      }
      if (bBetterOrEqAll && bStrictlyBetterAny) {
        doms.push(b);
      }
    }
    dominatedBy.set(a.id, doms);
    if (doms.length === 0) paretoIds.add(a.id);
  }
  return { paretoIds, dominatedBy };
}

function makeScale(values, minPx, maxPx, mode) {
  if (!values.length) return { map: () => (minPx + maxPx) / 2, ticks: [] };
  if (mode === 'log') {
    const pos = values.filter((v) => v > 0);
    if (!pos.length) return { map: () => (minPx + maxPx) / 2, ticks: [] };
    const lo = Math.min(...pos);
    const hi = Math.max(...pos);
    const logLo = Math.floor(Math.log10(lo) * 2) / 2 - 0.15;
    const logHi = Math.ceil(Math.log10(hi) * 2) / 2 + 0.15;
    const span = Math.max(0.5, logHi - logLo);
    const map = (v) => minPx + ((Math.log10(Math.max(1e-6, v)) - logLo) / span) * (maxPx - minPx);

    const ticks = [];
    const minExp = Math.floor(logLo);
    const maxExp = Math.ceil(logHi);
    for (let e = minExp; e <= maxExp; e++) {
      for (const mult of [1, 2, 5]) {
        const tv = mult * Math.pow(10, e);
        const lt = Math.log10(tv);
        if (lt >= logLo - 1e-6 && lt <= logHi + 1e-6) ticks.push(tv);
      }
    }
    return { map, ticks: ticks.slice(0, 12) };
  }

  let lo = Math.min(...values);
  let hi = Math.max(...values);
  if (Math.abs(hi - lo) < 1e-9) {
    lo -= 0.5;
    hi += 0.5;
  }
  const pad = (hi - lo) * 0.08;
  lo = Math.max(0, lo - pad);
  hi = hi + pad;
  const span = hi - lo;
  const map = (v) => minPx + ((v - lo) / span) * (maxPx - minPx);

  const rawStep = span / 6;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const step = (norm <= 1.5 ? 1 : norm <= 3 ? 2 : norm <= 7 ? 5 : 10) * mag;
  const ticks = [];
  const start = Math.ceil(lo / step) * step;
  for (let tv = start; tv <= hi + step * 0.001; tv += step) {
    ticks.push(Number(tv.toPrecision(6)));
  }
  return { map, ticks };
}

function fmtTick(v, metric) {
  if (metric.id === 'codec_bytes' || metric.id === 'encoded_bytes') return fmtBytes(v);
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  if (v >= 10) return v.toFixed(0);
  if (v >= 1) return v.toFixed(1);
  if (v >= 0.1) return v.toFixed(2);
  return v.toFixed(3);
}

function encodingShape(enc) {
  if (enc === 'utf8') return 'diamond';
  if (enc === 'bpe-tokens') return 'square';
  if (enc === 'words') return 'triangle';
  return 'circle';
}

function pointSvg(shape, cx, cy, r) {
  const f = (n) => Number(n).toFixed(1);
  if (shape === 'diamond') {
    const d = r * 1.25;
    return `<polygon points="${f(cx)},${f(cy - d)} ${f(cx + d)},${f(cy)} ${f(cx)},${f(cy + d)} ${f(cx - d)},${f(cy)}" />`;
  }
  if (shape === 'square') {
    const s = r * 1.65;
    return `<rect x="${f(cx - s / 2)}" y="${f(cy - s / 2)}" width="${f(s)}" height="${f(s)}" rx="2" />`;
  }
  if (shape === 'triangle') {
    const h = r * 1.3;
    return `<polygon points="${f(cx)},${f(cy - h)} ${f(cx + h * 0.95)},${f(cy + h * 0.8)} ${f(cx - h * 0.95)},${f(cy + h * 0.8)}" />`;
  }
  return `<circle cx="${f(cx)}" cy="${f(cy)}" r="${f(r)}" />`;
}

function yieldToBrowser() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * Benchmarks a single loaded codec handle on `sampleBytes` inside WASM.
 * Uses adaptive repetition (targeting >= 15 ms up to 8 iters) for stable MB/s on small articles.
 */
async function benchmarkCodecHandle(wasm, handle, info, sampleBytes) {
  const useEos = info?.framing === 'eos_delimited';

  // Warmup / first encode
  const firstEnc = await wasm.encode(handle, sampleBytes, useEos);
  const encBytes = firstEnc.bytes;
  const symCount = firstEnc.symbolCount ?? sampleBytes.length;

  let encIters = 1;
  let encTotalMs = firstEnc.elapsedMs;
  if (encTotalMs < 15) {
    const targetIters = Math.min(8, Math.max(2, Math.round(18 / Math.max(0.2, encTotalMs))));
    const t0 = performance.now();
    for (let i = 0; i < targetIters; i++) {
      await wasm.encode(handle, sampleBytes, useEos);
    }
    encTotalMs = performance.now() - t0;
    encIters = targetIters;
  }

  // Decode benchmark
  const firstDec = await wasm.decode(handle, encBytes, symCount, useEos);
  let decIters = 1;
  let decTotalMs = firstDec.elapsedMs;
  if (decTotalMs < 15) {
    const targetIters = Math.min(8, Math.max(2, Math.round(18 / Math.max(0.2, decTotalMs))));
    const t1 = performance.now();
    for (let i = 0; i < targetIters; i++) {
      await wasm.decode(handle, encBytes, symCount, useEos);
    }
    decTotalMs = performance.now() - t1;
    decIters = targetIters;
  }

  const encMs = encTotalMs / encIters;
  const decMs = decTotalMs / decIters;
  const mb = sampleBytes.length / (1024 * 1024);
  const encodeMbS = encMs > 0 ? mb / (encMs / 1000) : 0;
  const decodeMbS = decMs > 0 ? mb / (decMs / 1000) : 0;
  const combinedMbS =
    encodeMbS > 0 && decodeMbS > 0 ? (2 * encodeMbS * decodeMbS) / (encodeMbS + decodeMbS) : 0;
  const ratio = encBytes.length > 0 ? sampleBytes.length / encBytes.length : 1;
  const bitsPerByte = sampleBytes.length > 0 ? (encBytes.length * 8) / sampleBytes.length : 8;

  return {
    raw_bytes: sampleBytes.length,
    encoded_bytes: encBytes.length,
    compression_ratio: ratio,
    bits_per_byte: bitsPerByte,
    encode_ms: encMs,
    decode_ms: decMs,
    encode_mb_s: encodeMbS,
    decode_mb_s: decodeMbS,
    combined_mb_s: combinedMbS,
    roundtrip_ok: firstDec.bytes.length === sampleBytes.length,
  };
}

export class ArticleParetoController {
  constructor({
    rootEl,
    library,
    wasm,
    onInspectHistogram,
    getCustomCodec,
    getArchiveCodecs,
    loadArchiveCodec,
  }) {
    this.root = rootEl;
    this.library = library;
    this.wasm = wasm;
    this.onInspectHistogram = onInspectHistogram;
    this.getCustomCodec = getCustomCodec || (() => null);
    this.getArchiveCodecs = getArchiveCodecs || (() => []);
    this.loadArchiveCodec = loadArchiveCodec || (async () => null);

    this.article = null; // { title, bytes, archiveCodec? }
    this.results = [];
    this.cache = new Map(); // cacheKey -> results[]
    this.runToken = 0;
    this.running = false;
    this.selectedId = null;
    this.sortCol = 'compression_ratio';
    this.sortDir = -1; // -1 desc, +1 asc

    this.state = {
      preset: 'curated',
      sampleCap: 0, // 0 = full article
      includeArchive: true,
      xMetric: 'compression_ratio',
      yMetric: 'encode_mb_s',
      sizeMetric: 'codec_bytes',
      colorBy: 'strategy',
      xScale: 'linear',
      yScale: 'log',
      hideDominated: false,
      showLabels: true,
    };

    this._renderShell();
    this._bindEvents();
  }

  _q(sel) {
    return this.root.querySelector(sel);
  }

  _renderShell() {
    this.root.innerHTML = `
      <div class="analysis-toolbar">
        <div class="toolbar-group">
          <label class="ctl-label">
            Codec Set
            <select id="ap-preset">
              <option value="curated" selected>Curated Mix (Fast, ~24)</option>
              <option value="english-fast">English Markov (Fast)</option>
              <option value="human-fast">Human Languages (Fast)</option>
              <option value="all-fast">All Library Markov (Non-Neural)</option>
              <option value="english-all">English + Neural (Slow)</option>
            </select>
          </label>
          <label class="ctl-label">
            Sample Cap
            <select id="ap-sample-cap">
              <option value="0" selected>Full article</option>
              <option value="16384">First 16 KB</option>
              <option value="4096">First 4 KB</option>
            </select>
          </label>
          <label class="ctl-label">
            X Axis
            <select id="ap-x-metric">
              <option value="compression_ratio" selected>Compression Ratio (×)</option>
              <option value="bits_per_byte">Bits / Byte</option>
              <option value="encoded_bytes">Encoded Size (B)</option>
              <option value="codec_bytes">.ecdc Model Size (B)</option>
            </select>
          </label>
          <label class="ctl-label">
            Y Axis
            <select id="ap-y-metric">
              <option value="encode_mb_s" selected>Encode Throughput (MB/s)</option>
              <option value="decode_mb_s">Decode Throughput (MB/s)</option>
              <option value="combined_mb_s">Harmonic Throughput (MB/s)</option>
              <option value="encode_ms">Encode Latency (ms)</option>
              <option value="decode_ms">Decode Latency (ms)</option>
              <option value="codec_bytes">.ecdc Model Size (B)</option>
            </select>
          </label>
          <label class="ctl-label">
            Bubble Size
            <select id="ap-size-metric">
              <option value="codec_bytes" selected>.ecdc Model Size</option>
              <option value="encoded_bytes">Encoded Size</option>
              <option value="depth">Context Order</option>
              <option value="uniform">Uniform</option>
            </select>
          </label>
          <label class="ctl-label">
            Color By
            <select id="ap-color-by">
              <option value="strategy" selected>Strategy</option>
              <option value="encoding">Encoding</option>
              <option value="corpus">Corpus / Domain</option>
              <option value="category">Category</option>
            </select>
          </label>
        </div>

        <div class="toolbar-group toolbar-actions">
          <label class="ctl-check"><input type="checkbox" id="ap-x-log" /> X Log</label>
          <label class="ctl-check"><input type="checkbox" id="ap-y-log" checked /> Y Log</label>
          <label class="ctl-check"><input type="checkbox" id="ap-hide-dom" /> Pareto only</label>
          <label class="ctl-check"><input type="checkbox" id="ap-show-labels" checked /> Labels</label>
          <label class="ctl-check"><input type="checkbox" id="ap-include-archive" checked /> Archive &amp; Custom</label>
          <button class="btn primary small" id="ap-run-btn">Run Benchmark</button>
          <button class="btn small" id="ap-stop-btn" hidden>Stop</button>
          <button class="btn small" id="ap-compare-hist-btn" disabled title="Compare Pareto-optimal codecs in Token Histogram">Compare Pareto in Histogram &rarr;</button>
        </div>
      </div>

      <div id="ap-progress" class="analysis-progress" hidden>
        <div class="analysis-progress-row">
          <span id="ap-progress-text">Preparing benchmark&hellip;</span>
          <span id="ap-progress-pct" class="muted">0%</span>
        </div>
        <div class="progress-bar"><div id="ap-progress-fill" class="progress-fill-bar"></div></div>
      </div>

      <div id="ap-kpis" class="kpi-strip"></div>

      <div class="chart-card">
        <div class="chart-card-head">
          <div>
            <h3 id="ap-chart-title">In-Browser Codec Pareto Front</h3>
            <div id="ap-chart-sub" class="muted">Runs live via ecdc.wasm directly on this article&rsquo;s bytes</div>
          </div>
          <div id="ap-legend" class="chart-legend"></div>
        </div>
        <div id="ap-chart-wrap" class="svg-chart-wrap">
          <svg id="ap-svg" class="analysis-svg" role="img" aria-label="Pareto front scatter plot"></svg>
          <div id="ap-tooltip" class="chart-tooltip" hidden></div>
        </div>
        <div class="chart-foot muted">
          Shapes: &#9679; Bytes &middot; &#9670; UTF-8 &middot; &#9632; BPE Tokens &middot; &#9650; Words &middot; Glowing halo = Pareto-optimal &middot; Click any point to inspect
        </div>
      </div>

      <div id="ap-detail-bar" class="detail-bar" hidden></div>

      <div class="table-card">
        <div class="table-card-head">
          <h3>Live Benchmark Results</h3>
          <span id="ap-table-count" class="muted">0 codecs</span>
        </div>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th data-sort="name">Codec</th>
                <th data-sort="strategy">Strategy</th>
                <th data-sort="encoding">Encoding</th>
                <th data-sort="compression_ratio" class="num">Ratio</th>
                <th data-sort="bits_per_byte" class="num">Bits/B</th>
                <th data-sort="encoded_bytes" class="num">Encoded</th>
                <th data-sort="encode_mb_s" class="num">Enc MB/s</th>
                <th data-sort="decode_mb_s" class="num">Dec MB/s</th>
                <th data-sort="codec_bytes" class="num">.ecdc</th>
                <th>Status</th>
                <th></th>
              </tr>
            </thead>
            <tbody id="ap-tbody"></tbody>
          </table>
        </div>
      </div>
    `;
  }

  _bindEvents() {
    this._q('#ap-preset').addEventListener('change', (e) => {
      this.state.preset = e.target.value;
      if (this.article) this.run({ force: false });
    });
    this._q('#ap-sample-cap').addEventListener('change', (e) => {
      this.state.sampleCap = Number(e.target.value);
      if (this.article) this.run({ force: false });
    });
    this._q('#ap-include-archive').addEventListener('change', (e) => {
      this.state.includeArchive = e.target.checked;
      if (this.article) this.run({ force: false });
    });

    this._q('#ap-x-metric').addEventListener('change', (e) => {
      this.state.xMetric = e.target.value;
      const defLog = METRICS[this.state.xMetric].defaultScale === 'log';
      this.state.xScale = defLog ? 'log' : 'linear';
      this._q('#ap-x-log').checked = defLog;
      this.render();
    });
    this._q('#ap-y-metric').addEventListener('change', (e) => {
      this.state.yMetric = e.target.value;
      const defLog = METRICS[this.state.yMetric].defaultScale === 'log';
      this.state.yScale = defLog ? 'log' : 'linear';
      this._q('#ap-y-log').checked = defLog;
      this.render();
    });
    this._q('#ap-size-metric').addEventListener('change', (e) => {
      this.state.sizeMetric = e.target.value;
      this.render();
    });
    this._q('#ap-color-by').addEventListener('change', (e) => {
      this.state.colorBy = e.target.value;
      this.render();
    });
    this._q('#ap-x-log').addEventListener('change', (e) => {
      this.state.xScale = e.target.checked ? 'log' : 'linear';
      this.render();
    });
    this._q('#ap-y-log').addEventListener('change', (e) => {
      this.state.yScale = e.target.checked ? 'log' : 'linear';
      this.render();
    });
    this._q('#ap-hide-dom').addEventListener('change', (e) => {
      this.state.hideDominated = e.target.checked;
      this.render();
    });
    this._q('#ap-show-labels').addEventListener('change', (e) => {
      this.state.showLabels = e.target.checked;
      this.render();
    });

    this._q('#ap-run-btn').addEventListener('click', () => {
      if (this.article) this.run({ force: true });
    });
    this._q('#ap-stop-btn').addEventListener('click', () => {
      this.cancel();
    });
    this._q('#ap-compare-hist-btn').addEventListener('click', () => {
      if (!this.results.length || !this.onInspectHistogram) return;
      const xm = METRICS[this.state.xMetric];
      const ym = METRICS[this.state.yMetric];
      const { paretoIds } = computePareto(this.results, [xm, ym]);
      const topIds = this.results
        .filter((r) => paretoIds.has(r.id))
        .sort((a, b) => b.compression_ratio - a.compression_ratio)
        .slice(0, 5)
        .map((r) => r.id);
      if (topIds.length) this.onInspectHistogram(topIds);
    });

    this.root.querySelectorAll('th[data-sort]').forEach((th) => {
      th.addEventListener('click', () => {
        const col = th.dataset.sort;
        if (this.sortCol === col) {
          this.sortDir = -this.sortDir;
        } else {
          this.sortCol = col;
          this.sortDir = col === 'name' || col === 'strategy' || col === 'encoding' ? 1 : -1;
        }
        this.render();
      });
    });

    window.addEventListener('resize', () => {
      if (!this.root.hidden && this.results.length) this.render();
    });
  }

  setArticle(articleContext) {
    this.cancel();
    this.article = articleContext;
    this.selectedId = null;
    const key = this._cacheKey();
    if (key && this.cache.has(key)) {
      this.results = this.cache.get(key);
    } else {
      this.results = [];
    }
    this.render();
  }

  onShow() {
    if (!this.article) return;
    const key = this._cacheKey();
    if (key && this.cache.has(key)) {
      this.results = this.cache.get(key);
      this.render();
    } else if (!this.running) {
      this.run({ force: false });
    }
  }

  cancel() {
    this.runToken++;
    this.running = false;
    this._q('#ap-stop-btn').hidden = true;
    this._q('#ap-run-btn').disabled = false;
    this._q('#ap-progress').hidden = true;
  }

  invalidateCustom() {
    this.cache.clear();
    if (!this.root.hidden && this.article) {
      this.run({ force: true });
    }
  }

  _cacheKey() {
    if (!this.article) return null;
    const customGen = this.getCustomCodec()?.generation ?? 0;
    return `${this.article.key}|${this.state.preset}|${this.state.sampleCap}|${this.state.includeArchive ? 1 : 0}|c${customGen}`;
  }

  getParetoTopIds(limit = 4) {
    if (!this.results.length) return [];
    const xm = METRICS[this.state.xMetric];
    const ym = METRICS[this.state.yMetric];
    const { paretoIds } = computePareto(this.results, [xm, ym]);
    return this.results
      .filter((r) => paretoIds.has(r.id))
      .sort((a, b) => b.compression_ratio - a.compression_ratio)
      .slice(0, limit)
      .map((r) => r.id);
  }

  async run({ force = false } = {}) {
    if (!this.article || !this.article.bytes?.length) return;
    const key = this._cacheKey();
    if (!force && key && this.cache.has(key)) {
      this.results = this.cache.get(key);
      this.render();
      return;
    }

    const token = ++this.runToken;
    this.running = true;
    this.results = [];
    this.selectedId = null;

    const progBox = this._q('#ap-progress');
    const progText = this._q('#ap-progress-text');
    const progPct = this._q('#ap-progress-pct');
    const progFill = this._q('#ap-progress-fill');
    const runBtn = this._q('#ap-run-btn');
    const stopBtn = this._q('#ap-stop-btn');

    progBox.hidden = false;
    runBtn.disabled = true;
    stopBtn.hidden = false;
    progText.textContent = 'Loading codec library catalog…';
    progPct.textContent = '0%';
    progFill.style.width = '2%';
    this.render();

    try {
      await this.library.ensureCatalog();
    } catch (err) {
      if (token !== this.runToken) return;
      progText.textContent = `Could not load codec library catalog: ${err.message}`;
      this.running = false;
      runBtn.disabled = false;
      stopBtn.hidden = true;
      return;
    }
    if (token !== this.runToken) return;

    const cap = this.state.sampleCap;
    const fullBytes = this.article.bytes;
    const sampleBytes = cap > 0 && fullBytes.length > cap ? fullBytes.subarray(0, cap) : fullBytes;

    // Build task queue: active custom codec + all archive-specific codecs, then library preset codecs
    const queue = [];
    if (this.state.includeArchive) {
      const custom = this.getCustomCodec();
      if (custom?.handle) {
        queue.push({ kind: 'custom', custom });
      }
      const seenArch = new Set();
      if (this.article.archiveCodec?.handle) {
        seenArch.add(this.article.archiveCodec.id);
        queue.push({ kind: 'archive-loaded', archiveCodec: this.article.archiveCodec });
      }
      for (const ac of this.getArchiveCodecs() || []) {
        if (!ac?.id || seenArch.has(ac.id)) continue;
        seenArch.add(ac.id);
        queue.push({ kind: 'archive-path', id: ac.id, path: ac.path });
      }
    }
    const presetCodecs = this.library.getPresetCodecs(this.state.preset);
    for (const meta of presetCodecs) {
      queue.push({ kind: 'library', meta });
    }

    const total = queue.length;
    for (let i = 0; i < total; i++) {
      if (token !== this.runToken) return;
      const item = queue[i];
      const label =
        item.kind === 'custom'
          ? `Custom: ${item.custom.name}`
          : item.kind === 'archive-loaded'
            ? `Archive: ${item.archiveCodec.id}`
            : item.kind === 'archive-path'
              ? `Archive: ${item.id}`
              : item.meta.id;

      const pct = Math.round((i / Math.max(1, total)) * 100);
      progText.textContent = `Benchmarking ${i + 1}/${total}: ${label} (${fmtBytes(sampleBytes.length)})…`;
      progPct.textContent = `${pct}%`;
      progFill.style.width = `${Math.max(3, pct)}%`;
      await yieldToBrowser();
      if (token !== this.runToken) return;

      try {
        if (item.kind === 'custom') {
          const c = item.custom;
          const bench = await benchmarkCodecHandle(this.wasm, c.handle, c.info, sampleBytes);
          if (token !== this.runToken) return;
          this.results.push({
            id: `__custom__:${c.id}`,
            name: `Custom: ${c.name} (v${c.generation})`,
            shortName: `★ ${c.name}`,
            strategy: c.strategy || 'custom',
            encoding: c.encoding || 'bytes',
            category: 'custom',
            corpus: 'custom',
            depth: c.depth ?? 0,
            codec_bytes: c.ecdcBytesLen ?? 0,
            isArchive: false,
            isCustom: true,
            ...bench,
          });
        } else if (item.kind === 'archive-loaded' || item.kind === 'archive-path') {
          let ac;
          if (item.kind === 'archive-loaded') {
            ac = item.archiveCodec;
          } else {
            const loaded = await this.loadArchiveCodec(item.path);
            if (!loaded || token !== this.runToken) continue;
            ac = {
              id: item.id,
              handle: loaded.handle,
              info: loaded.info,
              ecdcBytesLen: loaded.ecdcBytesLen,
            };
          }
          const bench = await benchmarkCodecHandle(this.wasm, ac.handle, ac.info, sampleBytes);
          if (token !== this.runToken) return;
          this.results.push({
            id: `__archive__:${ac.id}`,
            name: `Archive Codec (${ac.id})`,
            shortName: `◆ ${ac.id}`,
            strategy: ac.info?.strategy || 'archive',
            encoding: ac.info?.alphabet || 'bytes',
            category: 'archive',
            corpus: 'archive',
            depth: ac.info?.order ?? 0,
            codec_bytes: ac.ecdcBytesLen ?? 0,
            isArchive: true,
            isCustom: false,
            ...bench,
          });
        } else {
          const meta = item.meta;
          // For neural codecs on large articles, cap at 4 KB if full article > 8 KB to keep UI interactive
          const targetBytes =
            meta.strategy === 'neural' && cap === 0 && sampleBytes.length > 4096
              ? sampleBytes.subarray(0, 4096)
              : sampleBytes;
          const loaded = await this.library.loadCodec(meta);
          if (token !== this.runToken) return;
          const bench = await benchmarkCodecHandle(
            this.wasm,
            loaded.handle,
            loaded.info,
            targetBytes
          );
          if (token !== this.runToken) return;
          this.results.push({
            id: meta.id,
            name: meta.name || meta.id,
            shortName: meta.id.replace(/^markov-/, '').replace(/^neural-/, 'nn-'),
            strategy: meta.strategy || loaded.info?.strategy || 'unknown',
            encoding: meta.encoding || loaded.info?.alphabet || 'bytes',
            category: meta.category || 'general',
            corpus: meta.training?.corpus_file || 'unknown',
            depth: meta.depth ?? loaded.info?.order ?? 0,
            codec_bytes: meta.codec?.bytes ?? loaded.ecdcBytesLen ?? 0,
            isArchive: false,
            note:
              targetBytes.length < sampleBytes.length
                ? `capped ${fmtBytes(targetBytes.length)}`
                : null,
            ...bench,
          });
        }
        this.render();
      } catch (err) {
        console.warn(`Pareto benchmark skipped ${label}:`, err);
      }
    }

    if (token !== this.runToken) return;
    if (key) this.cache.set(key, [...this.results]);
    this.running = false;
    progFill.style.width = '100%';
    progPct.textContent = '100%';
    progText.textContent = `Benchmarked ${this.results.length} codecs on ${fmtBytes(sampleBytes.length)}.`;
    stopBtn.hidden = true;
    runBtn.disabled = false;
    setTimeout(() => {
      if (token === this.runToken && !this.running) progBox.hidden = true;
    }, 1200);
    this.render();
  }

  _groupValue(r, colorBy) {
    if (colorBy === 'corpus') return r.corpus || 'unknown';
    return r[colorBy] || 'other';
  }

  _groupLabel(val, colorBy) {
    if (val === 'custom') return 'Custom Codec';
    if (val === 'archive') return 'Archive Codec';
    if (colorBy === 'strategy')
      return this.library.catalog?.strategies?.[val] || titleCaseSlug(val);
    if (colorBy === 'category')
      return this.library.catalog?.categories?.[val] || titleCaseSlug(val);
    if (colorBy === 'corpus') return CORPUS_LABELS[val] || val;
    return String(val);
  }

  _colorFor(val, colorBy, uniqueGroups) {
    if (val === 'custom') return '#facc15';
    if (val === 'archive') return STRATEGY_COLORS.archive;
    if (colorBy === 'strategy' && STRATEGY_COLORS[val]) return STRATEGY_COLORS[val];
    if (colorBy === 'encoding' && ENCODING_COLORS[val]) return ENCODING_COLORS[val];
    const idx = uniqueGroups.indexOf(val);
    return SERIES_PALETTE[(idx >= 0 ? idx : 0) % SERIES_PALETTE.length];
  }

  render() {
    const xm = METRICS[this.state.xMetric];
    const ym = METRICS[this.state.yMetric];
    const sm = SIZE_METRICS[this.state.sizeMetric];

    const valid = this.results.filter((r) => {
      const xv = xm.get(r);
      const yv = ym.get(r);
      if (xv == null || yv == null || !Number.isFinite(xv) || !Number.isFinite(yv)) return false;
      if (this.state.xScale === 'log' && xv <= 0) return false;
      if (this.state.yScale === 'log' && yv <= 0) return false;
      return true;
    });

    const { paretoIds, dominatedBy } = computePareto(valid, [xm, ym]);
    this._q('#ap-compare-hist-btn').disabled = paretoIds.size === 0;

    this._renderKpis(valid, paretoIds);
    this._renderChart(valid, paretoIds, dominatedBy, xm, ym, sm);
    this._renderDetailBar(valid, paretoIds, dominatedBy);
    this._renderTable(valid, paretoIds);
  }

  _renderKpis(rows, paretoIds) {
    const el = this._q('#ap-kpis');
    if (!rows.length) {
      el.innerHTML = '';
      return;
    }
    const bestRatio = rows.reduce(
      (b, r) => (r.compression_ratio > b.compression_ratio ? r : b),
      rows[0]
    );
    const bestEnc = rows.reduce((b, r) => (r.encode_mb_s > b.encode_mb_s ? r : b), rows[0]);
    const bestDec = rows.reduce((b, r) => (r.decode_mb_s > b.decode_mb_s ? r : b), rows[0]);
    const smallestOut = rows.reduce((b, r) => (r.encoded_bytes < b.encoded_bytes ? r : b), rows[0]);

    const cards = [
      ['Benchmarked', `${rows.length} codecs`, `${paretoIds.size} Pareto-optimal`],
      ['Best Compression', `${bestRatio.compression_ratio.toFixed(2)}×`, bestRatio.shortName],
      ['Fastest Encode', `${fmtNum(bestEnc.encode_mb_s, 1)} MB/s`, bestEnc.shortName],
      ['Fastest Decode', `${fmtNum(bestDec.decode_mb_s, 1)} MB/s`, bestDec.shortName],
      [
        'Smallest Output',
        fmtBytes(smallestOut.encoded_bytes),
        `from ${fmtBytes(smallestOut.raw_bytes)}`,
      ],
    ];
    el.innerHTML = cards
      .map(
        ([k, v, sub]) =>
          `<div class="kpi-card"><div class="kpi-label">${escHtml(k)}</div><div class="kpi-val">${escHtml(v)}</div><div class="kpi-sub">${escHtml(sub)}</div></div>`
      )
      .join('');
  }

  _renderChart(rows, paretoIds, dominatedBy, xm, ym, sm) {
    const svg = this._q('#ap-svg');
    const wrap = this._q('#ap-chart-wrap');
    const tooltip = this._q('#ap-tooltip');
    const W = Math.max(620, wrap.clientWidth || 880);
    const H = 430;
    const pad = { top: 24, right: 30, bottom: 50, left: 74 };

    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

    const title = this.article
      ? `${this.article.title} — ${xm.short} vs ${ym.short}`
      : 'Codec Pareto Front';
    this._q('#ap-chart-title').textContent = title;
    this._q('#ap-chart-sub').textContent = rows.length
      ? `${paretoIds.size} Pareto-optimal of ${rows.length} codecs · Size = ${sm.short}`
      : this.running
        ? 'Running live WebAssembly benchmarks…'
        : 'Click Run Benchmark to evaluate codecs on this article.';

    const visible = this.state.hideDominated ? rows.filter((r) => paretoIds.has(r.id)) : rows;
    if (!visible.length) {
      svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#8b9bb4" font-size="14">${
        this.running ? 'Running live WASM benchmarks…' : 'No benchmark data yet.'
      }</text>`;
      this._q('#ap-legend').innerHTML = '';
      return;
    }

    const xVals = visible.map((r) => xm.get(r));
    const yVals = visible.map((r) => ym.get(r));
    const sVals = visible.map((r) => sm.get(r)).filter((v) => v != null && Number.isFinite(v));

    const xScale = makeScale(xVals, pad.left, W - pad.right, this.state.xScale);
    const yScale = makeScale(yVals, H - pad.bottom, pad.top, this.state.yScale);

    const sMin = sVals.length ? Math.min(...sVals) : 1;
    const sMax = sVals.length ? Math.max(...sVals) : 1;
    const radiusFor = (v) => {
      if (this.state.sizeMetric === 'uniform' || sMax <= sMin || v == null) return 7;
      const t =
        (Math.sqrt(Math.max(0, v)) - Math.sqrt(Math.max(0, sMin))) /
        Math.max(1e-9, Math.sqrt(Math.max(0, sMax)) - Math.sqrt(Math.max(0, sMin)));
      return 5 + Math.max(0, Math.min(1, t)) * 12;
    };

    const uniqueGroups = [
      ...new Set(visible.map((r) => this._groupValue(r, this.state.colorBy))),
    ].sort();
    this._q('#ap-legend').innerHTML = uniqueGroups
      .map((g) => {
        const col = this._colorFor(g, this.state.colorBy, uniqueGroups);
        return `<span class="legend-chip"><span class="legend-dot" style="background:${col}"></span>${escHtml(
          this._groupLabel(g, this.state.colorBy)
        )}</span>`;
      })
      .join('');

    const parts = [];
    // Gridlines
    for (const tx of xScale.ticks) {
      const px = xScale.map(tx);
      parts.push(
        `<line x1="${px.toFixed(1)}" y1="${pad.top}" x2="${px.toFixed(1)}" y2="${H - pad.bottom}" stroke="#1e293b" stroke-width="1" />`
      );
      parts.push(
        `<text x="${px.toFixed(1)}" y="${H - pad.bottom + 18}" text-anchor="middle" fill="#8b9bb4" font-size="11" font-family="ui-monospace, monospace">${escHtml(fmtTick(tx, xm))}</text>`
      );
    }
    for (const ty of yScale.ticks) {
      const py = yScale.map(ty);
      parts.push(
        `<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${W - pad.right}" y2="${py.toFixed(1)}" stroke="#1e293b" stroke-width="1" />`
      );
      parts.push(
        `<text x="${pad.left - 10}" y="${(py + 4).toFixed(1)}" text-anchor="end" fill="#8b9bb4" font-size="11" font-family="ui-monospace, monospace">${escHtml(fmtTick(ty, ym))}</text>`
      );
    }

    // Axes
    parts.push(
      `<line x1="${pad.left}" y1="${H - pad.bottom}" x2="${W - pad.right}" y2="${H - pad.bottom}" stroke="#334155" stroke-width="1.2" />`
    );
    parts.push(
      `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${H - pad.bottom}" stroke="#334155" stroke-width="1.2" />`
    );
    parts.push(
      `<text x="${(pad.left + W - pad.right) / 2}" y="${H - 10}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600">${escHtml(xm.label)}${this.state.xScale === 'log' ? ' [log]' : ''}</text>`
    );
    parts.push(
      `<text x="16" y="${(pad.top + H - pad.bottom) / 2}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600" transform="rotate(-90 16 ${(pad.top + H - pad.bottom) / 2})">${escHtml(ym.label)}${this.state.yScale === 'log' ? ' [log]' : ''}</text>`
    );

    // Pareto frontier polyline (sorted by screen X)
    const paretoPts = visible
      .filter((r) => paretoIds.has(r.id))
      .map((r) => ({ r, px: xScale.map(xm.get(r)), py: yScale.map(ym.get(r)) }))
      .sort((a, b) => a.px - b.px);

    if (paretoPts.length >= 2) {
      const d = paretoPts
        .map((p, idx) => `${idx === 0 ? 'M' : 'L'}${p.px.toFixed(1)},${p.py.toFixed(1)}`)
        .join(' ');
      parts.push(
        `<path d="${d}" fill="none" stroke="#34d399" stroke-width="2" stroke-dasharray="5 4" opacity="0.85" />`
      );
    }

    // Draw dominated first, then Pareto-optimal on top
    const ordered = [
      ...visible.filter((r) => !paretoIds.has(r.id)),
      ...visible.filter((r) => paretoIds.has(r.id)),
    ];

    for (const r of ordered) {
      const px = xScale.map(xm.get(r));
      const py = yScale.map(ym.get(r));
      const rad = radiusFor(sm.get(r));
      const gVal = this._groupValue(r, this.state.colorBy);
      const col = this._colorFor(gVal, this.state.colorBy, uniqueGroups);
      const isP = paretoIds.has(r.id);
      const isSel = r.id === this.selectedId;
      const shape = encodingShape(r.encoding);

      const halo = isP
        ? `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${(rad + 4.5).toFixed(1)}" fill="none" stroke="${isSel ? '#f8fafc' : '#34d399'}" stroke-width="${isSel ? 2.2 : 1.5}" opacity="0.9" />`
        : isSel
          ? `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${(rad + 4).toFixed(1)}" fill="none" stroke="#f8fafc" stroke-width="2" />`
          : '';

      const isSpecial = r.isArchive || r.isCustom;
      const pointStroke = r.isCustom ? '#facc15' : r.isArchive ? '#f8fafc' : '#0b0f17';
      const inner = pointSvg(shape, px, py, rad)
        .replace(
          '<circle ',
          `<circle fill="${r.isCustom ? '#facc15' : col}" fill-opacity="${isP || isSpecial ? 0.94 : 0.45}" stroke="${pointStroke}" stroke-width="${isSpecial ? 2.2 : 1.2}" `
        )
        .replace(
          '<polygon ',
          `<polygon fill="${r.isCustom ? '#facc15' : col}" fill-opacity="${isP || isSpecial ? 0.94 : 0.45}" stroke="${pointStroke}" stroke-width="${isSpecial ? 2.2 : 1.2}" `
        )
        .replace(
          '<rect ',
          `<rect fill="${r.isCustom ? '#facc15' : col}" fill-opacity="${isP || isSpecial ? 0.94 : 0.45}" stroke="${pointStroke}" stroke-width="${isSpecial ? 2.2 : 1.2}" `
        );

      const labelHtml =
        this.state.showLabels && (isP || isSel || isSpecial)
          ? `<text x="${(px + rad + 6).toFixed(1)}" y="${(py + 3.5).toFixed(1)}" fill="${r.isCustom ? '#fde047' : isP ? '#e6edf7' : '#94a3b8'}" font-size="10.5" font-weight="${r.isCustom ? 700 : 400}" font-family="ui-monospace, monospace" pointer-events="none">${escHtml(r.shortName)}</text>`
          : '';

      parts.push(
        `<g class="pf-point" data-id="${escHtml(r.id)}" style="cursor:pointer">${halo}${inner}${labelHtml}</g>`
      );
    }

    svg.innerHTML = parts.join('');

    const byId = new Map(visible.map((r) => [r.id, r]));
    svg.querySelectorAll('.pf-point').forEach((g) => {
      g.addEventListener('mouseenter', (ev) => {
        const r = byId.get(g.dataset.id);
        if (!r) return;
        const isP = paretoIds.has(r.id);
        const doms = dominatedBy.get(r.id) || [];
        tooltip.innerHTML = `
          <div class="tt-title">${escHtml(r.name)}</div>
          <div class="tt-meta">${escHtml(r.strategy)} &middot; ${escHtml(r.encoding)} &middot; ${isP ? '<span class="tt-pareto">Pareto-optimal</span>' : `Dominated by ${doms.length}`}</div>
          <div class="tt-grid">
            <span>Ratio:</span><strong>${r.compression_ratio.toFixed(2)}× (${r.bits_per_byte.toFixed(2)} b/B)</strong>
            <span>Output:</span><strong>${fmtBytes(r.encoded_bytes)} / ${fmtBytes(r.raw_bytes)}</strong>
            <span>Encode:</span><strong>${fmtNum(r.encode_mb_s, 2)} MB/s (${r.encode_ms.toFixed(2)} ms)</strong>
            <span>Decode:</span><strong>${fmtNum(r.decode_mb_s, 2)} MB/s (${r.decode_ms.toFixed(2)} ms)</strong>
            <span>.ecdc Size:</span><strong>${fmtBytes(r.codec_bytes)}</strong>
          </div>
        `;
        tooltip.hidden = false;
        this._positionTooltip(ev, wrap, tooltip);
      });
      g.addEventListener('mousemove', (ev) => this._positionTooltip(ev, wrap, tooltip));
      g.addEventListener('mouseleave', () => {
        tooltip.hidden = true;
      });
      g.addEventListener('click', () => {
        this.selectedId = g.dataset.id;
        this.render();
      });
    });
  }

  _positionTooltip(ev, wrap, tooltip) {
    const rect = wrap.getBoundingClientRect();
    const x = ev.clientX - rect.left + 14;
    const y = ev.clientY - rect.top + 14;
    const maxX = Math.max(10, rect.width - tooltip.offsetWidth - 12);
    const maxY = Math.max(10, rect.height - tooltip.offsetHeight - 12);
    tooltip.style.left = `${Math.min(x, maxX)}px`;
    tooltip.style.top = `${Math.min(y, maxY)}px`;
  }

  _renderDetailBar(rows, paretoIds, dominatedBy) {
    const bar = this._q('#ap-detail-bar');
    const r = rows.find((x) => x.id === this.selectedId);
    if (!r) {
      bar.hidden = true;
      return;
    }
    const isP = paretoIds.has(r.id);
    const doms = dominatedBy.get(r.id) || [];
    bar.hidden = false;
    bar.innerHTML = `
      <div>
        <strong>${escHtml(r.name)}</strong>
        <span class="pill ${isP ? 'pill-green' : 'pill-muted'}">${
          isP
            ? 'Pareto-optimal'
            : `Dominated by ${doms
                .slice(0, 2)
                .map((d) => d.shortName)
                .join(', ')}`
        }</span>
        <span class="muted"> &middot; ${r.compression_ratio.toFixed(2)}× &middot; ${fmtNum(r.encode_mb_s, 2)} MB/s enc &middot; ${fmtNum(r.decode_mb_s, 2)} MB/s dec &middot; ${fmtBytes(r.codec_bytes)} model</span>
      </div>
      <button class="btn small primary" id="ap-detail-hist">Inspect Token Histogram &rarr;</button>
    `;
    bar.querySelector('#ap-detail-hist').addEventListener('click', () => {
      if (this.onInspectHistogram) this.onInspectHistogram([r.id]);
    });
  }

  _renderTable(rows, paretoIds) {
    this._q('#ap-table-count').textContent = `${rows.length} codec${rows.length === 1 ? '' : 's'}`;
    const tbody = this._q('#ap-tbody');
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="11" class="muted" style="text-align:center;padding:18px">No results yet.</td></tr>`;
      return;
    }

    const sorted = [...rows].sort((a, b) => {
      const av = a[this.sortCol];
      const bv = b[this.sortCol];
      if (typeof av === 'string' && typeof bv === 'string') {
        return av.localeCompare(bv) * this.sortDir;
      }
      return ((av ?? 0) - (bv ?? 0)) * this.sortDir;
    });

    tbody.innerHTML = sorted
      .map((r) => {
        const isP = paretoIds.has(r.id);
        const isSel = r.id === this.selectedId;
        return `
          <tr class="${isSel ? 'selected' : ''}" data-id="${escHtml(r.id)}">
            <td><strong>${escHtml(r.shortName)}</strong>${r.note ? ` <span class="muted">(${escHtml(r.note)})</span>` : ''}</td>
            <td>${escHtml(r.strategy)}</td>
            <td>${escHtml(r.encoding)}</td>
            <td class="num"><strong>${r.compression_ratio.toFixed(2)}×</strong></td>
            <td class="num">${r.bits_per_byte.toFixed(3)}</td>
            <td class="num">${fmtBytes(r.encoded_bytes)}</td>
            <td class="num">${fmtNum(r.encode_mb_s, 2)}</td>
            <td class="num">${fmtNum(r.decode_mb_s, 2)}</td>
            <td class="num">${fmtBytes(r.codec_bytes)}</td>
            <td>${isP ? '<span class="pill pill-green">Pareto</span>' : '<span class="pill pill-muted">Dominated</span>'}</td>
            <td><button class="btn small ap-row-hist" data-id="${escHtml(r.id)}">Histogram</button></td>
          </tr>
        `;
      })
      .join('');

    tbody.querySelectorAll('tr[data-id]').forEach((tr) => {
      tr.addEventListener('click', (e) => {
        if (e.target.closest('.ap-row-hist')) return;
        this.selectedId = tr.dataset.id;
        this.render();
      });
    });
    tbody.querySelectorAll('.ap-row-hist').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (this.onInspectHistogram) this.onInspectHistogram([btn.dataset.id]);
      });
    });
  }
}
