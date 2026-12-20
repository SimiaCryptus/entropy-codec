// Article-level WASM Surprisal Heatmap tab for the unified Wikipedia Studio.
// Shades each character/byte of an article by its exact bit surprisal under the
// Active Custom Codec, the Article's Tree Leaf Codec, or the Archive Codec.

import { escHtml, fmtBytes } from './codec-library.js';

const CHUNK_BYTES = 4096;
const textDecoder = new TextDecoder('utf-8');

function surprisalColor(bits) {
  if (bits <= 1.5) return 'rgba(52, 211, 153, 0.28)';
  if (bits <= 3.0) return 'rgba(56, 189, 248, 0.26)';
  if (bits <= 5.0) return 'rgba(251, 191, 36, 0.30)';
  if (bits <= 7.5) return 'rgba(249, 115, 22, 0.38)';
  return 'rgba(248, 113, 113, 0.48)';
}

export class ArticleSurprisalController {
  constructor({ rootEl, wasm, codecStore, getTreeStore, getArchiveSource, loadArchiveCodec }) {
    this.root = rootEl;
    this.wasm = wasm;
    this.codecStore = codecStore;
    this.getTreeStore = getTreeStore;
    this.getArchiveSource = getArchiveSource;
    this.loadArchiveCodec = loadArchiveCodec;

    this.article = null; // { key, title, bytes, leafId, archiveCodecPath, archiveCodecId }
    this.codecChoice = 'auto'; // 'auto' | 'active' | 'leaf' | 'archive'
    this.chunkIndex = 0;
    this.runToken = 0;

    this._renderShell();
    this._bindEvents();
  }

  _renderShell() {
    this.root.innerHTML = `
      <div class="surprisal-toolbar">
        <div class="surprisal-ctl-group">
          <label class="ctl-label-inline">
            Codec
            <select id="as-codec-select" class="select">
              <option value="auto">Auto (Active &rarr; Leaf &rarr; Archive)</option>
              <option value="active">Active Studio Codec</option>
              <option value="leaf">Article's Tree Leaf Codec</option>
              <option value="archive">Archive Codec</option>
            </select>
          </label>
          <button type="button" class="btn small primary" id="as-run-btn">Analyze</button>
        </div>
        <div class="surprisal-ctl-group">
          <button type="button" class="btn small" id="as-prev-chunk" disabled>&larr; Prev 4 KiB</button>
          <span id="as-chunk-label" class="muted" style="font-size:0.82rem">Chunk 1 / 1</span>
          <button type="button" class="btn small" id="as-next-chunk" disabled>Next 4 KiB &rarr;</button>
        </div>
      </div>
      <div id="as-status" class="muted" style="font-size:0.84rem;margin:8px 0">Select an article to inspect per-symbol surprisal.</div>
      <div id="as-metrics" class="metrics-grid"></div>
      <div class="surprisal-legend">
        <span>Surprisal (bits/symbol):</span>
        <span class="leg-chip" style="background:${surprisalColor(1.0)}">&le; 1.5</span>
        <span class="leg-chip" style="background:${surprisalColor(2.5)}">1.5 – 3.0</span>
        <span class="leg-chip" style="background:${surprisalColor(4.5)}">3.0 – 5.0</span>
        <span class="leg-chip" style="background:${surprisalColor(6.5)}">5.0 – 7.5</span>
        <span class="leg-chip" style="background:${surprisalColor(9.0)}">&gt; 7.5</span>
      </div>
      <div id="as-heatmap" class="heatmap" style="margin-top:10px">—</div>
    `;
  }

  _bindEvents() {
    this.root.querySelector('#as-codec-select')?.addEventListener('change', (e) => {
      this.codecChoice = e.target.value;
      this.analyze();
    });
    this.root.querySelector('#as-run-btn')?.addEventListener('click', () => this.analyze());
    this.root.querySelector('#as-prev-chunk')?.addEventListener('click', () => {
      if (this.chunkIndex > 0) {
        this.chunkIndex--;
        this.analyze();
      }
    });
    this.root.querySelector('#as-next-chunk')?.addEventListener('click', () => {
      const total = this._totalChunks();
      if (this.chunkIndex + 1 < total) {
        this.chunkIndex++;
        this.analyze();
      }
    });
  }

  _totalChunks() {
    if (!this.article?.bytes?.length) return 1;
    return Math.max(1, Math.ceil(this.article.bytes.length / CHUNK_BYTES));
  }

  setArticle(articleData) {
    this.article = articleData;
    this.chunkIndex = 0;
  }

  async _resolveCodec() {
    const active = this.codecStore?.getActive();
    const tree = this.getTreeStore?.();
    const leafId = this.article?.leafId;
    const hasLeaf = tree && leafId != null && leafId >= 0 && tree.hasNodeModel(leafId);
    const hasArchive = !!this.article?.archiveCodecPath;

    const tryActive = async () => (active ? { handle: active.handle, label: active.name } : null);
    const tryLeaf = async () => {
      if (!hasLeaf) return null;
      const entry = await this.codecStore.loadTreeNodeCodec(tree, leafId);
      return { handle: entry.handle, label: `Tree Leaf ${entry.name}` };
    };
    const tryArchive = async () => {
      if (!hasArchive || !this.loadArchiveCodec) return null;
      const entry = await this.loadArchiveCodec(this.article.archiveCodecPath);
      return entry
        ? { handle: entry.handle, label: `Archive (${this.article.archiveCodecId || 'codec'})` }
        : null;
    };

    if (this.codecChoice === 'active')
      return (await tryActive()) || Promise.reject(new Error('No active codec loaded in Studio.'));
    if (this.codecChoice === 'leaf')
      return (
        (await tryLeaf()) ||
        Promise.reject(new Error('No precompiled tree leaf codec available for this article.'))
      );
    if (this.codecChoice === 'archive')
      return (
        (await tryArchive()) ||
        Promise.reject(new Error('No archive codec available for this article.'))
      );

    return (await tryActive()) || (await tryLeaf()) || (await tryArchive());
  }

  async analyze() {
    const token = ++this.runToken;
    const statusEl = this.root.querySelector('#as-status');
    const metricsEl = this.root.querySelector('#as-metrics');
    const heatmapEl = this.root.querySelector('#as-heatmap');
    const prevBtn = this.root.querySelector('#as-prev-chunk');
    const nextBtn = this.root.querySelector('#as-next-chunk');
    const chunkLbl = this.root.querySelector('#as-chunk-label');

    if (!this.article?.bytes?.length) {
      statusEl.textContent = 'No article loaded.';
      metricsEl.innerHTML = '';
      heatmapEl.textContent = '—';
      return;
    }

    const totalChunks = this._totalChunks();
    this.chunkIndex = Math.max(0, Math.min(totalChunks - 1, this.chunkIndex));
    prevBtn.disabled = this.chunkIndex <= 0;
    nextBtn.disabled = this.chunkIndex + 1 >= totalChunks;

    const start = this.chunkIndex * CHUNK_BYTES;
    const end = Math.min(this.article.bytes.length, start + CHUNK_BYTES);
    chunkLbl.textContent = `Chunk ${this.chunkIndex + 1} / ${totalChunks} (${fmtBytes(start)}–${fmtBytes(end)} of ${fmtBytes(this.article.bytes.length)})`;

    statusEl.textContent = 'Computing per-symbol surprisal in WebAssembly…';
    try {
      const resolved = await this._resolveCodec();
      if (token !== this.runToken) return;
      if (!resolved) {
        statusEl.textContent =
          'No codec available yet. Train a custom codec in Codec Lab, load a tree node codec, or open an archive.';
        metricsEl.innerHTML = '';
        heatmapEl.textContent = '—';
        return;
      }

      const slice = this.article.bytes.subarray(start, end);
      const t0 = performance.now();
      const res = await this.wasm.analyze(resolved.handle, slice);
      if (token !== this.runToken) return;
      const dt = performance.now() - t0;

      statusEl.innerHTML = `Analyzed <strong>${fmtBytes(slice.length)}</strong> using <strong>${escHtml(resolved.label)}</strong> in ${dt.toFixed(1)} ms.`;

      const ratio =
        res.compression_ratio ?? (res.bits_per_symbol > 0 ? 8 / res.bits_per_symbol : 0);
      const cards = [
        [
          'Empirical Entropy (H0)',
          `${(res.empirical_h0 ?? res.empirical_entropy ?? 0).toFixed(3)} b/sym`,
        ],
        ['Mean Bits / Symbol', `${(res.bits_per_symbol ?? 0).toFixed(3)} b/sym`],
        ['Redundancy', `${(res.redundancy_bits ?? res.coding_redundancy ?? 0).toFixed(3)} b/sym`],
        ['Chunk Ratio', `${ratio.toFixed(2)}×`],
        ['Total Bits', `${Math.round(res.total_bits ?? 0).toLocaleString()} bits`],
      ];
      metricsEl.innerHTML = cards
        .map(
          ([k, v]) =>
            `<div class="metric"><div class="k">${escHtml(k)}</div><div class="v">${escHtml(v)}</div></div>`
        )
        .join('');

      const trace = res.surprisal || res.surprisal_trace || [];
      if (!trace.length) {
        heatmapEl.textContent = textDecoder.decode(slice);
        return;
      }

      const parts = [];
      for (let i = 0; i < trace.length; i++) {
        const t = trace[i];
        const bits = t.b ?? t.bits ?? t.bit_len ?? 0;
        const symCode = t.s ?? t.symbol;
        const rawSym =
          t.t ??
          t.token ??
          t.text ??
          t.symbol_text ??
          (symCode != null ? String.fromCharCode(symCode) : '');
        const display = rawSym === '\n' ? '↵\n' : rawSym === '\t' ? '→   ' : rawSym;
        const title = `pos ${start + (t.i ?? i)} | state ${t.st ?? t.state ?? 0} | ${bits.toFixed(2)} bits`;
        parts.push(
          `<span class="hm-tok" style="background:${surprisalColor(bits)}" title="${escHtml(title)}">${escHtml(display)}</span>`
        );
      }
      heatmapEl.innerHTML = parts.join('');
    } catch (err) {
      if (token !== this.runToken) return;
      statusEl.textContent = `Surprisal analysis unavailable: ${err.message}`;
      metricsEl.innerHTML = '';
      heatmapEl.textContent = '—';
    }
  }
}
