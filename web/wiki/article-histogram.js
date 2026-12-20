// Live in-browser Token Weight (Bit-Length) Histogram comparison tab
// for encoding the currently open Wikipedia article across multiple codecs via ecdc.wasm.

import { HISTOGRAM_PRESETS, SERIES_PALETTE, escHtml, fmtBytes } from './codec-library.js';

function yieldToBrowser() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function computePercentile(bins, totalTokens, q) {
  if (!totalTokens || !bins.length) return 0;
  const target = totalTokens * q;
  let acc = 0;
  for (const b of bins) {
    acc += b.count;
    if (acc >= target) return b.bits;
  }
  return bins[bins.length - 1].bits;
}

export class ArticleHistogramController {
  constructor({
    rootEl,
    library,
    wasm,
    getParetoTopIds,
    getCustomCodec,
    getArchiveCodecs,
    loadArchiveCodec,
  }) {
    this.root = rootEl;
    this.library = library;
    this.wasm = wasm;
    this.getParetoTopIds = getParetoTopIds;
    this.getCustomCodec = getCustomCodec || (() => null);
    this.getArchiveCodecs = getArchiveCodecs || (() => []);
    this.loadArchiveCodec = loadArchiveCodec || (async () => null);

    this.article = null; // { key, title, bytes, archiveCodec? }
    this.selectedIds = []; // array of codec ids (or '__archive__:<id>')
    this.results = new Map(); // id -> { id, name, shortName, encoding, strategy, hist, svg?, elapsedMs, rawBytes, color }
    this.cache = new Map(); // `${articleKey}|${sampleCap}|${codecId}` -> result
    this.runToken = 0;
    this.running = false;
    this.soloId = null;

    this.state = {
      preset: 'english-strategies',
      mode: 'overlay-pct', // 'overlay-pct' | 'overlay-count' | 'grouped' | 'cards'
      yScale: 'linear', // 'linear' | 'log'
      sampleCap: 0,
      includeArchive: true,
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
            Preset
            <select id="ah-preset">
              <option value="english-strategies" selected>English Strategies (Huffman / GW / Arith / Range)</option>
              <option value="english-orders">English Context Orders (o0 &rarr; o6)</option>
              <option value="tokenizers">Tokenizers (Bytes vs BPE vs Words)</option>
              <option value="cross-domain">Cross-Domain (En / Fr / De / HTML / JS / DNA)</option>
              <option value="custom">Custom Selection</option>
            </select>
          </label>
          <label class="ctl-label">
            View Mode
            <select id="ah-mode">
              <option value="overlay-pct" selected>Overlay (% of tokens)</option>
              <option value="overlay-count">Overlay (Token count)</option>
              <option value="grouped">Grouped Bars (%)</option>
              <option value="cards">Individual WASM SVG Cards</option>
            </select>
          </label>
          <label class="ctl-label">
            Sample Cap
            <select id="ah-sample-cap">
              <option value="0" selected>Full article</option>
              <option value="16384">First 16 KB</option>
              <option value="4096">First 4 KB</option>
            </select>
          </label>
          <label class="ctl-label">
            Add Codec
            <select id="ah-add-codec">
              <option value="">+ Add from library&hellip;</option>
            </select>
          </label>
        </div>

        <div class="toolbar-group toolbar-actions">
          <label class="ctl-check"><input type="checkbox" id="ah-y-log" /> Y Log</label>
          <label class="ctl-check"><input type="checkbox" id="ah-include-archive" checked /> Archive &amp; Custom</label>
          <button class="btn small" id="ah-use-pareto" title="Load Pareto-optimal codecs from Pareto tab">Use Top Pareto</button>
          <button class="btn primary small" id="ah-run-btn">Compute</button>
        </div>
      </div>

      <div id="ah-chips" class="codec-chips"></div>

      <div id="ah-progress" class="analysis-progress" hidden>
        <div class="analysis-progress-row">
          <span id="ah-progress-text">Computing histograms&hellip;</span>
          <span id="ah-progress-pct" class="muted">0%</span>
        </div>
        <div class="progress-bar"><div id="ah-progress-fill" class="progress-fill-bar"></div></div>
      </div>

      <div id="ah-chart-card" class="chart-card">
        <div class="chart-card-head">
          <div>
            <h3 id="ah-chart-title">Token Weight (Bit-Length) Histogram</h3>
            <div id="ah-chart-sub" class="muted">Distribution of encoded token bit lengths via ecdc.wasm</div>
          </div>
          <div id="ah-legend" class="chart-legend"></div>
        </div>
        <div id="ah-chart-wrap" class="svg-chart-wrap">
          <svg id="ah-svg" class="analysis-svg" role="img" aria-label="Token weight histogram"></svg>
          <div id="ah-tooltip" class="chart-tooltip" hidden></div>
        </div>
        <div class="chart-foot muted">
          X-axis = encoded token weight (bits/token; dashed vertical lines show mean bits/token) &middot; Click a legend chip to solo/highlight
        </div>
      </div>

      <div id="ah-cards-grid" class="hist-cards-grid" hidden></div>

      <div class="table-card">
        <div class="table-card-head">
          <h3>Token Weight Distribution Summary</h3>
          <span id="ah-table-count" class="muted">0 codecs</span>
        </div>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Codec</th>
                <th>Encoding</th>
                <th class="num">Tokens</th>
                <th class="num">Mean b/tok</th>
                <th class="num">Eff. b/Byte</th>
                <th class="num">Median</th>
                <th class="num">P95</th>
                <th class="num">Min–Max</th>
                <th class="num">Total Bits</th>
                <th class="num">Time (ms)</th>
              </tr>
            </thead>
            <tbody id="ah-tbody"></tbody>
          </table>
        </div>
      </div>
    `;
  }

  _bindEvents() {
    this._q('#ah-preset').addEventListener('change', async (e) => {
      this.state.preset = e.target.value;
      if (this.state.preset !== 'custom') {
        await this._applyPreset(this.state.preset);
        this.compute();
      }
    });
    this._q('#ah-mode').addEventListener('change', (e) => {
      this.state.mode = e.target.value;
      if (this.state.mode === 'cards') {
        this._ensureSvgsAndRender();
      } else {
        this.render();
      }
    });
    this._q('#ah-sample-cap').addEventListener('change', (e) => {
      this.state.sampleCap = Number(e.target.value);
      this.compute();
    });
    this._q('#ah-y-log').addEventListener('change', (e) => {
      this.state.yScale = e.target.checked ? 'log' : 'linear';
      this.render();
    });
    this._q('#ah-include-archive').addEventListener('change', (e) => {
      this.state.includeArchive = e.target.checked;
      this._syncArchiveInSelection();
      this.compute();
    });
    this._q('#ah-add-codec').addEventListener('change', (e) => {
      const id = e.target.value;
      e.target.value = '';
      if (!id) return;
      if (!this.selectedIds.includes(id)) {
        this.selectedIds.push(id);
        this.state.preset = 'custom';
        this._q('#ah-preset').value = 'custom';
        this._renderChips();
        this.compute();
      }
    });
    this._q('#ah-use-pareto').addEventListener('click', () => {
      const topIds = this.getParetoTopIds ? this.getParetoTopIds(5) : [];
      if (!topIds.length) return;
      this.selectCodecIds(topIds);
    });
    this._q('#ah-run-btn').addEventListener('click', () => this.compute({ force: true }));

    window.addEventListener('resize', () => {
      if (!this.root.hidden && this.results.size) this.render();
    });
  }

  async _populateAddDropdown() {
    const sel = this._q('#ah-add-codec');
    try {
      await this.library.ensureCatalog();
    } catch {
      // still populate custom/archive codecs
    }

    // Rebuild cleanly so newly trained custom codec & archive codecs always appear
    sel.innerHTML = `<option value="">+ Add from library / archive…</option>`;

    const specialGroup = document.createElement('optgroup');
    specialGroup.label = 'Custom & Archive Codecs';
    let specialCount = 0;

    const custom = this.getCustomCodec();
    if (custom?.handle) {
      const opt = document.createElement('option');
      opt.value = `__custom__:${custom.id}`;
      opt.textContent = `★ Custom: ${custom.name} (v${custom.generation}, ${custom.strategy})`;
      specialGroup.appendChild(opt);
      specialCount++;
    }

    const seenArch = new Set();
    if (this.article?.archiveCodec?.id) {
      seenArch.add(this.article.archiveCodec.id);
      const opt = document.createElement('option');
      opt.value = `__archive__:${this.article.archiveCodec.id}`;
      opt.textContent = `◆ Archive: ${this.article.archiveCodec.id}`;
      specialGroup.appendChild(opt);
      specialCount++;
    }
    for (const ac of this.getArchiveCodecs() || []) {
      if (!ac?.id || seenArch.has(ac.id)) continue;
      seenArch.add(ac.id);
      const opt = document.createElement('option');
      opt.value = `__archive__:${ac.id}`;
      opt.textContent = `◆ Archive: ${ac.id}`;
      specialGroup.appendChild(opt);
      specialCount++;
    }
    if (specialCount > 0) sel.appendChild(specialGroup);

    const grouped = new Map();
    for (const c of this.library.codecs) {
      const cat = this.library.catalog?.categories?.[c.category] || c.category || 'Other';
      if (!grouped.has(cat)) grouped.set(cat, []);
      grouped.get(cat).push(c);
    }
    for (const [cat, items] of grouped.entries()) {
      const og = document.createElement('optgroup');
      og.label = cat;
      for (const c of items) {
        const opt = document.createElement('option');
        opt.value = c.id;
        opt.textContent = `${c.id} (${c.strategy}, ${c.encoding || 'bytes'})`;
        og.appendChild(opt);
      }
      sel.appendChild(og);
    }
  }

  invalidateCustom() {
    for (const k of [...this.cache.keys()]) {
      if (k.includes('|__custom__:')) this.cache.delete(k);
    }
    this._syncArchiveInSelection();
    this._populateAddDropdown();
    this._renderChips();
    if (!this.root.hidden && this.article) {
      this.compute({ force: false });
    }
  }

  async _applyPreset(presetKey) {
    try {
      await this.library.ensureCatalog();
    } catch {
      return;
    }
    const ids = this.library.resolveHistogramPresetIds(presetKey);
    this.selectedIds = [...ids];
    this._syncArchiveInSelection();
    this._renderChips();
  }

  _syncArchiveInSelection() {
    this.selectedIds = this.selectedIds.filter(
      (id) => !id.startsWith('__archive__:') && !id.startsWith('__custom__:')
    );
    if (this.state.includeArchive) {
      const extras = [];
      const custom = this.getCustomCodec();
      if (custom?.handle) {
        extras.push(`__custom__:${custom.id}`);
      }
      const seen = new Set();
      if (this.article?.archiveCodec?.id) {
        seen.add(this.article.archiveCodec.id);
        extras.push(`__archive__:${this.article.archiveCodec.id}`);
      }
      for (const ac of (this.getArchiveCodecs() || []).slice(0, 2)) {
        if (ac?.id && !seen.has(ac.id)) {
          seen.add(ac.id);
          extras.push(`__archive__:${ac.id}`);
        }
      }
      this.selectedIds.unshift(...extras);
    }
  }

  selectCodecIds(ids) {
    this.selectedIds = [...new Set(ids)];
    this.state.preset = 'custom';
    this._q('#ah-preset').value = 'custom';
    this.soloId = null;
    this._renderChips();
    this.compute();
  }

  setArticle(articleContext) {
    this.runToken++;
    this.running = false;
    this.article = articleContext;
    this.results.clear();
    this.soloId = null;
    this._syncArchiveInSelection();
    this._renderChips();
    this.render();
  }

  async onShow() {
    if (!this.article) return;
    await this._populateAddDropdown();
    const hasLibraryCodec = this.selectedIds.some(
      (id) => !id.startsWith('__archive__:') && !id.startsWith('__custom__:')
    );
    if (!this.selectedIds.length || (!hasLibraryCodec && this.state.preset !== 'custom')) {
      await this._applyPreset(
        this.state.preset === 'custom' ? 'english-strategies' : this.state.preset
      );
    } else {
      this._syncArchiveInSelection();
      this._renderChips();
    }
    this.compute();
  }

  _colorForIndex(idx) {
    return SERIES_PALETTE[idx % SERIES_PALETTE.length];
  }

  _renderChips() {
    const el = this._q('#ah-chips');
    el.innerHTML = this.selectedIds
      .map((id, idx) => {
        const col = this._colorForIndex(idx);
        const label = id.startsWith('__custom__:')
          ? `★ ${this.getCustomCodec()?.name || 'Custom'}`
          : id.startsWith('__archive__:')
            ? `◆ Archive (${id.slice('__archive__:'.length)})`
            : id.replace(/^markov-/, '').replace(/^neural-/, 'nn-');
        return `<span class="codec-chip" style="border-color:${col}66">
          <span class="legend-dot" style="background:${col}"></span>
          <span>${escHtml(label)}</span>
          <button type="button" class="chip-rm" data-id="${escHtml(id)}" title="Remove">&times;</button>
        </span>`;
      })
      .join('');

    el.querySelectorAll('.chip-rm').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.id;
        this.selectedIds = this.selectedIds.filter((x) => x !== id);
        if (this.soloId === id) this.soloId = null;
        this.results.delete(id);
        this.state.preset = 'custom';
        this._q('#ah-preset').value = 'custom';
        this._renderChips();
        this.render();
      });
    });
  }

  async compute({ force = false } = {}) {
    if (!this.article || !this.article.bytes?.length) return;
    const token = ++this.runToken;
    this.running = true;

    const progBox = this._q('#ah-progress');
    const progText = this._q('#ah-progress-text');
    const progPct = this._q('#ah-progress-pct');
    const progFill = this._q('#ah-progress-fill');

    try {
      await this.library.ensureCatalog();
    } catch (err) {
      if (token !== this.runToken) return;
      progBox.hidden = false;
      progText.textContent = `Could not load codec library: ${err.message}`;
      this.running = false;
      return;
    }
    if (token !== this.runToken) return;

    await this._populateAddDropdown();
    if (!this.selectedIds.length) {
      await this._applyPreset('english-strategies');
    }

    const cap = this.state.sampleCap;
    const fullBytes = this.article.bytes;
    const sampleBytes = cap > 0 && fullBytes.length > cap ? fullBytes.subarray(0, cap) : fullBytes;

    // Remove unselected entries from active results map
    const activeSet = new Set(this.selectedIds);
    for (const key of [...this.results.keys()]) {
      if (!activeSet.has(key)) this.results.delete(key);
    }

    const total = this.selectedIds.length;
    progBox.hidden = false;

    for (let i = 0; i < total; i++) {
      if (token !== this.runToken) return;
      const id = this.selectedIds[i];
      const color = this._colorForIndex(i);
      const cacheKey = `${this.article.key}|${cap}|${id}`;

      if (!force && this.cache.has(cacheKey)) {
        const cached = { ...this.cache.get(cacheKey), color };
        this.results.set(id, cached);
        this.render();
        continue;
      }

      const pct = Math.round((i / Math.max(1, total)) * 100);
      progText.textContent = `Encoding histogram ${i + 1}/${total}: ${id}…`;
      progPct.textContent = `${pct}%`;
      progFill.style.width = `${Math.max(4, pct)}%`;
      await yieldToBrowser();
      if (token !== this.runToken) return;

      try {
        let handle;
        let name;
        let shortName;
        let encoding;
        let strategy;
        let targetBytes = sampleBytes;

        if (id.startsWith('__custom__:')) {
          const c = this.getCustomCodec();
          if (!c?.handle) continue;
          handle = c.handle;
          name = `Custom: ${c.name} (v${c.generation})`;
          shortName = `★ ${c.name}`;
          encoding = c.encoding || 'bytes';
          strategy = c.strategy || 'custom';
        } else if (id.startsWith('__archive__:')) {
          const archId = id.slice('__archive__:'.length);
          let ac = this.article.archiveCodec?.id === archId ? this.article.archiveCodec : null;
          if (!ac?.handle) {
            const match = (this.getArchiveCodecs() || []).find((x) => x.id === archId);
            if (!match) continue;
            const loaded = await this.loadArchiveCodec(match.path);
            if (!loaded || token !== this.runToken) continue;
            ac = { id: archId, handle: loaded.handle, info: loaded.info };
          }
          handle = ac.handle;
          name = `Archive Codec (${ac.id})`;
          shortName = `◆ ${ac.id}`;
          encoding = ac.info?.alphabet || 'bytes';
          strategy = ac.info?.strategy || 'archive';
        } else {
          const meta = this.library.byId.get(id);
          if (!meta) continue;
          if (meta.strategy === 'neural' && cap === 0 && sampleBytes.length > 4096) {
            targetBytes = sampleBytes.subarray(0, 4096);
          }
          const loaded = await this.library.loadCodec(meta);
          if (token !== this.runToken) return;
          handle = loaded.handle;
          name = meta.name || meta.id;
          shortName = meta.id.replace(/^markov-/, '').replace(/^neural-/, 'nn-');
          encoding = meta.encoding || loaded.info?.alphabet || 'bytes';
          strategy = meta.strategy || loaded.info?.strategy || 'unknown';
        }

        const { content, elapsedMs } = await this.wasm.encodeHistogram(handle, targetBytes, 'json');
        if (token !== this.runToken) return;
        const hist = JSON.parse(content);
        let svg = null;
        if (this.state.mode === 'cards') {
          const svgRes = await this.wasm.encodeHistogram(handle, targetBytes, 'svg');
          svg = svgRes.content;
        }

        const entry = {
          id,
          name,
          shortName,
          encoding,
          strategy,
          hist,
          svg,
          elapsedMs,
          rawBytes: targetBytes.length,
          color,
        };
        this.cache.set(cacheKey, entry);
        this.results.set(id, entry);
        this.render();
      } catch (err) {
        console.warn(`Histogram skipped ${id}:`, err);
      }
    }

    if (token !== this.runToken) return;
    this.running = false;
    progFill.style.width = '100%';
    progPct.textContent = '100%';
    progText.textContent = `Computed ${this.results.size} token weight histograms.`;
    setTimeout(() => {
      if (token === this.runToken && !this.running) progBox.hidden = true;
    }, 900);
    this.render();
  }

  async _ensureSvgsAndRender() {
    if (!this.article) return;
    const cap = this.state.sampleCap;
    const fullBytes = this.article.bytes;
    const sampleBytes = cap > 0 && fullBytes.length > cap ? fullBytes.subarray(0, cap) : fullBytes;

    for (const id of this.selectedIds) {
      const r = this.results.get(id);
      if (!r || r.svg) continue;
      try {
        let handle = null;
        let targetBytes = sampleBytes;
        if (id.startsWith('__custom__:')) {
          handle = this.getCustomCodec()?.handle;
        } else if (id.startsWith('__archive__:')) {
          const archId = id.slice('__archive__:'.length);
          if (this.article.archiveCodec?.id === archId) {
            handle = this.article.archiveCodec.handle;
          } else {
            const match = (this.getArchiveCodecs() || []).find((x) => x.id === archId);
            if (match) {
              const loaded = await this.loadArchiveCodec(match.path);
              handle = loaded?.handle;
            }
          }
        } else {
          const meta = this.library.byId.get(id);
          if (!meta) continue;
          if (meta.strategy === 'neural' && cap === 0 && sampleBytes.length > 4096) {
            targetBytes = sampleBytes.subarray(0, 4096);
          }
          const loaded = await this.library.loadCodec(meta);
          handle = loaded.handle;
        }
        if (handle) {
          const res = await this.wasm.encodeHistogram(handle, targetBytes, 'svg');
          r.svg = res.content;
        }
      } catch (err) {
        console.warn(`SVG histogram failed for ${id}:`, err);
      }
    }
    this.render();
  }

  render() {
    const ordered = this.selectedIds.map((id) => this.results.get(id)).filter(Boolean);

    const isCards = this.state.mode === 'cards';
    this._q('#ah-chart-card').hidden = isCards;
    this._q('#ah-cards-grid').hidden = !isCards;

    if (isCards) {
      this._renderCards(ordered);
    } else {
      this._renderComparisonSvg(ordered);
    }
    this._renderSummaryTable(ordered);
  }

  _renderCards(series) {
    const grid = this._q('#ah-cards-grid');
    if (!series.length) {
      grid.innerHTML = `<div class="muted" style="padding:18px">Select codecs and click Compute to render individual WASM SVG histograms.</div>`;
      return;
    }
    grid.innerHTML = series
      .map(
        (s) => `
        <div class="hist-card">
          <div class="hist-card-head">
            <span class="legend-dot" style="background:${s.color}"></span>
            <strong>${escHtml(s.name)}</strong>
            <span class="muted">${s.hist.mean_bits.toFixed(2)} b/tok &middot; ${s.hist.total_tokens.toLocaleString()} tokens</span>
          </div>
          <div class="hist-card-svg">${s.svg || '<span class="muted">Rendering SVG…</span>'}</div>
        </div>`
      )
      .join('');
  }

  _renderComparisonSvg(series) {
    const svg = this._q('#ah-svg');
    const wrap = this._q('#ah-chart-wrap');
    const tooltip = this._q('#ah-tooltip');
    const W = Math.max(620, wrap.clientWidth || 880);
    const H = 400;
    const pad = { top: 26, right: 26, bottom: 48, left: 68 };

    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

    const useCount = this.state.mode === 'overlay-count';
    const useGrouped = this.state.mode === 'grouped';
    const useLog = this.state.yScale === 'log';

    this._q('#ah-chart-title').textContent = this.article
      ? `${this.article.title} — Token Weight Histogram`
      : 'Token Weight Histogram';
    this._q('#ah-chart-sub').textContent = series.length
      ? `${series.length} codec${series.length === 1 ? '' : 's'} · ${useCount ? 'Raw token count' : '% of encoded tokens'} per bit-length bin`
      : this.running
        ? 'Computing histograms via ecdc.wasm…'
        : 'Select codecs to inspect their token weight distribution.';

    // Legend
    const legEl = this._q('#ah-legend');
    legEl.innerHTML = series
      .map(
        (s) =>
          `<span class="legend-chip clickable${this.soloId && this.soloId !== s.id ? ' dimmed' : ''}" data-id="${escHtml(s.id)}">
            <span class="legend-dot" style="background:${s.color}"></span>
            ${escHtml(s.shortName)} <span class="muted">(${s.hist.mean_bits.toFixed(2)}b)</span>
          </span>`
      )
      .join('');
    legEl.querySelectorAll('.legend-chip[data-id]').forEach((chip) => {
      chip.addEventListener('click', () => {
        const id = chip.dataset.id;
        this.soloId = this.soloId === id ? null : id;
        this.render();
      });
    });

    if (!series.length) {
      svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#8b9bb4" font-size="14">${
        this.running ? 'Computing token histograms…' : 'No histogram data yet.'
      }</text>`;
      return;
    }

    // Build unified bit-length domain [minBit .. maxBit]
    let minBit = Infinity;
    let maxBit = 0;
    const binMaps = series.map((s) => {
      const m = new Map();
      for (const b of s.hist.bins || []) {
        if (b.bits < minBit) minBit = b.bits;
        if (b.bits > maxBit) maxBit = b.bits;
        m.set(b.bits, b);
      }
      return m;
    });
    if (!Number.isFinite(minBit)) minBit = 0;
    // Clamp ultra-long tail beyond p99.9 if span > 40 so the main distribution stays crisp
    const spanMax = Math.min(maxBit, Math.max(minBit + 24, 32));
    const displayMax = maxBit - minBit > 40 ? spanMax : maxBit;
    const bitsAxis = [];
    for (let b = minBit; b <= displayMax; b++) bitsAxis.push(b);

    const valFor = (binObj, totalTokens) => {
      if (!binObj) return 0;
      if (useCount) return binObj.count;
      return totalTokens > 0 ? (binObj.count * 100) / totalTokens : 0;
    };

    let yMax = 0;
    for (let si = 0; si < series.length; si++) {
      if (this.soloId && series[si].id !== this.soloId) continue;
      for (const b of bitsAxis) {
        const v = valFor(binMaps[si].get(b), series[si].hist.total_tokens);
        if (v > yMax) yMax = v;
      }
    }
    if (yMax <= 0) yMax = 1;

    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const stepX = plotW / Math.max(1, bitsAxis.length);
    const xCenter = (idx) => pad.left + (idx + 0.5) * stepX;

    const yMap = (v) => {
      if (useLog) {
        const floor = useCount ? 0.5 : 0.05;
        if (v <= 0) return H - pad.bottom;
        const lv = Math.log10(Math.max(floor, v));
        const lMin = Math.log10(floor);
        const lMax = Math.log10(Math.max(floor * 10, yMax * 1.15));
        const t = Math.max(0, Math.min(1, (lv - lMin) / Math.max(1e-6, lMax - lMin)));
        return H - pad.bottom - t * plotH;
      }
      const t = Math.max(0, Math.min(1, v / (yMax * 1.1)));
      return H - pad.bottom - t * plotH;
    };

    const parts = [];

    // Y gridlines
    const yTicks = useLog
      ? (useCount ? [1, 10, 100, 1000, 10000, 100000] : [0.1, 1, 5, 10, 25, 50, 100]).filter(
          (t) => t <= yMax * 1.2
        )
      : [0, 0.25, 0.5, 0.75, 1].map((f) => f * yMax * 1.05);

    for (const ty of yTicks) {
      const py = yMap(ty);
      parts.push(
        `<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${W - pad.right}" y2="${py.toFixed(1)}" stroke="#1e293b" stroke-width="1" />`
      );
      const lbl = useCount
        ? ty >= 1000
          ? `${(ty / 1000).toFixed(1)}k`
          : Math.round(ty).toString()
        : `${ty >= 10 ? ty.toFixed(0) : ty.toFixed(1)}%`;
      parts.push(
        `<text x="${pad.left - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" fill="#8b9bb4" font-size="11" font-family="ui-monospace, monospace">${escHtml(lbl)}</text>`
      );
    }

    // X ticks
    const tickStride = bitsAxis.length > 24 ? 2 : 1;
    bitsAxis.forEach((b, idx) => {
      if (idx % tickStride !== 0 && idx !== bitsAxis.length - 1) return;
      const px = xCenter(idx);
      parts.push(
        `<text x="${px.toFixed(1)}" y="${H - pad.bottom + 18}" text-anchor="middle" fill="#8b9bb4" font-size="11" font-family="ui-monospace, monospace">${b}</text>`
      );
    });

    // Axes
    parts.push(
      `<line x1="${pad.left}" y1="${H - pad.bottom}" x2="${W - pad.right}" y2="${H - pad.bottom}" stroke="#334155" stroke-width="1.2" />`
    );
    parts.push(
      `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${H - pad.bottom}" stroke="#334155" stroke-width="1.2" />`
    );
    parts.push(
      `<text x="${pad.left + plotW / 2}" y="${H - 10}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600">Token Weight (encoded bits / token)</text>`
    );
    parts.push(
      `<text x="16" y="${pad.top + plotH / 2}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600" transform="rotate(-90 16 ${pad.top + plotH / 2})">${useCount ? 'Token Count' : '% of Encoded Tokens'}${useLog ? ' [log]' : ''}</text>`
    );

    // Series geometry
    if (useGrouped) {
      const visibleSeries = series
        .map((s, si) => ({ s, si }))
        .filter(({ s }) => !this.soloId || s.id === this.soloId);
      const groupW = Math.max(4, stepX * 0.84);
      const barW = Math.max(2, groupW / Math.max(1, visibleSeries.length));
      visibleSeries.forEach(({ s, si }, vi) => {
        bitsAxis.forEach((b, bi) => {
          const v = valFor(binMaps[si].get(b), s.hist.total_tokens);
          if (v <= 0) return;
          const x = pad.left + bi * stepX + (stepX - groupW) / 2 + vi * barW;
          const y = yMap(v);
          const h = Math.max(1, H - pad.bottom - y);
          parts.push(
            `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(1.5, barW - 1).toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${s.color}" fill-opacity="0.82" />`
          );
        });
      });
    } else {
      // Smooth step/area overlay for clean multi-codec comparison
      series.forEach((s, si) => {
        const dimmed = this.soloId && s.id !== this.soloId;
        const opacity = dimmed ? 0.12 : 1;
        const fillOpacity = dimmed ? 0.03 : 0.16;
        const pts = bitsAxis.map((b, bi) => {
          const v = valFor(binMaps[si].get(b), s.hist.total_tokens);
          return [xCenter(bi), yMap(v)];
        });
        if (pts.length) {
          const lineD = pts
            .map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`)
            .join(' ');
          const areaD = `${lineD} L${pts[pts.length - 1][0].toFixed(1)},${(H - pad.bottom).toFixed(1)} L${pts[0][0].toFixed(1)},${(H - pad.bottom).toFixed(1)} Z`;
          parts.push(`<path d="${areaD}" fill="${s.color}" fill-opacity="${fillOpacity}" />`);
          parts.push(
            `<path d="${lineD}" fill="none" stroke="${s.color}" stroke-width="${dimmed ? 1.2 : 2.3}" stroke-opacity="${opacity}" />`
          );
          for (const [x, y] of pts) {
            if (y < H - pad.bottom - 1) {
              parts.push(
                `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${dimmed ? 2 : 3.2}" fill="${s.color}" fill-opacity="${opacity}" />`
              );
            }
          }
        }
      });
    }

    // Vertical dashed mean-bits markers
    series.forEach((s) => {
      const dimmed = this.soloId && s.id !== this.soloId;
      const mean = s.hist.mean_bits;
      if (mean >= minBit && mean <= displayMax) {
        const fracIdx = mean - minBit;
        const mx = pad.left + (fracIdx + 0.5) * stepX;
        parts.push(
          `<line x1="${mx.toFixed(1)}" y1="${pad.top}" x2="${mx.toFixed(1)}" y2="${H - pad.bottom}" stroke="${s.color}" stroke-width="1.3" stroke-dasharray="4 3" opacity="${dimmed ? 0.15 : 0.75}" />`
        );
      }
    });

    // Invisible hover columns per bit bin
    bitsAxis.forEach((b, bi) => {
      const x = pad.left + bi * stepX;
      parts.push(
        `<rect class="hist-hover-col" data-bit="${b}" x="${x.toFixed(1)}" y="${pad.top}" width="${stepX.toFixed(1)}" height="${plotH.toFixed(1)}" fill="transparent" />`
      );
    });

    svg.innerHTML = parts.join('');

    svg.querySelectorAll('.hist-hover-col').forEach((rect) => {
      rect.addEventListener('mouseenter', (ev) => {
        const bit = Number(rect.dataset.bit);
        const rowsHtml = series
          .map((s, si) => {
            const bObj = binMaps[si].get(bit);
            const cnt = bObj ? bObj.count : 0;
            const pct = s.hist.total_tokens > 0 ? (cnt * 100) / s.hist.total_tokens : 0;
            return `<span class="tt-series"><span class="legend-dot" style="background:${s.color}"></span>${escHtml(s.shortName)}:</span><strong>${pct.toFixed(2)}% (${cnt.toLocaleString()})</strong>`;
          })
          .join('');
        tooltip.innerHTML = `
          <div class="tt-title">Token Weight: ${bit} bit${bit === 1 ? '' : 's'}</div>
          <div class="tt-grid">${rowsHtml}</div>
        `;
        tooltip.hidden = false;
        this._positionTooltip(ev, wrap, tooltip);
      });
      rect.addEventListener('mousemove', (ev) => this._positionTooltip(ev, wrap, tooltip));
      rect.addEventListener('mouseleave', () => {
        tooltip.hidden = true;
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

  _renderSummaryTable(series) {
    this._q('#ah-table-count').textContent =
      `${series.length} codec${series.length === 1 ? '' : 's'}`;
    const tbody = this._q('#ah-tbody');
    if (!series.length) {
      tbody.innerHTML = `<tr><td colspan="10" class="muted" style="text-align:center;padding:18px">No histograms computed yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = series
      .map((s) => {
        const h = s.hist;
        const effBpb = s.rawBytes > 0 ? h.total_bits / s.rawBytes : 0;
        const med = computePercentile(h.bins || [], h.total_tokens, 0.5);
        const p95 = computePercentile(h.bins || [], h.total_tokens, 0.95);
        return `
          <tr>
            <td><span class="legend-dot" style="background:${s.color};margin-right:6px"></span><strong>${escHtml(s.shortName)}</strong></td>
            <td>${escHtml(s.encoding)}</td>
            <td class="num">${h.total_tokens.toLocaleString()}</td>
            <td class="num"><strong>${h.mean_bits.toFixed(3)}</strong></td>
            <td class="num">${effBpb.toFixed(3)}</td>
            <td class="num">${med} b</td>
            <td class="num">${p95} b</td>
            <td class="num">${h.min_bits}–${h.max_bits} b</td>
            <td class="num">${h.total_bits.toLocaleString()}</td>
            <td class="num">${s.elapsedMs.toFixed(2)}</td>
          </tr>
        `;
      })
      .join('');
  }
}
