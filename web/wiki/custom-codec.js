// Custom Codec Workshop:
// 1) Article "Shopping List" (training basket)
// 2) Single in-browser custom codec training via ecdc.wasm
// 3) Streaming benefit scanner to discover new articles that benefit from the codec
// 4) One-click re-training on matching articles

import { escHtml, fmtBytes, fmtNum } from './codec-library.js';
import { articleHash, wikitextToMarkdown } from './wikitext.js';

const textDecoder = new TextDecoder('utf-8');

const DEFAULT_DISPLAY_ROWS = 100;
const DISPLAY_ROWS_STEP = 100;
const SCAN_RENDER_INTERVAL_MS = 150;
const SCAN_YIELD_INTERVAL_MS = 24;
const MAX_DECODED_CACHE = 64;

function yieldToBrowser() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function parseTitleFilterTerms(raw) {
  const trimmed = (raw || '').trim().toLowerCase();
  if (!trimmed) return [];
  return trimmed.split(/\s+/).filter(Boolean);
}

function matchesTitleFilter(title, terms) {
  if (!terms.length) return true;
  const lower = (title || '').toLowerCase();
  for (let i = 0; i < terms.length; i++) {
    if (!lower.includes(terms[i])) return false;
  }
  return true;
}

function concatCorpus(byteChunks, maxBytes = 2 * 1024 * 1024) {
  let total = 0;
  const kept = [];
  for (const chunk of byteChunks) {
    if (!chunk?.length) continue;
    const sep = kept.length > 0 ? 2 : 0;
    if (total + sep >= maxBytes) break;
    const take = Math.min(chunk.length, maxBytes - total - sep);
    kept.push(chunk.subarray(0, take));
    total += sep + take;
  }
  const out = new Uint8Array(total);
  let pos = 0;
  for (let i = 0; i < kept.length; i++) {
    if (i > 0) {
      out[pos++] = 0x0a;
      out[pos++] = 0x0a;
    }
    out.set(kept[i], pos);
    pos += kept[i].length;
  }
  return out;
}

export class CustomCodecWorkshop {
  constructor({
    rootEl,
    wasm,
    decoder,
    getSource,
    onOpenArticle,
    onBasketChanged,
    onCodecChanged,
    onNegativeCodecChanged,
    onOpenTestBench,
    onSeedFromTreeNode,
    renderMarkdown,
    toast,
  }) {
    this.root = rootEl;
    this.wasm = wasm;
    this.decoder = decoder;
    this.getSource = getSource;
    this.onOpenArticle = onOpenArticle;
    this.onBasketChanged = onBasketChanged;
    this.onCodecChanged = onCodecChanged;
    this.onNegativeCodecChanged = onNegativeCodecChanged;
    this.onOpenTestBench = onOpenTestBench;
    this.onSeedFromTreeNode = onSeedFromTreeNode;
    this.renderMarkdown = renderMarkdown || ((md) => `<p>${escHtml(md)}</p>`);
    this.toast = toast || (() => {});

    this.basket = new Map(); // positive sample collection: article.path -> article
    this.negativeBasket = new Map(); // negative sample collection: article.path -> article
    this.decodedCache = new Map(); // article.path -> { bytes, rawBytes, sfxBytes, codecId }
    this.customCodec = null;
    this.negativeCodec = null;
    this.generation = 0;
    this.negativeGeneration = 0;
    this.userChangedMatchRule = false;

    this.scanToken = 0;
    this.scanning = false;
    this.scanResults = []; // sorted descending by active score
    this.scanResultsByPath = new Map(); // article.path -> row
    this.displayLimit = DEFAULT_DISPLAY_ROWS;

    this._hoverShowTimer = null;
    this._hoverHideTimer = null;
    this._hoverRequestId = 0;
    this._hoverPath = null;
    this._popupRow = null;
    this._popupMode = 'rendered';
    this._popupRequestId = 0;

    this.config = {
      name: 'Custom Wiki Codec',
      strategy: 'range',
      order: 6,
      maxStates: 256,
      alphabet: 'bytes',
      framing: 'eos_delimited',
      lz77: false,
      lz77Window: 32768,
      lz77MinMatch: 4,
      lz77MaxMatch: 258,
      lz77MaxChain: 32,
      lz77Lazy: true,
      nnLayers: 2,
      nnAttention: 1,
      nnHeads: 2,
      nnContext: 6,
      nnEmbed: 16,
      nnHidden: 48,
      nnActivation: 'gelu',
      nnEpochs: 6,
      nnLr: 0.01,
      nnBatch: 32,
      scanLimit: 50,
      matchRule: 'beats-archive', // 'beats-archive' | 'beats-negative' | 'beats-both' | 'ratio-1.6' | 'ratio-2.0' | 'top-half'
      titleFilter: '',
      includeTrained: false,
      combineMode: 'standalone', // 'standalone' | 'interleave' | 'thermo'
      thermoTemperature: 1.0,
      thermoDecay: 0.96,
    };

    this._renderShell();
    this._bindEvents();
    this.render();
  }

  _q(sel) {
    return this.root.querySelector(sel);
  }

  resetForNewSource() {
    this.stopScan();
    this._hideHoverPreview?.(true);
    this._closePreviewPopup?.();
    this.basket.clear();
    this.negativeBasket.clear();
    this.decodedCache.clear();
    this.scanResults = [];
    this.scanResultsByPath.clear();
    this.displayLimit = DEFAULT_DISPLAY_ROWS;
    if (this.customCodec?.handle > 0) {
      this.wasm.ecarFreeCodec(this.customCodec.handle);
    }
    if (this.negativeCodec?.handle > 0) {
      this.wasm.ecarFreeCodec(this.negativeCodec.handle);
    }
    this.customCodec = null;
    this.negativeCodec = null;
    this.generation = 0;
    this.negativeGeneration = 0;
    this.userChangedMatchRule = false;
    this.config.matchRule = 'beats-archive';
    const mrSel = this._q('#cc-match-rule');
    if (mrSel) mrSel.value = 'beats-archive';
    this.render();
    this.onBasketChanged?.();
    this.onCodecChanged?.(null);
  }

  hasArticle(article) {
    return !!article && this.basket.has(article.path);
  }

  hasNegative(article) {
    return !!article && this.negativeBasket.has(article.path);
  }

  addArticle(article) {
    if (!article) return false;
    const removedNeg = this.negativeBasket.delete(article.path);
    const alreadyPos = this.basket.has(article.path);
    if (alreadyPos && !removedNeg) return false;
    this.basket.set(article.path, article);
    this.render();
    this.onBasketChanged?.();
    return true;
  }

  addNegative(article) {
    if (!article) return false;
    const removedPos = this.basket.delete(article.path);
    const alreadyNeg = this.negativeBasket.has(article.path);
    if (alreadyNeg && !removedPos) return false;
    this.negativeBasket.set(article.path, article);
    this.render();
    this.onBasketChanged?.();
    return true;
  }

  removeArticle(articlePath) {
    if (!this.basket.delete(articlePath)) return false;
    this.render();
    this.onBasketChanged?.();
    return true;
  }

  removeNegative(articlePath) {
    if (!this.negativeBasket.delete(articlePath)) return false;
    this.render();
    this.onBasketChanged?.();
    return true;
  }

  toggleArticle(article) {
    if (!article) return false;
    if (this.basket.has(article.path)) {
      this.basket.delete(article.path);
      this.render();
      this.onBasketChanged?.();
      return false;
    }
    this.negativeBasket.delete(article.path);
    this.basket.set(article.path, article);
    this.render();
    this.onBasketChanged?.();
    return true;
  }

  toggleNegative(article) {
    if (!article) return false;
    if (this.negativeBasket.has(article.path)) {
      this.negativeBasket.delete(article.path);
      this.render();
      this.onBasketChanged?.();
      return false;
    }
    this.basket.delete(article.path);
    this.negativeBasket.set(article.path, article);
    this.render();
    this.onBasketChanged?.();
    return true;
  }

  getBasketCount() {
    return this.basket.size;
  }

  getNegativeCount() {
    return this.negativeBasket.size;
  }

  getCustomCodec() {
    return this.customCodec;
  }

  getNegativeCodec() {
    return this.negativeCodec;
  }

  _renderShell() {
    this.root.innerHTML = `
      <div class="workshop-header">
        <div>
          <h1>Custom Codec Workshop</h1>
          <p class="muted">
            Curate positive and negative Wikipedia sample collections, train custom <code>ecdc.wasm</code> codecs in your browser,
            stream-scan the archive with contrastive filtering, and route results to either positive or negative training sets.
          </p>
        </div>
        <button class="btn small" id="cc-back-article" hidden>&larr; Back to Article</button>
      </div>

      <div class="workshop-grid">
        <!-- 1. Sample Collections (Positive & Negative) -->
        <div class="workshop-samples-col">
          <section class="workshop-card sample-card-pos">
            <div class="card-head">
              <div>
                <h3>1a. Positive Samples <span class="pill pill-green" style="margin-left:6px">Include</span></h3>
                <span id="cc-basket-meta" class="muted">0 articles selected</span>
              </div>
              <div style="display:flex;gap:6px">
                <button class="btn small" id="cc-seed-node-pos" title="Seed positive basket with exemplars from the selected tree node">Seed from Tree Node</button>
                <button class="btn small" id="cc-clear-basket" disabled>Clear</button>
              </div>
            </div>
            <div id="cc-basket-empty" class="empty-hint">
              No positive articles yet. Click <strong>+ Basket</strong> on articles in the search bar, article header, or scan results to add seed articles.
            </div>
            <ul id="cc-basket-list" class="basket-list"></ul>
          </section>

          <section class="workshop-card sample-card-neg">
            <div class="card-head">
              <div>
                <h3>1b. Negative Samples <span class="pill pill-red" style="margin-left:6px">Exclude</span></h3>
                <span id="cc-neg-basket-meta" class="muted">0 negative articles</span>
              </div>
              <div style="display:flex;gap:6px">
                <button class="btn small btn-neg" id="cc-seed-node-neg" title="Seed negative basket from the selected node's sibling cluster">Seed Sibling Node</button>
                <button class="btn small" id="cc-clear-neg-basket" disabled>Clear</button>
              </div>
            </div>
            <div id="cc-neg-basket-empty" class="empty-hint">
              No negative examples yet. Send off-topic articles here via <strong>− Neg</strong> in the search bar, article header, or scan results to train a contrastive negative codec.
            </div>
            <ul id="cc-neg-basket-list" class="basket-list"></ul>
          </section>
        </div>

        <!-- 2. Prototype Codec Trainer (Positive + Negative) -->
        <section class="workshop-card">
          <div class="card-head">
            <div>
              <h3>2. Prototype Custom Codecs</h3>
              <span class="muted">Browser-trained positive &amp; contrastive negative codecs</span>
            </div>
            <div class="status-pills">
              <span id="cc-status-pill" class="pill pill-muted">Not Trained</span>
              <span id="cc-neg-status-pill" class="pill pill-muted">Neg: Not Trained</span>
            </div>
          </div>

          <div class="trainer-form">
            <label class="ctl-label">
              Codec Name
              <input id="cc-name" type="text" value="Custom Wiki Codec" />
            </label>
            <div class="trainer-row">
              <label class="ctl-label">
                Strategy
                <select id="cc-strategy">
                  <option value="range" selected>Range (fast, sort-preserving)</option>
                  <option value="arithmetic">Arithmetic (high ratio)</option>
                  <option value="garsia_wachs">Garsia-Wachs (alphabetic)</option>
                  <option value="gilbert_moore">Gilbert-Moore (alphabetic)</option>
                  <option value="fuzzy_huffman">Fuzzy Huffman</option>
                  <option value="huffman">Canonical Huffman</option>
                  <option value="neural">Neural Network (MLP + Attention)</option>
                </select>
              </label>
              <label class="ctl-label">
                Alphabet
                <select id="cc-alphabet">
                  <option value="bytes" selected>Bytes</option>
                  <option value="utf8">UTF-8</option>
                  <option value="words">Words</option>
                  <option value="tokens">BPE-512 Tokens</option>
                </select>
              </label>
              <label class="ctl-label">
                Order (n)
                <select id="cc-order">
                  <option value="1">1</option>
                  <option value="2">2</option>
                  <option value="3">3</option>
                  <option value="4">4</option>
                  <option value="5">5</option>
                  <option value="6" selected>6</option>
                </select>
              </label>
              <label class="ctl-label">
                Max States
                <select id="cc-states">
                  <option value="128">128</option>
                  <option value="256" selected>256</option>
                  <option value="512">512</option>
                  <option value="1024">1024</option>
                  <option value="2048">2048</option>
                </select>
              </label>
              <label class="ctl-label">
                Framing
                <select id="cc-framing">
                  <option value="eos_delimited" selected>EOS-Delimited</option>
                  <option value="length_declared">Length-Declared</option>
                </select>
              </label>
              <label class="ctl-label">
                LZ77 Window
                <select id="cc-lz77">
                  <option value="off" selected>Disabled</option>
                  <option value="on">Enabled (LZ77 + Entropy)</option>
                </select>
              </label>
            </div>

            <div id="cc-lz77-panel" class="trainer-row" hidden style="margin-top:8px;padding-top:8px;border-top:1px solid var(--border)">
              <label class="ctl-label">Window <input id="cc-lz77-win" type="number" min="64" max="65536" value="32768" /></label>
              <label class="ctl-label">Min Match <input id="cc-lz77-min" type="number" min="2" max="16" value="4" /></label>
              <label class="ctl-label">Max Match <input id="cc-lz77-max" type="number" min="4" max="4096" value="258" /></label>
              <label class="ctl-label">Chain <input id="cc-lz77-chain" type="number" min="1" max="512" value="32" /></label>
              <label class="ctl-label">Mode
                <select id="cc-lz77-lazy"><option value="1" selected>Lazy</option><option value="0">Greedy</option></select>
              </label>
            </div>

            <div id="cc-nn-panel" class="trainer-row" hidden style="margin-top:8px;padding-top:8px;border-top:1px solid var(--border)">
              <label class="ctl-label">Layers <select id="cc-nn-layers"><option value="1">1</option><option value="2" selected>2</option><option value="3">3</option></select></label>
              <label class="ctl-label">Attn <select id="cc-nn-attn"><option value="0">0</option><option value="1" selected>1</option></select></label>
              <label class="ctl-label">Heads <select id="cc-nn-heads"><option value="1">1</option><option value="2" selected>2</option><option value="4">4</option></select></label>
              <label class="ctl-label">Context <input id="cc-nn-ctx" type="number" min="1" max="16" value="6" /></label>
              <label class="ctl-label">Hidden <input id="cc-nn-hid" type="number" min="8" max="128" step="8" value="48" /></label>
              <label class="ctl-label">Epochs <input id="cc-nn-epochs" type="number" min="1" max="30" value="6" /></label>
            </div>

            <details style="margin-top:8px">
              <summary class="muted" style="cursor:pointer;font-size:0.82rem">Or train directly on custom text / pasted corpus…</summary>
              <textarea id="cc-custom-text" rows="4" placeholder="Paste any custom text corpus here to train without Wiki basket articles…" style="width:100%;margin-top:6px"></textarea>
              <div class="btn-row" style="margin-top:6px">
                <button class="btn small primary" id="cc-train-text-btn">Train on Custom Text</button>
              </div>
            </details>

            <div class="btn-row">
              <button class="btn primary" id="cc-train-btn" disabled>Train Custom Codec</button>
              <button class="btn" id="cc-test-bench-btn" disabled>Open in Test Bench &rarr;</button>
              <button class="btn" id="cc-download-btn" disabled>Download .ecdc</button>
              <button class="btn" id="cc-discard-btn" disabled>Discard Pos</button>
            </div>
            <div class="btn-row" style="margin-top:4px">
              <button class="btn btn-neg" id="cc-train-neg-btn" disabled>Train Negative Codec</button>
              <button class="btn" id="cc-download-neg-btn" disabled>Download Neg .ecdc</button>
              <button class="btn" id="cc-discard-neg-btn" disabled>Discard Neg</button>
            </div>
          </div>

          <div id="cc-codec-summary" class="kpi-strip" style="margin-top:12px" hidden></div>
          <div id="cc-neg-codec-summary" class="kpi-strip kpi-strip-neg" style="margin-top:10px" hidden></div>
        </section>
      </div>

      <!-- 3. Streaming Benefit Scanner & Re-train -->
      <section class="workshop-card" style="margin-top:16px">
        <div class="card-head">
          <div>
            <h3>3. Streaming Article Benefit Scanner</h3>
            <span class="muted">
              Streams through archive articles in <code>ecdc.wasm</code> to find articles that compress better with your positive codec (and contrast against your negative codec when trained).
            </span>
          </div>
          <div class="toolbar-actions" style="display:flex;gap:8px;flex-wrap:wrap">
            <button class="btn small" id="cc-add-matches-btn" disabled>Add Selected &rarr; Pos</button>
            <button class="btn small btn-neg" id="cc-add-negatives-btn" disabled>Add Selected &rarr; Neg</button>
            <button class="btn primary small" id="cc-retrain-matches-btn" disabled>Re-train Pos on Selected</button>
            <button class="btn small btn-neg" id="cc-retrain-negatives-btn" disabled>Re-train Neg on Selected</button>
          </div>
        </div>

        <div class="scanner-controls">
          <label class="ctl-label scanner-filter-label">
            Title Filter
            <input id="cc-scan-filter" type="search" placeholder="Filter article names…" autocomplete="off" />
          </label>
          <label class="ctl-label">
            Scan Limit
            <select id="cc-scan-limit">
              <option value="25">25 random articles</option>
              <option value="50" selected>50 random articles</option>
              <option value="150">150 random articles</option>
              <option value="500">500 random articles</option>
              <option value="0">All archive (random)</option>
            </select>
          </label>
          <label class="ctl-label">
            Match Rule
            <select id="cc-match-rule">
              <option value="beats-archive" selected>Beats archive codec (&gt; 0% gain)</option>
              <option value="beats-negative">Beats negative codec (Pos &lt; Neg)</option>
              <option value="beats-both">Beats archive &amp; negative</option>
              <option value="ratio-1.6">High compression (&ge; 1.6× ratio)</option>
              <option value="ratio-2.0">Very high compression (&ge; 2.0× ratio)</option>
              <option value="top-half">Top 50% of scanned</option>
            </select>
          </label>
          <label class="ctl-check" style="margin-bottom:6px">
            <input type="checkbox" id="cc-include-trained" /> Include training articles
          </label>
          <label class="ctl-label" title="How to combine your custom codec with each article's original archive codec during scanning">
            Combine Mode
            <select id="cc-combine-mode">
              <option value="standalone" selected>Standalone (custom only)</option>
              <option value="interleave">Interleave with original codec</option>
              <option value="thermo">Thermodynamic mix (arith/range)</option>
            </select>
          </label>
          <label class="ctl-label" id="cc-thermo-temp-wrap" hidden title="Boltzmann temperature T = 1/β (1.0 = exact Bayesian weighting; lower = sharper winner-take-all)">
            Temp (T)
            <select id="cc-thermo-temp">
              <option value="0.25">0.25 (sharp)</option>
              <option value="0.5">0.50</option>
              <option value="1.0" selected>1.00 (Bayesian)</option>
              <option value="2.0">2.00</option>
              <option value="4.0">4.00 (smooth)</option>
            </select>
          </label>
          <label class="ctl-label" id="cc-thermo-decay-wrap" hidden title="Per-symbol energy decay γ (1.0 = stationary; < 1.0 tracks local regime shifts)">
            Decay (&gamma;)
            <select id="cc-thermo-decay">
              <option value="0.90">0.90 (fast)</option>
              <option value="0.96" selected>0.96 (local)</option>
              <option value="0.99">0.99 (slow)</option>
              <option value="1.0">1.00 (stationary)</option>
            </select>
          </label>
          <div class="btn-row" style="margin-top:0">
            <button class="btn primary small" id="cc-scan-btn" disabled>Start Streaming Scan</button>
            <button class="btn small" id="cc-stop-scan-btn" hidden>Stop Scan</button>
          </div>
        </div>

        <div id="cc-scan-progress" class="analysis-progress" style="margin-top:10px" hidden>
          <div class="analysis-progress-row">
            <span id="cc-scan-text">Scanning archive&hellip;</span>
            <span id="cc-scan-pct" class="muted">0%</span>
          </div>
          <div class="progress-bar"><div id="cc-scan-fill" class="progress-fill-bar"></div></div>
        </div>

        <div id="cc-scan-kpis" class="kpi-strip" style="margin-top:10px" hidden></div>

        <div class="table-scroll" style="margin-top:10px">
          <table class="data-table scan-table">
            <thead>
              <tr>
                <th style="width:28px"><input type="checkbox" id="cc-select-all-matches" title="Select all scanned rows" /></th>
                <th>Article (hover to preview)</th>
                <th class="num">Raw</th>
                <th class="num">Archive</th>
                <th class="num" id="cc-col-custom-size">Pos Size</th>
                <th class="num neg-col" id="cc-col-neg-size" hidden>Neg Size</th>
                <th class="num">Ratio</th>
                <th class="num">b/B</th>
                <th class="num">vs Arch</th>
                <th class="num neg-col" id="cc-col-neg-gain" hidden>vs Neg</th>
                <th>Match</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody id="cc-scan-tbody">
              <tr><td colspan="10" class="muted" style="text-align:center;padding:18px">Train a prototype custom codec above, then run a streaming scan to discover matching articles.</td></tr>
            </tbody>
          </table>
        </div>
      </section>

      <!-- Hover preview popover -->
      <div id="cc-hover-preview" class="cc-hover-preview" hidden></div>

      <!-- Article preview popup div -->
      <div id="cc-article-popup" class="cc-popup-backdrop" hidden role="dialog" aria-modal="true" aria-labelledby="cc-popup-title">
        <div class="cc-popup-card">
          <div class="cc-popup-header">
            <div class="cc-popup-title-wrap">
              <h2 id="cc-popup-title"></h2>
              <div id="cc-popup-meta" class="telemetry"></div>
            </div>
            <div class="cc-popup-actions">
              <button type="button" class="btn small active" id="cc-popup-tab-rendered">Rendered</button>
              <button type="button" class="btn small" id="cc-popup-tab-raw">Raw</button>
              <button type="button" class="btn small" id="cc-popup-pos-btn">+ Pos</button>
              <button type="button" class="btn small btn-neg" id="cc-popup-neg-btn">+ Neg</button>
              <a class="btn small primary" id="cc-popup-open-link" href="#">Open Article</a>
              <button type="button" class="btn small" id="cc-popup-close" aria-label="Close preview">&times; Close</button>
            </div>
          </div>
          <div id="cc-popup-body" class="cc-popup-body wiki-body"></div>
          <pre id="cc-popup-raw" class="cc-popup-body raw-box" hidden></pre>
        </div>
      </div>
    `;
  }

  _bindEvents() {
    this._q('#cc-name').addEventListener('input', (e) => {
      this.config.name = e.target.value.trim() || 'Custom Wiki Codec';
      if (this.customCodec) {
        this.customCodec.name = this.config.name;
        this.onCodecChanged?.(this.customCodec);
      }
      if (this.negativeCodec) {
        this.negativeCodec.name = `${this.config.name} (Negative)`;
      }
    });
    this._q('#cc-strategy').addEventListener('change', (e) => {
      this.config.strategy = e.target.value;
    });
    this._q('#cc-alphabet').addEventListener('change', (e) => {
      this.config.alphabet = e.target.value;
      if (this.config.alphabet === 'words' && this.config.order > 2) {
        this.config.order = 1;
        this._q('#cc-order').value = '1';
      }
    });
    this._q('#cc-order').addEventListener('change', (e) => {
      this.config.order = Number(e.target.value);
    });
    this._q('#cc-states').addEventListener('change', (e) => {
      this.config.maxStates = Number(e.target.value);
    });
    this._q('#cc-scan-filter').addEventListener('input', (e) => {
      this.config.titleFilter = e.target.value;
      this.displayLimit = DEFAULT_DISPLAY_ROWS;
      this._renderScanTable();
    });
    this._q('#cc-scan-limit').addEventListener('change', (e) => {
      this.config.scanLimit = Number(e.target.value);
    });
    this._q('#cc-match-rule').addEventListener('change', (e) => {
      this.config.matchRule = e.target.value;
      this.userChangedMatchRule = true;
      this._sortScanResults();
      this._recomputeMatches(true);
      this._renderScanTable();
    });
    this._q('#cc-include-trained').addEventListener('change', (e) => {
      this.config.includeTrained = e.target.checked;
    });
    this._q('#cc-combine-mode').addEventListener('change', (e) => {
      this.config.combineMode = e.target.value;
      const isThermo = this.config.combineMode === 'thermo';
      const tempWrap = this._q('#cc-thermo-temp-wrap');
      const decayWrap = this._q('#cc-thermo-decay-wrap');
      if (tempWrap) tempWrap.hidden = !isThermo;
      if (decayWrap) decayWrap.hidden = !isThermo;
      const colHead = this._q('#cc-col-custom-size');
      if (colHead) {
        colHead.textContent =
          this.config.combineMode === 'thermo'
            ? 'Mixed Size'
            : this.config.combineMode === 'interleave'
              ? 'Interleaved Size'
              : 'Pos Size';
      }
    });
    this._q('#cc-thermo-temp').addEventListener('change', (e) => {
      this.config.thermoTemperature = Number(e.target.value) || 1.0;
    });
    this._q('#cc-thermo-decay').addEventListener('change', (e) => {
      this.config.thermoDecay = Number(e.target.value) || 0.96;
    });

    const syncExtraTrainerPanels = () => {
      const strat = this._q('#cc-strategy')?.value || 'range';
      const isNeural = strat === 'neural';
      const nnPanel = this._q('#cc-nn-panel');
      const lzPanel = this._q('#cc-lz77-panel');
      const lzSel = this._q('#cc-lz77');
      if (nnPanel) nnPanel.hidden = !isNeural;
      if (lzSel) lzSel.disabled = isNeural;
      if (lzPanel) lzPanel.hidden = isNeural || lzSel?.value !== 'on';
    };
    this._q('#cc-strategy')?.addEventListener('change', syncExtraTrainerPanels);
    this._q('#cc-lz77')?.addEventListener('change', (e) => {
      this.config.lz77 = e.target.value === 'on';
      syncExtraTrainerPanels();
    });
    this._q('#cc-framing')?.addEventListener('change', (e) => {
      this.config.framing = e.target.value;
    });
    this._q('#cc-seed-node-pos')?.addEventListener('click', () => {
      this.onSeedFromTreeNode?.(false);
    });
    this._q('#cc-seed-node-neg')?.addEventListener('click', () => {
      this.onSeedFromTreeNode?.(true);
    });
    this._q('#cc-test-bench-btn')?.addEventListener('click', () => {
      this.onOpenTestBench?.();
    });
    this._q('#cc-train-text-btn')?.addEventListener('click', () => {
      this.trainOnCustomText();
    });
    syncExtraTrainerPanels();

    this._q('#cc-clear-basket').addEventListener('click', () => {
      this.basket.clear();
      this.render();
      this.onBasketChanged?.();
    });

    this._q('#cc-clear-neg-basket').addEventListener('click', () => {
      this.negativeBasket.clear();
      this.render();
      this.onBasketChanged?.();
    });

    this._q('#cc-train-btn').addEventListener('click', () => {
      this.trainOnBasket();
    });

    this._q('#cc-train-neg-btn').addEventListener('click', () => {
      this.trainNegativeCodec();
    });

    this._q('#cc-download-btn').addEventListener('click', async () => {
      if (!this.customCodec?.handle) return;
      await this._downloadCodec(this.customCodec, 'custom-wiki-codec');
    });

    this._q('#cc-download-neg-btn').addEventListener('click', async () => {
      if (!this.negativeCodec?.handle) return;
      await this._downloadCodec(this.negativeCodec, 'custom-wiki-codec-negative');
    });

    this._q('#cc-discard-btn').addEventListener('click', () => {
      this.stopScan();
      if (this.customCodec?.handle > 0) {
        this.wasm.ecarFreeCodec(this.customCodec.handle);
      }
      this.customCodec = null;
      this.scanResults = [];
      this.scanResultsByPath.clear();
      this.displayLimit = DEFAULT_DISPLAY_ROWS;
      this.render();
      this.onCodecChanged?.(null);
      this.toast('Discarded positive custom codec');
    });

    this._q('#cc-discard-neg-btn').addEventListener('click', () => {
      this.stopScan();
      if (this.negativeCodec?.handle > 0) {
        this.wasm.ecarFreeCodec(this.negativeCodec.handle);
      }
      this.negativeCodec = null;
      if (this.config.matchRule === 'beats-negative' || this.config.matchRule === 'beats-both') {
        this.config.matchRule = 'beats-archive';
        const mrSel = this._q('#cc-match-rule');
        if (mrSel) mrSel.value = 'beats-archive';
      }
      for (const r of this.scanResults) {
        r.negBytes = null;
        r.negRatio = null;
        r.negGainPct = -Infinity;
        r.negBitsDelta = null;
        r.hasNegative = false;
      }
      this._sortScanResults();
      this._recomputeMatches(false);
      this.render();
      this.onCodecChanged?.(this.customCodec);
      this.onNegativeCodecChanged?.(null);
      this.toast('Discarded negative codec');
    });

    this._q('#cc-scan-btn').addEventListener('click', () => this.startScan());
    this._q('#cc-stop-scan-btn').addEventListener('click', () => this.stopScan());

    this._q('#cc-select-all-matches').addEventListener('change', (e) => {
      const checked = e.target.checked;
      const visible = this._getFilteredScanResults();
      for (const r of visible) {
        r.selected = checked;
        r.userToggled = true;
      }
      this._renderScanTable();
    });

    // Event delegation on scan table body (avoids re-binding 3*N listeners per render)
    const tbody = this._q('#cc-scan-tbody');
    tbody.addEventListener('change', (e) => {
      const chk = e.target.closest('.scan-chk');
      if (!chk) return;
      const r = this.scanResultsByPath.get(chk.dataset.path);
      if (r) {
        r.selected = chk.checked;
        r.userToggled = true;
        this._renderScanTable();
      }
    });
    tbody.addEventListener('click', (e) => {
      const showMoreBtn = e.target.closest('#cc-show-more-btn');
      if (showMoreBtn) {
        this.displayLimit += DISPLAY_ROWS_STEP;
        this._renderScanTable();
        return;
      }
      const showAllBtn = e.target.closest('#cc-show-all-btn');
      if (showAllBtn) {
        this.displayLimit = Math.max(this.displayLimit, this.scanResults.length);
        this._renderScanTable();
        return;
      }
      const link = e.target.closest('.scan-art-link');
      if (link) {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
        e.preventDefault();
        this._hideHoverPreview(true);
        const r = this.scanResultsByPath.get(link.dataset.path);
        if (r) this.onOpenArticle?.(r.article);
        return;
      }
      const showBtn = e.target.closest('.scan-show-btn');
      if (showBtn) {
        this._hideHoverPreview(true);
        const r = this.scanResultsByPath.get(showBtn.dataset.path);
        if (r) this._openPreviewPopup(r);
        return;
      }
      const basketBtn = e.target.closest('.scan-basket-btn');
      if (basketBtn) {
        const r = this.scanResultsByPath.get(basketBtn.dataset.path);
        if (r) {
          const added = this.toggleArticle(r.article);
          this.toast(
            added
              ? `Added "${r.article.title}" to positive samples`
              : `Removed "${r.article.title}" from positive samples`,
            2000
          );
        }
        return;
      }
      const negBtn = e.target.closest('.scan-neg-btn');
      if (negBtn) {
        const r = this.scanResultsByPath.get(negBtn.dataset.path);
        if (r) {
          const added = this.toggleNegative(r.article);
          this.toast(
            added
              ? `Added "${r.article.title}" to negative samples`
              : `Removed "${r.article.title}" from negative samples`,
            2000
          );
        }
      }
    });

    // Hover preview on scanner article links
    tbody.addEventListener('mouseover', (e) => {
      const link = e.target.closest('.scan-art-link');
      if (!link) return;
      const r = this.scanResultsByPath.get(link.dataset.path);
      if (!r) return;
      this._scheduleHoverPreview(r, link);
    });
    tbody.addEventListener('mouseout', (e) => {
      const link = e.target.closest('.scan-art-link');
      if (!link) return;
      if (e.relatedTarget && link.contains(e.relatedTarget)) return;
      this._scheduleHideHoverPreview();
    });

    const hoverEl = this._q('#cc-hover-preview');
    hoverEl.addEventListener('mouseenter', () => {
      clearTimeout(this._hoverHideTimer);
    });
    hoverEl.addEventListener('mouseleave', () => {
      this._scheduleHideHoverPreview();
    });

    // Article preview popup div controls
    const popupEl = this._q('#cc-article-popup');
    this._q('#cc-popup-close').addEventListener('click', () => this._closePreviewPopup());
    popupEl.addEventListener('click', (e) => {
      if (e.target === popupEl) this._closePreviewPopup();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !popupEl.hidden) {
        this._closePreviewPopup();
      }
    });
    this._q('#cc-popup-tab-rendered').addEventListener('click', () => {
      this._popupMode = 'rendered';
      this._syncPopupTabs();
    });
    this._q('#cc-popup-tab-raw').addEventListener('click', () => {
      this._popupMode = 'raw';
      this._syncPopupTabs();
    });
    this._q('#cc-popup-pos-btn').addEventListener('click', () => {
      if (!this._popupRow) return;
      const art = this._popupRow.article;
      const added = this.toggleArticle(art);
      this._syncPopupActionButtons();
      this.toast(
        added
          ? `Added "${art.title}" to positive samples`
          : `Removed "${art.title}" from positive samples`,
        2000
      );
    });
    this._q('#cc-popup-neg-btn').addEventListener('click', () => {
      if (!this._popupRow) return;
      const art = this._popupRow.article;
      const added = this.toggleNegative(art);
      this._syncPopupActionButtons();
      this.toast(
        added
          ? `Added "${art.title}" to negative samples`
          : `Removed "${art.title}" from negative samples`,
        2000
      );
    });
    this._q('#cc-popup-open-link').addEventListener('click', (e) => {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
      if (!this._popupRow) return;
      e.preventDefault();
      const art = this._popupRow.article;
      this._closePreviewPopup();
      this.onOpenArticle?.(art);
    });

    this._q('#cc-add-matches-btn').addEventListener('click', () => {
      const selected = this.scanResults.filter((r) => r.selected);
      if (!selected.length) return;
      let added = 0;
      for (const r of selected) {
        this.negativeBasket.delete(r.article.path);
        if (!this.basket.has(r.article.path)) {
          this.basket.set(r.article.path, r.article);
          added++;
        }
      }
      this.render();
      this.onBasketChanged?.();
      this.toast(`Added ${added} article${added === 1 ? '' : 's'} to positive sample collection`);
    });

    this._q('#cc-add-negatives-btn').addEventListener('click', () => {
      const selected = this.scanResults.filter((r) => r.selected);
      if (!selected.length) return;
      let added = 0;
      for (const r of selected) {
        this.basket.delete(r.article.path);
        if (!this.negativeBasket.has(r.article.path)) {
          this.negativeBasket.set(r.article.path, r.article);
          added++;
        }
      }
      this.render();
      this.onBasketChanged?.();
      this.toast(`Added ${added} article${added === 1 ? '' : 's'} to negative sample collection`);
    });

    this._q('#cc-retrain-matches-btn').addEventListener('click', async () => {
      const selected = this.scanResults.filter((r) => r.selected);
      if (!selected.length) return;
      for (const r of selected) {
        this.negativeBasket.delete(r.article.path);
        this.basket.set(r.article.path, r.article);
      }
      this.onBasketChanged?.();
      await this.trainOnBasket({ includeNegative: false });
    });

    this._q('#cc-retrain-negatives-btn').addEventListener('click', async () => {
      const selected = this.scanResults.filter((r) => r.selected);
      if (!selected.length) return;
      for (const r of selected) {
        this.basket.delete(r.article.path);
        this.negativeBasket.set(r.article.path, r.article);
      }
      this.onBasketChanged?.();
      await this.trainNegativeCodec();
    });
  }

  async _downloadCodec(codec, fallbackSlug) {
    try {
      const bytes = await this.wasm.saveCodec(codec.handle);
      const blob = new Blob([bytes], { type: 'application/octet-stream' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      const slug =
        codec.name
          .toLowerCase()
          .replace(/[^a-z0-9]+/g, '-')
          .replace(/^-|-$/g, '') || fallbackSlug;
      a.href = url;
      a.download = `${slug}.ecdc`;
      a.click();
      URL.revokeObjectURL(url);
      this.toast(`Downloaded ${slug}.ecdc (${fmtBytes(bytes.length)})`);
    } catch (err) {
      this.toast(`Download failed: ${err.message}`, 4500);
    }
  }

  setBackButtonHandler(fn) {
    const btn = this._q('#cc-back-article');
    btn.addEventListener('click', fn);
  }

  setHasActiveArticle(has) {
    this._q('#cc-back-article').hidden = !has;
  }

  _extractArticleText(article, bytes) {
    const raw = textDecoder.decode(bytes);
    const isMd =
      article.path.toLowerCase().endsWith('.md.sfx') || article.title.toLowerCase().endsWith('.md');
    const markdown = isMd ? raw : wikitextToMarkdown(raw).markdown;
    return { raw, markdown };
  }

  _positionHoverPreview(el, anchorRect) {
    const pad = 12;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const rect = el.getBoundingClientRect();
    let left = anchorRect.right + 12;
    if (left + rect.width > vw - pad) {
      left = Math.max(pad, anchorRect.left - rect.width - 12);
    }
    if (left + rect.width > vw - pad) {
      left = Math.max(pad, vw - rect.width - pad);
    }
    let top = anchorRect.top - 10;
    if (top + rect.height > vh - pad) {
      top = Math.max(pad, vh - rect.height - pad);
    }
    if (top < pad) top = pad;
    el.style.left = `${Math.round(left)}px`;
    el.style.top = `${Math.round(top)}px`;
  }

  _scheduleHoverPreview(row, anchorEl) {
    clearTimeout(this._hoverHideTimer);
    clearTimeout(this._hoverShowTimer);
    const hoverEl = this._q('#cc-hover-preview');
    if (!hoverEl) return;

    const anchorRect = anchorEl.getBoundingClientRect();
    if (!hoverEl.hidden && this._hoverPath === row.article.path) {
      this._positionHoverPreview(hoverEl, anchorRect);
      return;
    }

    this._hoverShowTimer = setTimeout(async () => {
      const source = this.getSource();
      if (!source) return;
      const reqId = ++this._hoverRequestId;
      this._hoverPath = row.article.path;

      const ratioStr = row.customRatio ? `${row.customRatio.toFixed(2)}×` : '—';
      const gainStr = Number.isFinite(row.gainPct)
        ? `${row.gainPct >= 0 ? '+' : ''}${row.gainPct.toFixed(1)}%`
        : '—';
      hoverEl.innerHTML =
        `<div class="cc-hover-head"><strong>${escHtml(row.article.title)}</strong>` +
        `<span class="cc-hover-meta">${row.rawBytes ? fmtBytes(row.rawBytes) : ''} · ${ratioStr} (${gainStr})</span></div>` +
        `<div class="cc-hover-body muted">Decoding preview&hellip;</div>`;
      hoverEl.hidden = false;
      this._positionHoverPreview(hoverEl, anchorRect);

      try {
        const dec = await this._decodeArticleCached(source, row.article, { cache: true });
        if (reqId !== this._hoverRequestId || hoverEl.hidden) return;
        const { markdown } = this._extractArticleText(row.article, dec.bytes);
        const snippetMd = markdown.length > 900 ? markdown.slice(0, 900).trimEnd() + '…' : markdown;
        const bodyEl = hoverEl.querySelector('.cc-hover-body');
        if (bodyEl) {
          bodyEl.classList.remove('muted');
          bodyEl.innerHTML = this.renderMarkdown(snippetMd);
          this._positionHoverPreview(hoverEl, anchorRect);
        }
      } catch (err) {
        if (reqId !== this._hoverRequestId || hoverEl.hidden) return;
        const bodyEl = hoverEl.querySelector('.cc-hover-body');
        if (bodyEl) {
          bodyEl.textContent = `Preview unavailable: ${err.message}`;
        }
      }
    }, 180);
  }

  _scheduleHideHoverPreview() {
    clearTimeout(this._hoverShowTimer);
    clearTimeout(this._hoverHideTimer);
    this._hoverHideTimer = setTimeout(() => {
      this._hideHoverPreview(false);
    }, 180);
  }

  _hideHoverPreview(immediate = true) {
    clearTimeout(this._hoverShowTimer);
    clearTimeout(this._hoverHideTimer);
    if (immediate) this._hoverRequestId++;
    this._hoverPath = null;
    const hoverEl = this._q('#cc-hover-preview');
    if (hoverEl) hoverEl.hidden = true;
  }

  _syncPopupTabs() {
    const isRendered = this._popupMode === 'rendered';
    this._q('#cc-popup-body').hidden = !isRendered;
    this._q('#cc-popup-raw').hidden = isRendered;
    this._q('#cc-popup-tab-rendered').classList.toggle('active', isRendered);
    this._q('#cc-popup-tab-raw').classList.toggle('active', !isRendered);
  }

  _syncPopupActionButtons() {
    if (!this._popupRow) return;
    const art = this._popupRow.article;
    const inPos = this.basket.has(art.path);
    const inNeg = this.negativeBasket.has(art.path);
    const posBtn = this._q('#cc-popup-pos-btn');
    const negBtn = this._q('#cc-popup-neg-btn');
    posBtn.textContent = inPos ? '✓ Pos' : '+ Pos';
    posBtn.classList.toggle('active-pos', inPos);
    negBtn.textContent = inNeg ? '✓ Neg' : '+ Neg';
    negBtn.classList.toggle('active-neg', inNeg);
  }

  async _openPreviewPopup(row) {
    const source = this.getSource();
    if (!source || !row) return;
    this._popupRow = row;
    this._popupMode = 'rendered';
    const reqId = ++this._popupRequestId;

    const popupEl = this._q('#cc-article-popup');
    const titleEl = this._q('#cc-popup-title');
    const metaEl = this._q('#cc-popup-meta');
    const bodyEl = this._q('#cc-popup-body');
    const rawEl = this._q('#cc-popup-raw');
    const openLink = this._q('#cc-popup-open-link');

    titleEl.textContent = row.article.title;
    openLink.setAttribute('href', articleHash(row.article.title));
    const ratioStr = row.customRatio ? `${row.customRatio.toFixed(2)}×` : '—';
    const gainStr = Number.isFinite(row.gainPct)
      ? `${row.gainPct >= 0 ? '+' : ''}${row.gainPct.toFixed(1)}%`
      : '—';
    metaEl.innerHTML =
      `<span>Raw: <strong>${row.rawBytes ? fmtBytes(row.rawBytes) : '—'}</strong></span>` +
      `<span>Archive: <strong>${row.sfxBytes ? fmtBytes(row.sfxBytes) : '—'}</strong></span>` +
      `<span>Pos: <strong>${row.customBytes ? fmtBytes(row.customBytes) : '—'}</strong> (${ratioStr}, ${gainStr})</span>` +
      (row.hasNegative
        ? `<span>Neg: <strong>${fmtBytes(row.negBytes)}</strong> (${row.negGainPct >= 0 ? '+' : ''}${row.negGainPct.toFixed(1)}%)</span>`
        : '');
    bodyEl.innerHTML = `<p class="muted">Decoding article via ecdc.wasm&hellip;</p>`;
    rawEl.textContent = '';
    this._syncPopupTabs();
    this._syncPopupActionButtons();
    popupEl.hidden = false;

    try {
      const dec = await this._decodeArticleCached(source, row.article, { cache: true });
      if (reqId !== this._popupRequestId || popupEl.hidden) return;
      const { raw, markdown } = this._extractArticleText(row.article, dec.bytes);
      bodyEl.innerHTML = this.renderMarkdown(markdown);
      rawEl.textContent = raw;
      bodyEl.scrollTop = 0;
      rawEl.scrollTop = 0;
    } catch (err) {
      if (reqId !== this._popupRequestId || popupEl.hidden) return;
      bodyEl.innerHTML = `<p style="color:#f87171">Failed to decode article: ${escHtml(err.message)}</p>`;
    }
  }

  _closePreviewPopup() {
    this._popupRequestId++;
    this._popupRow = null;
    const popupEl = this._q('#cc-article-popup');
    if (popupEl) popupEl.hidden = true;
  }

  async _decodeArticleCached(source, article, { cache = true } = {}) {
    const cached = this.decodedCache.get(article.path);
    if (cached) return cached;
    const res = await this.decoder.decodeArticle(source, article);
    const entry = {
      bytes: res.bytes,
      rawBytes: res.rawBytes,
      sfxBytes: res.sfxBytes,
      codecId: res.codecId,
      codecHandle: res.codecHandle ?? null,
      codecInfo: res.codecInfo ?? null,
    };
    if (cache) {
      if (this.decodedCache.size >= MAX_DECODED_CACHE) {
        for (const key of this.decodedCache.keys()) {
          if (!this.basket.has(key) && !this.negativeBasket.has(key)) {
            this.decodedCache.delete(key);
            break;
          }
        }
        if (this.decodedCache.size >= MAX_DECODED_CACHE) {
          const oldest = this.decodedCache.keys().next().value;
          if (oldest !== undefined) this.decodedCache.delete(oldest);
        }
      }
      this.decodedCache.set(article.path, entry);
    }
    return entry;
  }

  _buildTrainOpts() {
    const strategy = this._q('#cc-strategy')?.value || this.config.strategy;
    const alphabet = this._q('#cc-alphabet')?.value || this.config.alphabet;
    const order = Number(this._q('#cc-order')?.value) || this.config.order;
    const maxStates = Number(this._q('#cc-states')?.value) || this.config.maxStates;
    const framing = this._q('#cc-framing')?.value || this.config.framing || 'eos_delimited';
    const opts = { order, max_states: maxStates, alphabet, strategy, framing };
    if (strategy === 'neural') {
      opts.neural = {
        num_layers: Number(this._q('#cc-nn-layers')?.value) || 2,
        attention_layers: Number(this._q('#cc-nn-attn')?.value) || 1,
        num_heads: Number(this._q('#cc-nn-heads')?.value) || 2,
        context_len: Number(this._q('#cc-nn-ctx')?.value) || 6,
        embed_dim: 16,
        hidden_dim: Number(this._q('#cc-nn-hid')?.value) || 48,
        activation: 'gelu',
        epochs: Number(this._q('#cc-nn-epochs')?.value) || 6,
        learning_rate: 0.01,
        batch_size: 32,
        weight_decay: 1e-4,
        seed: 42,
      };
    } else if (this._q('#cc-lz77')?.value === 'on') {
      opts.lz77 = {
        window_size: Number(this._q('#cc-lz77-win')?.value) || 32768,
        min_match: Number(this._q('#cc-lz77-min')?.value) || 4,
        max_match: Number(this._q('#cc-lz77-max')?.value) || 258,
        max_chain: Number(this._q('#cc-lz77-chain')?.value) || 32,
        lazy_match: this._q('#cc-lz77-lazy')?.value !== '0',
      };
    }
    return opts;
  }

  async trainOnCustomText() {
    const raw = (this._q('#cc-custom-text')?.value || '').trim();
    if (!raw) return this.toast('Paste custom training text first.', 3000);
    const corpusBytes = new TextEncoder().encode(raw);
    const name = this._q('#cc-name').value.trim() || 'Custom Text Codec';
    const opts = this._buildTrainOpts();
    const t0 = performance.now();
    try {
      const info = await this.wasm.train(corpusBytes, opts);
      const trainMs = performance.now() - t0;
      const saved = await this.wasm.saveCodec(info.handle);
      if (this.customCodec?.handle > 0) this.wasm.ecarFreeCodec(this.customCodec.handle);
      this.generation++;
      this.customCodec = {
        id: 'custom-wiki-codec',
        name,
        shortName: `★ ${name}`,
        handle: info.handle,
        info,
        ecdcBytes: saved,
        ecdcBytesLen: saved.length,
        strategy: opts.strategy,
        encoding: opts.alphabet === 'tokens' ? 'bpe-tokens' : opts.alphabet,
        depth: opts.order,
        trainedOnPaths: new Set(),
        trainedArticleCount: 0,
        trainedBytes: corpusBytes.length,
        trainMs,
        generation: this.generation,
      };
      this.toast(
        `Trained "${name}" (v${this.generation}) on ${fmtBytes(corpusBytes.length)} custom text in ${trainMs.toFixed(0)} ms`
      );
      this.render();
      this.onCodecChanged?.(this.customCodec);
    } catch (err) {
      this.toast(`Training failed: ${err.message}`, 5000);
    }
  }

  async _trainCodecFromArticles(source, articles, { id, name, shortName }) {
    const chunks = [];
    for (const art of articles) {
      const dec = await this._decodeArticleCached(source, art);
      chunks.push(dec.bytes);
    }
    const corpusBytes = concatCorpus(chunks);
    if (!corpusBytes.length) {
      throw new Error('Selected articles produced an empty training corpus');
    }

    const opts = this._buildTrainOpts();
    const t0 = performance.now();
    const info = await this.wasm.train(corpusBytes, opts);
    const trainMs = performance.now() - t0;

    const saved = await this.wasm.saveCodec(info.handle);
    return {
      id,
      name,
      shortName,
      handle: info.handle,
      info,
      ecdcBytes: saved,
      ecdcBytesLen: saved.length,
      strategy: opts.strategy,
      encoding: opts.alphabet === 'tokens' ? 'bpe-tokens' : opts.alphabet,
      depth: opts.order,
      trainedOnPaths: new Set(articles.map((a) => a.path)),
      trainedArticleCount: articles.length,
      trainedBytes: corpusBytes.length,
      trainMs,
    };
  }

  _isNegativeCodecStale() {
    if (this.negativeBasket.size === 0) return false;
    if (!this.negativeCodec) return true;
    const trained = this.negativeCodec.trainedOnPaths;
    if (trained.size !== this.negativeBasket.size) return true;
    for (const path of this.negativeBasket.keys()) {
      if (!trained.has(path)) return true;
    }
    return false;
  }

  async trainOnBasket({ includeNegative = true } = {}) {
    const source = this.getSource();
    if (!source || this.basket.size === 0) return;

    this.stopScan();
    const trainBtn = this._q('#cc-train-btn');
    const retrainBtn = this._q('#cc-retrain-matches-btn');
    trainBtn.disabled = true;
    retrainBtn.disabled = true;
    trainBtn.textContent = 'Training in WASM…';

    try {
      const articles = [...this.basket.values()];
      const name = this._q('#cc-name').value.trim() || 'Custom Wiki Codec';
      const trained = await this._trainCodecFromArticles(source, articles, {
        id: 'custom-wiki-codec',
        name,
        shortName: `★ ${name}`,
      });

      if (this.customCodec?.handle > 0) {
        this.wasm.ecarFreeCodec(this.customCodec.handle);
      }

      this.generation++;
      this.customCodec = { ...trained, generation: this.generation };

      let extraMsg = '';
      if (includeNegative && this.negativeBasket.size > 0 && this._isNegativeCodecStale()) {
        await this._trainNegativeCodecInternal(source, { silent: true });
        if (this.negativeCodec) {
          extraMsg = ` + Negative (v${this.negativeGeneration})`;
        }
      }

      this.toast(
        `Trained "${name}" (v${this.generation}) on ${articles.length} articles (${fmtBytes(trained.trainedBytes)}) in ${trained.trainMs.toFixed(0)} ms${extraMsg}`
      );
      this.render();
      this.onCodecChanged?.(this.customCodec);
    } catch (err) {
      this.toast(`Training failed: ${err.message}`, 5000);
      console.error(err);
    } finally {
      trainBtn.textContent = this.customCodec ? 'Re-train on Basket' : 'Train Custom Codec';
      this.render();
    }
  }

  async _trainNegativeCodecInternal(source, { silent = false } = {}) {
    const articles = [...this.negativeBasket.values()];
    if (!articles.length) return null;

    const baseName = this._q('#cc-name').value.trim() || 'Custom Wiki Codec';
    const name = `${baseName} (Negative)`;
    const trained = await this._trainCodecFromArticles(source, articles, {
      id: 'custom-wiki-codec-negative',
      name,
      shortName: `⊘ ${name}`,
    });

    if (this.negativeCodec?.handle > 0) {
      this.wasm.ecarFreeCodec(this.negativeCodec.handle);
    }

    const wasUntrained = !this.negativeCodec;
    this.negativeGeneration++;
    this.negativeCodec = { ...trained, generation: this.negativeGeneration };

    // Auto-switch match rule to contrastive negative filtering when first training negative codec
    if (wasUntrained && !this.userChangedMatchRule && this.config.matchRule === 'beats-archive') {
      this.config.matchRule = 'beats-negative';
      const mrSel = this._q('#cc-match-rule');
      if (mrSel) mrSel.value = 'beats-negative';
    }

    if (!silent) {
      this.toast(
        `Trained negative codec (v${this.negativeGeneration}) on ${articles.length} article${articles.length === 1 ? '' : 's'} (${fmtBytes(trained.trainedBytes)}) in ${trained.trainMs.toFixed(0)} ms`
      );
    }
    this.onNegativeCodecChanged?.(this.negativeCodec);
    return this.negativeCodec;
  }

  async trainNegativeCodec() {
    const source = this.getSource();
    if (!source || this.negativeBasket.size === 0) return;

    this.stopScan();
    const negBtn = this._q('#cc-train-neg-btn');
    const retrainNegBtn = this._q('#cc-retrain-negatives-btn');
    negBtn.disabled = true;
    retrainNegBtn.disabled = true;
    negBtn.textContent = 'Training Neg…';

    try {
      await this._trainNegativeCodecInternal(source, { silent: false });
      this.render();
      this.onCodecChanged?.(this.customCodec);
    } catch (err) {
      this.toast(`Negative training failed: ${err.message}`, 5000);
      console.error(err);
    } finally {
      this.render();
    }
  }

  _usesNegativeScore() {
    const hasNegData = !!this.negativeCodec || this.scanResults.some((r) => r.hasNegative);
    if (!hasNegData) return false;
    return (
      this.config.matchRule === 'beats-negative' ||
      this.config.matchRule === 'beats-both' ||
      this.config.matchRule === 'top-half'
    );
  }

  _getRowScore(row) {
    if (this._usesNegativeScore() && row.hasNegative && Number.isFinite(row.negGainPct)) {
      return row.negGainPct;
    }
    return row.gainPct;
  }

  _sortScanResults() {
    this.scanResults.sort((a, b) => this._getRowScore(b) - this._getRowScore(a));
  }

  _evalMatch(row, medianScore = 0) {
    if (row.encodeError || !Number.isFinite(row.gainPct)) {
      return false;
    }
    const beatsArchive =
      row.gainPct > 0 && (!(row.interleaved || row.thermoMixed) || row.customSharePct > 0);
    const beatsNegative = row.hasNegative && Number.isFinite(row.negGainPct) && row.negGainPct > 0;

    if (this.config.matchRule === 'beats-archive') {
      return beatsArchive;
    }
    if (this.config.matchRule === 'beats-negative') {
      return row.hasNegative ? beatsNegative : beatsArchive;
    }
    if (this.config.matchRule === 'beats-both') {
      return row.hasNegative ? beatsArchive && beatsNegative : beatsArchive;
    }
    if (this.config.matchRule === 'ratio-1.6') {
      return row.customRatio >= 1.6;
    }
    if (this.config.matchRule === 'ratio-2.0') {
      return row.customRatio >= 2.0;
    }
    if (this.config.matchRule === 'top-half') {
      return this._getRowScore(row) >= medianScore;
    }
    return beatsArchive;
  }

  _insertScanRowSorted(row) {
    this.scanResultsByPath.set(row.article.path, row);
    const arr = this.scanResults;
    const score = this._getRowScore(row);
    let lo = 0;
    let hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (this._getRowScore(arr[mid]) >= score) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    arr.splice(lo, 0, row);
  }

  _getFilteredScanResults() {
    const terms = parseTitleFilterTerms(this.config.titleFilter);
    if (!terms.length) return this.scanResults;
    return this.scanResults.filter((r) => matchesTitleFilter(r.article.title, terms));
  }

  _recomputeMatches(resetSelections = false) {
    if (!this.scanResults.length) return;
    let medianScore = 0;
    if (this.config.matchRule === 'top-half') {
      const finiteCount = this.scanResults.reduce(
        (n, r) => n + (Number.isFinite(this._getRowScore(r)) ? 1 : 0),
        0
      );
      if (finiteCount > 0) {
        // scanResults is sorted descending, so finite values occupy [0..finiteCount-1]
        medianScore = this._getRowScore(this.scanResults[Math.floor((finiteCount - 1) / 2)]) ?? 0;
      }
    }
    for (const r of this.scanResults) {
      r.isMatch = this._evalMatch(r, medianScore);
      if (resetSelections) {
        r.userToggled = false;
      }
      if (!r.userToggled) {
        r.selected = r.isMatch && !r.inTraining && !r.inNegativeTraining;
      }
    }
  }

  async _encodeWithMode(codecHandle, useEos, dec, combineMode, thermoTemp, thermoDecay, token) {
    let encodedBytes = null;
    let interleaved = false;
    let thermoMixed = false;
    let switches = 0;
    let customSharePct = 100;
    let thermoEntropy = 0;
    let combineFallback = null;
    let encodeError = null;

    if (dec.bytes.length === 0) {
      return {
        encodedBytes,
        interleaved,
        thermoMixed,
        switches,
        customSharePct,
        thermoEntropy,
        combineFallback,
        encodeError: 'Empty article',
      };
    }

    if (combineMode === 'interleave') {
      if (dec.codecHandle > 0) {
        try {
          const trace = await this.wasm.interleaveTrace(dec.codecHandle, codecHandle, dec.bytes, {
            useEos,
          });
          if (token !== this.scanToken) return null;
          encodedBytes = trace.encoded_bytes;
          interleaved = true;
          switches = trace.switches || 0;
          const totalSyms = trace.total_symbols || 0;
          const customSyms = trace.codec_symbol_counts?.[1] || 0;
          customSharePct = totalSyms > 0 ? (customSyms / totalSyms) * 100 : 0;
        } catch (ilErr) {
          combineFallback = ilErr?.message || 'Incompatible alphabet';
        }
      } else {
        combineFallback = 'No original archive codec';
      }
    } else if (combineMode === 'thermo') {
      if (dec.codecHandle > 0) {
        try {
          const trace = await this.wasm.thermoMixTrace(dec.codecHandle, codecHandle, dec.bytes, {
            useEos,
            temperature: thermoTemp,
            decay: thermoDecay,
          });
          if (token !== this.scanToken) return null;
          encodedBytes = trace.encoded_bytes;
          thermoMixed = true;
          customSharePct = (trace.mean_weights?.[1] || 0) * 100;
          thermoEntropy = trace.mean_weight_entropy || 0;
        } catch (mixErr) {
          combineFallback = mixErr?.message || 'Requires compatible arithmetic/range codecs';
        }
      } else {
        combineFallback = 'No original archive codec';
      }
    }

    if (!interleaved && !thermoMixed) {
      try {
        const enc = await this.wasm.encode(codecHandle, dec.bytes, useEos);
        if (token !== this.scanToken) return null;
        encodedBytes = enc.bytes.length;
      } catch (encErr) {
        encodeError = encErr?.message || 'Encode failed';
      }
    }

    return {
      encodedBytes,
      interleaved,
      thermoMixed,
      switches,
      customSharePct,
      thermoEntropy,
      combineFallback,
      encodeError,
    };
  }

  stopScan() {
    const wasScanning = this.scanning;
    this.scanToken++;
    this.scanning = false;
    const stopBtn = this._q('#cc-stop-scan-btn');
    const scanBtn = this._q('#cc-scan-btn');
    if (stopBtn) stopBtn.hidden = true;
    if (scanBtn) scanBtn.disabled = !this.customCodec;
    if (wasScanning) {
      if (this.config.matchRule === 'top-half') {
        this._recomputeMatches();
      }
      this._renderScanTable();
    }
  }

  async startScan() {
    const source = this.getSource();
    if (!source || !this.customCodec?.handle) return;

    // If negative samples were accumulated but negative codec hasn't been trained yet (or is stale),
    // automatically train/update it so the filtered search uses the latest negative examples.
    if (this.negativeBasket.size > 0 && this._isNegativeCodecStale()) {
      try {
        await this._trainNegativeCodecInternal(source, { silent: false });
        this._renderCodecStatus();
      } catch (err) {
        this.toast(`Negative codec auto-train failed: ${err.message}`, 4500);
      }
    }

    const token = ++this.scanToken;
    this.scanning = true;
    this.scanResults = [];
    this.scanResultsByPath.clear();
    this.displayLimit = DEFAULT_DISPLAY_ROWS;

    const progBox = this._q('#cc-scan-progress');
    const progText = this._q('#cc-scan-text');
    const progPct = this._q('#cc-scan-pct');
    const progFill = this._q('#cc-scan-fill');
    const scanBtn = this._q('#cc-scan-btn');
    const stopBtn = this._q('#cc-stop-scan-btn');

    progBox.hidden = false;
    scanBtn.disabled = true;
    stopBtn.hidden = false;
    this._renderScanTable();

    const trainedPaths = this.customCodec.trainedOnPaths;
    const negTrainedPaths = this.negativeCodec?.trainedOnPaths ?? new Set();
    const filterTerms = parseTitleFilterTerms(this.config.titleFilter);
    const candidates = source.articles.filter(
      (a) =>
        (this.config.includeTrained ||
          (!trainedPaths.has(a.path) && !negTrainedPaths.has(a.path))) &&
        matchesTitleFilter(a.title, filterTerms)
    );
    const totalCandidates = candidates.length;
    const limit =
      this.config.scanLimit > 0
        ? Math.min(this.config.scanLimit, totalCandidates)
        : totalCandidates;

    if (limit === 0) {
      this.scanning = false;
      stopBtn.hidden = true;
      scanBtn.disabled = false;
      progFill.style.width = '100%';
      progPct.textContent = '100%';
      progText.textContent = filterTerms.length
        ? `No archive articles match filter "${this.config.titleFilter.trim()}".`
        : 'No eligible archive articles to scan.';
      this._renderScanTable();
      return;
    }

    // Lazy Fisher-Yates index pool: uniform random sampling without replacement
    // for both finite limits and unending ("all archive") scans, with O(1) per step.
    const pool = new Uint32Array(totalCandidates);
    for (let k = 0; k < totalCandidates; k++) pool[k] = k;

    const useEos = this.customCodec.info?.framing === 'eos_delimited';
    const negCodec = this.negativeCodec?.handle > 0 ? this.negativeCodec : null;
    const negUseEos = negCodec?.info?.framing === 'eos_delimited';
    const combineMode = this.config.combineMode;
    const thermoTemp = this.config.thermoTemperature;
    const thermoDecay = this.config.thermoDecay;
    const modePrefix =
      (negCodec ? 'contrastive ' : '') +
      (combineMode === 'interleave'
        ? 'interleaved '
        : combineMode === 'thermo'
          ? 'thermo-mixed '
          : '');
    let lastYieldAt = performance.now();
    let lastRenderAt = 0;

    for (let i = 0; i < limit; i++) {
      if (token !== this.scanToken) return;
      const swapIdx = i + Math.floor(Math.random() * (totalCandidates - i));
      const picked = pool[swapIdx];
      pool[swapIdx] = pool[i];
      const art = candidates[picked];

      const now = performance.now();
      if (i === 0 || now - lastYieldAt >= SCAN_YIELD_INTERVAL_MS) {
        const pct = Math.round((i / Math.max(1, limit)) * 100);
        progText.textContent = `Random ${modePrefix}scan ${i + 1}/${limit}: ${art.title}…`;
        progPct.textContent = `${pct}%`;
        progFill.style.width = `${Math.max(3, pct)}%`;
        await yieldToBrowser();
        if (token !== this.scanToken) return;
        lastYieldAt = performance.now();
      }

      const inTraining = trainedPaths.has(art.path);
      const inNegativeTraining = negTrainedPaths.has(art.path);
      try {
        // Avoid filling decodedCache during large scans unless already in positive or negative basket
        const dec = await this._decodeArticleCached(source, art, {
          cache: this.basket.has(art.path) || this.negativeBasket.has(art.path),
        });
        if (token !== this.scanToken) return;

        const rawBytes = dec.bytes.length;
        const sfxBytes = dec.sfxBytes || rawBytes;

        const posEnc = await this._encodeWithMode(
          this.customCodec.handle,
          useEos,
          dec,
          combineMode,
          thermoTemp,
          thermoDecay,
          token
        );
        if (!posEnc) return;

        let negBytes = null;
        let negEncodeError = null;
        if (negCodec && rawBytes > 0) {
          const negEnc = await this._encodeWithMode(
            negCodec.handle,
            negUseEos,
            dec,
            combineMode,
            thermoTemp,
            thermoDecay,
            token
          );
          if (!negEnc) return;
          negBytes = negEnc.encodedBytes;
          negEncodeError = negEnc.encodeError;
        }

        const customBytes = posEnc.encodedBytes;
        const encodeError = posEnc.encodeError;
        const hasCustom = customBytes != null && encodeError == null;
        const hasNegative = hasCustom && negBytes != null && negEncodeError == null;
        const customRatio = hasCustom ? rawBytes / Math.max(1, customBytes) : null;
        const negRatio = hasNegative ? rawBytes / Math.max(1, negBytes) : null;
        const archiveRatio = rawBytes / Math.max(1, sfxBytes);
        const bitsPerByte = hasCustom ? (customBytes * 8) / Math.max(1, rawBytes) : null;
        const gainPct = hasCustom
          ? ((sfxBytes - customBytes) / Math.max(1, sfxBytes)) * 100
          : -Infinity;
        const negGainPct = hasNegative
          ? ((negBytes - customBytes) / Math.max(1, negBytes)) * 100
          : -Infinity;
        const negBitsDelta = hasNegative
          ? ((negBytes - customBytes) * 8) / Math.max(1, rawBytes)
          : null;

        const row = {
          article: art,
          rawBytes,
          sfxBytes,
          customBytes,
          negBytes,
          hasNegative,
          customRatio,
          negRatio,
          archiveRatio,
          bitsPerByte,
          gainPct,
          negGainPct,
          negBitsDelta,
          inTraining,
          inNegativeTraining,
          interleaved: posEnc.interleaved,
          thermoMixed: posEnc.thermoMixed,
          switches: posEnc.switches,
          customSharePct: posEnc.customSharePct,
          thermoTemp,
          thermoEntropy: posEnc.thermoEntropy,
          combineFallback: posEnc.combineFallback,
          encodeError,
          negEncodeError,
          isMatch: false,
          selected: false,
          userToggled: false,
        };
        if (this.config.matchRule !== 'top-half') {
          row.isMatch = this._evalMatch(row);
          row.selected = row.isMatch && !row.inTraining && !row.inNegativeTraining;
        }
        this._insertScanRowSorted(row);
      } catch (err) {
        console.warn(`Scan decode failed for ${art.title}:`, err);
        this._insertScanRowSorted({
          article: art,
          rawBytes: art.rawBytes ?? 0,
          sfxBytes: art.sfxBytes ?? 0,
          customBytes: null,
          negBytes: null,
          hasNegative: false,
          customRatio: null,
          negRatio: null,
          archiveRatio: null,
          bitsPerByte: null,
          gainPct: -Infinity,
          negGainPct: -Infinity,
          negBitsDelta: null,
          inTraining,
          inNegativeTraining,
          interleaved: false,
          thermoMixed: false,
          switches: 0,
          customSharePct: 0,
          thermoTemp,
          thermoEntropy: 0,
          combineFallback: null,
          encodeError: err?.message || 'Decode failed',
          negEncodeError: null,
          isMatch: false,
          selected: false,
          userToggled: false,
        });
      }

      const renderNow = performance.now();
      if (i < 8 || renderNow - lastRenderAt >= SCAN_RENDER_INTERVAL_MS) {
        if (this.config.matchRule === 'top-half') {
          this._recomputeMatches();
        }
        this._renderScanTable();
        lastRenderAt = performance.now();
      }
    }

    if (token !== this.scanToken) return;
    if (this.config.matchRule === 'top-half') {
      this._recomputeMatches();
    }
    this.scanning = false;
    stopBtn.hidden = true;
    scanBtn.disabled = false;
    progFill.style.width = '100%';
    progPct.textContent = '100%';
    const matches = this.scanResults.filter((r) => r.isMatch).length;
    progText.textContent = `Scan complete: ${matches} of ${this.scanResults.length} randomly scanned articles match${negCodec ? ' (contrastive vs negative codec)' : ''}.`;
    this._renderScanTable();
  }

  render() {
    this._renderBasket();
    this._renderCodecStatus();
    this._renderScanTable();
  }

  _renderBasket() {
    // Positive sample collection
    const items = [...this.basket.values()];
    const count = items.length;
    const totalRaw = items.reduce((acc, a) => acc + (a.rawBytes || 0), 0);
    this._q('#cc-basket-meta').textContent =
      `${count} article${count === 1 ? '' : 's'} selected${totalRaw > 0 ? ` · ~${fmtBytes(totalRaw)}` : ''}`;
    this._q('#cc-clear-basket').disabled = count === 0;
    this._q('#cc-train-btn').disabled = count === 0;
    this._q('#cc-basket-empty').hidden = count > 0;

    const ul = this._q('#cc-basket-list');
    ul.innerHTML = items
      .map(
        (a) => `
        <li class="basket-item">
          <a href="${articleHash(a.title)}" class="basket-link" data-path="${escHtml(a.path)}">${escHtml(a.title)}</a>
          <span class="basket-right">
            <span class="muted">${a.rawBytes ? fmtBytes(a.rawBytes) : ''}</span>
            <button type="button" class="chip-rm basket-rm" data-path="${escHtml(a.path)}" title="Remove">&times;</button>
          </span>
        </li>`
      )
      .join('');

    ul.querySelectorAll('.basket-link').forEach((el) => {
      el.addEventListener('click', (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
        e.preventDefault();
        const art = this.basket.get(el.dataset.path);
        if (art) this.onOpenArticle?.(art);
      });
    });
    ul.querySelectorAll('.basket-rm').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.removeArticle(btn.dataset.path);
      });
    });

    // Negative sample collection
    const negItems = [...this.negativeBasket.values()];
    const negCount = negItems.length;
    const negTotalRaw = negItems.reduce((acc, a) => acc + (a.rawBytes || 0), 0);
    this._q('#cc-neg-basket-meta').textContent =
      `${negCount} negative article${negCount === 1 ? '' : 's'}${negTotalRaw > 0 ? ` · ~${fmtBytes(negTotalRaw)}` : ''}`;
    this._q('#cc-clear-neg-basket').disabled = negCount === 0;
    this._q('#cc-train-neg-btn').disabled = negCount === 0;
    this._q('#cc-neg-basket-empty').hidden = negCount > 0;

    const negUl = this._q('#cc-neg-basket-list');
    negUl.innerHTML = negItems
      .map(
        (a) => `
        <li class="basket-item basket-item-neg">
          <a href="${articleHash(a.title)}" class="basket-link" data-path="${escHtml(a.path)}">${escHtml(a.title)}</a>
          <span class="basket-right">
            <span class="muted">${a.rawBytes ? fmtBytes(a.rawBytes) : ''}</span>
            <button type="button" class="chip-rm neg-basket-rm" data-path="${escHtml(a.path)}" title="Remove">&times;</button>
          </span>
        </li>`
      )
      .join('');

    negUl.querySelectorAll('.basket-link').forEach((el) => {
      el.addEventListener('click', (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
        e.preventDefault();
        const art = this.negativeBasket.get(el.dataset.path);
        if (art) this.onOpenArticle?.(art);
      });
    });
    negUl.querySelectorAll('.neg-basket-rm').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.removeNegative(btn.dataset.path);
      });
    });
  }

  _renderCodecStatus() {
    const pill = this._q('#cc-status-pill');
    const summary = this._q('#cc-codec-summary');
    const dlBtn = this._q('#cc-download-btn');
    const benchBtn = this._q('#cc-test-bench-btn');
    if (benchBtn) benchBtn.disabled = !this.customCodec;
    const discBtn = this._q('#cc-discard-btn');
    const scanBtn = this._q('#cc-scan-btn');
    const trainBtn = this._q('#cc-train-btn');

    if (!this.customCodec) {
      pill.textContent = 'Not Trained';
      pill.className = 'pill pill-muted';
      summary.hidden = true;
      dlBtn.disabled = true;
      discBtn.disabled = true;
      scanBtn.disabled = true;
      trainBtn.textContent = 'Train Custom Codec';
    } else {
      const c = this.customCodec;
      pill.textContent = `Active · v${c.generation}`;
      pill.className = 'pill pill-green';
      dlBtn.disabled = false;
      discBtn.disabled = false;
      scanBtn.disabled = this.scanning;
      trainBtn.textContent = 'Re-train on Basket';

      summary.hidden = false;
      summary.innerHTML = [
        ['Positive Codec', `v${c.generation}`, c.name],
        ['Positive Set', `${c.trainedArticleCount} articles`, fmtBytes(c.trainedBytes)],
        ['Model Size', fmtBytes(c.ecdcBytesLen), `${c.strategy} · n=${c.depth}`],
        ['Train Time', `${c.trainMs.toFixed(0)} ms`, `${c.encoding}`],
      ]
        .map(
          ([k, v, sub]) =>
            `<div class="kpi-card"><div class="kpi-label">${escHtml(k)}</div><div class="kpi-val">${escHtml(v)}</div><div class="kpi-sub">${escHtml(sub)}</div></div>`
        )
        .join('');
    }

    const negPill = this._q('#cc-neg-status-pill');
    const negSummary = this._q('#cc-neg-codec-summary');
    const negDlBtn = this._q('#cc-download-neg-btn');
    const negDiscBtn = this._q('#cc-discard-neg-btn');
    const negTrainBtn = this._q('#cc-train-neg-btn');
    const negStale = this._isNegativeCodecStale();

    if (!this.negativeCodec) {
      negPill.textContent =
        this.negativeBasket.size > 0
          ? `Neg: ${this.negativeBasket.size} Queued`
          : 'Neg: Not Trained';
      negPill.className = this.negativeBasket.size > 0 ? 'pill pill-amber' : 'pill pill-muted';
      negSummary.hidden = true;
      negDlBtn.disabled = true;
      negDiscBtn.disabled = true;
      negTrainBtn.textContent = 'Train Negative Codec';
    } else {
      const nc = this.negativeCodec;
      negPill.textContent = negStale
        ? `Neg: v${nc.generation} (Stale)`
        : `Neg: Active · v${nc.generation}`;
      negPill.className = negStale ? 'pill pill-amber' : 'pill pill-red';
      negDlBtn.disabled = false;
      negDiscBtn.disabled = false;
      negTrainBtn.textContent = negStale
        ? 'Re-train Negative (Updated)'
        : 'Re-train Negative Codec';

      negSummary.hidden = false;
      negSummary.innerHTML = [
        ['Negative Codec', `v${nc.generation}`, nc.name],
        ['Negative Set', `${nc.trainedArticleCount} articles`, fmtBytes(nc.trainedBytes)],
        ['Neg Model Size', fmtBytes(nc.ecdcBytesLen), `${nc.strategy} · n=${nc.depth}`],
        ['Train Time', `${nc.trainMs.toFixed(0)} ms`, `${nc.encoding}`],
      ]
        .map(
          ([k, v, sub]) =>
            `<div class="kpi-card kpi-card-neg"><div class="kpi-label">${escHtml(k)}</div><div class="kpi-val">${escHtml(v)}</div><div class="kpi-sub">${escHtml(sub)}</div></div>`
        )
        .join('');
    }
  }

  _renderScanTable() {
    const tbody = this._q('#cc-scan-tbody');
    const kpis = this._q('#cc-scan-kpis');
    const addBtn = this._q('#cc-add-matches-btn');
    const addNegBtn = this._q('#cc-add-negatives-btn');
    const retrainBtn = this._q('#cc-retrain-matches-btn');
    const retrainNegBtn = this._q('#cc-retrain-negatives-btn');

    const totalScanned = this.scanResults.length;
    const filtered = this._getFilteredScanResults();
    const hasFilter = parseTitleFilterTerms(this.config.titleFilter).length > 0;
    const showNegCols = !!this.negativeCodec || this.scanResults.some((r) => r.hasNegative);
    const colSpan = showNegCols ? 12 : 10;

    const negSizeTh = this._q('#cc-col-neg-size');
    const negGainTh = this._q('#cc-col-neg-gain');
    if (negSizeTh) negSizeTh.hidden = !showNegCols;
    if (negGainTh) negGainTh.hidden = !showNegCols;

    let selectedCount = 0;
    let matchCount = 0;
    let ratioSum = 0;
    let encodedCount = 0;
    let best = null;
    for (let i = 0; i < totalScanned; i++) {
      const r = this.scanResults[i];
      if (r.selected) selectedCount++;
      if (r.isMatch) matchCount++;
      if (!r.encodeError && Number.isFinite(r.gainPct)) {
        if (!best) best = r;
        ratioSum += r.customRatio;
        encodedCount++;
      }
    }

    let filteredSelectedCount = 0;
    for (let i = 0; i < filtered.length; i++) {
      if (filtered[i].selected) filteredSelectedCount++;
    }
    const selectAllChk = this._q('#cc-select-all-matches');
    if (selectAllChk) {
      selectAllChk.checked = filtered.length > 0 && filteredSelectedCount === filtered.length;
      selectAllChk.indeterminate =
        filteredSelectedCount > 0 && filteredSelectedCount < filtered.length;
    }
    addBtn.disabled = selectedCount === 0;
    addNegBtn.disabled = selectedCount === 0;
    retrainBtn.disabled = selectedCount === 0;
    retrainNegBtn.disabled = selectedCount === 0;
    addBtn.textContent = selectedCount > 0 ? `Add (${selectedCount}) → Pos` : 'Add Selected → Pos';
    addNegBtn.textContent =
      selectedCount > 0 ? `Add (${selectedCount}) → Neg` : 'Add Selected → Neg';
    retrainBtn.textContent =
      selectedCount > 0 ? `Re-train Pos (${selectedCount})` : 'Re-train Pos on Selected';
    retrainNegBtn.textContent =
      selectedCount > 0 ? `Re-train Neg (${selectedCount})` : 'Re-train Neg on Selected';

    if (!totalScanned) {
      kpis.hidden = true;
      tbody.innerHTML = `<tr><td colspan="${colSpan}" class="muted" style="text-align:center;padding:18px">${
        this.scanning
          ? 'Streaming random articles through ecdc.wasm…'
          : 'Train a prototype custom codec above, then run a streaming scan to discover matching articles.'
      }</td></tr>`;
      return;
    }

    const avgRatio = encodedCount > 0 ? ratioSum / encodedCount : null;
    const useNeg = this._usesNegativeScore();

    kpis.hidden = false;
    kpis.innerHTML = [
      [
        'Scanned',
        `${totalScanned} articles`,
        hasFilter
          ? `${filtered.length} match title filter · ${matchCount} match`
          : `${matchCount} matching`,
      ],
      [
        useNeg ? 'Best Pos vs Neg' : 'Best Gain',
        best
          ? useNeg && best.hasNegative
            ? `${best.negGainPct >= 0 ? '+' : ''}${best.negGainPct.toFixed(1)}%`
            : `${best.gainPct >= 0 ? '+' : ''}${best.gainPct.toFixed(1)}%`
          : '—',
        best ? best.article.title : 'No encodable articles',
      ],
      [
        'Best Ratio',
        best ? `${fmtNum(best.customRatio, 2)}×` : '—',
        best ? `${best.bitsPerByte.toFixed(2)} b/B` : '',
      ],
      [
        'Mean Ratio',
        avgRatio != null ? `${fmtNum(avgRatio, 2)}×` : '—',
        `${selectedCount} selected`,
      ],
    ]
      .map(
        ([k, v, sub]) =>
          `<div class="kpi-card"><div class="kpi-label">${escHtml(k)}</div><div class="kpi-val">${escHtml(v)}</div><div class="kpi-sub">${escHtml(sub)}</div></div>`
      )
      .join('');

    const colHead = this._q('#cc-col-custom-size');
    if (colHead) {
      const anyThermo =
        this.config.combineMode === 'thermo' || this.scanResults.some((r) => r.thermoMixed);
      const anyInterleaved =
        this.config.combineMode === 'interleave' || this.scanResults.some((r) => r.interleaved);
      colHead.textContent = anyThermo
        ? 'Mixed Size'
        : anyInterleaved
          ? 'Interleaved Size'
          : 'Pos Size';
    }

    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="${colSpan}" class="muted" style="text-align:center;padding:18px">No scanned articles match filter "${escHtml(this.config.titleFilter.trim())}". Click <strong>Start Streaming Scan</strong> to sample matching articles from the archive.</td></tr>`;
      return;
    }

    const visibleCount = Math.min(filtered.length, this.displayLimit);
    const rowsHtml = new Array(visibleCount);
    for (let i = 0; i < visibleCount; i++) {
      const r = filtered[i];
      const pathAttr = escHtml(r.article.path);
      const inBasket = this.basket.has(r.article.path);
      const inNeg = this.negativeBasket.has(r.article.path);
      const hasCustom = !r.encodeError && Number.isFinite(r.gainPct);
      const gainStr = hasCustom ? `${r.gainPct >= 0 ? '+' : ''}${r.gainPct.toFixed(1)}%` : 'N/A';
      const gainCls = hasCustom ? (r.gainPct > 0 ? 'gain-pos' : 'gain-neg') : 'muted';
      const negGainStr = r.hasNegative
        ? `${r.negGainPct >= 0 ? '+' : ''}${r.negGainPct.toFixed(1)}%`
        : '—';
      const negGainCls = r.hasNegative ? (r.negGainPct > 0 ? 'gain-pos' : 'gain-neg') : 'muted';
      const sizeSub = r.encodeError
        ? `<div class="muted" style="font-size:11px" title="${escHtml(r.encodeError)}">unencodable</div>`
        : r.thermoMixed
          ? `<div class="muted" style="font-size:11px" title="Boltzmann thermodynamic mix · mean weight entropy ${r.thermoEntropy.toFixed(2)} bits">${r.customSharePct.toFixed(0)}% custom · T=${r.thermoTemp}</div>`
          : r.interleaved
            ? `<div class="muted" style="font-size:11px">${r.customSharePct.toFixed(0)}% custom · ${r.switches} sw</div>`
            : r.combineFallback
              ? `<div class="muted" style="font-size:11px" title="${escHtml(r.combineFallback)}">standalone</div>`
              : '';
      const matchPill = r.encodeError
        ? `<span class="pill pill-muted" title="${escHtml(r.encodeError)}">Incompatible</span>`
        : r.isMatch
          ? `<span class="pill pill-green">${showNegCols ? 'Pos Match' : 'Benefit'}</span>`
          : r.hasNegative && r.negGainPct < 0
            ? '<span class="pill pill-red">Neg Match</span>'
            : '<span class="pill pill-muted">Below</span>';
      const negSizeCell = showNegCols
        ? `<td class="num">${r.hasNegative ? fmtBytes(r.negBytes) : '—'}</td>`
        : '';
      const negGainCell = showNegCols
        ? `<td class="num ${negGainCls}"${r.hasNegative ? ` title="Positive saves ${r.negBitsDelta.toFixed(2)} bits/byte vs Negative"` : ''}>${negGainStr}</td>`
        : '';
      rowsHtml[i] = `
          <tr class="${r.isMatch ? 'scan-match' : r.hasNegative && r.negGainPct < 0 ? 'scan-neg-match' : ''}">
            <td><input type="checkbox" class="scan-chk" data-path="${pathAttr}" ${r.selected ? 'checked' : ''} /></td>
            <td class="scan-title-cell">
              <a href="${articleHash(r.article.title)}" class="scan-art-link" data-path="${pathAttr}"><strong>${escHtml(r.article.title)}</strong></a>
              ${r.inTraining ? ' <span class="pill pill-green">Pos Trained</span>' : ''}
              ${r.inNegativeTraining ? ' <span class="pill pill-red">Neg Trained</span>' : ''}
            </td>
            <td class="num">${r.rawBytes ? fmtBytes(r.rawBytes) : '—'}</td>
            <td class="num">${r.sfxBytes ? fmtBytes(r.sfxBytes) : '—'}</td>
            <td class="num">${hasCustom ? `<strong>${fmtBytes(r.customBytes)}</strong>` : '—'}${sizeSub}</td>
            ${negSizeCell}
            <td class="num">${hasCustom ? `<strong>${r.customRatio.toFixed(2)}×</strong>` : '—'}</td>
            <td class="num">${hasCustom ? r.bitsPerByte.toFixed(2) : '—'}</td>
            <td class="num ${gainCls}"${r.encodeError ? ` title="${escHtml(r.encodeError)}"` : ''}>${gainStr}</td>
            ${negGainCell}
            <td>${matchPill}</td>
            <td class="scan-action-cell">
              <button type="button" class="btn small scan-show-btn" data-path="${pathAttr}" title="Preview article in popup">Show</button>
              <button type="button" class="btn small scan-basket-btn${inBasket ? ' active-pos' : ''}" data-path="${pathAttr}" title="Add or remove from positive sample collection">${inBasket ? '✓ Pos' : '+ Pos'}</button>
              <button type="button" class="btn small scan-neg-btn${inNeg ? ' active-neg' : ''}" data-path="${pathAttr}" title="Add or remove from negative sample collection">${inNeg ? '✓ Neg' : '+ Neg'}</button>
            </td>
          </tr>`;
    }

    if (filtered.length > visibleCount) {
      const remaining = filtered.length - visibleCount;
      rowsHtml.push(`
        <tr class="scan-more-row">
          <td colspan="${colSpan}" style="text-align:center;padding:12px">
            <span class="muted" style="margin-right:10px">Showing top ${visibleCount} of ${filtered.length} results (sorted by ${useNeg ? 'Pos vs Neg margin' : 'gain'})</span>
            <button type="button" class="btn small" id="cc-show-more-btn">Show ${Math.min(DISPLAY_ROWS_STEP, remaining)} more</button>
            <button type="button" class="btn small" id="cc-show-all-btn" style="margin-left:6px">Show all (${filtered.length})</button>
          </td>
        </tr>`);
    }

    tbody.innerHTML = rowsHtml.join('');
  }
}
