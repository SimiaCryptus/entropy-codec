// Custom Codec Workshop:
// 1) Article "Shopping List" (training basket)
// 2) Single in-browser custom codec training via ecdc.wasm
// 3) Streaming benefit scanner to discover new articles that benefit from the codec
// 4) One-click re-training on matching articles

import { escHtml, fmtBytes, fmtNum } from './codec-library.js';

function yieldToBrowser() {
  return new Promise((resolve) => setTimeout(resolve, 0));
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
    toast,
  }) {
    this.root = rootEl;
    this.wasm = wasm;
    this.decoder = decoder;
    this.getSource = getSource;
    this.onOpenArticle = onOpenArticle;
    this.onBasketChanged = onBasketChanged;
    this.onCodecChanged = onCodecChanged;
    this.toast = toast || (() => {});

    this.basket = new Map(); // article.path -> article
    this.decodedCache = new Map(); // article.path -> { bytes, rawBytes, sfxBytes, codecId }
    this.customCodec = null;
    this.generation = 0;

    this.scanToken = 0;
    this.scanning = false;
    this.scanResults = []; // [{ article, rawBytes, sfxBytes, customBytes, customRatio, archiveRatio, bitsPerByte, gainPct, isMatch, selected, inTraining }]

    this.config = {
      name: 'Custom Wiki Codec',
      strategy: 'range',
      order: 3,
      maxStates: 256,
      alphabet: 'bytes',
      scanLimit: 50,
      matchRule: 'beats-archive', // 'beats-archive' | 'ratio-1.8' | 'ratio-2.0' | 'top-half'
      includeTrained: false,
      interleaveWithOriginal: false,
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
    this.basket.clear();
    this.decodedCache.clear();
    this.scanResults = [];
    if (this.customCodec?.handle > 0) {
      this.wasm.ecarFreeCodec(this.customCodec.handle);
    }
    this.customCodec = null;
    this.generation = 0;
    this.render();
    this.onBasketChanged?.();
    this.onCodecChanged?.(null);
  }

  hasArticle(article) {
    return !!article && this.basket.has(article.path);
  }

  addArticle(article) {
    if (!article || this.basket.has(article.path)) return false;
    this.basket.set(article.path, article);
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

  toggleArticle(article) {
    if (!article) return false;
    if (this.basket.has(article.path)) {
      this.basket.delete(article.path);
      this.render();
      this.onBasketChanged?.();
      return false;
    }
    this.basket.set(article.path, article);
    this.render();
    this.onBasketChanged?.();
    return true;
  }

  getBasketCount() {
    return this.basket.size;
  }

  getCustomCodec() {
    return this.customCodec;
  }

  _renderShell() {
    this.root.innerHTML = `
      <div class="workshop-header">
        <div>
          <h1>Custom Codec Workshop</h1>
          <p class="muted">
            Build a shopping list of Wikipedia articles, train a single custom <code>ecdc.wasm</code> codec in your browser,
            stream-scan the archive for other articles that benefit from it, and re-train on the discovered cluster.
          </p>
        </div>
        <button class="btn small" id="cc-back-article" hidden>&larr; Back to Article</button>
      </div>

      <div class="workshop-grid">
        <!-- 1. Shopping List (Training Basket) -->
        <section class="workshop-card">
          <div class="card-head">
            <div>
              <h3>1. Article Shopping List</h3>
              <span id="cc-basket-meta" class="muted">0 articles selected</span>
            </div>
            <button class="btn small" id="cc-clear-basket" disabled>Clear</button>
          </div>
          <div id="cc-basket-empty" class="empty-hint">
            No articles in your shopping list yet. Click <strong>+ Basket</strong> on articles in the sidebar or article header to add seed articles for training.
          </div>
          <ul id="cc-basket-list" class="basket-list"></ul>
        </section>

        <!-- 2. Prototype Codec Trainer -->
        <section class="workshop-card">
          <div class="card-head">
            <div>
              <h3>2. Prototype Custom Codec</h3>
              <span class="muted">Single active custom slot (browser memory-bounded)</span>
            </div>
            <span id="cc-status-pill" class="pill pill-muted">Not Trained</span>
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
                  <option value="fuzzy_huffman">Fuzzy Huffman</option>
                  <option value="huffman">Canonical Huffman</option>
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
                  <option value="3" selected>3</option>
                  <option value="4">4</option>
                  <option value="5">5</option>
                  <option value="6">6</option>
                </select>
              </label>
              <label class="ctl-label">
                Max States
                <select id="cc-states">
                  <option value="128">128</option>
                  <option value="256" selected>256</option>
                  <option value="512">512</option>
                  <option value="1024">1024</option>
                </select>
              </label>
            </div>

            <div class="btn-row">
              <button class="btn primary" id="cc-train-btn" disabled>Train Custom Codec</button>
              <button class="btn" id="cc-download-btn" disabled>Download .ecdc</button>
              <button class="btn" id="cc-discard-btn" disabled>Discard</button>
            </div>
          </div>

          <div id="cc-codec-summary" class="kpi-strip" style="margin-top:12px" hidden></div>
        </section>
      </div>

      <!-- 3. Streaming Benefit Scanner & Re-train -->
      <section class="workshop-card" style="margin-top:16px">
        <div class="card-head">
          <div>
            <h3>3. Streaming Article Benefit Scanner</h3>
            <span class="muted">
              Streams through archive articles in <code>ecdc.wasm</code> to find new articles that compress better with your custom codec.
            </span>
          </div>
          <div class="toolbar-actions" style="display:flex;gap:8px;flex-wrap:wrap">
            <button class="btn small" id="cc-add-matches-btn" disabled>Add Selected to Basket</button>
            <button class="btn primary small" id="cc-retrain-matches-btn" disabled>Re-train on Selected Articles</button>
          </div>
        </div>

        <div class="scanner-controls">
          <label class="ctl-label">
            Scan Limit
            <select id="cc-scan-limit">
              <option value="25">25 articles</option>
              <option value="50" selected>50 articles</option>
              <option value="150">150 articles</option>
              <option value="0">All archive articles</option>
            </select>
          </label>
          <label class="ctl-label">
            Match Rule
            <select id="cc-match-rule">
              <option value="beats-archive" selected>Beats archive codec (&gt; 0% gain)</option>
              <option value="ratio-1.6">High compression (&ge; 1.6× ratio)</option>
              <option value="ratio-2.0">Very high compression (&ge; 2.0× ratio)</option>
              <option value="top-half">Top 50% of scanned</option>
            </select>
          </label>
          <label class="ctl-check" style="margin-bottom:6px">
            <input type="checkbox" id="cc-include-trained" /> Include training articles
          </label>
          <label class="ctl-check" style="margin-bottom:6px" title="Cyclically interleave each article's original archive codec with your custom codec (requires matching alphabet/tokenizer)">
            <input type="checkbox" id="cc-interleave-original" /> Interleave with original codec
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
          <table class="data-table">
            <thead>
              <tr>
                <th style="width:28px"><input type="checkbox" id="cc-select-all-matches" title="Select all scanned rows" /></th>
                <th>Article (click to browse)</th>
                <th class="num">Raw</th>
                <th class="num">Archive .sfx</th>
                <th class="num" id="cc-col-custom-size">Custom Size</th>
                <th class="num">Custom Ratio</th>
                <th class="num">Bits/Byte</th>
                <th class="num">Gain vs Archive</th>
                <th>Match</th>
                <th></th>
              </tr>
            </thead>
            <tbody id="cc-scan-tbody">
              <tr><td colspan="10" class="muted" style="text-align:center;padding:18px">Train a prototype custom codec above, then run a streaming scan to discover matching articles.</td></tr>
            </tbody>
          </table>
        </div>
      </section>
    `;
  }

  _bindEvents() {
    this._q('#cc-name').addEventListener('input', (e) => {
      this.config.name = e.target.value.trim() || 'Custom Wiki Codec';
      if (this.customCodec) {
        this.customCodec.name = this.config.name;
        this.onCodecChanged?.(this.customCodec);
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
    this._q('#cc-scan-limit').addEventListener('change', (e) => {
      this.config.scanLimit = Number(e.target.value);
    });
    this._q('#cc-match-rule').addEventListener('change', (e) => {
      this.config.matchRule = e.target.value;
      this._recomputeMatches(true);
      this._renderScanTable();
    });
    this._q('#cc-include-trained').addEventListener('change', (e) => {
      this.config.includeTrained = e.target.checked;
    });
    this._q('#cc-interleave-original').addEventListener('change', (e) => {
      this.config.interleaveWithOriginal = e.target.checked;
      const colHead = this._q('#cc-col-custom-size');
      if (colHead) {
        colHead.textContent = e.target.checked ? 'Interleaved Size' : 'Custom Size';
      }
    });

    this._q('#cc-clear-basket').addEventListener('click', () => {
      this.basket.clear();
      this.render();
      this.onBasketChanged?.();
    });

    this._q('#cc-train-btn').addEventListener('click', () => {
      this.trainOnBasket();
    });

    this._q('#cc-download-btn').addEventListener('click', async () => {
      if (!this.customCodec?.handle) return;
      try {
        const bytes = await this.wasm.saveCodec(this.customCodec.handle);
        const blob = new Blob([bytes], { type: 'application/octet-stream' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        const slug = this.customCodec.name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'custom-wiki-codec';
        a.href = url;
        a.download = `${slug}.ecdc`;
        a.click();
        URL.revokeObjectURL(url);
        this.toast(`Downloaded ${slug}.ecdc (${fmtBytes(bytes.length)})`);
      } catch (err) {
        this.toast(`Download failed: ${err.message}`, 4500);
      }
    });

    this._q('#cc-discard-btn').addEventListener('click', () => {
      this.stopScan();
      if (this.customCodec?.handle > 0) {
        this.wasm.ecarFreeCodec(this.customCodec.handle);
      }
      this.customCodec = null;
      this.scanResults = [];
      this.render();
      this.onCodecChanged?.(null);
      this.toast('Discarded custom codec');
    });

    this._q('#cc-scan-btn').addEventListener('click', () => this.startScan());
    this._q('#cc-stop-scan-btn').addEventListener('click', () => this.stopScan());

    this._q('#cc-select-all-matches').addEventListener('change', (e) => {
      const checked = e.target.checked;
      for (const r of this.scanResults) {
        r.selected = checked;
        r.userToggled = true;
      }
      this._renderScanTable();
    });

    this._q('#cc-add-matches-btn').addEventListener('click', () => {
      const selected = this.scanResults.filter((r) => r.selected);
      if (!selected.length) return;
      let added = 0;
      for (const r of selected) {
        if (!this.basket.has(r.article.path)) {
          this.basket.set(r.article.path, r.article);
          added++;
        }
      }
      this.render();
      this.onBasketChanged?.();
      this.toast(`Added ${added} matching article${added === 1 ? '' : 's'} to shopping list`);
    });

    this._q('#cc-retrain-matches-btn').addEventListener('click', async () => {
      const selected = this.scanResults.filter((r) => r.selected);
      if (!selected.length) return;
      for (const r of selected) {
        this.basket.set(r.article.path, r.article);
      }
      this.onBasketChanged?.();
      await this.trainOnBasket();
    });
  }

  setBackButtonHandler(fn) {
    const btn = this._q('#cc-back-article');
    btn.addEventListener('click', fn);
  }

  setHasActiveArticle(has) {
    this._q('#cc-back-article').hidden = !has;
  }

  async _decodeArticleCached(source, article) {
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
    this.decodedCache.set(article.path, entry);
    return entry;
  }

  async trainOnBasket() {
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
      const chunks = [];
      for (const art of articles) {
        const dec = await this._decodeArticleCached(source, art);
        chunks.push(dec.bytes);
      }
      const corpusBytes = concatCorpus(chunks);
      if (!corpusBytes.length) {
        throw new Error('Selected articles produced an empty training corpus');
      }

      const t0 = performance.now();
      const info = await this.wasm.train(corpusBytes, {
        order: this.config.order,
        max_states: this.config.maxStates,
        alphabet: this.config.alphabet,
        strategy: this.config.strategy,
        framing: 'eos_delimited',
      });
      const trainMs = performance.now() - t0;

      const saved = await this.wasm.saveCodec(info.handle);

      if (this.customCodec?.handle > 0) {
        this.wasm.ecarFreeCodec(this.customCodec.handle);
      }

      this.generation++;
      const name = this._q('#cc-name').value.trim() || 'Custom Wiki Codec';
      this.customCodec = {
        id: 'custom-wiki-codec',
        name,
        shortName: `★ ${name}`,
        handle: info.handle,
        info,
        ecdcBytesLen: saved.length,
        strategy: this.config.strategy,
        encoding: this.config.alphabet === 'tokens' ? 'bpe-tokens' : this.config.alphabet,
        depth: this.config.order,
        trainedOnPaths: new Set(articles.map((a) => a.path)),
        trainedArticleCount: articles.length,
        trainedBytes: corpusBytes.length,
        trainMs,
        generation: this.generation,
      };

      this.toast(
        `Trained "${name}" (v${this.generation}) on ${articles.length} articles (${fmtBytes(corpusBytes.length)}) in ${trainMs.toFixed(0)} ms`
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

  _evalMatch(row, medianGain = 0) {
    if (row.encodeError || !Number.isFinite(row.gainPct)) {
      return false;
    }
    if (this.config.matchRule === 'beats-archive') {
      return row.gainPct > 0 && (!row.interleaved || row.customSharePct > 0);
    }
    if (this.config.matchRule === 'ratio-1.6') {
      return row.customRatio >= 1.6;
    }
    if (this.config.matchRule === 'ratio-2.0') {
      return row.customRatio >= 2.0;
    }
    if (this.config.matchRule === 'top-half') {
      return row.gainPct >= medianGain;
    }
    return row.gainPct > 0;
  }

  _recomputeMatches(resetSelections = false) {
    if (!this.scanResults.length) return;
    const gains = this.scanResults
      .map((r) => r.gainPct)
      .filter((g) => Number.isFinite(g))
      .sort((a, b) => a - b);
    const medianGain = gains[Math.floor(gains.length / 2)] ?? 0;
    for (const r of this.scanResults) {
      r.isMatch = this._evalMatch(r, medianGain);
      if (resetSelections) {
        r.userToggled = false;
      }
      if (!r.userToggled) {
        r.selected = r.isMatch && !r.inTraining;
      }
    }
  }

  stopScan() {
    this.scanToken++;
    this.scanning = false;
    const stopBtn = this._q('#cc-stop-scan-btn');
    const scanBtn = this._q('#cc-scan-btn');
    if (stopBtn) stopBtn.hidden = true;
    if (scanBtn) scanBtn.disabled = !this.customCodec;
  }

  async startScan() {
    const source = this.getSource();
    if (!source || !this.customCodec?.handle) return;

    const token = ++this.scanToken;
    this.scanning = true;
    this.scanResults = [];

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
    const candidates = source.articles.filter(
      (a) => this.config.includeTrained || !trainedPaths.has(a.path)
    );
    const limit = this.config.scanLimit > 0 ? Math.min(this.config.scanLimit, candidates.length) : candidates.length;
    const queue = candidates.slice(0, limit);
    const useEos = this.customCodec.info?.framing === 'eos_delimited';
    const interleaveOriginal = !!this.config.interleaveWithOriginal;

    for (let i = 0; i < queue.length; i++) {
      if (token !== this.scanToken) return;
      const art = queue[i];
      const pct = Math.round((i / Math.max(1, queue.length)) * 100);
      progText.textContent = `Streaming ${interleaveOriginal ? 'interleaved ' : ''}scan ${i + 1}/${queue.length}: ${art.title}…`;
      progPct.textContent = `${pct}%`;
      progFill.style.width = `${Math.max(3, pct)}%`;
      await yieldToBrowser();
      if (token !== this.scanToken) return;

      const inTraining = trainedPaths.has(art.path);
      try {
        const dec = await this._decodeArticleCached(source, art);
        if (token !== this.scanToken) return;

        const rawBytes = dec.bytes.length;
        const sfxBytes = dec.sfxBytes || rawBytes;
        let customBytes = null;
        let interleaved = false;
        let switches = 0;
        let customSharePct = 100;
        let interleaveFallback = null;
        let encodeError = null;

        if (rawBytes === 0) {
          encodeError = 'Empty article';
        } else {
          if (interleaveOriginal && dec.codecHandle > 0) {
            try {
              const trace = await this.wasm.interleaveTrace(
                dec.codecHandle,
                this.customCodec.handle,
                dec.bytes,
                { useEos }
              );
              if (token !== this.scanToken) return;
              customBytes = trace.encoded_bytes;
              interleaved = true;
              switches = trace.switches || 0;
              const totalSyms = trace.total_symbols || 0;
              const customSyms = trace.codec_symbol_counts?.[1] || 0;
              customSharePct = totalSyms > 0 ? (customSyms / totalSyms) * 100 : 0;
            } catch (ilErr) {
              interleaveFallback = ilErr?.message || 'Incompatible alphabet';
            }
          } else if (interleaveOriginal) {
            interleaveFallback = 'No original archive codec';
          }

          if (!interleaved) {
            try {
              const enc = await this.wasm.encode(this.customCodec.handle, dec.bytes, useEos);
              if (token !== this.scanToken) return;
              customBytes = enc.bytes.length;
            } catch (encErr) {
              encodeError = encErr?.message || 'Encode failed';
            }
          }
        }

        const hasCustom = customBytes != null && encodeError == null;
        const customRatio = hasCustom ? rawBytes / Math.max(1, customBytes) : null;
        const archiveRatio = rawBytes / Math.max(1, sfxBytes);
        const bitsPerByte = hasCustom ? (customBytes * 8) / Math.max(1, rawBytes) : null;
        const gainPct = hasCustom ? ((sfxBytes - customBytes) / Math.max(1, sfxBytes)) * 100 : -Infinity;

        const row = {
          article: art,
          rawBytes,
          sfxBytes,
          customBytes,
          customRatio,
          archiveRatio,
          bitsPerByte,
          gainPct,
          inTraining,
          interleaved,
          switches,
          customSharePct,
          interleaveFallback,
          encodeError,
          isMatch: false,
          selected: false,
          userToggled: false,
        };
        this.scanResults.push(row);
        this.scanResults.sort((a, b) => b.gainPct - a.gainPct);
        this._recomputeMatches();
        this._renderScanTable();
      } catch (err) {
        console.warn(`Scan decode failed for ${art.title}:`, err);
        this.scanResults.push({
          article: art,
          rawBytes: art.rawBytes ?? 0,
          sfxBytes: art.sfxBytes ?? 0,
          customBytes: null,
          customRatio: null,
          archiveRatio: null,
          bitsPerByte: null,
          gainPct: -Infinity,
          inTraining,
          interleaved: false,
          switches: 0,
          customSharePct: 0,
          interleaveFallback: null,
          encodeError: err?.message || 'Decode failed',
          isMatch: false,
          selected: false,
          userToggled: false,
        });
        this.scanResults.sort((a, b) => b.gainPct - a.gainPct);
        this._recomputeMatches();
        this._renderScanTable();
      }
    }

    if (token !== this.scanToken) return;
    this.scanning = false;
    stopBtn.hidden = true;
    scanBtn.disabled = false;
    progFill.style.width = '100%';
    progPct.textContent = '100%';
    const matches = this.scanResults.filter((r) => r.isMatch).length;
    progText.textContent = `Scan complete: ${matches} of ${this.scanResults.length} scanned articles match.`;
    this._renderScanTable();
  }

  render() {
    this._renderBasket();
    this._renderCodecStatus();
    this._renderScanTable();
  }

  _renderBasket() {
    const items = [...this.basket.values()];
    const count = items.length;
    const totalRaw = items.reduce((acc, a) => acc + (a.rawBytes || 0), 0);
    this._q('#cc-basket-meta').textContent = `${count} article${count === 1 ? '' : 's'} selected${totalRaw > 0 ? ` · ~${fmtBytes(totalRaw)}` : ''}`;
    this._q('#cc-clear-basket').disabled = count === 0;
    this._q('#cc-train-btn').disabled = count === 0;
    this._q('#cc-basket-empty').hidden = count > 0;

    const ul = this._q('#cc-basket-list');
    ul.innerHTML = items
      .map(
        (a) => `
        <li class="basket-item">
          <a href="#" class="basket-link" data-path="${escHtml(a.path)}">${escHtml(a.title)}</a>
          <span class="basket-right">
            <span class="muted">${a.rawBytes ? fmtBytes(a.rawBytes) : ''}</span>
            <button type="button" class="chip-rm basket-rm" data-path="${escHtml(a.path)}" title="Remove">&times;</button>
          </span>
        </li>`
      )
      .join('');

    ul.querySelectorAll('.basket-link').forEach((el) => {
      el.addEventListener('click', (e) => {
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
  }

  _renderCodecStatus() {
    const pill = this._q('#cc-status-pill');
    const summary = this._q('#cc-codec-summary');
    const dlBtn = this._q('#cc-download-btn');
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
      return;
    }

    const c = this.customCodec;
    pill.textContent = `Active · v${c.generation}`;
    pill.className = 'pill pill-green';
    dlBtn.disabled = false;
    discBtn.disabled = false;
    scanBtn.disabled = this.scanning;
    trainBtn.textContent = 'Re-train on Basket';

    summary.hidden = false;
    summary.innerHTML = [
      ['Version', `v${c.generation}`, c.name],
      ['Training Set', `${c.trainedArticleCount} articles`, fmtBytes(c.trainedBytes)],
      ['Model Size', fmtBytes(c.ecdcBytesLen), `${c.strategy} · n=${c.depth}`],
      ['Train Time', `${c.trainMs.toFixed(0)} ms`, `${c.encoding}`],
    ]
      .map(
        ([k, v, sub]) =>
          `<div class="kpi-card"><div class="kpi-label">${escHtml(k)}</div><div class="kpi-val">${escHtml(v)}</div><div class="kpi-sub">${escHtml(sub)}</div></div>`
      )
      .join('');
  }

  _renderScanTable() {
    const tbody = this._q('#cc-scan-tbody');
    const kpis = this._q('#cc-scan-kpis');
    const addBtn = this._q('#cc-add-matches-btn');
    const retrainBtn = this._q('#cc-retrain-matches-btn');

    const selectedCount = this.scanResults.filter((r) => r.selected).length;
    const selectAllChk = this._q('#cc-select-all-matches');
    if (selectAllChk) {
      selectAllChk.checked = this.scanResults.length > 0 && selectedCount === this.scanResults.length;
      selectAllChk.indeterminate = selectedCount > 0 && selectedCount < this.scanResults.length;
    }
    addBtn.disabled = selectedCount === 0;
    retrainBtn.disabled = selectedCount === 0;
    addBtn.textContent = selectedCount > 0 ? `Add Selected (${selectedCount}) to Basket` : 'Add Selected to Basket';
    retrainBtn.textContent = selectedCount > 0 ? `Re-train on Selected (${selectedCount})` : 'Re-train on Selected Articles';

    if (!this.scanResults.length) {
      kpis.hidden = true;
      tbody.innerHTML = `<tr><td colspan="10" class="muted" style="text-align:center;padding:18px">${
        this.scanning
          ? 'Streaming articles through ecdc.wasm…'
          : 'Train a prototype custom codec above, then run a streaming scan to discover matching articles.'
      }</td></tr>`;
      return;
    }

    const matchCount = this.scanResults.filter((r) => r.isMatch).length;
    const encodedRows = this.scanResults.filter((r) => !r.encodeError && Number.isFinite(r.gainPct));
    const best = encodedRows[0] ?? null;
    const avgRatio = encodedRows.length
      ? encodedRows.reduce((s, r) => s + r.customRatio, 0) / encodedRows.length
      : null;

    kpis.hidden = false;
    kpis.innerHTML = [
      ['Scanned', `${this.scanResults.length} articles`, `${matchCount} matching`],
      [
        'Best Gain',
        best ? `${best.gainPct >= 0 ? '+' : ''}${best.gainPct.toFixed(1)}%` : '—',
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
        `${selectedCount} selected for re-train`,
      ],
    ]
      .map(
        ([k, v, sub]) =>
          `<div class="kpi-card"><div class="kpi-label">${escHtml(k)}</div><div class="kpi-val">${escHtml(v)}</div><div class="kpi-sub">${escHtml(sub)}</div></div>`
      )
      .join('');

    const colHead = this._q('#cc-col-custom-size');
    if (colHead) {
      const anyInterleaved = this.config.interleaveWithOriginal || this.scanResults.some((r) => r.interleaved);
      colHead.textContent = anyInterleaved ? 'Interleaved Size' : 'Custom Size';
    }

    tbody.innerHTML = this.scanResults
      .map((r, idx) => {
        const inBasket = this.basket.has(r.article.path);
        const hasCustom = !r.encodeError && Number.isFinite(r.gainPct);
        const gainStr = hasCustom ? `${r.gainPct >= 0 ? '+' : ''}${r.gainPct.toFixed(1)}%` : 'N/A';
        const gainCls = hasCustom ? (r.gainPct > 0 ? 'gain-pos' : 'gain-neg') : 'muted';
        const sizeSub = r.encodeError
          ? `<div class="muted" style="font-size:11px" title="${escHtml(r.encodeError)}">unencodable</div>`
          : r.interleaved
          ? `<div class="muted" style="font-size:11px">${r.customSharePct.toFixed(0)}% custom · ${r.switches} sw</div>`
          : r.interleaveFallback
          ? `<div class="muted" style="font-size:11px" title="${escHtml(r.interleaveFallback)}">standalone</div>`
          : '';
        const matchPill = r.encodeError
          ? `<span class="pill pill-muted" title="${escHtml(r.encodeError)}">Incompatible</span>`
          : r.isMatch
          ? '<span class="pill pill-green">Benefit</span>'
          : '<span class="pill pill-muted">Below</span>';
        return `
          <tr class="${r.isMatch ? 'scan-match' : ''}">
            <td><input type="checkbox" class="scan-chk" data-idx="${idx}" ${r.selected ? 'checked' : ''} /></td>
            <td>
              <a href="#" class="scan-art-link" data-idx="${idx}"><strong>${escHtml(r.article.title)}</strong></a>
              ${r.inTraining ? ' <span class="pill pill-muted">Trained</span>' : ''}
            </td>
            <td class="num">${r.rawBytes ? fmtBytes(r.rawBytes) : '—'}</td>
            <td class="num">${r.sfxBytes ? fmtBytes(r.sfxBytes) : '—'}</td>
            <td class="num">${hasCustom ? `<strong>${fmtBytes(r.customBytes)}</strong>` : '—'}${sizeSub}</td>
            <td class="num">${hasCustom ? `<strong>${r.customRatio.toFixed(2)}×</strong>` : '—'}</td>
            <td class="num">${hasCustom ? r.bitsPerByte.toFixed(2) : '—'}</td>
            <td class="num ${gainCls}"${r.encodeError ? ` title="${escHtml(r.encodeError)}"` : ''}>${gainStr}</td>
            <td>${matchPill}</td>
            <td>
              <button type="button" class="btn small scan-basket-btn" data-idx="${idx}">${inBasket ? '✓ In Basket' : '+ Basket'}</button>
            </td>
          </tr>`;
      })
      .join('');

    tbody.querySelectorAll('.scan-chk').forEach((chk) => {
      chk.addEventListener('change', () => {
        const r = this.scanResults[Number(chk.dataset.idx)];
        if (r) {
          r.selected = chk.checked;
          r.userToggled = true;
          this._renderScanTable();
        }
      });
    });

    tbody.querySelectorAll('.scan-art-link').forEach((a) => {
      a.addEventListener('click', (e) => {
        e.preventDefault();
        const r = this.scanResults[Number(a.dataset.idx)];
        if (r) this.onOpenArticle?.(r.article);
      });
    });

    tbody.querySelectorAll('.scan-basket-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const r = this.scanResults[Number(btn.dataset.idx)];
        if (r) {
          this.toggleArticle(r.article);
          this._renderScanTable();
        }
      });
    });
  }
}
