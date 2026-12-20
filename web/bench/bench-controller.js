// Integrated Codec Test Bench (Consolidates Utility Workbench Tabs 2–9)
// Operates directly on `ActiveCodecStore` (Active Custom Codec, Tree Node Codec,
// Library Codec, or Imported .ecdc) with live Wikipedia context.

import { escHtml, fmtBytes } from '../wiki/codec-library.js';

const textEnc = new TextEncoder();
const textDec = new TextDecoder();

const SORTED_B64_ALPHABET = '-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz';

function bytesToHex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

function hexToBytes(hex) {
  const clean = hex.replace(/\s+/g, '');
  if (clean.length % 2 !== 0) throw new Error('Hex string must have even length');
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) {
    const v = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
    if (Number.isNaN(v)) throw new Error('Invalid hex character');
    out[i] = v;
  }
  return out;
}

function bytesToSortedBase64(bytes) {
  let out = '';
  let i = 0;
  while (i + 3 <= bytes.length) {
    const n = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
    out +=
      SORTED_B64_ALPHABET[(n >>> 18) & 63] +
      SORTED_B64_ALPHABET[(n >>> 12) & 63] +
      SORTED_B64_ALPHABET[(n >>> 6) & 63] +
      SORTED_B64_ALPHABET[n & 63];
    i += 3;
  }
  const rem = bytes.length - i;
  if (rem === 1) {
    const n = bytes[i] << 16;
    out += SORTED_B64_ALPHABET[(n >>> 18) & 63] + SORTED_B64_ALPHABET[(n >>> 12) & 63];
  } else if (rem === 2) {
    const n = (bytes[i] << 16) | (bytes[i + 1] << 8);
    out +=
      SORTED_B64_ALPHABET[(n >>> 18) & 63] +
      SORTED_B64_ALPHABET[(n >>> 12) & 63] +
      SORTED_B64_ALPHABET[(n >>> 6) & 63];
  }
  return out;
}

function sortedBase64ToBytes(str) {
  const clean = str.replace(/\s+/g, '');
  const map = new Map();
  for (let i = 0; i < SORTED_B64_ALPHABET.length; i++) map.set(SORTED_B64_ALPHABET[i], i);
  const out = [];
  let i = 0;
  while (i < clean.length) {
    const c0 = map.get(clean[i++]);
    const c1 = map.get(clean[i++]);
    if (c0 == null || c1 == null) throw new Error('Invalid Sorted Base64 input');
    out.push(((c0 << 2) | (c1 >>> 4)) & 255);
    if (i < clean.length) {
      const c2 = map.get(clean[i++]);
      if (c2 == null) throw new Error('Invalid Sorted Base64 input');
      out.push((((c1 & 15) << 4) | (c2 >>> 2)) & 255);
      if (i < clean.length) {
        const c3 = map.get(clean[i++]);
        if (c3 == null) throw new Error('Invalid Sorted Base64 input');
        out.push((((c2 & 3) << 6) | c3) & 255);
      }
    }
  }
  return new Uint8Array(out);
}

function surprisalColor(bits) {
  if (bits <= 1.5) return 'rgba(52, 211, 153, 0.28)';
  if (bits <= 3.0) return 'rgba(56, 189, 248, 0.26)';
  if (bits <= 5.0) return 'rgba(251, 191, 36, 0.30)';
  if (bits <= 7.5) return 'rgba(249, 115, 22, 0.38)';
  return 'rgba(248, 113, 113, 0.48)';
}

const LAB_LANGUAGES = [
  {
    code: 'en',
    name: 'English',
    corpus:
      'The quick brown fox jumps over the lazy dog. Information theory measures the average surprise of symbols in a language using context-conditioned probability models. '.repeat(
        8
      ),
    sample:
      'The engineers inspected the latency bottlenecks of the distributed service under realistic traffic.',
  },
  {
    code: 'es',
    name: 'Spanish',
    corpus:
      'La teoria de la informacion mide la sorpresa media de los simbolos en un idioma mediante modelos probabilisticos condicionados por el contexto. El veloz murcielago hindu comia feliz cardillo y kiwi. '.repeat(
        8
      ),
    sample:
      'Los ingenieros examinaron los cuellos de botella de rendimiento bajo una carga realista.',
  },
  {
    code: 'fr',
    name: 'French',
    corpus:
      "La theorie de l'information mesure la surprise moyenne des symboles dans une langue a l'aide de modeles probabilistes conditionnes par le contexte. Portez ce vieux whisky au juge blond qui fume. ".repeat(
        8
      ),
    sample:
      "Les ingenieurs ont examine les goulots d'etranglement de performance de l'application.",
  },
  {
    code: 'de',
    name: 'German',
    corpus:
      'Die Informationstheorie misst die mittlere Ueberraschung von Symbolen in einer Sprache mit kontextabhaengigen Wahrscheinlichkeitsmodellen. Zwolf Boxkampfer jagen Viktor quer uber den grossen Sylter Deich. '.repeat(
        8
      ),
    sample:
      'Die Ingenieure untersuchten die Leistungsengpaesse der Anwendung unter realistischer Last.',
  },
  {
    code: 'it',
    name: 'Italian',
    corpus:
      "La teoria dell'informazione misura la sorpresa media dei simboli in una lingua tramite modelli probabilistici condizionati dal contesto. Quel vituperabile xenofobo zelante assaggia il whisky ed esclama alleluja. ".repeat(
        8
      ),
    sample:
      'Gli ingegneri hanno analizzato i colli di bottiglia delle prestazioni sotto carico realistico.',
  },
  {
    code: 'pt',
    name: 'Portuguese',
    corpus:
      'A teoria da informacao mede a surpresa media dos simbolos em um idioma usando modelos probabilisticos condicionados pelo contexto. Bancos futeis pagavam-lhe queijo, whisky e xadrez. '.repeat(
        8
      ),
    sample:
      'Os engenheiros investigaram os gargalos de desempenho do aplicativo sob carga realista.',
  },
];

function renderMetrics(el, pairs) {
  el.innerHTML = pairs
    .map(
      ([k, v]) =>
        `<div class="metric"><div class="k">${escHtml(k)}</div><div class="v">${escHtml(v)}</div></div>`
    )
    .join('');
}

export class BenchController {
  constructor({
    rootEl,
    backend,
    wasm,
    codecStore,
    getTreeStore,
    getCurrentArticle,
    getSelectedNodeId,
    getBasketArticles,
    decodeArticle,
    onSelectTreeNode,
    toast,
  }) {
    this.root = rootEl;
    this.backend = backend;
    this.wasm = wasm || backend;
    this.codecStore = codecStore;
    this.getTreeStore = getTreeStore;
    this.getCurrentArticle = getCurrentArticle;
    this.getSelectedNodeId = getSelectedNodeId;
    this.getBasketArticles = getBasketArticles;
    this.decodeArticle = decodeArticle;
    this.onSelectTreeNode = onSelectTreeNode;
    this.toast = toast || (() => {});

    this.activeSubTab = 'encode';
    this.lastEncodedBytes = null;
    this.lastSymbolCount = 0;
    this.lastHistContent = '';
    this.lastHistFormat = 'svg';
    this.langSuite = null;
    this.mcBank = [];
    this.mcResultHandle = null;
    this.ecarQueue = [];
    this.ecarOpenedBytes = null;

    this._renderShell();
    this._bindEvents();
    this.codecStore.onChange(() => this._syncActiveCodecBanner());
    this._syncActiveCodecBanner();
  }

  _q(sel) {
    return this.root.querySelector(sel);
  }

  _renderShell() {
    this.root.innerHTML = `
      <div class="bench-header">
        <div>
          <h2>Codec Test Bench</h2>
          <p class="muted" style="margin:2px 0 0;font-size:0.85rem">
            Test the active studio codec (Custom, Tree Node, Library, or Imported) across round-trip coding, surprisal, sort-preservation, throughput, generative sampling, tree/language classification, multi-codec interleaving, and <code>.ecar</code> archives.
          </p>
        </div>
        <div id="bench-codec-status" class="status-pill-inline">No active codec loaded</div>
      </div>

      <nav class="subtab-bar" role="tablist" aria-label="Test Bench tools">
        <button class="subtab-btn active" data-bench-tab="encode">Encode / Decode</button>
        <button class="subtab-btn" data-bench-tab="surprisal">Entropy &amp; Surprisal</button>
        <button class="subtab-btn" data-bench-tab="sort">Sort-Preservation</button>
        <button class="subtab-btn" data-bench-tab="bench">Benchmark</button>
        <button class="subtab-btn" data-bench-tab="generate">Generate</button>
        <button class="subtab-btn" data-bench-tab="classify">Classify (Tree &amp; Lang)</button>
        <button class="subtab-btn" data-bench-tab="multicodec">Multi-Codec (.ecic)</button>
        <button class="subtab-btn" data-bench-tab="archive">Archive (.ecar)</button>
      </nav>

      <!-- 1. Encode / Decode -->
      <section class="bench-panel active" data-bench-panel="encode">
        <div class="grid-2">
          <div class="card">
            <div class="card-head">
              <h3>Plaintext Input</h3>
              <button class="btn small" id="b-enc-fill-article">Fill from Active Article</button>
            </div>
            <textarea id="b-enc-plain" rows="6">The quick brown fox jumps over the lazy dog. Entropy coding assigns shorter bitstreams to predictable symbols.</textarea>
            <div class="btn-row">
              <button class="btn primary" id="b-btn-encode">Encode &rarr;</button>
              <button class="btn" id="b-btn-roundtrip">Verify Round-Trip</button>
            </div>
          </div>
          <div class="card">
            <div class="card-head">
              <h3>Encoded Bitstream</h3>
              <select id="b-enc-fmt" class="select">
                <option value="hex" selected>Hex (2×)</option>
                <option value="sorted-base64">Sorted Base64 (1.33×)</option>
              </select>
            </div>
            <div id="b-enc-metrics" class="metrics-grid"></div>
            <div id="b-enc-hex" class="hex-box">—</div>
            <div class="btn-row">
              <button class="btn primary" id="b-btn-decode">&larr; Decode Back</button>
            </div>
            <div id="b-enc-decoded" class="hex-box" style="margin-top:8px;color:var(--green)">—</div>
          </div>
        </div>
        <div class="card" style="margin-top:14px">
          <div class="card-head">
            <h3>Encoded Token Bit-Length Histogram</h3>
            <div style="display:flex;gap:8px;align-items:center">
              <select id="b-hist-fmt" class="select">
                <option value="svg" selected>SVG Chart</option>
                <option value="txt">TXT Bar Chart</option>
                <option value="json">JSON Data</option>
              </select>
              <button class="btn primary small" id="b-btn-hist">Output Histogram</button>
              <button class="btn small" id="b-btn-hist-copy" disabled>Copy</button>
              <button class="btn small" id="b-btn-hist-dl" disabled>Download</button>
            </div>
          </div>
          <div id="b-hist-out" class="histogram-box"><span class="muted">Click Encode or Output Histogram to inspect bit-length distribution.</span></div>
        </div>
      </section>

      <!-- 2. Entropy & Surprisal -->
      <section class="bench-panel" data-bench-panel="surprisal">
        <div class="card">
          <div class="card-head">
            <h3>Evaluation Sample</h3>
            <button class="btn small" id="b-surp-fill-article">Fill from Active Article</button>
          </div>
          <textarea id="b-surp-input" rows="5">The quick brown fox jumps over the lazy dog. ZZZ999 unexpected burst!</textarea>
          <div class="btn-row">
            <button class="btn primary" id="b-btn-surp">Analyze Entropy &amp; Surprisal</button>
          </div>
        </div>
        <div class="card" style="margin-top:14px">
          <h3>Information-Theoretic Metrics &amp; Per-Symbol Surprisal Heatmap</h3>
          <div id="b-surp-metrics" class="metrics-grid"></div>
          <div id="b-surp-heatmap" class="heatmap" style="margin-top:10px">—</div>
        </div>
      </section>

      <!-- 3. Sort-Preservation -->
      <section class="bench-panel" data-bench-panel="sort">
        <div class="card">
          <div class="card-head">
            <h3>Lexicographical Sort-Order Keys (one per line)</h3>
            <button class="btn small" id="b-sort-fill-node">Fill Wikipedia Titles from Current Node</button>
          </div>
          <textarea id="b-sort-keys" rows="8">Algebra
Algorithm
Alpha Centauri
Quantum electrodynamics
Quantum mechanics
Quark
Relativity
Thermodynamics</textarea>
          <div class="btn-row">
            <button class="btn primary" id="b-btn-sort">Verify Lexicographical Order</button>
          </div>
        </div>
        <div class="card" style="margin-top:14px">
          <h3>Verification Result</h3>
          <div id="b-sort-banner"></div>
          <div style="overflow-x:auto">
            <table>
              <thead>
                <tr><th>Key</th><th>Encoded Hex</th><th>Sorted Base64</th><th>Bytes</th><th>Orig Rank</th><th>Enc Rank</th></tr>
              </thead>
              <tbody id="b-sort-body"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- 4. Benchmark -->
      <section class="bench-panel" data-bench-panel="bench">
        <div class="card">
          <div class="card-head">
            <h3>Throughput Benchmark</h3>
            <button class="btn small" id="b-bench-fill-article">Fill from Active Article</button>
          </div>
          <div class="form-row" style="max-width:420px;margin-bottom:10px">
            <label>Iterations <input id="b-bench-iters" type="number" min="1" max="5000" value="100" /></label>
          </div>
          <textarea id="b-bench-input" rows="5">Wikipedia articles combine structured wikitext templates, infoboxes, categories, and natural language prose.</textarea>
          <div class="btn-row">
            <button class="btn primary" id="b-btn-bench">Run Benchmark</button>
          </div>
        </div>
        <div class="card" style="margin-top:14px">
          <h3>Results</h3>
          <div id="b-bench-metrics" class="metrics-grid"></div>
        </div>
      </section>

      <!-- 5. Generate -->
      <section class="bench-panel" data-bench-panel="generate">
        <div class="card">
          <h3>Generative Random-Bitstream Decoding</h3>
          <p class="muted" style="font-size:0.84rem;margin-top:0">
            Feeds a uniform random bitstream into the active codec's decoder, sampling synthetic text from its learned Markov/dyadic distribution.
          </p>
          <div class="form-grid">
            <label>Symbols to Generate <input id="b-gen-symbols" type="number" min="1" max="8192" value="320" /></label>
            <label>PRNG Seed (SplitMix64) <input id="b-gen-seed" type="number" min="0" max="9007199254740991" value="42" /></label>
            <label>Random Source
              <select id="b-gen-src">
                <option value="seed" selected>Deterministic Seed (SplitMix64)</option>
                <option value="crypto">Browser CSPRNG (crypto.getRandomValues)</option>
              </select>
            </label>
            <label>EOS Handling
              <select id="b-gen-eos">
                <option value="0" selected>Skip EOS (full length)</option>
                <option value="1">Stop on EOS codeword</option>
              </select>
            </label>
          </div>
          <div class="btn-row">
            <button class="btn primary" id="b-btn-gen">Generate Output</button>
            <button class="btn" id="b-btn-gen-rand">Random Seed &amp; Generate</button>
            <button class="btn" id="b-btn-gen-copy" disabled>Copy Output</button>
          </div>
        </div>
        <div class="card" style="margin-top:14px">
          <h3>Sampling Metrics</h3>
          <div id="b-gen-metrics" class="metrics-grid"></div>
        </div>
        <div class="grid-2" style="margin-top:14px">
          <div class="card">
            <h3>Decoded Generative Output</h3>
            <pre id="b-gen-out" class="hex-box" style="white-space:pre-wrap;color:var(--green);min-height:140px">—</pre>
          </div>
          <div class="card">
            <h3>Consumed Random Bitstream (Hex)</h3>
            <div id="b-gen-hex" class="hex-box" style="min-height:140px">—</div>
          </div>
        </div>
      </section>

      <!-- 6. Classify (Wiki Tree Hierarchical + Flat + Pos/Neg + 6-Language) -->
      <section class="bench-panel" data-bench-panel="classify">
        <div class="card">
          <div class="card-head">
            <h3>Minimum Cross-Entropy Classifier</h3>
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              <button class="btn small" id="b-cls-fill-article">Fill from Active Article</button>
              <button class="btn small" data-cls-sample="en">EN</button>
              <button class="btn small" data-cls-sample="es">ES</button>
              <button class="btn small" data-cls-sample="fr">FR</button>
              <button class="btn small" data-cls-sample="de">DE</button>
              <button class="btn small" data-cls-sample="it">IT</button>
              <button class="btn small" data-cls-sample="pt">PT</button>
            </div>
          </div>
          <div class="form-grid" style="margin-bottom:10px">
            <label>Classification Bank
              <select id="b-cls-mode">
                <option value="tree-hier" selected>Wiki Tree — Hierarchical Top-Down Routing (Fast)</option>
                <option value="tree-flat">Wiki Tree — Flat Leaf Ranking (All Leaves)</option>
                <option value="pos-neg">Custom Positive vs. Negative Codecs</option>
                <option value="languages">6-Language Preset (EN / ES / FR / DE / IT / PT)</option>
              </select>
            </label>
            <label id="b-cls-lang-strat-wrap" hidden>Language Strategy
              <select id="b-cls-lang-strat">
                <option value="arithmetic" selected>Arithmetic</option>
                <option value="range">Range</option>
                <option value="huffman">Canonical Huffman</option>
                <option value="garsia_wachs">Garsia-Wachs</option>
              </select>
            </label>
            <label id="b-cls-lang-order-wrap" hidden>Markov Order
              <input id="b-cls-lang-order" type="number" min="0" max="3" value="2" />
            </label>
          </div>
          <textarea id="b-cls-input" rows="5">In quantum mechanics, the wave function describes the quantum state of an isolated system of particles and evolves according to the Schrodinger equation.</textarea>
          <div class="btn-row">
            <button class="btn primary" id="b-btn-classify">Classify Text</button>
            <span id="b-cls-status" class="muted" style="font-size:0.82rem"></span>
          </div>
        </div>
        <div class="card" style="margin-top:14px">
          <h3>Classification Result</h3>
          <div id="b-cls-banner"></div>
          <div id="b-cls-path" style="margin:8px 0"></div>
          <div id="b-cls-metrics" class="metrics-grid" style="margin-top:8px"></div>
          <div style="overflow-x:auto;margin-top:12px">
            <table>
              <thead><tr><th>Rank</th><th>Target / Cluster</th><th>Mean Bits / Token</th><th>Total Bits</th><th>Delta vs Winner</th><th>Action</th></tr></thead>
              <tbody id="b-cls-body"></tbody>
            </table>
          </div>
        </div>
        <div class="grid-2" style="margin-top:14px">
          <div class="card">
            <h3 id="b-cls-win-title">Winner Bit-Length Histogram</h3>
            <div id="b-cls-win-hist" class="histogram-box"><span class="muted">Run Classify to compare histograms.</span></div>
          </div>
          <div class="card">
            <h3 id="b-cls-run-title">Runner-Up Bit-Length Histogram</h3>
            <div id="b-cls-run-hist" class="histogram-box"><span class="muted">Runner-up histogram will appear here.</span></div>
          </div>
        </div>
      </section>

      <!-- 7. Multi-Codec Lab (.ecic) -->
      <section class="bench-panel" data-bench-panel="multicodec">
        <div class="grid-2">
          <div class="card">
            <h3>Candidate Codec Bank &amp; Input</h3>
            <div class="btn-row">
              <input type="file" id="b-mc-files" accept=".ecdc,application/octet-stream" multiple hidden />
              <button class="btn primary small" id="b-mc-load-studio">Add Active + Neg + Node Codecs</button>
              <button class="btn small" id="b-mc-demo">3-Regime Demo Bank</button>
              <button class="btn small" id="b-mc-import">Import .ecdc…</button>
              <button class="btn small" id="b-mc-clear">Clear</button>
            </div>
            <div id="b-mc-status" class="muted" style="font-size:0.83rem;margin:8px 0">No candidate codecs loaded yet.</div>
            <textarea id="b-mc-input" rows="6" placeholder="Paste mixed-regime text or click 'Add Active + Neg + Node Codecs'…"></textarea>
          </div>
          <div class="card">
            <h3>PCA, Cyclic Interleaving &amp; Masked EM</h3>
            <div class="form-row">
              <label>Max K <input type="number" id="b-mc-maxk" value="3" min="2" max="8" /></label>
              <label>PCA Preprocess
                <select id="b-mc-prep">
                  <option value="row-centered" selected>Row-Centered</option>
                  <option value="excess-over-oracle">Excess over Oracle</option>
                  <option value="column-centered">Column-Centered</option>
                </select>
              </label>
              <label>PCA Window <input type="number" id="b-mc-win" value="16" min="1" max="256" /></label>
            </div>
            <div class="form-row" style="margin-top:8px">
              <label style="display:flex;align-items:center;gap:6px"><input type="checkbox" id="b-mc-lz77" checked /> Orthogonal LZ77</label>
              <label>EM Mode
                <select id="b-mc-em-mode">
                  <option value="hard" selected>Hard EM (Viterbi)</option>
                  <option value="soft">Soft EM (Boltzmann)</option>
                </select>
              </label>
              <label>EM Iters <input type="number" id="b-mc-em-iters" value="4" min="1" max="12" /></label>
            </div>
            <div class="btn-row" style="margin-top:12px">
              <button class="btn small" id="b-mc-pca" disabled>Run Bank PCA</button>
              <button class="btn primary small" id="b-mc-opt" disabled>Optimize Interleaving</button>
              <button class="btn small" id="b-mc-em" disabled>Train EM Successors</button>
              <button class="btn small" id="b-mc-dl" disabled>Download .ecic</button>
            </div>
            <div id="b-mc-metrics" class="metrics-grid" style="margin-top:10px"></div>
          </div>
        </div>
        <div class="grid-2" style="margin-top:14px">
          <div class="card">
            <h3>Per-Codec Bank Statistics</h3>
            <div style="overflow-x:auto">
              <table>
                <thead><tr><th>Codec</th><th>Bits</th><th>BPB</th><th>Oracle Win%</th><th>Unique Bits</th></tr></thead>
                <tbody id="b-mc-stats-body"><tr><td colspan="5" class="muted">Run Bank PCA or Optimize Interleaving.</td></tr></tbody>
              </table>
            </div>
          </div>
          <div class="card">
            <h3>Cross-Codec PCA Spectrum</h3>
            <div id="b-mc-pca-sum" class="muted" style="font-size:0.84rem">Run Bank PCA or Optimize Interleaving.</div>
            <div id="b-mc-pca-bars" style="margin-top:10px"></div>
          </div>
        </div>
      </section>

      <!-- 8. Archive (.ecar) -->
      <section class="bench-panel" data-bench-panel="archive">
        <div class="grid-2">
          <div class="card">
            <h3>Pack Wiki Basket / Local Files &rarr; <code>.ecar</code></h3>
            <div class="form-grid" style="margin-bottom:10px">
              <label>Filename Order <input id="b-ecar-order" type="number" min="0" max="4" value="2" /></label>
              <label>Max States <input id="b-ecar-states" type="number" min="16" max="2048" value="256" /></label>
              <label>Filename Strategy
                <select id="b-ecar-strat">
                  <option value="huffman" selected>Canonical Huffman</option>
                  <option value="range">Range Coder</option>
                  <option value="arithmetic">Arithmetic Coder</option>
                </select>
              </label>
              <label>Archive Name <input id="b-ecar-name" type="text" value="wiki-subset.ecar" /></label>
            </div>
            <div class="btn-row">
              <input type="file" id="b-ecar-files" multiple hidden />
              <button class="btn small" id="b-ecar-add-basket">Queue Pos Basket Articles</button>
              <button class="btn small" id="b-ecar-add-files">Select Local Files…</button>
              <button class="btn small" id="b-ecar-clear">Clear</button>
              <button class="btn primary small" id="b-ecar-pack" disabled>Pack &amp; Download .ecar</button>
            </div>
            <div id="b-ecar-pack-status" class="muted" style="font-size:0.83rem;margin-top:8px">No files queued yet.</div>
            <div id="b-ecar-pack-metrics" class="metrics-grid" style="margin-top:8px"></div>
          </div>
          <div class="card">
            <h3>Inspect &amp; Unpack <code>.ecar</code> Archive</h3>
            <div class="btn-row">
              <input type="file" id="b-ecar-open-input" accept=".ecar,application/octet-stream" hidden />
              <button class="btn primary small" id="b-ecar-open">Open Local .ecar…</button>
              <span id="b-ecar-open-status" class="muted" style="font-size:0.83rem">No archive loaded.</span>
            </div>
            <div id="b-ecar-open-metrics" class="metrics-grid" style="margin-top:8px"></div>
          </div>
        </div>
        <div class="card" style="margin-top:14px">
          <h3>Archive Entries</h3>
          <div style="overflow-x:auto;max-height:360px">
            <table>
              <thead><tr><th>Filename</th><th>Mode</th><th>Enc. Name</th><th>Payload Size</th><th>Action</th></tr></thead>
              <tbody id="b-ecar-entries"><tr><td colspan="5" class="muted">Open or pack an <code>.ecar</code> archive to inspect entries.</td></tr></tbody>
            </table>
          </div>
        </div>
      </section>
    `;
  }

  setSubTab(tab) {
    this.activeSubTab = tab;
    this.root.querySelectorAll('[data-bench-tab]').forEach((b) => {
      b.classList.toggle('active', b.dataset.benchTab === tab);
    });
    this.root.querySelectorAll('[data-bench-panel]').forEach((p) => {
      p.classList.toggle('active', p.dataset.benchPanel === tab);
    });
  }

  _syncActiveCodecBanner() {
    const el = this._q('#bench-codec-status');
    if (!el) return;
    const act = this.codecStore.getActive();
    if (!act) {
      el.innerHTML =
        'No active codec — train one in <strong>Codec Lab</strong>, load a <strong>Tree Node Codec</strong>, or import <code>.ecdc</code>';
      el.classList.remove('ready');
    } else {
      const strat = act.info?.strategy || 'codec';
      const ord = act.info?.order != null ? `k=${act.info.order}` : '';
      el.innerHTML = `Active: <strong>${escHtml(act.name)}</strong> <span class="muted">(${escHtml(strat)}${ord ? ', ' + ord : ''})</span>`;
      el.classList.add('ready');
    }
  }

  _requireActive() {
    const act = this.codecStore.getActive();
    if (!act) {
      this.toast(
        'Load or train an active codec first (Codec Lab, Tree Node, Library, or Import .ecdc).',
        true
      );
      return null;
    }
    return act;
  }

  _getArticleTextExcerpt(maxChars = 4096) {
    const art = this.getCurrentArticle?.();
    if (!art?.decodedBytes?.length) {
      this.toast('Open a Wikipedia article first to pull its text.', true);
      return null;
    }
    const s = textDec.decode(art.decodedBytes.subarray(0, maxChars));
    return s;
  }

  _bindEvents() {
    this.root.querySelectorAll('[data-bench-tab]').forEach((btn) => {
      btn.addEventListener('click', () => this.setSubTab(btn.dataset.benchTab));
    });

    // --- 1. Encode / Decode ---
    this._q('#b-enc-fill-article').addEventListener('click', () => {
      const txt = this._getArticleTextExcerpt(4096);
      if (txt) this._q('#b-enc-plain').value = txt;
    });

    this._q('#b-btn-encode').addEventListener('click', async () => {
      const act = this._requireActive();
      if (!act) return;
      try {
        const bytes = textEnc.encode(this._q('#b-enc-plain').value);
        const useEos = act.info?.framing !== 'length_declared';
        const res = await this.backend.encode(act.handle, bytes, useEos);
        this.lastEncodedBytes = res.bytes;
        this.lastSymbolCount = res.symbolCount;
        const fmt = this._q('#b-enc-fmt').value;
        this._q('#b-enc-hex').textContent =
          fmt === 'sorted-base64' ? bytesToSortedBase64(res.bytes) : bytesToHex(res.bytes);
        const ratio = res.bytes.length > 0 ? bytes.length / res.bytes.length : 0;
        renderMetrics(this._q('#b-enc-metrics'), [
          ['Raw Size', fmtBytes(bytes.length)],
          ['Encoded Size', fmtBytes(res.bytes.length)],
          ['Ratio', `${ratio.toFixed(2)}×`],
          ['Time', `${res.elapsedMs.toFixed(2)} ms`],
        ]);
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    this._q('#b-enc-fmt').addEventListener('change', () => {
      if (!this.lastEncodedBytes) return;
      const fmt = this._q('#b-enc-fmt').value;
      this._q('#b-enc-hex').textContent =
        fmt === 'sorted-base64'
          ? bytesToSortedBase64(this.lastEncodedBytes)
          : bytesToHex(this.lastEncodedBytes);
    });

    this._q('#b-btn-decode').addEventListener('click', async () => {
      const act = this._requireActive();
      if (!act) return;
      try {
        const rawStr = this._q('#b-enc-hex').textContent.trim();
        if (!rawStr || rawStr === '—') return;
        const fmt = this._q('#b-enc-fmt').value;
        const encBytes = fmt === 'sorted-base64' ? sortedBase64ToBytes(rawStr) : hexToBytes(rawStr);
        const useEos = act.info?.framing !== 'length_declared';
        const res = await this.backend.decode(act.handle, encBytes, this.lastSymbolCount, useEos);
        this._q('#b-enc-decoded').textContent = textDec.decode(res.bytes);
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    this._q('#b-btn-roundtrip').addEventListener('click', async () => {
      const act = this._requireActive();
      if (!act) return;
      try {
        const plain = this._q('#b-enc-plain').value;
        const bytes = textEnc.encode(plain);
        const useEos = act.info?.framing !== 'length_declared';
        const enc = await this.backend.encode(act.handle, bytes, useEos);
        const dec = await this.backend.decode(act.handle, enc.bytes, enc.symbolCount, useEos);
        const restored = textDec.decode(dec.bytes);
        this._q('#b-enc-decoded').textContent = restored;
        if (restored === plain) {
          this.toast(
            `Exact lossless round-trip verified (${bytes.length} B → ${enc.bytes.length} B)`
          );
        } else {
          this.toast('Round-trip mismatch!', true);
        }
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    this._q('#b-btn-hist').addEventListener('click', async () => {
      const act = this._requireActive();
      if (!act) return;
      try {
        const fmt = this._q('#b-hist-fmt').value;
        const bytes = textEnc.encode(this._q('#b-enc-plain').value);
        const res = await this.backend.encodeHistogram(act.handle, bytes, fmt);
        this.lastHistContent = res.content;
        this.lastHistFormat = fmt;
        const out = this._q('#b-hist-out');
        if (fmt === 'svg') out.innerHTML = res.content;
        else
          out.innerHTML = `<pre class="hex-box" style="white-space:pre-wrap">${escHtml(res.content)}</pre>`;
        this._q('#b-btn-hist-copy').disabled = false;
        this._q('#b-btn-hist-dl').disabled = false;
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    this._q('#b-btn-hist-copy').addEventListener('click', async () => {
      if (!this.lastHistContent) return;
      await navigator.clipboard.writeText(this.lastHistContent);
      this.toast(`Copied ${this.lastHistFormat.toUpperCase()} histogram`);
    });

    this._q('#b-btn-hist-dl').addEventListener('click', () => {
      if (!this.lastHistContent) return;
      const blob = new Blob([this.lastHistContent], { type: 'text/plain;charset=utf-8' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `histogram.${this.lastHistFormat}`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1500);
    });

    // --- 2. Entropy & Surprisal ---
    this._q('#b-surp-fill-article').addEventListener('click', () => {
      const txt = this._getArticleTextExcerpt(4096);
      if (txt) this._q('#b-surp-input').value = txt;
    });

    this._q('#b-btn-surp').addEventListener('click', async () => {
      const act = this._requireActive();
      if (!act) return;
      try {
        const bytes = textEnc.encode(this._q('#b-surp-input').value);
        const res = await this.backend.analyze(act.handle, bytes);
        const ratio =
          res.compression_ratio ?? (res.bits_per_symbol > 0 ? 8 / res.bits_per_symbol : 0);
        renderMetrics(this._q('#b-surp-metrics'), [
          [
            'Empirical Entropy (H0)',
            `${(res.empirical_h0 ?? res.empirical_entropy ?? 0).toFixed(3)} b/sym`,
          ],
          ['Bits / Symbol', `${(res.bits_per_symbol ?? 0).toFixed(3)} b/sym`],
          ['Redundancy', `${(res.redundancy_bits ?? res.coding_redundancy ?? 0).toFixed(3)} b/sym`],
          ['Ratio', `${ratio.toFixed(2)}×`],
        ]);
        const trace = res.surprisal || res.surprisal_trace || [];
        this._q('#b-surp-heatmap').innerHTML = trace
          .map((t, idx) => {
            const bits = t.b ?? t.bits ?? t.bit_len ?? 0;
            const symCode = t.s ?? t.symbol;
            const rawSym =
              t.t ??
              t.token ??
              t.text ??
              t.symbol_text ??
              (symCode != null ? String.fromCharCode(symCode) : '');
            const display = rawSym === '\n' ? '↵\n' : rawSym;
            return `<span class="hm-tok" style="background:${surprisalColor(bits)}" title="pos ${t.i ?? idx} | state ${t.st ?? t.state ?? 0} | ${bits.toFixed(2)} bits">${escHtml(display)}</span>`;
          })
          .join('');
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    // --- 3. Sort-Preservation ---
    this._q('#b-sort-fill-node').addEventListener('click', async () => {
      const tree = this.getTreeStore?.();
      const nid = this.getSelectedNodeId?.() ?? 0;
      if (!tree) return this.toast('Load a Wikipedia tree first.', true);
      const arts = await tree.getNodeSampleArticles(nid, 20);
      if (!arts.length) return this.toast('No articles in selected node.', true);
      const titles = arts.map((a) => a.title).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      this._q('#b-sort-keys').value = titles.join('\n');
      this.toast(`Loaded ${titles.length} sorted Wikipedia titles from node #${nid}`);
    });

    this._q('#b-btn-sort').addEventListener('click', async () => {
      const act = this._requireActive();
      if (!act) return;
      try {
        const res = await this.backend.sortCheck(act.handle, this._q('#b-sort-keys').value);
        const items = res.items || res.rows || [];
        const ok = !!(res.preserved ?? res.order_preserved);
        this._q('#b-sort-banner').innerHTML = ok
          ? `<div class="banner ok">Order Preserved: all ${items.length} encoded keys maintain exact lexicographical order.</div>`
          : `<div class="banner warn">Order NOT Preserved: inversions detected (switch to Garsia-Wachs, Gilbert-Moore, Range, or Arithmetic without LZ77).</div>`;
        this._q('#b-sort-body').innerHTML = items
          .map((r) => {
            const hex = r.hex || r.encoded_hex || '';
            const b64 = r.sorted_base64 || (hex ? bytesToSortedBase64(hexToBytes(hex)) : '');
            const origRank = r.orig_rank ?? r.original_rank;
            const encRank = r.enc_rank ?? r.encoded_rank;
            const match = origRank === encRank;
            return `<tr>
              <td>${escHtml(r.key)}</td>
              <td class="mono">${escHtml(hex.slice(0, 40))}</td>
              <td class="mono">${escHtml(b64.slice(0, 32))}</td>
              <td class="mono">${r.bytes ?? r.encoded_bytes ?? ''}</td>
              <td class="mono">${origRank}</td>
              <td class="mono" style="color:${match ? 'var(--green)' : 'var(--red)'}">${encRank}</td>
            </tr>`;
          })
          .join('');
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    // --- 4. Benchmark ---
    this._q('#b-bench-fill-article').addEventListener('click', () => {
      const txt = this._getArticleTextExcerpt(16384);
      if (txt) this._q('#b-bench-input').value = txt;
    });

    this._q('#b-btn-bench').addEventListener('click', async () => {
      const act = this._requireActive();
      if (!act) return;
      try {
        const iters = Math.max(1, Number(this._q('#b-bench-iters').value) || 100);
        const bytes = textEnc.encode(this._q('#b-bench-input').value);
        const useEos = act.info?.framing !== 'length_declared';
        const res = await this.backend.bench(act.handle, bytes, iters, useEos);
        renderMetrics(this._q('#b-bench-metrics'), [
          ['Input Size', fmtBytes(res.raw_bytes)],
          ['Encoded Size', fmtBytes(res.encoded_bytes)],
          ['Compression Ratio', `${res.ratio.toFixed(2)}×`],
          ['Encode Throughput', `${res.encode_mb_s.toFixed(2)} MB/s`],
          ['Decode Throughput', `${res.decode_mb_s.toFixed(2)} MB/s`],
          ['Iterations', String(res.iters)],
        ]);
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    // --- 5. Generate ---
    const runGenerate = async (randomizeSeed = false) => {
      const act = this._requireActive();
      if (!act) return;
      try {
        if (randomizeSeed) {
          this._q('#b-gen-seed').value = String(Math.floor(Math.random() * 1e9));
        }
        const symbols = Math.max(1, Number(this._q('#b-gen-symbols').value) || 256);
        const seed = Number(this._q('#b-gen-seed').value) || 42;
        const stopOnEos = this._q('#b-gen-eos').value === '1';
        let randomBytes = null;
        if (this._q('#b-gen-src').value === 'crypto') {
          randomBytes = new Uint8Array(Math.max(256, symbols * 4));
          crypto.getRandomValues(randomBytes);
        }
        const res = await this.backend.generate(act.handle, {
          symbols,
          seed,
          stopOnEos,
          randomBytes,
        });
        this._q('#b-gen-out').textContent = res.output_text ?? res.text ?? '';
        this._q('#b-gen-hex').textContent = res.random_hex ?? res.consumed_hex ?? '—';
        this._q('#b-btn-gen-copy').disabled = false;
        renderMetrics(this._q('#b-gen-metrics'), [
          ['Symbols Generated', String(res.symbols_generated ?? symbols)],
          ['Random Bits Consumed', String(res.bits_consumed ?? '—')],
          [
            'Avg Bits / Symbol',
            res.bits_consumed && res.symbols_generated
              ? (res.bits_consumed / res.symbols_generated).toFixed(2)
              : '—',
          ],
          ['Time', `${(res.elapsedMs ?? 0).toFixed(1)} ms`],
        ]);
      } catch (err) {
        this.toast(err.message, true);
      }
    };
    this._q('#b-btn-gen').addEventListener('click', () => runGenerate(false));
    this._q('#b-btn-gen-rand').addEventListener('click', () => runGenerate(true));
    this._q('#b-btn-gen-copy').addEventListener('click', async () => {
      await navigator.clipboard.writeText(this._q('#b-gen-out').textContent);
      this.toast('Copied generated output');
    });

    // --- 6. Classify (Hierarchical Tree + Flat Tree + Pos/Neg + 6-Language) ---
    this._q('#b-cls-mode').addEventListener('change', (e) => {
      const isLang = e.target.value === 'languages';
      this._q('#b-cls-lang-strat-wrap').hidden = !isLang;
      this._q('#b-cls-lang-order-wrap').hidden = !isLang;
    });

    this._q('#b-cls-fill-article').addEventListener('click', () => {
      const txt = this._getArticleTextExcerpt(4096);
      if (txt) this._q('#b-cls-input').value = txt;
    });

    this.root.querySelectorAll('[data-cls-sample]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const entry = LAB_LANGUAGES.find((l) => l.code === btn.dataset.clsSample);
        if (entry) {
          this._q('#b-cls-input').value = entry.sample;
          this._q('#b-cls-mode').value = 'languages';
          this._q('#b-cls-lang-strat-wrap').hidden = false;
          this._q('#b-cls-lang-order-wrap').hidden = false;
        }
      });
    });

    this._q('#b-btn-classify').addEventListener('click', () => this._runClassify());

    // --- 7. Multi-Codec Lab (.ecic) ---
    this._bindMultiCodecEvents();

    // --- 8. Archive (.ecar) ---
    this._bindEcarEvents();
  }

  async _scoreCodecHandle(handle, bytes) {
    const { content } = await this.wasm.encodeHistogram(handle, bytes, 'json');
    return JSON.parse(content);
  }

  async _runClassify() {
    const text = this._q('#b-cls-input').value.trim();
    if (!text) return this.toast('Enter text to classify.', true);
    const bytes = textEnc.encode(text);
    const mode = this._q('#b-cls-mode').value;
    const statusEl = this._q('#b-cls-status');
    const pathEl = this._q('#b-cls-path');
    pathEl.innerHTML = '';

    try {
      const t0 = performance.now();
      let scores = [];
      let routeSteps = [];

      if (mode === 'tree-hier' || mode === 'tree-flat') {
        const tree = this.getTreeStore?.();
        if (!tree || !tree.modelsMap.size) {
          throw new Error(
            'No precompiled tree node codecs loaded. Build & load wiki/data/tree/models/ first.'
          );
        }

        if (mode === 'tree-hier') {
          statusEl.textContent = 'Routing top-down through Wikipedia entropy tree…';
          let cur = tree.getNode(0);
          while (cur && cur.children && cur.children.length > 0) {
            const childScores = [];
            for (const cid of cur.children) {
              if (!tree.hasNodeModel(cid)) continue;
              const entry = await this.codecStore.loadTreeNodeCodec(tree, cid);
              const hist = await this._scoreCodecHandle(entry.handle, bytes);
              childScores.push({
                id: String(cid),
                nodeId: cid,
                name: tree.getNodeLabel(cid),
                handle: entry.handle,
                mean_bits: hist.mean_bits,
                total_bits: hist.total_bits,
              });
            }
            if (!childScores.length) break;
            childScores.sort((a, b) => a.mean_bits - b.mean_bits);
            routeSteps.push({
              parent: cur.id,
              winner: childScores[0],
              runnerUp: childScores[1] || null,
            });
            scores.push(...childScores);
            cur = tree.getNode(childScores[0].nodeId);
          }
          // Deduplicate & sort so final winning leaf is first
          const finalWinner = routeSteps.length ? routeSteps[routeSteps.length - 1].winner : null;
          scores.sort((a, b) => a.mean_bits - b.mean_bits);
          if (finalWinner) {
            pathEl.innerHTML =
              `<div class="breadcrumb-row"><strong>Hierarchical Route:</strong> ` +
              routeSteps
                .map(
                  (s) =>
                    `<span class="stat-pill">${escHtml(s.winner.name)} (${s.winner.mean_bits.toFixed(2)} b/tok)</span>`
                )
                .join(' &rarr; ') +
              `</div>`;
          }
        } else {
          // Flat leaf ranking across all leaves (streaming load -> score -> free to protect WASM memory)
          const leaves = tree.leafNodes.filter((n) => tree.hasNodeModel(n.id));
          for (let i = 0; i < leaves.length; i++) {
            const leaf = leaves[i];
            statusEl.textContent = `Scoring leaf ${i + 1}/${leaves.length} (${tree.getNodeLabel(leaf.id)})…`;
            const modelBytes = await tree.readNodeModelBytes(leaf.id);
            const info = await this.wasm.loadCodec(modelBytes);
            try {
              const hist = await this._scoreCodecHandle(info.handle, bytes);
              scores.push({
                id: String(leaf.id),
                nodeId: leaf.id,
                name: tree.getNodeLabel(leaf.id),
                handle: null, // freed immediately; reload top-2 for SVG
                mean_bits: hist.mean_bits,
                total_bits: hist.total_bits,
              });
            } finally {
              this.wasm.ecarFreeCodec(info.handle);
            }
          }
          scores.sort((a, b) => a.mean_bits - b.mean_bits);
        }
      } else if (mode === 'pos-neg') {
        const pos = this.codecStore.getActive();
        const neg = this.codecStore.getNegative();
        if (!pos) throw new Error('Train or load an Active (Positive) codec first.');
        const candidates = [{ name: `Positive: ${pos.name}`, handle: pos.handle }];
        if (neg) candidates.push({ name: `Negative: ${neg.name}`, handle: neg.handle });
        for (const c of candidates) {
          const hist = await this._scoreCodecHandle(c.handle, bytes);
          scores.push({
            name: c.name,
            handle: c.handle,
            mean_bits: hist.mean_bits,
            total_bits: hist.total_bits,
          });
        }
        scores.sort((a, b) => a.mean_bits - b.mean_bits);
      } else {
        // 6-Language Preset
        const strat = this._q('#b-cls-lang-strat').value;
        const order = Number(this._q('#b-cls-lang-order').value) || 2;
        const key = `${strat}:${order}`;
        if (!this.langSuite || this.langSuite.key !== key) {
          statusEl.textContent = `Training 6 ${strat} (k=${order}) language codecs…`;
          const models = [];
          for (const lang of LAB_LANGUAGES) {
            const info = await this.backend.train(textEnc.encode(lang.corpus), {
              order,
              max_states: 256,
              alphabet: 'bytes',
              strategy: strat,
              framing: 'eos_delimited',
            });
            models.push({ name: `${lang.name} (${lang.code.toUpperCase()})`, handle: info.handle });
          }
          this.langSuite = { key, models };
        }
        for (const m of this.langSuite.models) {
          const hist = await this._scoreCodecHandle(m.handle, bytes);
          scores.push({
            name: m.name,
            handle: m.handle,
            mean_bits: hist.mean_bits,
            total_bits: hist.total_bits,
          });
        }
        scores.sort((a, b) => a.mean_bits - b.mean_bits);
      }

      if (!scores.length) throw new Error('No codecs were scored.');
      const dt = performance.now() - t0;
      statusEl.textContent = `Scored ${scores.length} codecs in ${dt.toFixed(1)} ms`;

      const winner = scores[0];
      const runnerUp = scores[1] || null;
      const margin = runnerUp ? runnerUp.mean_bits - winner.mean_bits : 0;

      this._q('#b-cls-banner').innerHTML =
        `<div class="banner ok">Winner: <strong>${escHtml(winner.name)}</strong> — ${winner.mean_bits.toFixed(3)} bits/token` +
        (runnerUp ? ` (margin +${margin.toFixed(3)} b/tok over ${escHtml(runnerUp.name)})` : '') +
        `</div>`;

      renderMetrics(this._q('#b-cls-metrics'), [
        ['Winner', winner.name],
        ['Winning Mean', `${winner.mean_bits.toFixed(3)} b/tok`],
        ['Margin', runnerUp ? `+${margin.toFixed(3)} b/tok` : '—'],
        ['Codecs Scored', String(scores.length)],
        ['Latency', `${dt.toFixed(1)} ms`],
      ]);

      const minMean = winner.mean_bits;
      this._q('#b-cls-body').innerHTML = scores
        .slice(0, 15)
        .map((s, idx) => {
          const delta = s.mean_bits - minMean;
          const jumpBtn =
            s.nodeId != null
              ? `<button class="btn small" data-jump-node="${s.nodeId}">Inspect Node</button>`
              : '—';
          return `<tr>
            <td>#${idx + 1}</td>
            <td><strong>${escHtml(s.name)}</strong></td>
            <td class="mono" style="color:${idx === 0 ? 'var(--green)' : 'var(--text)'}">${s.mean_bits.toFixed(3)}</td>
            <td class="mono">${Math.round(s.total_bits)}</td>
            <td class="mono">${idx === 0 ? 'WINNER' : `+${delta.toFixed(3)}`}</td>
            <td>${jumpBtn}</td>
          </tr>`;
        })
        .join('');

      this._q('#b-cls-body')
        .querySelectorAll('[data-jump-node]')
        .forEach((btn) => {
          btn.addEventListener('click', () => {
            this.onSelectTreeNode?.(Number(btn.dataset.jumpNode));
          });
        });

      // Render Winner vs Runner-Up SVG Histograms
      const tree = this.getTreeStore?.();
      const loadSvg = async (item) => {
        if (!item) return null;
        if (item.handle) {
          const r = await this.wasm.encodeHistogram(item.handle, bytes, 'svg');
          return r.content;
        }
        if (item.nodeId != null && tree) {
          const entry = await this.codecStore.loadTreeNodeCodec(tree, item.nodeId);
          const r = await this.wasm.encodeHistogram(entry.handle, bytes, 'svg');
          return r.content;
        }
        return null;
      };
      const [winSvg, runSvg] = await Promise.all([loadSvg(winner), loadSvg(runnerUp)]);
      this._q('#b-cls-win-title').textContent =
        `Winner: ${winner.name} (${winner.mean_bits.toFixed(3)} b/tok)`;
      this._q('#b-cls-win-hist').innerHTML = winSvg || '<span class="muted">Unavailable</span>';
      this._q('#b-cls-run-title').textContent = runnerUp
        ? `Runner-Up: ${runnerUp.name} (${runnerUp.mean_bits.toFixed(3)} b/tok)`
        : 'Runner-Up';
      this._q('#b-cls-run-hist').innerHTML = runSvg || '<span class="muted">—</span>';
    } catch (err) {
      statusEl.textContent = '';
      this.toast(err.message, true);
    }
  }

  _bindMultiCodecEvents() {
    const updateBankUi = () => {
      const has2 = this.mcBank.length >= 2;
      this._q('#b-mc-pca').disabled = !has2;
      this._q('#b-mc-opt').disabled = !has2;
      this._q('#b-mc-em').disabled = !has2;
      this._q('#b-mc-dl').disabled = this.mcResultHandle == null;
      this._q('#b-mc-status').textContent = this.mcBank.length
        ? `Bank (${this.mcBank.length}): ${this.mcBank.map((c) => c.name).join(', ')}`
        : 'No candidate codecs loaded yet.';
    };

    const renderStatsAndPca = (stats, pca) => {
      if (stats?.codecs?.length) {
        const sorted = [...stats.codecs].sort((a, b) => a.total_bits - b.total_bits);
        this._q('#b-mc-stats-body').innerHTML = sorted
          .map((c) => {
            const name = this.mcBank[c.index]?.name || `codec_${c.index}`;
            return `<tr>
              <td>${escHtml(name)}</td>
              <td class="mono">${c.total_bits.toFixed(1)}</td>
              <td class="mono">${c.bits_per_byte.toFixed(3)}</td>
              <td class="mono">${(c.oracle_share * 100).toFixed(1)}%</td>
              <td class="mono">${c.unique_win_bits.toFixed(1)}</td>
            </tr>`;
          })
          .join('');
      }
      if (pca?.explained_variance_ratio?.length) {
        this._q('#b-mc-pca-sum').textContent =
          `Preprocess: ${pca.preprocess} | Window: ${pca.window_size} | Samples: ${pca.num_samples} | Effective Dim (95%): ${pca.effective_dim_95}`;
        this._q('#b-mc-pca-bars').innerHTML = pca.explained_variance_ratio
          .slice(0, 6)
          .map((r, idx) => {
            const pct = (r * 100).toFixed(1);
            const cum = ((pca.cumulative_variance[idx] || 0) * 100).toFixed(1);
            return `<div style="margin-bottom:6px;font-size:0.82rem">
              <div style="display:flex;justify-content:space-between"><span>PC${idx + 1}</span><span>${pct}% (cum ${cum}%)</span></div>
              <div style="height:8px;background:var(--border);border-radius:4px;overflow:hidden"><div style="height:100%;width:${Math.min(100, r * 100).toFixed(1)}%;background:var(--accent)"></div></div>
            </div>`;
          })
          .join('');
      }
    };

    this._q('#b-mc-load-studio').addEventListener('click', async () => {
      try {
        const added = [];
        const addIfNew = (name, handle) => {
          if (!this.mcBank.some((c) => c.handle === handle)) {
            this.mcBank.push({ name, handle });
            added.push(name);
          }
        };
        const act = this.codecStore.getActive();
        if (act) addIfNew(act.name, act.handle);
        const neg = this.codecStore.getNegative();
        if (neg) addIfNew(`Neg: ${neg.name}`, neg.handle);
        const tree = this.getTreeStore?.();
        const nid = this.getSelectedNodeId?.() ?? 0;
        if (tree && tree.hasNodeModel(nid)) {
          const entry = await this.codecStore.loadTreeNodeCodec(tree, nid);
          addIfNew(entry.name, entry.handle);
          const sib = tree.getSiblingNode(nid);
          if (sib && tree.hasNodeModel(sib.id)) {
            const sEntry = await this.codecStore.loadTreeNodeCodec(tree, sib.id);
            addIfNew(sEntry.name, sEntry.handle);
          }
        }
        const art = this.getCurrentArticle?.();
        if (art?.decodedBytes?.length && !this._q('#b-mc-input').value.trim()) {
          this._q('#b-mc-input').value = textDec.decode(art.decodedBytes.subarray(0, 4096));
        }
        updateBankUi();
        this.toast(
          added.length
            ? `Added ${added.length} studio codecs to bank`
            : 'No new studio codecs available to add'
        );
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    this._q('#b-mc-demo').addEventListener('click', async () => {
      try {
        const prose =
          'The quick brown fox jumps over the lazy dog in the quiet sunlit meadow. '.repeat(24);
        const json = '{"service":"edge","region":"us-east-1","status":200,"ok":true}\n'.repeat(24);
        const code =
          'pub fn decode_segment(buf: &[u8]) -> Result<usize, Error> { Ok(buf.len()) }\n'.repeat(
            24
          );
        const h1 = await this.wasm.train(textEnc.encode(prose), {
          order: 2,
          max_states: 256,
          alphabet: 'bytes',
          strategy: 'range',
          framing: 'eos_delimited',
        });
        const h2 = await this.wasm.train(textEnc.encode(json), {
          order: 2,
          max_states: 256,
          alphabet: 'bytes',
          strategy: 'range',
          framing: 'eos_delimited',
        });
        const h3 = await this.wasm.train(textEnc.encode(code), {
          order: 2,
          max_states: 256,
          alphabet: 'bytes',
          strategy: 'range',
          framing: 'eos_delimited',
        });
        this.mcBank = [
          { name: 'prose-o2-range', handle: h1.handle },
          { name: 'json-o2-range', handle: h2.handle },
          { name: 'code-o2-range', handle: h3.handle },
        ];
        this.mcResultHandle = null;
        this._q('#b-mc-input').value = (
          prose.slice(0, 160) +
          json.slice(0, 160) +
          code.slice(0, 160)
        ).repeat(3);
        updateBankUi();
        this.toast('Trained 3-regime demo bank');
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    const filesInput = this._q('#b-mc-files');
    this._q('#b-mc-import').addEventListener('click', () => filesInput.click());
    filesInput.addEventListener('change', async (e) => {
      try {
        for (const f of Array.from(e.target.files || [])) {
          const bytes = new Uint8Array(await f.arrayBuffer());
          const info = await this.wasm.loadCodec(bytes);
          this.mcBank.push({ name: f.name, handle: info.handle });
        }
        e.target.value = '';
        updateBankUi();
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    this._q('#b-mc-clear').addEventListener('click', () => {
      this.mcBank = [];
      this.mcResultHandle = null;
      this._q('#b-mc-metrics').innerHTML = '';
      this._q('#b-mc-stats-body').innerHTML =
        '<tr><td colspan="5" class="muted">Run Bank PCA or Optimize Interleaving.</td></tr>';
      this._q('#b-mc-pca-sum').textContent = 'Run Bank PCA or Optimize Interleaving.';
      this._q('#b-mc-pca-bars').innerHTML = '';
      updateBankUi();
    });

    this._q('#b-mc-pca').addEventListener('click', async () => {
      try {
        const inputBytes = textEnc.encode(this._q('#b-mc-input').value || '');
        if (!inputBytes.length) return this.toast('Enter input text first.', true);
        const res = await this.wasm.bankAnalyze(
          this.mcBank.map((c) => c.handle),
          inputBytes,
          {
            pcaPreprocess: this._q('#b-mc-prep').value,
            pcaWindow: Number(this._q('#b-mc-win').value) || 16,
          }
        );
        renderStatsAndPca(res.stats, res.pca);
        renderMetrics(this._q('#b-mc-metrics'), [
          ['Input', fmtBytes(inputBytes.length)],
          ['Oracle Bits', res.stats.oracle_total_bits.toFixed(1)],
          ['PCA Eff. Dim (95%)', String(res.pca.effective_dim_95)],
        ]);
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    this._q('#b-mc-opt').addEventListener('click', async () => {
      try {
        const inputBytes = textEnc.encode(this._q('#b-mc-input').value || '');
        if (!inputBytes.length) return this.toast('Enter input text first.', true);
        const t0 = performance.now();
        const res = await this.wasm.interleaveOptimize(
          this.mcBank.map((c) => c.handle),
          inputBytes,
          { maxK: Number(this._q('#b-mc-maxk').value) || 3, lz77: this._q('#b-mc-lz77').checked }
        );
        const ms = performance.now() - t0;
        this.mcResultHandle = res.winner === 'interleaved' ? res.handle : null;
        updateBankUi();
        renderStatsAndPca(res.stats, res.pca);
        renderMetrics(this._q('#b-mc-metrics'), [
          ['Winner', `${res.winner}${res.lz77 ? ' + LZ77' : ''}`],
          ['Best Single', fmtBytes(res.best_single_bytes)],
          ['Optimized', fmtBytes(res.encoded_bytes)],
          ['Saved', `${res.net_savings_bytes} B`],
          ['Time', `${ms.toFixed(1)} ms`],
        ]);
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    this._q('#b-mc-em').addEventListener('click', async () => {
      try {
        const trainBytes = textEnc.encode(this._q('#b-mc-input').value || '');
        if (!trainBytes.length) return this.toast('Enter training text first.', true);
        const t0 = performance.now();
        const res = await this.wasm.emTrain(
          this.mcBank.map((c) => c.handle),
          trainBytes,
          {
            order: 2,
            maxStates: 256,
            strategy: 'range',
            mode: this._q('#b-mc-em-mode').value,
            iters: Number(this._q('#b-mc-em-iters').value) || 4,
            lz77: this._q('#b-mc-lz77').checked,
          }
        );
        const ms = performance.now() - t0;
        if (res.handle > 0) this.mcResultHandle = res.handle;
        updateBankUi();
        renderMetrics(this._q('#b-mc-metrics'), [
          ['EM Mode', this._q('#b-mc-em-mode').value],
          ['Seed Bytes', fmtBytes(res.initial_val_bytes)],
          ['Evolved Bytes', fmtBytes(res.best_val_bytes)],
          ['Saved', `${res.initial_val_bytes - res.best_val_bytes} B`],
          ['Time', `${ms.toFixed(1)} ms`],
        ]);
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    this._q('#b-mc-dl').addEventListener('click', async () => {
      if (this.mcResultHandle == null) return;
      try {
        const bytes = await this.wasm.saveCodec(this.mcResultHandle);
        const blob = new Blob([bytes], { type: 'application/octet-stream' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'optimized-interleaved.ecic';
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1500);
      } catch (err) {
        this.toast(err.message, true);
      }
    });
  }

  _bindEcarEvents() {
    const syncQueueUi = () => {
      const total = this.ecarQueue.reduce((s, e) => s + e.data.length, 0);
      this._q('#b-ecar-pack').disabled = this.ecarQueue.length === 0;
      this._q('#b-ecar-pack-status').textContent = this.ecarQueue.length
        ? `${this.ecarQueue.length} files queued (${fmtBytes(total)})`
        : 'No files queued yet.';
    };

    const renderEntries = (info, archiveBytes) => {
      this.ecarOpenedBytes = archiveBytes;
      const body = this._q('#b-ecar-entries');
      body.innerHTML = (info.entries || [])
        .map(
          (ent, idx) => `<tr>
          <td class="mono">${escHtml(ent.name)}</td>
          <td class="mono">${ent.exec ? '0755' : '0644'}</td>
          <td class="mono">${ent.enc_name_len ?? '—'} B</td>
          <td class="mono">${fmtBytes(ent.size)}</td>
          <td><button class="btn small" data-ecar-dl="${idx}">Extract</button></td>
        </tr>`
        )
        .join('');
      body.querySelectorAll('[data-ecar-dl]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const ent = info.entries[Number(btn.dataset.ecarDl)];
          if (!ent || !this.ecarOpenedBytes) return;
          const slice = this.ecarOpenedBytes.subarray(ent.data_offset, ent.data_offset + ent.size);
          const blob = new Blob([slice], { type: 'application/octet-stream' });
          const a = document.createElement('a');
          a.href = URL.createObjectURL(blob);
          a.download = ent.name.split('/').pop() || 'file.bin';
          a.click();
          setTimeout(() => URL.revokeObjectURL(a.href), 1500);
        });
      });
    };

    this._q('#b-ecar-add-basket').addEventListener('click', async () => {
      const arts = this.getBasketArticles?.() || [];
      if (!arts.length)
        return this.toast('Positive basket is empty. Add Wikipedia articles first.', true);
      this.toast(`Decoding ${arts.length} basket articles for .ecar packing…`);
      for (const art of arts) {
        const dec = await this.decodeArticle(art);
        const safeName = `articles/${art.title.replace(/[^a-zA-Z0-9._-]+/g, '_')}.txt`;
        this.ecarQueue.push({ name: safeName, data: dec.bytes, exec: false });
      }
      syncQueueUi();
      this.toast(`Queued ${arts.length} Wikipedia articles for .ecar packing`);
    });

    const filesIn = this._q('#b-ecar-files');
    this._q('#b-ecar-add-files').addEventListener('click', () => filesIn.click());
    filesIn.addEventListener('change', async (e) => {
      for (const f of Array.from(e.target.files || [])) {
        this.ecarQueue.push({
          name: f.name,
          data: new Uint8Array(await f.arrayBuffer()),
          exec: false,
        });
      }
      e.target.value = '';
      syncQueueUi();
    });

    this._q('#b-ecar-clear').addEventListener('click', () => {
      this.ecarQueue = [];
      syncQueueUi();
    });

    this._q('#b-ecar-pack').addEventListener('click', () => {
      try {
        const archive = this.wasm.ecarPack(this.ecarQueue, {
          order: Number(this._q('#b-ecar-order').value) || 2,
          maxStates: Number(this._q('#b-ecar-states').value) || 256,
          strategy: this._q('#b-ecar-strat').value,
        });
        const info = this.wasm.ecarList(archive);
        renderMetrics(this._q('#b-ecar-pack-metrics'), [
          ['Entries', String(info.entries.length)],
          ['Archive Size', fmtBytes(archive.length)],
          ['Filename Codec', fmtBytes(info.codec_bytes || 0)],
        ]);
        renderEntries(info, archive);
        const blob = new Blob([archive], { type: 'application/octet-stream' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = this._q('#b-ecar-name').value.trim() || 'wiki-subset.ecar';
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1500);
        this.toast(`Packed ${archive.length.toLocaleString()} B .ecar archive`);
      } catch (err) {
        this.toast(err.message, true);
      }
    });

    const openIn = this._q('#b-ecar-open-input');
    this._q('#b-ecar-open').addEventListener('click', () => openIn.click());
    openIn.addEventListener('change', async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      try {
        const bytes = new Uint8Array(await f.arrayBuffer());
        const info = this.wasm.ecarList(bytes);
        this._q('#b-ecar-open-status').textContent = `${f.name} (${fmtBytes(bytes.length)})`;
        renderMetrics(this._q('#b-ecar-open-metrics'), [
          ['Entries', String(info.entries.length)],
          ['Archive Size', fmtBytes(bytes.length)],
          ['Filename Codec', fmtBytes(info.codec_bytes || 0)],
        ]);
        renderEntries(info, bytes);
      } catch (err) {
        this.toast(err.message, true);
      } finally {
        e.target.value = '';
      }
    });
  }
}
