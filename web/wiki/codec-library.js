// Browser-side Codec Library catalog loader and LRU-cached WASM handle manager
// for cross-product analysis of Wikipedia articles × prebuilt codecs.

const CATALOG_CANDIDATES = [
  { base: './library', url: './library/catalog.json' },
  { base: '../library', url: '../library/catalog.json' },
  { base: '../../library', url: '../../library/catalog.json' },
];

export const STRATEGY_COLORS = {
  neural: '#a78bfa',
  arithmetic: '#38bdf8',
  range: '#2dd4bf',
  garsia_wachs: '#34d399',
  fuzzy_huffman: '#f59e0b',
  huffman: '#fbbf24',
  gilbert_moore: '#fb923c',
  archive: '#f472b6',
};

export const ENCODING_COLORS = {
  bytes: '#38bdf8',
  utf8: '#34d399',
  'bpe-tokens': '#a78bfa',
  words: '#fbbf24',
};

export const SERIES_PALETTE = [
  '#38bdf8', // sky
  '#34d399', // emerald
  '#f472b6', // pink
  '#fbbf24', // amber
  '#a78bfa', // violet
  '#fb923c', // orange
  '#2dd4bf', // teal
  '#f87171', // red
  '#60a5fa', // blue
  '#c084fc', // purple
];

export const CORPUS_LABELS = {
  'english.txt': 'English Prose',
  'spanish.txt': 'Spanish Prose',
  'french.txt': 'French Prose',
  'german.txt': 'German Prose',
  'multilingual_utf8.txt': 'Multilingual UTF-8',
  'rust.rs': 'Rust Source',
  'javascript.js': 'JavaScript ES6',
  'web_markup.html': 'HTML & CSS',
  'logs.jsonl': 'JSON API Logs',
  'telemetry.csv': 'CSV Telemetry',
  'markdown.md': 'Markdown Docs',
  'dna.txt': 'DNA Genomics',
  'urls.txt': 'URLs & API Paths',
  'emails.txt': 'Email Addresses',
  'postal_addresses.txt': 'Postal Addresses',
};

// Curated fast cross-domain & multi-strategy mix for responsive default Pareto runs
const CURATED_MIX_IDS = [
  'markov-english-o0-huffman',
  'markov-english-o1-gw',
  'markov-english-gw',
  'markov-english-o4-gw',
  'markov-english-o6-gw',
  'markov-english-gm',
  'markov-english-huffman',
  'markov-english-o6-huffman',
  'markov-english-arith',
  'markov-english-o4-arith',
  'markov-english-o6-arith',
  'markov-english-range',
  'markov-english-o6-range',
  'markov-english-bpe-gw',
  'markov-english-bpe-o4-arith',
  'markov-english-words-huffman',
  'markov-english-words-o2-arith',
  'markov-markdown-o4-arith',
  'markov-html-o4-arith',
  'markov-french-o4-arith',
  'markov-german-o4-arith',
  'markov-spanish-o4-arith',
  'markov-js-arith',
  'markov-dna-arith',
];

export const HISTOGRAM_PRESETS = {
  'english-strategies': {
    label: 'English Strategies (o2/o4)',
    ids: [
      'markov-english-o0-huffman',
      'markov-english-gw',
      'markov-english-o4-arith',
      'markov-english-o6-range',
    ],
  },
  'english-orders': {
    label: 'English Orders (o0 → o6)',
    ids: [
      'markov-english-o0-huffman',
      'markov-english-o1-gw',
      'markov-english-gw',
      'markov-english-o4-gw',
      'markov-english-o6-gw',
    ],
  },
  tokenizers: {
    label: 'Tokenizers (Bytes vs BPE vs Words)',
    ids: [
      'markov-english-o4-arith',
      'markov-english-bpe-o4-arith',
      'markov-english-words-o2-arith',
      'markov-english-o0-huffman',
    ],
  },
  'cross-domain': {
    label: 'Cross-Domain (En / Fr / De / HTML / JS / DNA)',
    ids: [
      'markov-english-o4-arith',
      'markov-french-o4-arith',
      'markov-german-o4-arith',
      'markov-html-o4-arith',
      'markov-js-arith',
      'markov-dna-arith',
    ],
  },
};

export function fmtBytes(n) {
  if (n == null || !Number.isFinite(n)) return '—';
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${Math.round(n)} B`;
}

export function fmtNum(v, decimals = 2) {
  if (v == null || !Number.isFinite(v)) return '—';
  if (Math.abs(v) >= 100) return v.toFixed(1);
  if (Math.abs(v) >= 10) return v.toFixed(decimals === 0 ? 0 : 1);
  return v.toFixed(decimals);
}

export function escHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function titleCaseSlug(slug) {
  return String(slug || '')
    .replace(/[-_]+/g, ' ')
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

/**
 * Loads `library/catalog.json`, fetches `.ecdc` (+ optional `.bpe.txt`) files,
 * and caches loaded WASM handles with an LRU bound to avoid unbounded WASM heap growth.
 */
export class CodecLibraryManager {
  constructor(wasm, { maxCachedHandles = 40 } = {}) {
    this.wasm = wasm;
    this.maxCachedHandles = maxCachedHandles;
    this.catalog = null;
    this.baseUrl = null;
    this.codecs = [];
    this.byId = new Map();
    this._catalogPromise = null;
    this._handleCache = new Map(); // id -> { handle, info, ecdcBytesLen }
    this._inflight = new Map(); // id -> Promise
  }

  async ensureCatalog() {
    if (this.catalog) return this.catalog;
    if (this._catalogPromise) return this._catalogPromise;

    this._catalogPromise = (async () => {
      let lastErr = null;
      for (const cand of CATALOG_CANDIDATES) {
        try {
          const res = await fetch(cand.url);
          if (!res.ok) {
            lastErr = new Error(`HTTP ${res.status} loading ${cand.url}`);
            continue;
          }
          const json = await res.json();
          if (Array.isArray(json.codecs) && json.codecs.length > 0) {
            this.catalog = json;
            this.baseUrl = cand.base;
            this.codecs = json.codecs.filter((c) => c?.id && c?.codec?.file);
            this.byId.clear();
            for (const c of this.codecs) this.byId.set(c.id, c);
            return this.catalog;
          }
        } catch (err) {
          lastErr = err;
        }
      }
      this._catalogPromise = null;
      throw lastErr || new Error('Codec library catalog.json not found');
    })();

    return this._catalogPromise;
  }

  codecUrl(meta) {
    const rel = meta.codec?.rel_path || `${meta.id}/${meta.codec.file}`;
    return `${this.baseUrl}/${rel}`;
  }

  bpeUrl(meta) {
    return meta.tokenizer?.merges_rel_path
      ? `${this.baseUrl}/${meta.tokenizer.merges_rel_path}`
      : null;
  }

  /**
   * Returns a list of codec descriptors for a named Pareto preset.
   */
  getPresetCodecs(preset) {
    if (!this.codecs.length) return [];
    if (preset === 'curated') {
      const picked = [];
      for (const id of CURATED_MIX_IDS) {
        const c = this.byId.get(id);
        if (c) picked.push(c);
      }
      return picked.length
        ? picked
        : this.codecs.filter((c) => c.strategy !== 'neural').slice(0, 18);
    }
    if (preset === 'english-fast') {
      return this.codecs.filter(
        (c) => c.training?.corpus_file === 'english.txt' && c.strategy !== 'neural'
      );
    }
    if (preset === 'english-all') {
      return this.codecs.filter((c) => c.training?.corpus_file === 'english.txt');
    }
    if (preset === 'human-fast') {
      return this.codecs.filter((c) => c.category === 'human-language' && c.strategy !== 'neural');
    }
    if (preset === 'all-fast') {
      return this.codecs.filter((c) => c.strategy !== 'neural');
    }
    if (preset === 'all') {
      return [...this.codecs];
    }
    return this.codecs.filter((c) => c.strategy !== 'neural').slice(0, 18);
  }

  /**
   * Resolves a histogram preset to existing catalog codec IDs.
   */
  resolveHistogramPresetIds(presetKey) {
    const def = HISTOGRAM_PRESETS[presetKey];
    if (!def) return [];
    const out = [];
    for (const id of def.ids) {
      if (this.byId.has(id)) out.push(id);
    }
    if (!out.length) {
      return this.codecs
        .filter((c) => c.strategy !== 'neural')
        .slice(0, 4)
        .map((c) => c.id);
    }
    return out;
  }

  /**
   * Loads a library codec into WASM (with LRU handle caching).
   */
  async loadCodec(meta) {
    const id = meta.id;
    if (this._handleCache.has(id)) {
      const entry = this._handleCache.get(id);
      // Refresh LRU recency
      this._handleCache.delete(id);
      this._handleCache.set(id, entry);
      return entry;
    }
    if (this._inflight.has(id)) {
      return this._inflight.get(id);
    }

    const p = (async () => {
      const cUrl = this.codecUrl(meta);
      const bUrl = this.bpeUrl(meta);
      const [ecdcRes, bpeRes] = await Promise.all([
        fetch(cUrl),
        bUrl ? fetch(bUrl) : Promise.resolve(null),
      ]);
      if (!ecdcRes.ok) throw new Error(`HTTP ${ecdcRes.status} fetching ${cUrl}`);
      const ecdcBytes = new Uint8Array(await ecdcRes.arrayBuffer());
      let bpeBytes = null;
      if (bpeRes) {
        if (!bpeRes.ok) throw new Error(`HTTP ${bpeRes.status} fetching ${bUrl}`);
        bpeBytes = new Uint8Array(await bpeRes.arrayBuffer());
      }
      const info = await this.wasm.loadCodec(ecdcBytes, bpeBytes);
      const entry = { handle: info.handle, info, ecdcBytesLen: ecdcBytes.length };

      this._evictIfNeeded();
      this._handleCache.set(id, entry);
      this._inflight.delete(id);
      return entry;
    })();

    this._inflight.set(id, p);
    try {
      return await p;
    } catch (err) {
      this._inflight.delete(id);
      throw err;
    }
  }

  _evictIfNeeded() {
    while (this._handleCache.size >= this.maxCachedHandles) {
      const oldestKey = this._handleCache.keys().next().value;
      const oldest = this._handleCache.get(oldestKey);
      this._handleCache.delete(oldestKey);
      if (oldest?.handle > 0) {
        this.wasm.ecarFreeCodec(oldest.handle);
      }
    }
  }
}
