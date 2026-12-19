// Dual-backend loader: automatically uses the native `ecdc ui` HTTP server
// when available, or falls back seamlessly to WebAssembly (`ecdc.wasm`) on static hosts.

import { WasmBackend } from './wasm-bridge.js';

export class NativeBackend {
  constructor(healthInfo) {
    this.mode = 'native';
    this._health = healthInfo;
  }

  async health() {
    return this._health;
  }

  async _fetchJson(url, opts = {}) {
    const res = await fetch(url, opts);
    const text = await res.text();
    if (!res.ok) throw new Error(text || `HTTP ${res.status}`);
    return JSON.parse(text);
  }

  async train(corpusBytes, opts) {
    const params = new URLSearchParams({
      order: String(opts.order ?? 1),
      max_states: String(opts.max_states ?? 256),
      alphabet: opts.alphabet ?? 'bytes',
      strategy: opts.strategy ?? 'huffman',
      framing: opts.framing ?? 'eos_delimited',
    });
    if (opts.alphabet === 'tokens' || opts.alphabet === 'bpe') {
      params.set('bpe_vocab', String(opts.bpe_vocab ?? 512));
    }
    if (opts.alphabet === 'words') {
      params.set('word_vocab', String(opts.word_vocab ?? 2048));
    }
    if (opts.strategy === 'neural' && opts.neural) {
      const nn = opts.neural;
      if (nn.num_layers != null) params.set('nn_layers', String(nn.num_layers));
      if (nn.attention_layers != null) params.set('nn_attention', String(nn.attention_layers));
      if (nn.num_heads != null) params.set('nn_heads', String(nn.num_heads));
      if (nn.context_len != null) params.set('nn_context', String(nn.context_len));
      if (nn.embed_dim != null) params.set('nn_embed', String(nn.embed_dim));
      if (nn.hidden_dim != null) params.set('nn_hidden', String(nn.hidden_dim));
      if (nn.activation != null) params.set('nn_activation', String(nn.activation));
      if (nn.learning_rate != null) params.set('nn_lr', String(nn.learning_rate));
      if (nn.epochs != null) params.set('nn_epochs', String(nn.epochs));
      if (nn.batch_size != null) params.set('nn_batch', String(nn.batch_size));
      if (nn.weight_decay != null) params.set('nn_weight_decay', String(nn.weight_decay));
      if (nn.seed != null) params.set('nn_seed', String(nn.seed));
    }
    if (opts.lz77 && opts.strategy !== 'neural') {
      params.set('lz77', '1');
      if (opts.lz77.window_size != null) params.set('lz77_window', String(opts.lz77.window_size));
      if (opts.lz77.min_match != null) params.set('lz77_min_match', String(opts.lz77.min_match));
      if (opts.lz77.max_match != null) params.set('lz77_max_match', String(opts.lz77.max_match));
      if (opts.lz77.max_chain != null) params.set('lz77_max_chain', String(opts.lz77.max_chain));
      if (opts.lz77.lazy_match != null) params.set('lz77_lazy', opts.lz77.lazy_match ? '1' : '0');
    }
    return this._fetchJson(`/api/train?${params}`, {
      method: 'POST',
      body: corpusBytes,
    });
  }

  async loadCodec(ecdcBytes, bpeBytes = null) {
    let info = await this._fetchJson('/api/load', {
      method: 'POST',
      body: ecdcBytes,
    });
    if (bpeBytes && bpeBytes.length > 0) {
      info = await this._fetchJson(`/api/attach-bpe?handle=${info.handle}`, {
        method: 'POST',
        body: bpeBytes,
      });
    }
    return info;
  }

  async saveCodec(handle) {
    const res = await fetch(`/api/save?handle=${handle}`);
    if (!res.ok) throw new Error(await res.text());
    return new Uint8Array(await res.arrayBuffer());
  }

  async saveBpe(handle) {
    const res = await fetch(`/api/save-bpe?handle=${handle}`);
    if (!res.ok) throw new Error(await res.text());
    return new Uint8Array(await res.arrayBuffer());
  }

  async inspect(handle) {
    return this._fetchJson(`/api/inspect?handle=${handle}`);
  }

  async encode(handle, inputBytes, useEos) {
    const t0 = performance.now();
    const res = await fetch(`/api/encode?handle=${handle}&eos=${useEos ? 1 : 0}`, {
      method: 'POST',
      body: inputBytes,
    });
    if (!res.ok) throw new Error(await res.text());
    const bytes = new Uint8Array(await res.arrayBuffer());
    const serverUs = Number(res.headers.get('X-Elapsed-Us') || 0);
    const symbolCount = Number(res.headers.get('X-Symbol-Count') || bytes.length);
    const elapsedMs = serverUs > 0 ? serverUs / 1000 : performance.now() - t0;
    return { bytes, symbolCount, elapsedMs };
  }

  async encodeHistogram(handle, inputBytes, format = 'svg') {
    const t0 = performance.now();
    const params = new URLSearchParams({
      handle: String(handle),
      format: String(format),
    });
    const res = await fetch(`/api/histogram?${params}`, {
      method: 'POST',
      body: inputBytes,
    });
    const content = await res.text();
    if (!res.ok) throw new Error(content || `HTTP ${res.status}`);
    const serverUs = Number(res.headers.get('X-Elapsed-Us') || 0);
    const elapsedMs = serverUs > 0 ? serverUs / 1000 : performance.now() - t0;
    return { content, format, elapsedMs };
  }

  async decode(handle, encodedBytes, expectedLen, useEos) {
    const t0 = performance.now();
    const res = await fetch(
      `/api/decode?handle=${handle}&eos=${useEos ? 1 : 0}&len=${expectedLen ?? 0}`,
      {
        method: 'POST',
        body: encodedBytes,
      }
    );
    if (!res.ok) throw new Error(await res.text());
    const bytes = new Uint8Array(await res.arrayBuffer());
    const serverUs = Number(res.headers.get('X-Elapsed-Us') || 0);
    const symbolCount = Number(res.headers.get('X-Symbol-Count') || bytes.length);
    const elapsedMs = serverUs > 0 ? serverUs / 1000 : performance.now() - t0;
    return { bytes, symbolCount, elapsedMs };
  }

  async analyze(handle, inputBytes) {
    return this._fetchJson(`/api/analyze?handle=${handle}`, {
      method: 'POST',
      body: inputBytes,
    });
  }

  async sortCheck(handle, keysText) {
    return this._fetchJson(`/api/sort-check?handle=${handle}`, {
      method: 'POST',
      body: new TextEncoder().encode(keysText),
    });
  }

  async bench(handle, inputBytes, iters = 100, useEos = false) {
    return this._fetchJson(
      `/api/bench?handle=${handle}&iters=${iters}&eos=${useEos ? 1 : 0}`,
      {
        method: 'POST',
        body: inputBytes,
      }
    );
  }

  async generate(handle, { symbols = 256, seed = 42, stopOnEos = false, randomBytes = null } = {}) {
    const t0 = performance.now();
    const params = new URLSearchParams({
      handle: String(handle),
      symbols: String(symbols),
      seed: String(seed),
      stop_on_eos: stopOnEos ? '1' : '0',
    });
    const data = await this._fetchJson(`/api/generate?${params}`, {
      method: 'POST',
      body: randomBytes && randomBytes.length ? randomBytes : undefined,
    });
    data.elapsedMs = data.elapsed_us > 0 ? data.elapsed_us / 1000 : performance.now() - t0;
    return data;
  }
}

/**
 * Probes `/api/health` for the embedded native `ecdc ui` server.
 * If absent (static site hosting), loads `./ecdc.wasm` via WebAssembly.
 */
export async function connectBackend() {
  const forced = new URLSearchParams(window.location.search).get('backend');
  const isLocal = /^(localhost|127\.0\.0\.1|\[::1\])$/i.test(window.location.hostname);
  if (forced === 'native' || (forced !== 'wasm' && isLocal)) {
    try {
      const res = await fetch('/api/health', { cache: 'no-store' });
      if (res.ok) {
        const info = await res.json();
        if (info && info.mode === 'native') {
          return new NativeBackend(info);
        }
      }
    } catch {
      // Fall through to WASM static mode
    }
  }
  return WasmBackend.init('./ecdc.wasm');
}
