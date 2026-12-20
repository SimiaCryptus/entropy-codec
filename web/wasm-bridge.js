// Zero-dependency ES6 WebAssembly bridge for `ecdc.wasm` (entropy-codec-wasm).

const encoder = new TextEncoder();
const decoder = new TextDecoder();

export class WasmBackend {
  constructor(instance) {
    this.mode = 'wasm';
    this.instance = instance;
    this.exp = instance.exports;
  }

  static async init(wasmUrl = './ecdc.wasm') {
    let instance;
    try {
      if (WebAssembly.instantiateStreaming) {
        const res = await fetch(wasmUrl);
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} fetching ${wasmUrl}`);
        }
        try {
          const out = await WebAssembly.instantiateStreaming(res.clone(), {});
          instance = out.instance;
        } catch {
          // Fallback for static servers without application/wasm MIME type
          const buf = await res.arrayBuffer();
          const out = await WebAssembly.instantiate(buf, {});
          instance = out.instance;
        }
      } else {
        const res = await fetch(wasmUrl);
        if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${wasmUrl}`);
        const buf = await res.arrayBuffer();
        const out = await WebAssembly.instantiate(buf, {});
        instance = out.instance;
      }
    } catch (err) {
      throw new Error(
        `Failed to load WebAssembly module (${wasmUrl}): ${err.message}. ` +
          `Build it with: cargo build --release --target wasm32-unknown-unknown -p entropy-codec-wasm ` +
          `and copy target/wasm32-unknown-unknown/release/ecdc_wasm.wasm to web/ecdc.wasm`
      );
    }
    return new WasmBackend(instance);
  }

  _withInputBytes(bytes, fn) {
    const len = bytes.length;
    const ptr = len > 0 ? this.exp.ecdc_wasm_alloc(len) : 0;
    try {
      if (len > 0) {
        new Uint8Array(this.exp.memory.buffer, ptr, len).set(bytes);
      }
      return fn(ptr, len);
    } finally {
      if (len > 0) {
        this.exp.ecdc_wasm_dealloc(ptr, len);
      }
    }
  }

  _readResultBytes() {
    const ptr = this.exp.ecdc_wasm_result_ptr();
    const len = this.exp.ecdc_wasm_result_len();
    return new Uint8Array(this.exp.memory.buffer, ptr, len).slice();
  }

  _readError() {
    const ptr = this.exp.ecdc_wasm_error_ptr();
    const len = this.exp.ecdc_wasm_error_len();
    if (len === 0) return 'Unknown WASM error';
    return decoder.decode(new Uint8Array(this.exp.memory.buffer, ptr, len));
  }

  async health() {
    return { mode: 'wasm', version: '0.1.0', threads: false, preloaded_codec: null };
  }

  async train(corpusBytes, opts) {
    const alphaId =
      opts.alphabet === 'utf8'
        ? 1
        : opts.alphabet === 'tokens' || opts.alphabet === 'bpe'
          ? 2
          : opts.alphabet === 'words'
            ? 3
            : 0;
    const stratId =
      opts.strategy === 'gilbert_moore'
        ? 1
        : opts.strategy === 'garsia_wachs'
          ? 2
          : opts.strategy === 'arithmetic'
            ? 3
            : opts.strategy === 'range'
              ? 4
              : opts.strategy === 'neural'
                ? 5
                : opts.strategy === 'fuzzy_huffman'
                  ? 6
                  : 0;
    const framingId = opts.framing === 'length_declared' ? 0 : 1;

    let handle;
    if (opts.strategy === 'neural' && this.exp.ecdc_wasm_train_neural) {
      const nn = opts.neural || {};
      const actMap = { gelu: 0, relu: 1, tanh: 2, silu: 3 };
      const actId = actMap[String(nn.activation ?? 'gelu').toLowerCase()] ?? 0;
      handle = this._withInputBytes(corpusBytes, (ptr, len) =>
        this.exp.ecdc_wasm_train_neural(
          ptr,
          len,
          alphaId,
          framingId,
          nn.num_layers ?? 2,
          nn.attention_layers ?? 1,
          nn.num_heads ?? 2,
          nn.context_len ?? 6,
          nn.embed_dim ?? 16,
          nn.hidden_dim ?? 48,
          actId,
          nn.learning_rate ?? 0.01,
          nn.epochs ?? 6,
          nn.batch_size ?? 32,
          nn.weight_decay ?? 1e-4,
          (nn.seed ?? 42) >>> 0,
          nn.cdf_bits ?? 14
        )
      );
    } else if (opts.lz77 && this.exp.ecdc_wasm_train_lz77) {
      const lz = opts.lz77;
      handle = this._withInputBytes(corpusBytes, (ptr, len) =>
        this.exp.ecdc_wasm_train_lz77(
          ptr,
          len,
          opts.order ?? 1,
          opts.max_states ?? 256,
          alphaId,
          stratId,
          framingId,
          lz.window_size ?? 32768,
          lz.min_match ?? 4,
          lz.max_match ?? 258,
          lz.max_chain ?? 32,
          lz.lazy_match === false ? 0 : 1
        )
      );
    } else {
      handle = this._withInputBytes(corpusBytes, (ptr, len) =>
        this.exp.ecdc_wasm_train(
          ptr,
          len,
          opts.order ?? 1,
          opts.max_states ?? 256,
          alphaId,
          stratId,
          framingId
        )
      );
    }
    if (handle < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }

  async loadCodec(ecdcBytes, bpeBytes = null) {
    let handle;
    if (bpeBytes && bpeBytes.length > 0 && this.exp.ecdc_wasm_load_codec_with_bpe) {
      handle = this._withInputBytes(ecdcBytes, (ePtr, eLen) =>
        this._withInputBytes(bpeBytes, (bPtr, bLen) =>
          this.exp.ecdc_wasm_load_codec_with_bpe(ePtr, eLen, bPtr, bLen)
        )
      );
    } else {
      handle = this._withInputBytes(ecdcBytes, (ptr, len) =>
        this.exp.ecdc_wasm_load_codec(ptr, len)
      );
    }
    if (handle < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }

  async saveCodec(handle) {
    const rc = this.exp.ecdc_wasm_save_codec(handle);
    if (rc < 0) throw new Error(this._readError());
    return this._readResultBytes();
  }

  async saveBpe(handle) {
    if (!this.exp.ecdc_wasm_save_bpe) {
      throw new Error('WASM module does not support BPE export');
    }
    const rc = this.exp.ecdc_wasm_save_bpe(handle);
    if (rc < 0) throw new Error(this._readError());
    return this._readResultBytes();
  }

  async inspect(handle) {
    const rc = this.exp.ecdc_wasm_inspect(handle);
    if (rc < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }

  async encode(handle, inputBytes, useEos) {
    const t0 = performance.now();
    const rc = this._withInputBytes(inputBytes, (ptr, len) =>
      this.exp.ecdc_wasm_encode(handle, ptr, len, useEos ? 1 : 0)
    );
    const elapsedMs = performance.now() - t0;
    if (rc < 0) throw new Error(this._readError());
    const symbolCount = this.exp.ecdc_wasm_last_symbol_count
      ? this.exp.ecdc_wasm_last_symbol_count()
      : encodedBytes.length;
    return { bytes: this._readResultBytes(), symbolCount, elapsedMs };
  }

  async encodeHistogram(handle, inputBytes, format = 'svg') {
    const fmtId = format === 'txt' ? 1 : format === 'svg' ? 2 : 0;
    const t0 = performance.now();
    const rc = this._withInputBytes(inputBytes, (ptr, len) =>
      this.exp.ecdc_wasm_encode_histogram(handle, ptr, len, fmtId)
    );
    const elapsedMs = performance.now() - t0;
    if (rc < 0) throw new Error(this._readError());
    const content = decoder.decode(this._readResultBytes());
    return { content, format, elapsedMs };
  }

  async decode(handle, encodedBytes, expectedLen, useEos) {
    const t0 = performance.now();
    const rc = this._withInputBytes(encodedBytes, (ptr, len) =>
      this.exp.ecdc_wasm_decode(handle, ptr, len, expectedLen ?? 0, useEos ? 1 : 0)
    );
    const elapsedMs = performance.now() - t0;
    if (rc < 0) throw new Error(this._readError());
    const symbolCount = this.exp.ecdc_wasm_last_symbol_count
      ? this.exp.ecdc_wasm_last_symbol_count()
      : encodedBytes.length;
    return { bytes: this._readResultBytes(), symbolCount, elapsedMs };
  }

  async analyze(handle, inputBytes) {
    const rc = this._withInputBytes(inputBytes, (ptr, len) =>
      this.exp.ecdc_wasm_analyze(handle, ptr, len)
    );
    if (rc < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }

  async sortCheck(handle, keysText) {
    const bytes = encoder.encode(keysText);
    const rc = this._withInputBytes(bytes, (ptr, len) =>
      this.exp.ecdc_wasm_sort_check(handle, ptr, len)
    );
    if (rc < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }

  async bench(handle, inputBytes, iters = 100, useEos = false) {
    let encBytes = new Uint8Array(0);
    let symCount = inputBytes.length;
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) {
      const r = await this.encode(handle, inputBytes, useEos);
      encBytes = r.bytes;
      symCount = r.symbolCount ?? inputBytes.length;
    }
    const encSec = (performance.now() - t0) / 1000;

    const t1 = performance.now();
    for (let i = 0; i < iters; i++) {
      await this.decode(handle, encBytes, symCount, useEos);
    }
    const decSec = (performance.now() - t1) / 1000;

    const totalMb = (inputBytes.length * iters) / (1024 * 1024);
    return {
      raw_bytes: inputBytes.length,
      encoded_bytes: encBytes.length,
      ratio: encBytes.length > 0 ? inputBytes.length / encBytes.length : 1,
      encode_mb_s: encSec > 0 ? totalMb / encSec : 0,
      decode_mb_s: decSec > 0 ? totalMb / decSec : 0,
      iters,
    };
  }

  async generate(handle, { symbols = 256, seed = 42, stopOnEos = false, randomBytes = null } = {}) {
    const t0 = performance.now();
    const seedLo = seed >>> 0;
    const seedHi = Math.floor(seed / 0x100000000) >>> 0;
    const rc =
      randomBytes && randomBytes.length
        ? this._withInputBytes(randomBytes, (ptr, len) =>
            this.exp.ecdc_wasm_generate(
              handle,
              ptr,
              len,
              symbols,
              seedLo,
              seedHi,
              stopOnEos ? 1 : 0
            )
          )
        : this.exp.ecdc_wasm_generate(handle, 0, 0, symbols, seedLo, seedHi, stopOnEos ? 1 : 0);
    const elapsedMs = performance.now() - t0;
    if (rc < 0) throw new Error(this._readError());
    const data = JSON.parse(decoder.decode(this._readResultBytes()));
    data.elapsedMs = elapsedMs;
    return data;
  }

  // --- ECAR (.ecar) entropy-coded archive helpers ---

  ecarParseHeader(headerBytes) {
    if (!this.exp.ecdc_wasm_ecar_parse_header) {
      throw new Error(
        'WASM binary does not export ecdc_wasm_ecar_parse_header; rebuild web/ecdc.wasm'
      );
    }
    const rc = this._withInputBytes(headerBytes, (ptr, len) =>
      this.exp.ecdc_wasm_ecar_parse_header(ptr, len)
    );
    if (rc < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }

  ecarDecodeName(codecHandle, encNameBytes) {
    const rc = this._withInputBytes(encNameBytes, (ptr, len) =>
      this.exp.ecdc_wasm_ecar_decode_name(codecHandle, ptr, len)
    );
    if (rc < 0) throw new Error(this._readError());
    return decoder.decode(this._readResultBytes());
  }

  ecarDecodeIndexBlock(codecHandle, blockBytes) {
    if (!this.exp.ecdc_wasm_ecar_decode_index_block) {
      throw new Error(
        'WASM binary does not export ecdc_wasm_ecar_decode_index_block; rebuild web/ecdc.wasm'
      );
    }
    const rc = this._withInputBytes(blockBytes, (ptr, len) =>
      this.exp.ecdc_wasm_ecar_decode_index_block(codecHandle, ptr, len)
    );
    if (rc < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }

  ecarFreeCodec(codecHandle) {
    if (codecHandle > 0 && this.exp.ecdc_wasm_free_codec) {
      this.exp.ecdc_wasm_free_codec(codecHandle);
    }
  }

  /**
   * Packs `entries` (`[{ name: string, data: Uint8Array, exec?: boolean }]`) into an `.ecar` Uint8Array.
   */
  ecarPack(entries, { order = 2, maxStates = 256, strategy = 'huffman' } = {}) {
    if (!this.exp.ecdc_wasm_ecar_pack) {
      throw new Error('WASM binary does not export ecdc_wasm_ecar_pack; rebuild web/ecdc.wasm');
    }
    const stratId =
      strategy === 'gilbert_moore'
        ? 1
        : strategy === 'garsia_wachs'
          ? 2
          : strategy === 'arithmetic'
            ? 3
            : strategy === 'range'
              ? 4
              : 0;

    const encodedNames = entries.map((e) => encoder.encode(e.name));
    let totalLen = 4;
    for (let i = 0; i < entries.length; i++) {
      totalLen += 4 + encodedNames[i].length + 1 + 4 + entries[i].data.length;
    }
    const wire = new Uint8Array(totalLen);
    const dv = new DataView(wire.buffer);
    let pos = 0;
    dv.setUint32(pos, entries.length, true);
    pos += 4;
    for (let i = 0; i < entries.length; i++) {
      const nb = encodedNames[i];
      const db = entries[i].data;
      dv.setUint32(pos, nb.length, true);
      pos += 4;
      wire.set(nb, pos);
      pos += nb.length;
      wire[pos++] = entries[i].exec ? 1 : 0;
      dv.setUint32(pos, db.length, true);
      pos += 4;
      wire.set(db, pos);
      pos += db.length;
    }

    const rc = this._withInputBytes(wire, (ptr, len) =>
      this.exp.ecdc_wasm_ecar_pack(ptr, len, order, maxStates, stratId)
    );
    if (rc < 0) throw new Error(this._readError());
    return this._readResultBytes();
  }

  ecarList(archiveBytes) {
    if (!this.exp.ecdc_wasm_ecar_list) {
      throw new Error('WASM binary does not export ecdc_wasm_ecar_list; rebuild web/ecdc.wasm');
    }
    const rc = this._withInputBytes(archiveBytes, (ptr, len) =>
      this.exp.ecdc_wasm_ecar_list(ptr, len)
    );
    if (rc < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }

  /**
   * Evaluates binary cyclic interleaving of two loaded codecs (`handleA`, `handleB`) on `inputBytes`.
   * Returns `{ total_symbols, encoded_bytes, switches, codec_symbol_counts, single_codec_bits, segments }`.
   */
  async interleaveTrace(
    handleA,
    handleB,
    inputBytes,
    { useEos = true, contextPolicy = 'lockstep', golombK = 4 } = {}
  ) {
    if (!this.exp.ecdc_wasm_interleave_trace) {
      throw new Error(
        'WASM binary does not export ecdc_wasm_interleave_trace; rebuild web/ecdc.wasm'
      );
    }
    const policyId = contextPolicy === 'resume' ? 1 : contextPolicy === 'reset' ? 2 : 0;
    const rc = this._withInputBytes(inputBytes, (ptr, len) =>
      this.exp.ecdc_wasm_interleave_trace(
        handleA,
        handleB,
        ptr,
        len,
        useEos ? 1 : 0,
        policyId,
        golombK
      )
    );
    if (rc < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }

  /**
   * Evaluates thermodynamic predictive model mixing of two compatible arithmetic/range codecs
   * (`handleA`, `handleB`) on `inputBytes`.
   * Returns `{ total_symbols, encoded_bytes, mixed_bits, single_codec_bits, mean_weights, final_weights, mean_weight_entropy, temperature, decay }`.
   */
  async thermoMixTrace(
    handleA,
    handleB,
    inputBytes,
    { useEos = true, coder = 'auto', temperature = 1.0, decay = 0.96 } = {}
  ) {
    if (!this.exp.ecdc_wasm_thermo_mix_trace) {
      throw new Error(
        'WASM binary does not export ecdc_wasm_thermo_mix_trace; rebuild web/ecdc.wasm'
      );
    }
    const coderId = coder === 'range' ? 1 : coder === 'arithmetic' ? 2 : 0;
    const rc = this._withInputBytes(inputBytes, (ptr, len) =>
      this.exp.ecdc_wasm_thermo_mix_trace(
        handleA,
        handleB,
        ptr,
        len,
        useEos ? 1 : 0,
        coderId,
        temperature,
        decay
      )
    );
    if (rc < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }

  /**
   * Evaluates a bank of loaded single-codec handles against `inputBytes`, returning
   * `{ stats, pca }` (summary-only by default).
   */
  async bankAnalyze(handles, inputBytes, { pcaPreprocess = 'row-centered', pcaWindow = 16 } = {}) {
    if (!this.exp.ecdc_wasm_bank_analyze) {
      throw new Error('WASM binary does not export ecdc_wasm_bank_analyze; rebuild web/ecdc.wasm');
    }
    const prepId =
      pcaPreprocess === 'excess-over-oracle' ? 1 : pcaPreprocess === 'column-centered' ? 2 : 0;
    const hBytes = new Uint8Array(new Int32Array(handles).buffer);
    const rc = this._withInputBytes(hBytes, (hPtr) =>
      this._withInputBytes(inputBytes, (inPtr, inLen) =>
        this.exp.ecdc_wasm_bank_analyze(hPtr, handles.length, inPtr, inLen, prepId, pcaWindow)
      )
    );
    if (rc < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }

  /**
   * Jointly optimizes codec subset, cyclic ordering, interval segmentation, and optional
   * orthogonal LZ77 over `handles`. Registers the winning `.ecic` handle if interleaved wins.
   */
  async interleaveOptimize(
    handles,
    inputBytes,
    { maxK = 4, contextPolicy = 'lockstep', lz77 = true } = {}
  ) {
    if (!this.exp.ecdc_wasm_interleave_optimize) {
      throw new Error(
        'WASM binary does not export ecdc_wasm_interleave_optimize; rebuild web/ecdc.wasm'
      );
    }
    const policyId = contextPolicy === 'resume' ? 1 : contextPolicy === 'reset' ? 2 : 0;
    const hBytes = new Uint8Array(new Int32Array(handles).buffer);
    const rc = this._withInputBytes(hBytes, (hPtr) =>
      this._withInputBytes(inputBytes, (inPtr, inLen) =>
        this.exp.ecdc_wasm_interleave_optimize(
          hPtr,
          handles.length,
          inPtr,
          inLen,
          maxK,
          policyId,
          lz77 ? 1 : 0
        )
      )
    );
    if (rc < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }

  /**
   * Runs symbol-level masked EM successor codec training (Hard or Soft) in WASM over
   * `seedHandles` and `trainBytes`. Registers the trained `.ecic` handle in WASM state.
   */
  async emTrain(
    seedHandles,
    trainBytes,
    { order = 2, maxStates = 256, strategy = 'range', mode = 'hard', iters = 4, lz77 = true } = {}
  ) {
    if (!this.exp.ecdc_wasm_em_train) {
      throw new Error('WASM binary does not export ecdc_wasm_em_train; rebuild web/ecdc.wasm');
    }
    const stratId = strategy === 'huffman' ? 0 : strategy === 'arithmetic' ? 3 : 4;
    const modeId = mode === 'soft' ? 1 : 0;
    const hBytes = new Uint8Array(new Int32Array(seedHandles).buffer);
    const rc = this._withInputBytes(hBytes, (hPtr) =>
      this._withInputBytes(trainBytes, (inPtr, inLen) =>
        this.exp.ecdc_wasm_em_train(
          hPtr,
          seedHandles.length,
          inPtr,
          inLen,
          order,
          maxStates,
          stratId,
          modeId,
          iters,
          lz77 ? 1 : 0
        )
      )
    );
    if (rc < 0) throw new Error(this._readError());
    return JSON.parse(decoder.decode(this._readResultBytes()));
  }
}
