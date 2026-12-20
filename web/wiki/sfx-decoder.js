// Self-extracting (.sfx) decoder backed by `ecdc.wasm` (WasmBackend) with lazy codec caching.

import { WasmBackend } from '../wasm-bridge.js';

const textDecoder = new TextDecoder('utf-8');

function splitShebangArgs(line) {
  const out = [];
  let cur = '';
  let inTok = false;
  let quote = null;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quote === "'") {
      if (ch === "'") quote = null;
      else cur += ch;
    } else if (quote === '"') {
      if (ch === '"') quote = null;
      else if (ch === '\\' && i + 1 < line.length) cur += line[++i];
      else cur += ch;
    } else if (/\s/.test(ch)) {
      if (inTok) {
        out.push(cur);
        cur = '';
        inTok = false;
      }
    } else if (ch === "'" || ch === '"') {
      quote = ch;
      inTok = true;
    } else {
      cur += ch;
      inTok = true;
    }
  }
  if (inTok) out.push(cur);
  return out;
}

/**
 * Parses a `#!...` header from an `.sfx` Uint8Array.
 * Supports both full headers (`#!... --codec codecs/foo.ecdc`) and compact alias headers
 * (`#!../../0`, `#!../0`, `#!./0`).
 * Returns `{ codecPath, aliasId, length, payload }`.
 */
export function parseSfxBuffer(bytes) {
  if (bytes.length < 3 || bytes[0] !== 0x23 || bytes[1] !== 0x21) {
    return { codecPath: null, aliasId: null, length: null, payload: bytes };
  }
  let nl = -1;
  for (let i = 2; i < Math.min(bytes.length, 4096); i++) {
    if (bytes[i] === 0x0a) {
      nl = i;
      break;
    }
  }
  if (nl < 0) {
    return { codecPath: null, aliasId: null, length: null, payload: bytes };
  }
  const headerLine = textDecoder.decode(bytes.subarray(2, nl)).replace(/\r$/, '').trim();
  const tokens = splitShebangArgs(headerLine);
  let codecPath = null;
  let length = null;
  for (let i = 0; i < tokens.length; i++) {
    if ((tokens[i] === '--codec' || tokens[i] === '-c') && i + 1 < tokens.length) {
      codecPath = tokens[++i];
    } else if ((tokens[i] === '--length' || tokens[i] === '-n') && i + 1 < tokens.length) {
      length = Number(tokens[++i]);
    }
  }
  let aliasId = null;
  if (!codecPath && tokens.length === 1) {
    // Compact alias header such as `#!../../0` or `#!./0`
    aliasId = tokens[0].split('/').pop() || null;
  }
  return {
    codecPath,
    aliasId,
    length,
    payload: bytes.subarray(nl + 1),
  };
}

export class WasmSfxDecoder {
  constructor(wasm) {
    this.wasm = wasm;
    this.codecHandles = new Map(); // codecPath -> { handle, info }
    this.loadingPromises = new Map();
    this.aliasCache = new Map(); // aliasId -> codecPath
  }

  static async init(wasmUrl = '../ecdc.wasm') {
    const wasm = await WasmBackend.init(wasmUrl);
    return new WasmSfxDecoder(wasm);
  }

  clearCache() {
    this.codecHandles.clear();
    this.loadingPromises.clear();
    this.aliasCache.clear();
  }

  async loadArchiveCodec(source, codecPath) {
    return this._ensureCodec(source, codecPath);
  }

  async _ensureCodec(source, codecPath) {
    const norm = codecPath.replace(/^\.\//, '');
    if (this.codecHandles.has(norm)) {
      return this.codecHandles.get(norm);
    }
    if (this.loadingPromises.has(norm)) {
      return this.loadingPromises.get(norm);
    }
    const p = (async () => {
      const ecdcBytes = await source.readBytes(norm);
      const info = await this.wasm.loadCodec(ecdcBytes);
      const entry = { handle: info.handle, info, ecdcBytesLen: ecdcBytes.length };
      this.codecHandles.set(norm, entry);
      this.loadingPromises.delete(norm);
      return entry;
    })();
    this.loadingPromises.set(norm, p);
    return p;
  }

  /**
   * Fetches and decodes an `.sfx` article from `source` using `ecdc.wasm`.
   */
  async decodeArticle(source, article) {
    const tFetch0 = performance.now();
    const sfxBytes = await source.readBytes(article.path);
    const fetchMs = performance.now() - tFetch0;

    const parsed = parseSfxBuffer(sfxBytes);
    let codecPath = parsed.codecPath;
    if (!codecPath && parsed.aliasId) {
      if (this.aliasCache.has(parsed.aliasId)) {
        codecPath = this.aliasCache.get(parsed.aliasId);
      } else {
        const aliased = source.manifest?.codec_aliases?.[parsed.aliasId];
        if (aliased) {
          codecPath = source.manifest?.codec_files?.[aliased] || `codecs/${aliased}.ecdc`;
          this.aliasCache.set(parsed.aliasId, codecPath);
        } else {
          // Read the runnable alias wrapper script (`0`, `1`, ...) directly from the archive
          try {
            const wrapperBytes = await source.readBytes(parsed.aliasId);
            const wrapperText = textDecoder.decode(wrapperBytes);
            const m = wrapperText.match(
              /--codec\s+["']?(?:\$\(dirname "\$0"\)\/)?([^\s"']+\.(?:ecdc|ecic))["']?/
            );
            if (m) {
              codecPath = m[1];
              this.aliasCache.set(parsed.aliasId, codecPath);
            }
          } catch {
            // Fall through to article.codecId if present
          }
        }
      }
    }
    if (!codecPath && article.codecId) {
      codecPath =
        source.manifest?.codec_files?.[article.codecId] || `codecs/${article.codecId}.ecdc`;
    }

    if (!codecPath) {
      // Plain uncompressed fallback
      const text = textDecoder.decode(sfxBytes);
      return {
        text,
        bytes: sfxBytes,
        rawBytes: sfxBytes.length,
        sfxBytes: sfxBytes.length,
        codecId: 'raw',
        codecHandle: null,
        codecEcdcBytesLen: 0,
        fetchMs,
        decodeMs: 0,
      };
    }

    const codecEntry = await this._ensureCodec(source, codecPath);
    const useEos = parsed.length == null;
    const tDec0 = performance.now();
    const res = await this.wasm.decode(
      codecEntry.handle,
      parsed.payload,
      parsed.length ?? 0,
      useEos
    );
    const decodeMs = performance.now() - tDec0;
    const text = textDecoder.decode(res.bytes);
    const codecId = codecPath
      .split('/')
      .pop()
      .replace(/\.(?:ecdc|ecic)$/i, '');

    return {
      text,
      bytes: res.bytes,
      rawBytes: res.bytes.length,
      sfxBytes: sfxBytes.length,
      codecId,
      codecHandle: codecEntry.handle,
      codecInfo: codecEntry.info,
      codecEcdcBytesLen: codecEntry.ecdcBytesLen,
      fetchMs,
      decodeMs,
    };
  }
}
