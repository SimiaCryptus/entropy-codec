// Random-access POSIX USTAR / PAX / GNU-LongName tar reader over browser File/Blob
// plus an Exploded-URL static-hosting data source for `.ecdc.tar` archives.

const textDecoder = new TextDecoder('utf-8');

function readCString(bytes, start, len) {
  let end = start;
  const max = start + len;
  while (end < max && bytes[end] !== 0) end++;
  return textDecoder.decode(bytes.subarray(start, end));
}

function parseOctal(bytes, start, len) {
  // Handle GNU base-256 binary size encoding (high bit set on first byte)
  if ((bytes[start] & 0x80) !== 0) {
    let val = 0;
    for (let i = 1; i < len; i++) {
      val = val * 256 + bytes[start + i];
    }
    return val;
  }
  const s = readCString(bytes, start, len).trim();
  if (!s) return 0;
  return parseInt(s, 8) || 0;
}

function parsePaxPath(paxBytes) {
  const text = textDecoder.decode(paxBytes);
  let pos = 0;
  while (pos < text.length) {
    const sp = text.indexOf(' ', pos);
    if (sp < 0) break;
    const recLen = parseInt(text.slice(pos, sp), 10);
    if (!recLen || recLen <= 0) break;
    const rec = text.slice(sp + 1, pos + recLen);
    if (rec.startsWith('path=')) {
      return rec.slice(5).replace(/\n$/, '');
    }
    pos += recLen;
  }
  return null;
}

function titleFromPath(path) {
  const base = path.split('/').pop() || path;
  const noSfx = base.replace(/\.sfx$/i, '');
  const noId = noSfx.replace(/__\d+$/, '');
  return noId.replace(/_/g, ' ');
}

function normalizeTitleKey(title) {
  return String(title || '')
    .trim()
    .replace(/_/g, ' ')
    .replace(/\s+/g, ' ')
    .toLowerCase();
}

function populateRedirectsMap(redirectsMap, rawObj) {
  if (!rawObj || typeof rawObj !== 'object') return;
  for (const [src, dst] of Object.entries(rawObj)) {
    if (typeof dst !== 'string' || !dst.trim()) continue;
    const key = normalizeTitleKey(src);
    if (key) redirectsMap.set(key, dst.trim());
  }
}

function resolveTitleWithRedirects(titleMap, redirectsMap, title) {
  const startKey = normalizeTitleKey(title);
  if (!startKey) return null;
  const direct = titleMap.get(startKey);
  if (direct) return { article: direct, redirectedFrom: null };

  let curKey = startKey;
  const visited = new Set([curKey]);
  for (let hop = 0; hop < 6; hop++) {
    const nextTitle = redirectsMap.get(curKey);
    if (!nextTitle) return null;
    const nextKey = normalizeTitleKey(nextTitle);
    const targetArt = titleMap.get(nextKey);
    if (targetArt) {
      return { article: targetArt, redirectedFrom: String(title || '').trim() };
    }
    if (visited.has(nextKey)) return null;
    visited.add(nextKey);
    curKey = nextKey;
  }
  return null;
}

/**
 * Random-access tar reader backed by a local `File` / `Blob` via `Blob.slice()`.
 * Handles multi-gigabyte `.ecdc.tar` archives without loading payloads into RAM.
 */
export class TarBlobSource {
  constructor(file) {
    this.kind = 'tar';
    this.label = file.name || 'local.ecdc.tar';
    this.file = file;
    this.entries = new Map(); // normalized path -> { name, offset, size }
    this.articles = []; // [{ title, path, rawBytes, sfxBytes, codecId }]
    this.titleMap = new Map(); // normalized lowercase title -> article
    this.redirects = new Map(); // normalized lowercase source title -> target title
    this.manifest = null;
  }

  async open(onProgress = null) {
    const totalSize = this.file.size;
    let offset = 0;
    let zeroBlocks = 0;
    let pendingLongName = null;
    let count = 0;
    let lastReport = 0;

    while (offset + 512 <= totalSize) {
      const hdrBuf = await this.file.slice(offset, offset + 512).arrayBuffer();
      const hdr = new Uint8Array(hdrBuf);

      // Detect end-of-archive (two consecutive 512-byte zero blocks)
      let allZero = true;
      for (let i = 0; i < 512; i++) {
        if (hdr[i] !== 0) {
          allZero = false;
          break;
        }
      }
      if (allZero) {
        zeroBlocks++;
        offset += 512;
        if (zeroBlocks >= 2) break;
        continue;
      }
      zeroBlocks = 0;

      const rawName = readCString(hdr, 0, 100);
      const prefix = readCString(hdr, 345, 155);
      const size = parseOctal(hdr, 124, 12);
      const typeFlag = hdr[156];
      const dataOffset = offset + 512;
      const padded = Math.ceil(size / 512) * 512;
      offset = dataOffset + padded;

      // GNU LongName ('L' = 76)
      if (typeFlag === 76) {
        const nameBuf = await this.file.slice(dataOffset, dataOffset + size).arrayBuffer();
        pendingLongName = readCString(new Uint8Array(nameBuf), 0, size).replace(/\0+$/, '');
        continue;
      }
      // PAX extended header ('x' = 120)
      if (typeFlag === 120) {
        const paxBuf = await this.file.slice(dataOffset, dataOffset + size).arrayBuffer();
        const paxPath = parsePaxPath(new Uint8Array(paxBuf));
        if (paxPath) pendingLongName = paxPath;
        continue;
      }

      let fullName = pendingLongName || (prefix ? `${prefix}/${rawName}` : rawName);
      pendingLongName = null;
      fullName = fullName.replace(/^\.\//, '');

      // Regular file ('0' = 48 or NUL = 0)
      if (typeFlag === 0 || typeFlag === 48) {
        this.entries.set(fullName, { name: fullName, offset: dataOffset, size });
        count++;
        const now = performance.now();
        if (onProgress && (count % 500 === 0 || now - lastReport > 120)) {
          lastReport = now;
          onProgress({ scanned: count, offset, totalSize });
        }
      }
    }

    if (onProgress) onProgress({ scanned: count, offset: totalSize, totalSize });

    // Load manifest.json if present
    if (this.entries.has('manifest.json')) {
      try {
        const mBytes = await this.readBytes('manifest.json');
        this.manifest = JSON.parse(textDecoder.decode(mBytes));
      } catch {
        this.manifest = null;
      }
    }

    // Load index.json if present (fast, preserves exact titles); otherwise synthesize from .sfx paths
    if (this.entries.has('index.json')) {
      const idxBytes = await this.readBytes('index.json');
      const rows = JSON.parse(textDecoder.decode(idxBytes));
      for (const row of rows) {
        const [title, path, rawBytes, sfxBytes, codecId] = row;
        const normPath = String(path).replace(/^\.\//, '');
        const art = { title, path: normPath, rawBytes, sfxBytes, codecId };
        this.articles.push(art);
        this.titleMap.set(normalizeTitleKey(title), art);
      }
    } else {
      for (const [name, entry] of this.entries.entries()) {
        if (name.endsWith('.sfx') && name !== 'redirects.json.sfx') {
          const title = titleFromPath(name);
          const art = { title, path: name, rawBytes: null, sfxBytes: entry.size, codecId: null };
          this.articles.push(art);
          this.titleMap.set(normalizeTitleKey(title), art);
        }
      }
    }

    // Load redirects.json if present (separate redirect manifest, not in article list)
    if (this.entries.has('redirects.json')) {
      try {
        const rBytes = await this.readBytes('redirects.json');
        populateRedirectsMap(this.redirects, JSON.parse(textDecoder.decode(rBytes)));
      } catch {
        this.redirects.clear();
      }
    }

    return {
      articleCount: this.articles.length,
      codecCount: [...this.entries.keys()].filter(
        (k) => k.startsWith('codecs/') && k.endsWith('.ecdc')
      ).length,
      redirectCount: this.redirects.size,
      manifest: this.manifest,
    };
  }

  async readBytes(path) {
    const clean = String(path).replace(/^\.\//, '');
    const entry = this.entries.get(clean);
    if (!entry) {
      throw new Error(`Entry not found in tar: ${clean}`);
    }
    const buf = await this.file.slice(entry.offset, entry.offset + entry.size).arrayBuffer();
    return new Uint8Array(buf);
  }

  resolveTitle(title) {
    return resolveTitleWithRedirects(this.titleMap, this.redirects, title);
  }

  findByTitle(title) {
    return this.resolveTitle(title)?.article || null;
  }

  listArchiveCodecs() {
    return collectArchiveCodecs({
      entries: this.entries,
      manifest: this.manifest,
      articles: this.articles,
    });
  }
}

/**
 * Static-website data source for an exploded `.ecdc.tar` hosted at a base URL.
 * Expects `<baseUrl>/index.json`, `<baseUrl>/codecs/*.ecdc`, and `<baseUrl>/articles/.../*.sfx`.
 */
export class ExplodedUrlSource {
  constructor(baseUrl) {
    this.kind = 'url';
    this.baseUrl = baseUrl.replace(/\/+$/, '');
    this.label = this.baseUrl;
    this.articles = [];
    this.titleMap = new Map();
    this.redirects = new Map();
    this.manifest = null;
  }

  async open(onProgress = null) {
    if (onProgress) onProgress({ scanned: 0, offset: 0, totalSize: 1 });

    // Optional manifest.json
    try {
      const mRes = await fetch(`${this.baseUrl}/manifest.json`, { cache: 'no-cache' });
      if (mRes.ok) {
        this.manifest = await mRes.json();
      }
    } catch {
      this.manifest = null;
    }

    const idxRes = await fetch(`${this.baseUrl}/index.json`, { cache: 'no-cache' });
    if (!idxRes.ok) {
      const err = new Error(`Failed to fetch ${this.baseUrl}/index.json (HTTP ${idxRes.status})`);
      err.status = idxRes.status;
      throw err;
    }
    const rows = await idxRes.json();
    for (const row of rows) {
      const [title, path, rawBytes, sfxBytes, codecId] = row;
      const normPath = String(path).replace(/^\.\//, '');
      const art = { title, path: normPath, rawBytes, sfxBytes, codecId };
      this.articles.push(art);
      this.titleMap.set(normalizeTitleKey(title), art);
    }

    // Optional redirects.json (separate redirect manifest)
    try {
      const rRes = await fetch(`${this.baseUrl}/redirects.json`, { cache: 'no-cache' });
      if (rRes.ok) {
        populateRedirectsMap(this.redirects, await rRes.json());
      }
    } catch {
      this.redirects.clear();
    }

    if (onProgress) onProgress({ scanned: this.articles.length, offset: 1, totalSize: 1 });

    return {
      articleCount: this.articles.length,
      codecCount: this.manifest?.codecs?.length ?? 0,
      redirectCount: this.redirects.size,
      manifest: this.manifest,
    };
  }

  async readBytes(path) {
    const clean = String(path).replace(/^\.\//, '');
    const res = await fetch(`${this.baseUrl}/${clean}`);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} fetching ${this.baseUrl}/${clean}`);
    }
    return new Uint8Array(await res.arrayBuffer());
  }

  resolveTitle(title) {
    return resolveTitleWithRedirects(this.titleMap, this.redirects, title);
  }

  findByTitle(title) {
    return this.resolveTitle(title)?.article || null;
  }

  listArchiveCodecs() {
    return collectArchiveCodecs({
      entries: null,
      manifest: this.manifest,
      articles: this.articles,
    });
  }

  async loadCompressedRedirects(decoder) {
    if (this.redirects.size > 0 || !decoder) {
      return this.redirects.size;
    }
    const redirPath = this.manifest?.redirects_file;
    if (redirPath && redirPath !== 'redirects.json.sfx') {
      return this.redirects.size;
    }
    try {
      const res = await decoder.decodeArticle(this, { path: 'redirects.json.sfx' });
      populateRedirectsMap(this.redirects, JSON.parse(res.text));
    } catch {
      // No compressed redirects file hosted; keep existing map
    }
    return this.redirects.size;
  }
}

function collectArchiveCodecs({ entries, manifest, articles }) {
  const map = new Map(); // id -> { id, path }
  const add = (raw) => {
    if (!raw) return;
    const str = String(raw).replace(/^\.\//, '');
    const isPath = str.includes('/') || /\.(?:ecdc|ecic)$/i.test(str);
    const path = isPath
      ? /\.(?:ecdc|ecic)$/i.test(str)
        ? str
        : `${str}.ecdc`
      : `codecs/${str}.ecdc`;
    const id = path
      .split('/')
      .pop()
      .replace(/\.(?:ecdc|ecic)$/i, '');
    if (id && !map.has(id)) map.set(id, { id, path });
  };
  if (entries) {
    for (const key of entries.keys()) {
      if (key.startsWith('codecs/') && /\.(?:ecdc|ecic)$/i.test(key)) add(key);
    }
  }
  if (Array.isArray(manifest?.codecs)) {
    for (const c of manifest.codecs) add(typeof c === 'string' ? c : c?.id || c?.path);
  }
  if (manifest?.codec_aliases && typeof manifest.codec_aliases === 'object') {
    for (const v of Object.values(manifest.codec_aliases)) add(v);
  }
  if (Array.isArray(articles)) {
    for (const a of articles) {
      if (a.codecId) add(a.codecId);
    }
  }
  return [...map.values()];
}

function decodeVarintU64(bytes, start) {
  let val = 0;
  let mul = 1;
  for (let i = start; i < Math.min(bytes.length, start + 10); i++) {
    const b = bytes[i];
    val += (b & 0x7f) * mul;
    if ((b & 0x80) === 0) {
      return { val, next: i + 1 };
    }
    mul *= 128;
  }
  throw new Error('Truncated or overflowed ECAR varint');
}

/**
 * Random-access `.ecar` (Entropy-Coded Archive) reader backed by a local `File` / `Blob`
 * via `Blob.slice()` and `ecdc.wasm` filename decoding. Zero 512-byte padding, handles
 * multi-gigabyte archives without loading payloads into RAM.
 */
export class EcarBlobSource {
  constructor(file, wasmBackend) {
    this.kind = 'ecar';
    this.label = file.name || 'local.ecar';
    this.file = file;
    this.wasm = wasmBackend;
    this.entries = new Map(); // normalized path -> { name, offset, size, exec }
    this.articles = [];
    this.titleMap = new Map();
    this.redirects = new Map();
    this.manifest = null;
  }

  async open(onProgress = null) {
    const totalSize = this.file.size;
    if (totalSize < 10) {
      throw new Error('File too small to be an ECAR archive');
    }
    const prefixBuf = new Uint8Array(await this.file.slice(0, 10).arrayBuffer());
    if (
      prefixBuf[0] !== 0x45 ||
      prefixBuf[1] !== 0x43 ||
      prefixBuf[2] !== 0x41 ||
      prefixBuf[3] !== 0x52
    ) {
      throw new Error('Not an ECAR archive (bad magic)');
    }
    const dv = new DataView(prefixBuf.buffer, prefixBuf.byteOffset, prefixBuf.byteLength);
    const nameCodecLen = dv.getUint32(6, true);
    const headerLen = 10 + nameCodecLen;
    const headerBuf = new Uint8Array(await this.file.slice(0, headerLen).arrayBuffer());
    const hdrInfo = this.wasm.ecarParseHeader(headerBuf);
    const nameCodecHandle = hdrInfo.codec_handle;

    let offset = hdrInfo.records_offset;
    let count = 0;
    let lastReport = 0;
    let codecCount = 0;

    // Page through the `.ecar` file in 4 MiB chunks to build the in-memory file index
    // directly from the entropy-coded record headers (no JSON manifest/index required).
    const PAGE_SIZE = 4 * 1024 * 1024;
    let pageStart = 0;
    let pageEnd = 0;
    let pageBuf = null;

    const ensurePage = async (pos, minBytes) => {
      if (pageBuf && pos >= pageStart && pos + minBytes <= pageEnd) {
        return;
      }
      const end = Math.min(totalSize, pos + Math.max(PAGE_SIZE, minBytes));
      pageBuf = new Uint8Array(await this.file.slice(pos, end).arrayBuffer());
      pageStart = pos;
      pageEnd = end;
    };

    try {
      if (hdrInfo.version === 2) {
        // ECAR v2: jump directly across 1 KiB filename index blocks via next_block_offset
        // without reading any payload bytes during open().
        const INDEX_BLOCK_SIZE = 1024;
        while (offset < totalSize) {
          if (offset + INDEX_BLOCK_SIZE > totalSize) {
            throw new Error('Truncated ECAR v2 1 KiB index block');
          }
          const blockBuf = new Uint8Array(
            await this.file.slice(offset, offset + INDEX_BLOCK_SIZE).arrayBuffer()
          );
          const blk = this.wasm.ecarDecodeIndexBlock(nameCodecHandle, blockBuf);
          const blockMeta = {
            dataStart: offset + INDEX_BLOCK_SIZE,
            nextBlockOffset: blk.next_block_offset || totalSize,
            entryCount: blk.entries.length,
            resolved: null,
          };
          for (let idx = 0; idx < blk.entries.length; idx++) {
            const ent = blk.entries[idx];
            const name = ent.name.replace(/^\.\//, '');
            this._indexV2Record(name, blockMeta, idx, ent.exec);
            if (name.startsWith('codecs/') && /\.(?:ecdc|ecic)$/i.test(name)) codecCount++;
            count++;
          }
          const now = performance.now();
          if (onProgress && (count % 2000 === 0 || now - lastReport > 100)) {
            lastReport = now;
            onProgress({ scanned: count, offset: blockMeta.nextBlockOffset, totalSize });
            await new Promise((r) => setTimeout(r, 0));
          }
          if (!blk.next_block_offset) break;
          offset = blk.next_block_offset;
        }
      } else {
        while (offset < totalSize) {
          // Ensure at least 2 KiB (or remaining bytes) are buffered in the current page
          const availNeeded = Math.min(totalSize - offset, 2048);
          await ensurePage(offset, availNeeded);

          let rel = offset - pageStart;
          const flags = pageBuf[rel];
          const v1 = decodeVarintU64(pageBuf, rel + 1);
          const encNameLen = v1.val;
          const encNameEnd = v1.next + encNameLen;

          // Handle unusually long encoded filenames that straddle the page boundary
          if (encNameEnd + 10 > pageBuf.length && offset + (encNameEnd - rel) + 10 <= totalSize) {
            const need = Math.min(totalSize - offset, encNameEnd - rel + 16);
            await ensurePage(offset, need);
            rel = offset - pageStart;
            const v1b = decodeVarintU64(pageBuf, rel + 1);
            const encNameEndB = v1b.next + v1b.val;
            const encName = pageBuf.subarray(v1b.next, encNameEndB);
            const name = this.wasm.ecarDecodeName(nameCodecHandle, encName).replace(/^\.\//, '');
            const v2 = decodeVarintU64(pageBuf, encNameEndB);
            const dataLen = v2.val;
            const dataOffset = offset + (v2.next - rel);
            offset = dataOffset + dataLen;
            this._indexRecord(name, dataOffset, dataLen, (flags & 1) !== 0);
            if (name.startsWith('codecs/') && /\.(?:ecdc|ecic)$/i.test(name)) codecCount++;
          } else {
            const encName = pageBuf.subarray(v1.next, encNameEnd);
            const name = this.wasm.ecarDecodeName(nameCodecHandle, encName).replace(/^\.\//, '');
            const v2 = decodeVarintU64(pageBuf, encNameEnd);
            const dataLen = v2.val;
            const dataOffset = offset + (v2.next - rel);
            offset = dataOffset + dataLen;
            this._indexRecord(name, dataOffset, dataLen, (flags & 1) !== 0);
            if (name.startsWith('codecs/') && /\.(?:ecdc|ecic)$/i.test(name)) codecCount++;
          }

          count++;
          const now = performance.now();
          if (onProgress && (count % 2000 === 0 || now - lastReport > 100)) {
            lastReport = now;
            onProgress({ scanned: count, offset, totalSize });
            // Yield briefly so the browser can paint progress updates during fast paging
            await new Promise((r) => setTimeout(r, 0));
          }
        }
      }
    } finally {
      this.wasm.ecarFreeCodec(nameCodecHandle);
      pageBuf = null;
    }

    if (onProgress) onProgress({ scanned: count, offset: totalSize, totalSize });

    if (this.entries.has('redirects.json')) {
      try {
        const rBytes = await this.readBytes('redirects.json');
        populateRedirectsMap(this.redirects, JSON.parse(textDecoder.decode(rBytes)));
      } catch {
        this.redirects.clear();
      }
    }

    return {
      articleCount: this.articles.length,
      codecCount,
      redirectCount: this.redirects.size,
      manifest: null,
    };
  }

  _indexRecord(name, dataOffset, dataLen, exec) {
    this.entries.set(name, {
      name,
      offset: dataOffset,
      size: dataLen,
      exec,
    });
    if (name.endsWith('.sfx') && name !== 'redirects.json.sfx') {
      const title = titleFromPath(name);
      const art = { title, path: name, rawBytes: null, sfxBytes: dataLen, codecId: null };
      this.articles.push(art);
      this.titleMap.set(normalizeTitleKey(title), art);
    }
  }

  _indexV2Record(name, blockMeta, indexInBlock, exec) {
    this.entries.set(name, {
      name,
      offset: null,
      size: null,
      exec,
      blockMeta,
      indexInBlock,
    });
    if (name.endsWith('.sfx') && name !== 'redirects.json.sfx') {
      const title = titleFromPath(name);
      const art = { title, path: name, rawBytes: null, sfxBytes: null, codecId: null };
      this.articles.push(art);
      this.titleMap.set(normalizeTitleKey(title), art);
    }
  }

  async _resolveBlockOffsets(blockMeta) {
    if (blockMeta.resolved) return blockMeta.resolved;
    const resolved = new Array(blockMeta.entryCount);
    const limit = blockMeta.nextBlockOffset;
    const CHUNK = 16384;
    let pos = blockMeta.dataStart;
    let bufStart = 0;
    let bufEnd = 0;
    let buf = null;

    for (let i = 0; i < blockMeta.entryCount; i++) {
      const need = Math.min(10, limit - pos);
      if (!buf || pos < bufStart || pos + need > bufEnd) {
        const end = Math.min(limit, pos + Math.max(CHUNK, need));
        buf = new Uint8Array(await this.file.slice(pos, end).arrayBuffer());
        bufStart = pos;
        bufEnd = end;
      }
      const rel = pos - bufStart;
      const v = decodeVarintU64(buf, rel);
      const dataOffset = pos + (v.next - rel);
      const dataLen = v.val;
      resolved[i] = { offset: dataOffset, size: dataLen };
      pos = dataOffset + dataLen;
    }
    blockMeta.resolved = resolved;
    return resolved;
  }

  async loadCompressedRedirects(decoder) {
    if (this.redirects.size > 0 || !this.entries.has('redirects.json.sfx') || !decoder) {
      return this.redirects.size;
    }
    try {
      const res = await decoder.decodeArticle(this, { path: 'redirects.json.sfx' });
      populateRedirectsMap(this.redirects, JSON.parse(res.text));
    } catch {
      this.redirects.clear();
    }
    return this.redirects.size;
  }

  async readBytes(path) {
    const clean = String(path).replace(/^\.\//, '');
    const entry = this.entries.get(clean);
    if (!entry) {
      throw new Error(`Entry not found in .ecar archive: ${clean}`);
    }
    if (entry.offset === null && entry.blockMeta) {
      const resolved = await this._resolveBlockOffsets(entry.blockMeta);
      const loc = resolved[entry.indexInBlock];
      entry.offset = loc.offset;
      entry.size = loc.size;
    }
    const buf = await this.file.slice(entry.offset, entry.offset + entry.size).arrayBuffer();
    return new Uint8Array(buf);
  }

  resolveTitle(title) {
    return resolveTitleWithRedirects(this.titleMap, this.redirects, title);
  }

  findByTitle(title) {
    return this.resolveTitle(title)?.article || null;
  }

  listArchiveCodecs() {
    return collectArchiveCodecs({
      entries: this.entries,
      manifest: this.manifest,
      articles: this.articles,
    });
  }
}

/**
 * Auto-detects `.ecar` (magic `"ECAR"`) vs `.tar` for a local browser `File`/`Blob`.
 */
export async function createLocalArchiveSource(file, wasmBackend) {
  if (file.size >= 4) {
    const magic = new Uint8Array(await file.slice(0, 4).arrayBuffer());
    if (magic[0] === 0x45 && magic[1] === 0x43 && magic[2] === 0x41 && magic[3] === 0x52) {
      return new EcarBlobSource(file, wasmBackend);
    }
  }
  return new TarBlobSource(file);
}
