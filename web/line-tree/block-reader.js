// Block-level random-access file readers, LRU page caches for .ltidx / .ltmap,
// and coalesced block reads for multi-gigabyte line-oriented datasets.

const LTIDX_MAGIC = 'LTIX';
const LTIDX_HEADER_LEN = 64;
const LTMAP_MAGIC = 'LTMP';
const LTMAP_HEADER_LEN = 32;
const FINGERPRINT_WINDOW = 65536;

const textDecoder = new TextDecoder('utf-8', { fatal: false });

/**
 * Abstract block-level file reader interface.
 */
export class BlockFileReader {
  get size() {
    throw new Error('Not implemented');
  }
  get name() {
    throw new Error('Not implemented');
  }
  /**
   * @param {number} _offset
   * @param {number} _length
   * @returns {Promise<Uint8Array>}
   */
  async readRange(_offset, _length) {
    throw new Error('Not implemented');
  }
}

/**
 * Browser File System Access API (`FileSystemFileHandle.getFile()` / `File.slice()`)
 * and `<input type="file">` / drag-and-drop zero-copy block reader.
 */
export class BrowserFileReader extends BlockFileReader {
  /** @param {File} file */
  constructor(file) {
    super();
    this.file = file;
    this.readCalls = 0;
    this.bytesRead = 0;
  }

  get size() {
    return this.file.size;
  }

  get name() {
    return this.file.name || 'local-file';
  }

  async readRange(offset, length) {
    const start = Math.max(0, Math.min(offset, this.file.size));
    const end = Math.max(start, Math.min(start + length, this.file.size));
    if (end <= start) return new Uint8Array(0);
    const buf = await this.file.slice(start, end).arrayBuffer();
    this.readCalls += 1;
    this.bytesRead += buf.byteLength;
    return new Uint8Array(buf);
  }
}

/**
 * Node.js `fs/promises` FileHandle adapter (for Electron / Node hosts).
 */
export class NodeFsReader extends BlockFileReader {
  /**
   * @param {any} fileHandle - `fs.promises.FileHandle`
   * @param {number} fileSize
   * @param {string} name
   */
  constructor(fileHandle, fileSize, name = 'node-file') {
    super();
    this.handle = fileHandle;
    this._size = fileSize;
    this._name = name;
    this.readCalls = 0;
    this.bytesRead = 0;
  }

  get size() {
    return this._size;
  }

  get name() {
    return this._name;
  }

  async readRange(offset, length) {
    const start = Math.max(0, Math.min(offset, this._size));
    const len = Math.max(0, Math.min(length, this._size - start));
    if (len === 0) return new Uint8Array(0);
    const buf = new Uint8Array(len);
    const { bytesRead } = await this.handle.read(buf, 0, len, start);
    this.readCalls += 1;
    this.bytesRead += bytesRead;
    return bytesRead === len ? buf : buf.subarray(0, bytesRead);
  }
}

/**
 * HTTP `Range: bytes=start-end` block reader (for `ecdc line-tree serve` / static hosting).
 */
export class HttpRangeReader extends BlockFileReader {
  /**
   * @param {string} url
   * @param {number} fileSize
   * @param {string} name
   */
  constructor(url, fileSize, name) {
    super();
    this.url = url;
    this._size = fileSize;
    this._name = name || url.split('/').pop() || 'remote-file';
    this.readCalls = 0;
    this.bytesRead = 0;
  }

  static async open(url, name = null) {
    const res = await fetch(url, { method: 'HEAD' });
    if (!res.ok) throw new Error(`HEAD ${url} failed (${res.status})`);
    const len = parseInt(res.headers.get('Content-Length') || '0', 10);
    return new HttpRangeReader(url, len, name || url.split('/').pop());
  }

  get size() {
    return this._size;
  }

  get name() {
    return this._name;
  }

  async readRange(offset, length) {
    const start = Math.max(0, Math.min(offset, this._size));
    const end = Math.max(start, Math.min(start + length, this._size)) - 1;
    if (end < start) return new Uint8Array(0);
    const res = await fetch(this.url, {
      headers: { Range: `bytes=${start}-${end}` },
    });
    if (!res.ok && res.status !== 206) {
      throw new Error(`Range GET ${this.url} [${start}-${end}] failed (${res.status})`);
    }
    const buf = await res.arrayBuffer();
    const u8 = new Uint8Array(buf);
    this.readCalls += 1;
    this.bytesRead += u8.byteLength;
    // Handle servers that ignore Range and return 200 full body
    if (res.status === 200 && u8.byteLength > end - start + 1) {
      return u8.subarray(start, end + 1);
    }
    return u8;
  }
}

/**
 * Virtual concatenated BlockFileReader over an ordered list of shard files.
 * Enables seamless block-level access across multi-file / directory datasets.
 */
export class MultiFileBlockReader extends BlockFileReader {
  /**
   * @param {Array<{ reader: BlockFileReader, offsetStart: number, size: number, filename: string }>} shards
   * @param {string} name
   */
  constructor(shards, name = 'multi-file') {
    super();
    this.shards = shards;
    this._name = name;
    this._size = shards.reduce((acc, s) => Math.max(acc, s.offsetStart + s.size), 0);
  }

  get size() {
    return this._size;
  }

  get name() {
    return this._name;
  }

  get readCalls() {
    return this.shards.reduce((acc, s) => acc + (s.reader.readCalls || 0), 0);
  }

  get bytesRead() {
    return this.shards.reduce((acc, s) => acc + (s.reader.bytesRead || 0), 0);
  }

  _locateShard(offset) {
    let lo = 0;
    let hi = this.shards.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const s = this.shards[mid];
      if (offset < s.offsetStart) {
        hi = mid - 1;
      } else if (offset >= s.offsetStart + s.size) {
        lo = mid + 1;
      } else {
        return mid;
      }
    }
    return Math.min(this.shards.length - 1, Math.max(0, lo));
  }

  async readRange(offset, length) {
    const start = Math.max(0, Math.min(offset, this._size));
    const end = Math.max(start, Math.min(start + length, this._size));
    const totalLen = end - start;
    if (totalLen <= 0 || !this.shards.length) return new Uint8Array(0);

    let idx = this._locateShard(start);
    const first = this.shards[idx];
    // Fast path: entire read falls within a single shard.
    if (start >= first.offsetStart && end <= first.offsetStart + first.size) {
      return first.reader.readRange(start - first.offsetStart, totalLen);
    }

    const out = new Uint8Array(totalLen);
    let written = 0;
    let cursor = start;
    while (written < totalLen && idx < this.shards.length) {
      const sh = this.shards[idx];
      if (sh.size === 0 || cursor >= sh.offsetStart + sh.size) {
        idx += 1;
        continue;
      }
      const localOff = cursor - sh.offsetStart;
      const take = Math.min(totalLen - written, sh.size - localOff);
      const chunk = await sh.reader.readRange(localOff, take);
      out.set(chunk, written);
      written += chunk.length;
      cursor += chunk.length;
      idx += 1;
    }
    return written === totalLen ? out : out.subarray(0, written);
  }
}

/**
 * Computes the combined 64-bit FNV-1a fingerprint matching Rust's `compute_multi_fingerprint`.
 * @param {BlockFileReader} reader
 * @returns {Promise<string>}
 */
export async function computeDatasetFingerprint(reader) {
  if (!(reader instanceof MultiFileBlockReader)) {
    return computeFileFingerprint(reader);
  }
  if (reader.shards.length === 1) {
    return computeFileFingerprint(reader.shards[0].reader);
  }
  const mask64 = 0xffffffffffffffffn;
  const prime = 0x100000001b3n;
  let h = 0xcbf29ce484222325n;
  const feedU64 = (v) => {
    const b = BigInt(v);
    for (let i = 0; i < 8; i++) {
      h ^= (b >> BigInt(i * 8)) & 0xffn;
      h = (h * prime) & mask64;
    }
  };
  feedU64(reader.shards.length);
  for (const sh of reader.shards) {
    const fpHex = await computeFileFingerprint(sh.reader);
    feedU64(sh.size);
    feedU64(BigInt('0x' + fpHex));
  }
  return h.toString(16).padStart(16, '0');
}

/**
 * Computes the 64-bit FNV-1a source fingerprint using two <= 64 KiB reads.
 * Returns a 16-char lowercase hex string matching Rust's `compute_fingerprint_parts`.
 * @param {BlockFileReader} reader
 * @returns {Promise<string>}
 */
export async function computeFileFingerprint(reader) {
  const size = BigInt(reader.size);
  const headLen = Math.min(reader.size, FINGERPRINT_WINDOW);
  const head = headLen > 0 ? await reader.readRange(0, headLen) : new Uint8Array(0);
  const tailStart = Math.max(0, reader.size - FINGERPRINT_WINDOW);
  const tailLen = reader.size - tailStart;
  const tail = tailLen > 0 ? await reader.readRange(tailStart, tailLen) : new Uint8Array(0);

  const mask64 = 0xffffffffffffffffn;
  const prime = 0x100000001b3n;
  let h = 0xcbf29ce484222325n;

  for (let i = 0; i < 8; i++) {
    const b = (size >> BigInt(i * 8)) & 0xffn;
    h ^= b;
    h = (h * prime) & mask64;
  }
  for (let i = 0; i < head.length; i++) {
    h ^= BigInt(head[i]);
    h = (h * prime) & mask64;
  }
  for (let i = 0; i < tail.length; i++) {
    h ^= BigInt(tail[i]);
    h = (h * prime) & mask64;
  }
  return h.toString(16).padStart(16, '0');
}

/**
 * Minimal LRU map for fixed-size binary pages.
 */
class PageLru {
  constructor(maxPages) {
    this.maxPages = maxPages;
    this.map = new Map();
  }
  get(key) {
    const v = this.map.get(key);
    if (v === undefined) return undefined;
    this.map.delete(key);
    this.map.set(key, v);
    return v;
  }
  set(key, val) {
    if (this.map.has(key)) this.map.delete(key);
    else if (this.map.size >= this.maxPages) {
      const oldest = this.map.keys().next().value;
      this.map.delete(oldest);
    }
    this.map.set(key, val);
  }
}

/**
 * Paged random-access reader for `.ltidx` line-position index files.
 * Reads 64 KiB aligned pages (8,192 u64 or 16,384 u32 offsets per page).
 */
export class IndexPageCache {
  /** @param {BlockFileReader} reader */
  constructor(reader, pageBytes = 65536, maxPages = 64) {
    this.reader = reader;
    this.pageBytes = pageBytes;
    this.cache = new PageLru(maxPages);
    this.header = null;
  }

  async open() {
    const hdr = await this.reader.readRange(0, LTIDX_HEADER_LEN);
    if (hdr.length < LTIDX_HEADER_LEN) {
      throw new Error('Truncated .ltidx header');
    }
    const magic = String.fromCharCode(hdr[0], hdr[1], hdr[2], hdr[3]);
    if (magic !== LTIDX_MAGIC) {
      throw new Error(`Invalid .ltidx magic "${magic}"`);
    }
    const dv = new DataView(hdr.buffer, hdr.byteOffset, hdr.byteLength);
    const version = dv.getUint16(4, true);
    if (version !== 1) throw new Error(`Unsupported .ltidx version ${version}`);
    const flags = dv.getUint16(6, true);
    const lineCount = Number(dv.getBigUint64(8, true));
    const sourceFileSize = Number(dv.getBigUint64(16, true));
    const fpBig = dv.getBigUint64(24, true);
    const delimiter = hdr[32];
    const isU32 = (flags & 1) !== 0;

    this.header = {
      version,
      flags,
      isU32,
      stride: isU32 ? 4 : 8,
      lineCount,
      sourceFileSize,
      sourceFingerprint: fpBig.toString(16).padStart(16, '0'),
      delimiter,
    };
    return this.header;
  }

  async _getPage(pageIdx) {
    let page = this.cache.get(pageIdx);
    if (!page) {
      const offset = LTIDX_HEADER_LEN + pageIdx * this.pageBytes;
      const bytes = await this.reader.readRange(offset, this.pageBytes);
      page = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      this.cache.set(pageIdx, page);
    }
    return page;
  }

  async getOffset(entryIdx) {
    const { stride, isU32 } = this.header;
    const entriesPerPage = this.pageBytes / stride;
    const pageIdx = Math.floor(entryIdx / entriesPerPage);
    const inPage = (entryIdx % entriesPerPage) * stride;
    const dv = await this._getPage(pageIdx);
    return isU32 ? dv.getUint32(inPage, true) : Number(dv.getBigUint64(inPage, true));
  }

  /** @returns {Promise<{offset: number, length: number}>} */
  async getLineSpan(lineId) {
    const start = await this.getOffset(lineId);
    const end = await this.getOffset(lineId + 1);
    return { offset: start, length: Math.max(0, end - start) };
  }
}

/**
 * Paged random-access reader for `.ltmap` binary Euler-tour assignments
 * (or inline `leaf_order` / `leaf_bpb` arrays from `.ltree.json`).
 */
export class MapPageCache {
  constructor(readerOrInline, pageBytes = 65536, maxPages = 32) {
    if (readerOrInline instanceof BlockFileReader) {
      this.reader = readerOrInline;
      this.inlineOrder = null;
      this.inlineBpb = null;
    } else {
      this.reader = null;
      this.inlineOrder = readerOrInline.leafOrder || [];
      this.inlineBpb = readerOrInline.leafBpb || null;
    }
    this.pageBytes = pageBytes;
    this.cache = new PageLru(maxPages);
    this.header = null;
  }

  async open() {
    if (!this.reader) {
      this.header = {
        lineCount: this.inlineOrder.length,
        hasBpb: Boolean(this.inlineBpb),
        idStride: 4,
      };
      return this.header;
    }
    const hdr = await this.reader.readRange(0, LTMAP_HEADER_LEN);
    if (hdr.length < LTMAP_HEADER_LEN) throw new Error('Truncated .ltmap header');
    const magic = String.fromCharCode(hdr[0], hdr[1], hdr[2], hdr[3]);
    if (magic !== LTMAP_MAGIC) throw new Error(`Invalid .ltmap magic "${magic}"`);
    const dv = new DataView(hdr.buffer, hdr.byteOffset, hdr.byteLength);
    const version = dv.getUint16(4, true);
    if (version !== 1) throw new Error(`Unsupported .ltmap version ${version}`);
    const flags = dv.getUint16(6, true);
    const isU64 = (flags & 1) !== 0;
    const hasBpb = (flags & 2) !== 0;
    const lineCount = Number(dv.getBigUint64(8, true));
    const fp = dv.getBigUint64(16, true).toString(16).padStart(16, '0');
    this.header = {
      version,
      flags,
      isU64,
      idStride: isU64 ? 8 : 4,
      hasBpb,
      lineCount,
      sourceFingerprint: fp,
      bpbOffset: LTMAP_HEADER_LEN + lineCount * (isU64 ? 8 : 4),
    };
    return this.header;
  }

  async _getPage(byteBase, pageIdx) {
    const key = `${byteBase}:${pageIdx}`;
    let page = this.cache.get(key);
    if (!page) {
      const bytes = await this.reader.readRange(byteBase + pageIdx * this.pageBytes, this.pageBytes);
      page = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      this.cache.set(key, page);
    }
    return page;
  }

  /**
   * Returns `{ lineIds: number[], bpbs: (number|null)[] }` for `[memberStart, memberStart + count)`.
   */
  async getMembers(memberStart, count) {
    const end = Math.min(this.header.lineCount, memberStart + count);
    const actual = Math.max(0, end - memberStart);
    if (!this.reader) {
      const lineIds = this.inlineOrder.slice(memberStart, memberStart + actual);
      const bpbs = this.inlineBpb
        ? this.inlineBpb.slice(memberStart, memberStart + actual)
        : new Array(actual).fill(null);
      return { lineIds, bpbs };
    }

    const lineIds = new Array(actual);
    const bpbs = new Array(actual).fill(null);
    const { idStride, isU64, hasBpb, bpbOffset } = this.header;
    const idsPerPage = this.pageBytes / idStride;
    const bpbsPerPage = this.pageBytes / 4;

    for (let i = 0; i < actual; i++) {
      const pos = memberStart + i;
      const pIdx = Math.floor(pos / idsPerPage);
      const inP = (pos % idsPerPage) * idStride;
      const dv = await this._getPage(LTMAP_HEADER_LEN, pIdx);
      lineIds[i] = isU64 ? Number(dv.getBigUint64(inP, true)) : dv.getUint32(inP, true);

      if (hasBpb) {
        const bpIdx = Math.floor(pos / bpbsPerPage);
        const bInP = (pos % bpbsPerPage) * 4;
        const bdv = await this._getPage(bpbOffset, bpIdx);
        bpbs[i] = bdv.getFloat32(bInP, true);
      }
    }
    return { lineIds, bpbs };
  }
}

/**
 * Coalesced block reader for fetching pages of lines from the source file.
 */
export class DataBlockReader {
  /**
   * @param {BlockFileReader} sourceReader
   * @param {IndexPageCache} indexCache
   */
  constructor(sourceReader, indexCache, opts = {}) {
    this.source = sourceReader;
    this.index = indexCache;
    this.gapThreshold = opts.gapThreshold ?? 32 * 1024;
    this.maxBlockBytes = opts.maxBlockBytes ?? 256 * 1024;
    this.previewCap = opts.previewCap ?? 16 * 1024;
  }

  /**
   * Fetches an array of line IDs using coalesced block reads, preserving input order.
   * @param {number[]} lineIds
   * @param {{ full?: boolean }} [opts]
   * @returns {Promise<Array<{lineId: number, offset: number, rawLength: number, truncated: boolean, bytes: Uint8Array, text: string}>>}
   */
  async readLines(lineIds, opts = {}) {
    if (!lineIds.length) return [];
    const cap = opts.full ? Number.MAX_SAFE_INTEGER : this.previewCap;

    // 1. Resolve spans via IndexPageCache
    const items = await Promise.all(
      lineIds.map(async (lineId, orderIdx) => {
        const span = await this.index.getLineSpan(lineId);
        const readLen = Math.min(span.length, cap);
        return {
          orderIdx,
          lineId,
          offset: span.offset,
          rawLength: span.length,
          readLen,
          truncated: readLen < span.length,
        };
      })
    );

    // 2. Sort by file offset and coalesce nearby spans into blocks
    const sorted = [...items].sort((a, b) => a.offset - b.offset);
    const blocks = [];
    for (const item of sorted) {
      const itemEnd = item.offset + item.readLen;
      const last = blocks[blocks.length - 1];
      if (
        last &&
        item.offset <= last.end + this.gapThreshold &&
        Math.max(last.end, itemEnd) - last.start <= this.maxBlockBytes
      ) {
        last.end = Math.max(last.end, itemEnd);
        last.items.push(item);
      } else {
        blocks.push({ start: item.offset, end: itemEnd, items: [item] });
      }
    }

    // 3. Execute coalesced block reads in parallel
    const results = new Array(lineIds.length);
    const delim = this.index.header.delimiter;

    await Promise.all(
      blocks.map(async (blk) => {
        const buf = await this.source.readRange(blk.start, blk.end - blk.start);
        for (const item of blk.items) {
          const relStart = item.offset - blk.start;
          const relEnd = Math.min(buf.length, relStart + item.readLen);
          let slice = buf.subarray(relStart, relEnd);
          if (!item.truncated && slice.length > 0 && slice[slice.length - 1] === delim) {
            slice = slice.subarray(0, slice.length - 1);
            if (delim === 10 && slice.length > 0 && slice[slice.length - 1] === 13) {
              slice = slice.subarray(0, slice.length - 1);
            }
          }
          results[item.orderIdx] = {
            lineId: item.lineId,
            offset: item.offset,
            rawLength: item.rawLength,
            truncated: item.truncated,
            bytes: slice,
            text: textDecoder.decode(slice),
          };
        }
      })
    );

    return results;
  }
}
