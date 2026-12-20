// CorpusSource adapters for generic `ecdc line-tree` / `ecdc-dataset` bundles.
// Supports both HTTP Range servers (`ecdc ui --dataset`, static S3) and local
// browser File/Folder uploads (`File.slice()`), with zero full-file RAM loading.

const textDec = new TextDecoder('utf-8');
const LTIDX_MAGIC = 'LTIX';
const LTIDX_HEADER_LEN = 64;

/**
 * Random-access reader for `.ltidx` line-position index files.
 */
export class LtidxReader {
  constructor(rangeReader) {
    this.reader = rangeReader;
    this.version = 1;
    this.isU32 = false;
    this.hasCrlf = false;
    this.lineCount = 0;
    this.sourceFileSize = 0;
    this.stride = 8;
  }

  async open() {
    const hdr = await this.reader.readRange(0, LTIDX_HEADER_LEN);
    if (hdr.length < LTIDX_HEADER_LEN) throw new Error('Truncated .ltidx header');
    const magic = String.fromCharCode(hdr[0], hdr[1], hdr[2], hdr[3]);
    if (magic !== LTIDX_MAGIC) throw new Error(`Invalid .ltidx magic "${magic}"`);
    const dv = new DataView(hdr.buffer, hdr.byteOffset, hdr.byteLength);
    this.version = dv.getUint16(4, true);
    const flags = dv.getUint16(6, true);
    this.isU32 = (flags & 1) !== 0;
    this.hasCrlf = (flags & 2) !== 0;
    this.lineCount = Number(dv.getBigUint64(8, true));
    this.sourceFileSize = Number(dv.getBigUint64(16, true));
    this.stride = this.isU32 ? 4 : 8;
    return this;
  }

  async getByteRange(lineId) {
    if (lineId < 0 || lineId >= this.lineCount) {
      throw new Error(`Line ID ${lineId} out of range (0..${this.lineCount})`);
    }
    const off = LTIDX_HEADER_LEN + lineId * this.stride;
    const raw = await this.reader.readRange(off, this.stride * 2);
    if (raw.length < this.stride * 2) throw new Error(`Truncated .ltidx entry for line ${lineId}`);
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    const start = this.isU32 ? dv.getUint32(0, true) : Number(dv.getBigUint64(0, true));
    const end = this.isU32 ? dv.getUint32(4, true) : Number(dv.getBigUint64(8, true));
    return { start, end, length: Math.max(0, end - start) };
  }
}

function summarizeRecordLine(lineText, lineId, recordFormat) {
  const trimmed = lineText.trim();
  if (!trimmed) return `Record #${lineId}`;
  if (recordFormat === 'jsonl' || recordFormat === 'json' || trimmed.startsWith('{')) {
    try {
      const obj = JSON.parse(trimmed);
      if (obj && typeof obj === 'object' && !Array.isArray(obj)) {
        const candidates = [
          'title',
          'name',
          'path',
          'url',
          'event',
          'type',
          'kind',
          'method',
          'service',
          'component',
          'level',
          'status',
          'id',
          'message',
          'msg',
        ];
        const parts = [];
        for (const k of candidates) {
          if (obj[k] != null && typeof obj[k] !== 'object') {
            const v = String(obj[k]).trim();
            if (v) parts.push(`${k}=${v}`);
            if (parts.length >= 2) break;
          }
        }
        if (parts.length) return parts.join(' · ').slice(0, 96);
      }
    } catch {
      // Fall through to plain-text preview
    }
  }
  const clean = trimmed.replace(/\s+/g, ' ');
  return clean.length > 84 ? `${clean.slice(0, 81)}…` : clean;
}

function inferRecordFormat(manifest, tree) {
  if (manifest?.record_format) return String(manifest.record_format).toLowerCase();
  const ext = (manifest?.leaf_ext || '').toLowerCase();
  if (ext === 'jsonl' || ext === 'ndjson' || ext === 'json') return 'jsonl';
  if (ext === 'csv' || ext === 'tsv') return ext;
  if (ext === 'md' || ext === 'markdown') return 'markdown';
  const srcFile = tree?.source?.file || manifest?.source?.files?.[0] || '';
  if (/\.(jsonl|ndjson)$/i.test(srcFile)) return 'jsonl';
  if (/\.csv$/i.test(srcFile)) return 'csv';
  if (/\.tsv$/i.test(srcFile)) return 'tsv';
  if (/\.md$/i.test(srcFile)) return 'markdown';
  return 'text';
}

function normalizeSourceFiles(manifest, tree) {
  // Multi-file offsets from tree.ltree.json or manifest.json
  const treeFiles = tree?.source?.files;
  if (Array.isArray(treeFiles) && treeFiles.length) {
    return treeFiles.map((f) => ({
      file: f.file || f.filename || f.path,
      offsetStart: Number(f.offset_start ?? 0),
      fileSize: Number(f.file_size ?? 0),
    }));
  }
  const mfFiles = manifest?.source?.files;
  if (Array.isArray(mfFiles) && mfFiles.length) {
    return mfFiles.map((f) =>
      typeof f === 'string'
        ? { file: f, offsetStart: 0, fileSize: Number.MAX_SAFE_INTEGER }
        : {
            file: f.file || f.filename || f.path,
            offsetStart: Number(f.offset_start ?? 0),
            fileSize: Number(f.file_size ?? Number.MAX_SAFE_INTEGER),
          }
    );
  }
  if (tree?.source?.file) {
    return [{ file: tree.source.file, offsetStart: 0, fileSize: Number.MAX_SAFE_INTEGER }];
  }
  return [];
}

/**
 * General-purpose dataset source backed by an `HttpTreeFolder` or `LocalTreeFolder`.
 * Supports:
 *   1. `ecdc-dataset` (`indexed-lines` via `.ltidx` + source file(s), optional `records.meta.json`)
 *   2. `ecdc-line-tree-export` (static `leaves/leaf-<id>.jsonl` files)
 */
export class DatasetFolderSource {
  constructor(folder, { label = null } = {}) {
    this.folder = folder;
    this.kind = 'dataset';
    this.isReferenceDemo = false;
    this.label = label || folder.folderName || folder.baseUrl || 'Dataset';
    this.manifest = null;
    this.tree = null;
    this.recordFormat = 'text';
    this.articles = []; // Studio record descriptors: [{ title, path, rawBytes, sfxBytes, codecId, lineId }]
    this.titleMap = new Map();
    this.ltidx = null;
    this.sourceFiles = [];
    this.sourceReaders = new Map();
    this.leafTextCache = new Map(); // leafId -> string[]
    this.recordToLeafSlot = null; // Map/array for exported-leaves mode
    this._recordBytesCache = new Map();
  }

  async open(onProgress = null) {
    onProgress?.({ scanned: 0, offset: 0, totalSize: 100 });
    this.manifest = JSON.parse(await this.folder.readText('manifest.json'));
    if (this.manifest.name) this.label = this.manifest.name;

    const treePath = this.manifest.tree || 'tree.ltree.json';
    this.tree = JSON.parse(await this.folder.readText(treePath));
    this.recordFormat = inferRecordFormat(this.manifest, this.tree);

    const recordCount = Number(
      this.manifest.record_count ??
        this.manifest.total_records ??
        this.tree?.source?.line_count ??
        0
    );

    // Optional rich per-record metadata (`records.meta.json`) for document-mode datasets
    let metaRows = null;
    const metaPath = this.manifest.source?.meta;
    if (metaPath) {
      try {
        metaRows = JSON.parse(await this.folder.readText(metaPath));
      } catch {
        metaRows = null;
      }
    }

    // Open `.ltidx` if configured (indexed-lines mode)
    const idxPath = this.manifest.source?.index;
    if (idxPath) {
      try {
        const reader = new LtidxReader(this.folder.openRangeReader(idxPath));
        await reader.open();
        this.ltidx = reader;
        this.sourceFiles = normalizeSourceFiles(this.manifest, this.tree);
      } catch (err) {
        console.warn('[DatasetFolderSource] Could not open .ltidx:', err);
      }
    }

    // Populate lightweight record descriptors
    this.articles = new Array(recordCount);
    this.titleMap.clear();
    for (let i = 0; i < recordCount; i++) {
      const m = Array.isArray(metaRows) ? metaRows[i] : null;
      const title = m?.title || m?.path || `Record #${i}`;
      const rec = {
        lineId: i,
        title,
        path: m?.path || `record/${i}`,
        rawBytes: Number(m?.rawBytes ?? 0),
        sfxBytes: 0,
        codecId: null,
        _hydrated: Boolean(m?.title),
      };
      this.articles[i] = rec;
      if (m?.title) {
        this.titleMap.set(title.toLowerCase(), rec);
      }
    }

    onProgress?.({ scanned: recordCount, offset: 100, totalSize: 100 });
    const modelCount = this.manifest.models ? Object.keys(this.manifest.models).length : 0;
    return {
      articleCount: recordCount,
      codecCount: modelCount,
      redirectCount: 0,
    };
  }

  _getSourceReader(relPath) {
    let r = this.sourceReaders.get(relPath);
    if (!r) {
      r = this.folder.openRangeReader(relPath);
      this.sourceReaders.set(relPath, r);
    }
    return r;
  }

  _resolveShard(globalOffset) {
    if (!this.sourceFiles.length) return null;
    if (this.sourceFiles.length === 1) {
      return { file: this.sourceFiles[0].file, localOffset: globalOffset };
    }
    for (const sf of this.sourceFiles) {
      if (globalOffset >= sf.offsetStart && globalOffset < sf.offsetStart + sf.fileSize) {
        return { file: sf.file, localOffset: globalOffset - sf.offsetStart };
      }
    }
    const last = this.sourceFiles[this.sourceFiles.length - 1];
    return { file: last.file, localOffset: Math.max(0, globalOffset - last.offsetStart) };
  }

  async _readIndexedLineBytes(lineId) {
    if (!this.ltidx) throw new Error('No .ltidx index available for this dataset');
    const { start, length } = await this.ltidx.getByteRange(lineId);
    if (length === 0) return new Uint8Array(0);
    const shard = this._resolveShard(start);
    if (!shard) throw new Error('No source file configured in dataset manifest');
    const reader = this._getSourceReader(shard.file);
    let raw = await reader.readRange(shard.localOffset, length);
    // Trim trailing \r\n or \n
    let end = raw.length;
    while (end > 0 && (raw[end - 1] === 0x0a || raw[end - 1] === 0x0d)) end--;
    if (end !== raw.length) raw = raw.subarray(0, end);
    return raw;
  }

  async _readExportedLeafLineBytes(lineId, treeStore = null) {
    if (!treeStore || !this.manifest?.leaves) {
      throw new Error('Dataset has neither .ltidx nor exported leaf files');
    }
    const leafId = treeStore.getLeafIdForArticleIndex(lineId);
    if (leafId < 0) throw new Error(`Record #${lineId} has no leaf assignment`);
    const leafMeta = this.manifest.leaves[String(leafId)];
    if (!leafMeta?.file) throw new Error(`Leaf #${leafId} file missing from manifest`);

    let lines = this.leafTextCache.get(leafId);
    if (!lines) {
      const txt = await this.folder.readText(leafMeta.file);
      lines = txt.split(/\r?\n/);
      if (lines.length && lines[lines.length - 1] === '') lines.pop();
      this.leafTextCache.set(leafId, lines);
    }
    const node = treeStore.getNode(leafId);
    const pos = treeStore.articleToPos?.[lineId] ?? -1;
    const slot = pos >= 0 && node ? pos - (node.member_start ?? 0) : 0;
    const lineStr = lines[slot] ?? '';
    return new TextEncoder().encode(lineStr);
  }

  async readRecordBytes(lineId, treeStore = null) {
    const cached = this._recordBytesCache.get(lineId);
    if (cached) return cached;

    let bytes;
    if (this.ltidx) {
      bytes = await this._readIndexedLineBytes(lineId);
    } else {
      bytes = await this._readExportedLeafLineBytes(lineId, treeStore);
    }

    // Hydrate title & rawBytes on first read
    const rec = this.articles[lineId];
    if (rec) {
      rec.rawBytes = bytes.length;
      if (!rec._hydrated) {
        const preview = summarizeRecordLine(textDec.decode(bytes), lineId, this.recordFormat);
        rec.title = preview;
        rec._hydrated = true;
        this.titleMap.set(preview.toLowerCase(), rec);
      }
    }

    // Bounded LRU cache (keep up to 256 decoded records)
    if (this._recordBytesCache.size >= 256) {
      const firstKey = this._recordBytesCache.keys().next().value;
      this._recordBytesCache.delete(firstKey);
    }
    this._recordBytesCache.set(lineId, bytes);
    return bytes;
  }

  async decodeRecord(record, treeStore = null) {
    const lineId = record.lineId ?? Number(String(record.path || '').replace(/^record\//, ''));
    const bytes = await this.readRecordBytes(lineId, treeStore);
    return {
      bytes,
      sfxBytes: 0,
      codecPath: null,
      codecId: null,
    };
  }

  resolveTitle(title) {
    const key = String(title || '')
      .trim()
      .toLowerCase();
    const direct = this.titleMap.get(key);
    if (direct) return { article: direct, redirectedFrom: null };
    const m = key.match(/^(?:record\s*#?|#)?(\d+)$/);
    if (m) {
      const idx = Number(m[1]);
      if (idx >= 0 && idx < this.articles.length) {
        return { article: this.articles[idx], redirectedFrom: null };
      }
    }
    return null;
  }

  findByTitle(title) {
    return this.resolveTitle(title)?.article || null;
  }

  getCodecList() {
    return [];
  }
}

/**
 * Inspect `manifest.json` in a folder to classify whether it is a standalone
 * generic dataset (`ecdc-dataset` / `ecdc-line-tree-export`) or a Wikipedia
 * tree overlay (`wiki-tree-overlay`).
 */
export async function detectFolderManifest(folder) {
  const raw = await folder.readText('manifest.json');
  const mf = JSON.parse(raw);
  const fmt = mf.format || mf.kind || '';
  if (fmt === 'ecdc-dataset' || fmt === 'ecdc-line-tree-export') {
    return { kind: 'dataset', manifest: mf };
  }
  if (fmt === 'wiki-tree-overlay') {
    return { kind: 'wiki-tree-overlay', manifest: mf };
  }
  if (mf.tree && (mf.source || mf.leaves || mf.leaves_dir)) {
    return { kind: 'dataset', manifest: mf };
  }
  return { kind: 'wiki-tree-overlay', manifest: mf };
}
