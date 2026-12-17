// Static-site bundle loader and lazy per-leaf JSONL reader for Line-Tree Explorer.
// Supports static HTTP / AWS S3 / CloudFront folders (via manifest.json) as well as
// local exported folders selected with <input type="file" webkitdirectory>.

const LTMAP_MAGIC = 'LTMP';
const LTMAP_HEADER_LEN = 32;

function normalizeRelPath(p) {
  return String(p || '')
    .replace(/\\/g, '/')
    .replace(/^\.?\//, '');
}

/**
 * Folder source backed by standard HTTP `fetch()` (static AWS S3, CloudFront, GitHub Pages, etc.).
 */
export class HttpFolderSource {
  /** @param {string} baseUrl - Base directory URL (e.g. "./datasets/emails/" or "https://.../demo/") */
  constructor(baseUrl) {
    this.baseUrl = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
    this.kind = 'http';
    this._fullCache = new Map();
  }

  resolve(relPath) {
    const clean = normalizeRelPath(relPath);
    return new URL(clean, new URL(this.baseUrl, window.location.href)).toString();
  }

  async readText(relPath) {
    const url = this.resolve(relPath);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${relPath}`);
    return res.text();
  }

  async readBytes(relPath) {
    const url = this.resolve(relPath);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${relPath}`);
    return new Uint8Array(await res.arrayBuffer());
  }

  openRangeReader(relPath) {
    const self = this;
    const url = this.resolve(relPath);
    return {
      async readRange(offset, length) {
        if (length <= 0) return new Uint8Array(0);
        // If we already fell back to full-file fetch for this asset, slice from cache.
        const cached = self._fullCache.get(url);
        if (cached) {
          return cached.subarray(offset, Math.min(cached.length, offset + length));
        }
        const end = offset + length - 1;
        const res = await fetch(url, { headers: { Range: `bytes=${offset}-${end}` } });
        if (res.status === 206) {
          return new Uint8Array(await res.arrayBuffer());
        }
        if (res.ok) {
          const full = new Uint8Array(await res.arrayBuffer());
          self._fullCache.set(url, full);
          return full.subarray(offset, Math.min(full.length, offset + length));
        }
        throw new Error(`HTTP ${res.status} reading range [${offset}..${end}] of ${relPath}`);
      },
    };
  }
}

/**
 * Folder source backed by a local `<input type="file" webkitdirectory>` FileList.
 */
export class LocalFolderSource {
  /** @param {FileList|File[]} fileList */
  constructor(fileList) {
    this.kind = 'local';
    this.files = new Map();
    const list = Array.from(fileList || []);
    // Detect common top-level directory prefix from webkitRelativePath.
    let prefix = '';
    if (list.length && list[0].webkitRelativePath && list[0].webkitRelativePath.includes('/')) {
      prefix = list[0].webkitRelativePath.split('/')[0] + '/';
    }
    this.folderName = prefix ? prefix.slice(0, -1) : 'local-folder';
    for (const f of list) {
      let rel = f.webkitRelativePath || f.name;
      if (prefix && rel.startsWith(prefix)) rel = rel.slice(prefix.length);
      this.files.set(normalizeRelPath(rel), f);
    }
  }

  has(relPath) {
    return this.files.has(normalizeRelPath(relPath));
  }

  _getFile(relPath) {
    const clean = normalizeRelPath(relPath);
    const f = this.files.get(clean);
    if (!f) throw new Error(`File not found in selected folder: ${clean}`);
    return f;
  }

  async readText(relPath) {
    return this._getFile(relPath).text();
  }

  async readBytes(relPath) {
    return new Uint8Array(await this._getFile(relPath).arrayBuffer());
  }

  openRangeReader(relPath) {
    const file = this._getFile(relPath);
    return {
      async readRange(offset, length) {
        if (length <= 0) return new Uint8Array(0);
        const end = Math.min(file.size, offset + length);
        if (offset >= end) return new Uint8Array(0);
        return new Uint8Array(await file.slice(offset, end).arrayBuffer());
      },
    };
  }
}

/**
 * Parses a `.ltmap` binary buffer into `{ leafOrder: Uint32Array, leafBpb: Float32Array | null }`.
 */
export function parseLtmapBytes(bytes) {
  if (bytes.length < LTMAP_HEADER_LEN) throw new Error('Truncated .ltmap header');
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== LTMAP_MAGIC) throw new Error(`Invalid .ltmap magic "${magic}"`);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint16(4, true);
  if (version !== 1) throw new Error(`Unsupported .ltmap version ${version}`);
  const flags = dv.getUint16(6, true);
  const isU64 = (flags & 1) !== 0;
  const hasBpb = (flags & 2) !== 0;
  const lineCount = Number(dv.getBigUint64(8, true));

  const idStride = isU64 ? 8 : 4;
  const idsEnd = LTMAP_HEADER_LEN + lineCount * idStride;
  const leafOrder = new Uint32Array(lineCount);
  if (isU64) {
    for (let i = 0; i < lineCount; i++) {
      leafOrder[i] = Number(dv.getBigUint64(LTMAP_HEADER_LEN + i * 8, true));
    }
  } else {
    for (let i = 0; i < lineCount; i++) {
      leafOrder[i] = dv.getUint32(LTMAP_HEADER_LEN + i * 4, true);
    }
  }

  let leafBpb = null;
  if (hasBpb && bytes.length >= idsEnd + lineCount * 4) {
    leafBpb = new Float32Array(lineCount);
    for (let i = 0; i < lineCount; i++) {
      leafBpb[i] = dv.getFloat32(idsEnd + i * 4, true);
    }
  }
  return { lineCount, leafOrder, leafBpb };
}

/**
 * Static bundle store: manages `manifest.json`, `tree.ltree.json`, optional `.ltmap`,
 * and an LRU cache of lazily fetched `leaves/node-<id>.jsonl` files.
 */
export class StaticBundleStore {
  /**
   * @param {HttpFolderSource | LocalFolderSource} source
   * @param {object} manifest
   * @param {object} tree
   * @param {{ leafOrder: Uint32Array | null, leafBpb: Float32Array | null }} mapData
   */
  constructor(source, manifest, tree, mapData) {
    this.source = source;
    this.manifest = manifest;
    this.tree = tree;
    this.leafOrder = mapData.leafOrder;
    this.leafBpb = mapData.leafBpb;

    this.nodeById = new Map(tree.nodes.map((n) => [n.id, n]));
    this.leaves = tree.nodes
      .filter((n) => n.is_leaf)
      .sort((a, b) => a.member_start - b.member_start);

    // LRU cache: leafId -> string[]
    this.maxCachedLeaves = 40;
    this._leafCache = new Map();
    this._leafInFlight = new Map();

    // Lazy reverse index: lineId -> eulerPos (built on first lookup by lineId)
    this._lineIdToPos = null;
  }

  static async load(source, manifestRelPath = 'manifest.json') {
    const manifestText = await source.readText(manifestRelPath);
    const manifest = JSON.parse(manifestText);
    const treePath = manifest.tree || 'tree.ltree.json';
    const treeText = await source.readText(treePath);
    const tree = JSON.parse(treeText);

    let leafOrder = null;
    let leafBpb = null;
    if (tree.assignments?.inline_leaf_order) {
      leafOrder = Uint32Array.from(tree.assignments.inline_leaf_order);
      if (tree.assignments.inline_leaf_bpb) {
        leafBpb = Float32Array.from(tree.assignments.inline_leaf_bpb);
      }
    } else if (manifest.map) {
      try {
        const mapBytes = await source.readBytes(manifest.map);
        const parsed = parseLtmapBytes(mapBytes);
        leafOrder = parsed.leafOrder;
        leafBpb = parsed.leafBpb;
      } catch {
        // Optional: viewer still works without .ltmap by numbering lines per leaf.
      }
    }

    return new StaticBundleStore(source, manifest, tree, { leafOrder, leafBpb });
  }

  /** Returns all leaf node objects inside `node`'s subtree in Euler-tour order. */
  getDescendantLeaves(node) {
    if (!node) return [];
    if (node.is_leaf) return [node];
    const start = node.member_start;
    const end = node.member_start + node.record_count;
    const out = [];
    for (const lf of this.leaves) {
      if (lf.member_start >= start && lf.member_start < end) {
        out.push(lf);
      }
    }
    return out;
  }

  /** Returns the relative path to a leaf's JSONL file. */
  leafFilePath(leafId) {
    const entry = this.manifest.leaves?.[String(leafId)];
    if (entry?.file) return entry.file;
    const dir = this.manifest.leaves_dir || 'leaves';
    const ext = this.manifest.leaf_ext || 'jsonl';
    return `${dir}/node-${leafId}.${ext}`;
  }

  /** Lazily fetches, splits, and caches the lines of a single leaf JSONL file. */
  async getLeafLines(leafId) {
    if (this._leafCache.has(leafId)) {
      const val = this._leafCache.get(leafId);
      this._leafCache.delete(leafId);
      this._leafCache.set(leafId, val);
      return val;
    }
    if (this._leafInFlight.has(leafId)) {
      return this._leafInFlight.get(leafId);
    }
    const promise = (async () => {
      const text = await this.source.readText(this.leafFilePath(leafId));
      const rawLines = text.split(/\r?\n/);
      if (rawLines.length > 0 && rawLines[rawLines.length - 1] === '') {
        rawLines.pop();
      }
      if (this._leafCache.size >= this.maxCachedLeaves) {
        const oldest = this._leafCache.keys().next().value;
        this._leafCache.delete(oldest);
      }
      this._leafCache.set(leafId, rawLines);
      this._leafInFlight.delete(leafId);
      return rawLines;
    })();
    this._leafInFlight.set(leafId, promise);
    return promise;
  }

  /** Maps a leaf index `j` (0..exportedCount-1) back to its original Euler position. */
  _eulerPosForLeafIndex(leaf, j, exportedLen) {
    if (exportedLen >= leaf.record_count || exportedLen <= 0) {
      return leaf.member_start + j;
    }
    const step = leaf.record_count / exportedLen;
    return leaf.member_start + Math.min(leaf.record_count - 1, Math.floor(j * step));
  }

  /**
   * Fetches one paginated slice `[offset, offset + limit)` of a node (leaf or internal).
   * Only fetches the 1–2 leaf JSONL files that overlap the requested page!
   */
  async getNodePage(node, offset, limit) {
    const descLeaves = this.getDescendantLeaves(node);
    // Compute total exported count across descendant leaves
    const leafMeta = descLeaves.map((lf) => {
      const m = this.manifest.leaves?.[String(lf.id)];
      const count = m?.exported_count ?? lf.record_count;
      return { lf, count };
    });
    const total = leafMeta.reduce((acc, x) => acc + x.count, 0);
    if (total === 0 || offset >= total) {
      return { total, rows: [] };
    }

    const pageEnd = Math.min(total, offset + limit);
    const rows = [];
    let cursor = 0;

    for (const { lf, count } of leafMeta) {
      const nextCursor = cursor + count;
      if (nextCursor > offset && cursor < pageEnd) {
        const localStart = Math.max(0, offset - cursor);
        const localEnd = Math.min(count, pageEnd - cursor);
        const lines = await this.getLeafLines(lf.id);
        const actualEnd = Math.min(localEnd, lines.length);
        for (let j = localStart; j < actualEnd; j++) {
          const eulerPos = this._eulerPosForLeafIndex(lf, j, lines.length);
          const lineId =
            this.leafOrder && eulerPos < this.leafOrder.length ? this.leafOrder[eulerPos] : eulerPos;
          const bpb =
            this.leafBpb && eulerPos < this.leafBpb.length ? this.leafBpb[eulerPos] : lf.bpb;
          rows.push({
            lineId,
            text: lines[j],
            bpb,
            leafId: lf.id,
            truncated: false,
          });
        }
      }
      cursor = nextCursor;
      if (cursor >= pageEnd) break;
    }
    return { total, rows };
  }

  /**
   * Compatible with `MapPageCache.getMembers(start, count)` for `EmbeddingsViewController`.
   */
  async getMembers(start, count) {
    const end = Math.min(this.tree.source.line_count, start + count);
    const n = Math.max(0, end - start);
    const lineIds = new Uint32Array(n);
    const bpbs = new Array(n);
    for (let i = 0; i < n; i++) {
      const pos = start + i;
      lineIds[i] = this.leafOrder && pos < this.leafOrder.length ? this.leafOrder[pos] : pos;
      bpbs[i] = this.leafBpb && pos < this.leafBpb.length ? this.leafBpb[pos] : null;
    }
    return { lineIds, bpbs };
  }

  _ensureReverseIndex() {
    if (this._lineIdToPos) return;
    this._lineIdToPos = new Map();
    if (this.leafOrder) {
      for (let pos = 0; pos < this.leafOrder.length; pos++) {
        this._lineIdToPos.set(this.leafOrder[pos], pos);
      }
    }
  }

  _findLeafForPos(pos) {
    let lo = 0;
    let hi = this.leaves.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const lf = this.leaves[mid];
      if (pos < lf.member_start) hi = mid - 1;
      else if (pos >= lf.member_start + lf.record_count) lo = mid + 1;
      else return lf;
    }
    return this.leaves[0] || null;
  }

  /**
   * Reads a single line by global `lineId` (compatible with `DataBlockReader.readLine`).
   */
  async readLine(lineId, maxBytes = 65536) {
    this._ensureReverseIndex();
    const pos = this._lineIdToPos.has(lineId) ? this._lineIdToPos.get(lineId) : lineId;
    const lf = this._findLeafForPos(pos);
    if (!lf) {
      return { lineId, text: '', bytes: new Uint8Array(0), truncated: false };
    }
    const lines = await this.getLeafLines(lf.id);
    const rel = pos - lf.member_start;
    let idx = rel;
    if (lines.length < lf.record_count && lf.record_count > 0) {
      idx = Math.min(lines.length - 1, Math.floor((rel * lines.length) / lf.record_count));
    }
    let text = lines[Math.max(0, Math.min(lines.length - 1, idx))] || '';
    const truncated = text.length > maxBytes;
    if (truncated) text = text.slice(0, maxBytes);
    const bytes = new TextEncoder().encode(text);
    const bpb = this.leafBpb && pos < this.leafBpb.length ? this.leafBpb[pos] : lf.bpb;
    return { lineId, text, bytes, truncated, bpb, leafId: lf.id };
  }

  /**
   * Reads an array of specific `lineIds` (used for Exemplars / Outliers tabs).
   */
  async readLinesByIds(lineIds) {
    const out = [];
    for (const lid of lineIds) {
      const r = await this.readLine(lid, 65536);
      out.push({
        lineId: lid,
        text: r.text,
        bpb: r.bpb,
        leafId: r.leafId,
        truncated: r.truncated,
      });
    }
    return out;
  }

  /**
   * Uniformly samples up to `maxSamples` lines across `node`'s descendant leaves
   * (fetching at most 16 representative leaf files so profiling stays instant).
   */
  async sampleNodeLines(node, maxSamples = 250) {
    const descLeaves = this.getDescendantLeaves(node);
    if (!descLeaves.length) return [];

    // Cap the number of leaf files fetched for huge internal nodes
    const maxLeafFetches = 16;
    let chosenLeaves = descLeaves;
    if (descLeaves.length > maxLeafFetches) {
      chosenLeaves = [];
      const step = descLeaves.length / maxLeafFetches;
      for (let i = 0; i < maxLeafFetches; i++) {
        chosenLeaves.push(descLeaves[Math.floor(i * step)]);
      }
    }

    const perLeaf = Math.max(1, Math.ceil(maxSamples / chosenLeaves.length));
    const sampled = [];
    for (const lf of chosenLeaves) {
      const lines = await this.getLeafLines(lf.id);
      if (!lines.length) continue;
      if (lines.length <= perLeaf) {
        for (const t of lines) {
          sampled.push(t);
          if (sampled.length >= maxSamples) return sampled;
        }
      } else {
        const stride = lines.length / perLeaf;
        for (let i = 0; i < perLeaf; i++) {
          sampled.push(lines[Math.floor(i * stride)]);
          if (sampled.length >= maxSamples) return sampled;
        }
      }
    }
    return sampled;
  }

  /**
   * Reads all lines of `node`'s descendant leaves as a Blob for download/export.
   */
  async exportSubtreeBlob(node, onProgress) {
    const descLeaves = this.getDescendantLeaves(node);
    const chunks = [];
    for (let i = 0; i < descLeaves.length; i++) {
      const lf = descLeaves[i];
      const text = await this.source.readText(this.leafFilePath(lf.id));
      chunks.push(text);
      if (text.length > 0 && !text.endsWith('\n')) chunks.push('\n');
      if (onProgress) onProgress(i + 1, descLeaves.length);
    }
    return new Blob(chunks, { type: 'application/x-ndjson;charset=utf-8' });
  }

  /** Opens a range reader for an embedding `.ltemb` entry from `manifest.embeddings`. */
  openEmbeddingReader(relPath) {
    return this.source.openRangeReader(relPath);
  }

  /** Loads an optional `.ecdc` model binary for WASM surprisal heatmap. */
  async readModelBytes(modelRelPath) {
    return this.source.readBytes(modelRelPath);
  }
}
