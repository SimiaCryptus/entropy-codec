// WikiTreeStore — Zero-duplication Wikipedia Line-Tree & BPB Embedding store.
// Maps `line_id` 1-to-1 to `wikiSource.articles[line_id]` (from index.json)
// so browsing tree nodes, exemplars, outliers, and 3D .ltemb embeddings requires
// zero duplicated wikitext files.

import { LtembReader } from './embeddings-view.js';

const LTMAP_MAGIC = 'LTMP';
const LTMAP_HEADER_LEN = 32;

function normalizeRelPath(p) {
  return String(p || '')
    .replace(/\\/g, '/')
    .replace(/^\.?\//, '');
}

export class HttpTreeFolder {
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
    const res = await fetch(this.resolve(relPath));
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${relPath}`);
    return res.text();
  }

  async readBytes(relPath) {
    const res = await fetch(this.resolve(relPath));
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${relPath}`);
    return new Uint8Array(await res.arrayBuffer());
  }

  openRangeReader(relPath) {
    const self = this;
    const url = this.resolve(relPath);
    return {
      async readRange(offset, length) {
        if (length <= 0) return new Uint8Array(0);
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

export class LocalTreeFolder {
  constructor(fileList) {
    this.kind = 'local';
    this.files = new Map();
    const list = Array.from(fileList || []);
    let prefix = '';
    if (list.length && list[0].webkitRelativePath && list[0].webkitRelativePath.includes('/')) {
      prefix = list[0].webkitRelativePath.split('/')[0] + '/';
    }
    this.folderName = prefix ? prefix.slice(0, -1) : 'local-tree';
    for (const f of list) {
      let rel = f.webkitRelativePath || f.name;
      if (prefix && rel.startsWith(prefix)) rel = rel.slice(prefix.length);
      this.files.set(normalizeRelPath(rel), f);
    }
  }

  _getFile(relPath) {
    const clean = normalizeRelPath(relPath);
    const f = this.files.get(clean);
    if (!f) throw new Error(`File not found in tree folder: ${clean}`);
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

export class WikiTreeStore {
  constructor(folder, getWikiSource) {
    this.folder = folder;
    this.getWikiSource = getWikiSource;
    this.manifest = null;
    this.tree = null;
    this.nodeById = new Map();
    this.parentById = new Map();
    this.leafNodes = [];
    this.leafOrder = null; // Uint32Array of article indices in Euler-tour order
    this.leafBpb = null; // Float32Array of per-article BPB in Euler-tour order
    this.articleToLeaf = null; // Int32Array mapping articleIndex -> leaf node id (-1 if unknown)
    this.articleToPos = null; // Int32Array mapping articleIndex -> Euler-tour position
    this.embeddings = new Map(); // filename -> LtembReader
    this.modelsMap = new Map(); // nodeId (string) -> relPath
  }

  async open() {
    this.manifest = JSON.parse(await this.folder.readText('manifest.json'));
    const treePath = this.manifest.tree || 'tree.ltree.json';
    this.tree = JSON.parse(await this.folder.readText(treePath));

    this.nodeById.clear();
    this.parentById.clear();
    this.leafNodes = [];

    for (const n of this.tree.nodes || []) {
      this.nodeById.set(n.id, n);
      const pid = n.parent_id ?? n.parent;
      if (pid != null) this.parentById.set(n.id, pid);
      if (n.is_leaf || !n.children || n.children.length === 0) {
        this.leafNodes.push(n);
      }
    }

    // Load Euler-tour assignments (.ltmap or inline)
    if (this.tree.assignments?.inline && Array.isArray(this.tree.assignments.leaf_order)) {
      this.leafOrder = Uint32Array.from(this.tree.assignments.leaf_order);
      this.leafBpb = Array.isArray(this.tree.assignments.leaf_bpb)
        ? Float32Array.from(this.tree.assignments.leaf_bpb)
        : null;
    } else if (this.manifest.map) {
      const mapBytes = await this.folder.readBytes(this.manifest.map);
      const parsed = parseLtmapBytes(mapBytes);
      this.leafOrder = parsed.leafOrder;
      this.leafBpb = parsed.leafBpb;
    }

    // Build O(1) reverse lookup: articleIndex -> leaf nodeId & Euler position
    const nTotal = this.leafOrder ? this.leafOrder.length : 0;
    this.articleToLeaf = new Int32Array(nTotal);
    this.articleToLeaf.fill(-1);
    this.articleToPos = new Int32Array(nTotal);
    this.articleToPos.fill(-1);

    if (this.leafOrder) {
      for (const leaf of this.leafNodes) {
        const start = leaf.member_start ?? 0;
        const end = Math.min(nTotal, start + (leaf.record_count ?? 0));
        for (let pos = start; pos < end; pos++) {
          const artIdx = this.leafOrder[pos];
          if (artIdx < nTotal) {
            this.articleToLeaf[artIdx] = leaf.id;
            this.articleToPos[artIdx] = pos;
          }
        }
      }
    }

    // Index available per-node .ecdc models (supports both explicit `models` map and `models_dir`)
    this.modelsMap.clear();
    if (this.manifest.models && typeof this.manifest.models === 'object') {
      for (const [nid, rel] of Object.entries(this.manifest.models)) {
        this.modelsMap.set(String(nid), rel);
      }
    } else if (this.manifest.models_dir) {
      const mdir = String(this.manifest.models_dir).replace(/\/+$/, '');
      for (const n of this.tree.nodes || []) {
        this.modelsMap.set(String(n.id), `${mdir}/node-${n.id}.ecdc`);
      }
    }

    // Open lazy HTTP Range / File.slice readers for .ltemb files
    // Supports both `string[]` (wiki-tree-overlay) and `{ name, file }[]` (ecdc-dataset / export)
    this.embeddings.clear();
    for (const entry of this.manifest.embeddings || []) {
      const rel = typeof entry === 'string' ? entry : entry?.file;
      if (!rel) continue;
      try {
        const reader = new LtembReader(this.folder.openRangeReader(rel));
        await reader.open();
        const key =
          typeof entry === 'object' && entry?.name ? entry.name : rel.split('/').pop() || rel;
        this.embeddings.set(key, reader);
      } catch (err) {
        console.warn(`[WikiTreeStore] Failed to open embedding ${rel}:`, err);
      }
    }

    return {
      nodeCount: this.nodeById.size,
      leafCount: this.leafNodes.length,
      articleCount: nTotal,
      embeddingCount: this.embeddings.size,
      modelCount: this.modelsMap.size,
    };
  }

  getNode(id) {
    return this.nodeById.get(Number(id)) || null;
  }

  getNodeLabel(id) {
    const n = this.getNode(id);
    if (!n) return `Node #${id}`;
    if (n.id === 0) {
      const rootName = this.manifest?.name || 'All Records';
      return `${rootName} (#0)`;
    }
    const words = (n.top_words || []).slice(0, 3).map((w) => (typeof w === 'string' ? w : w.word));
    return words.length ? `#${n.id} · ${words.join(', ')}` : `Cluster #${n.id}`;
  }

  getAncestors(nodeId) {
    const path = [];
    let cur = this.getNode(nodeId);
    const guard = new Set();
    while (cur && !guard.has(cur.id)) {
      guard.add(cur.id);
      path.push(cur);
      const pid = cur.parent_id ?? cur.parent;
      cur = pid != null ? this.getNode(pid) : null;
    }
    return path.reverse();
  }

  getSiblingNode(nodeId) {
    const node = this.getNode(nodeId);
    const pid = node?.parent_id ?? node?.parent;
    if (!node || pid == null) return null;
    const parent = this.getNode(pid);
    if (!parent?.children?.length) return null;
    const sibId = parent.children.find((c) => c !== node.id);
    return sibId != null ? this.getNode(sibId) : null;
  }

  getLeafIdForArticleIndex(articleIndex) {
    if (
      !this.articleToLeaf ||
      articleIndex == null ||
      articleIndex < 0 ||
      articleIndex >= this.articleToLeaf.length
    ) {
      return -1;
    }
    return this.articleToLeaf[articleIndex];
  }

  getBpbForArticleIndex(articleIndex) {
    if (
      !this.leafBpb ||
      !this.articleToPos ||
      articleIndex < 0 ||
      articleIndex >= this.articleToPos.length
    ) {
      return null;
    }
    const pos = this.articleToPos[articleIndex];
    return pos >= 0 ? this.leafBpb[pos] : null;
  }

  hasNodeModel(nodeId) {
    return this.modelsMap.has(String(nodeId));
  }

  async readNodeModelBytes(nodeId) {
    const rel = this.modelsMap.get(String(nodeId));
    if (!rel) throw new Error(`No precompiled .ecdc model available for node #${nodeId}`);
    return this.folder.readBytes(rel);
  }

  getArticleByIndex(idx) {
    const src = this.getWikiSource?.();
    if (!src || !Array.isArray(src.articles)) return null;
    return src.articles[idx] || null;
  }

  // --- Interface required by EmbeddingsViewController ---

  async getMembers(memberStart, count) {
    if (!this.leafOrder) return { lineIds: new Uint32Array(0), bpbs: null };
    const start = Math.max(0, memberStart | 0);
    const end = Math.min(this.leafOrder.length, start + Math.max(0, count | 0));
    return {
      lineIds: this.leafOrder.subarray(start, end),
      bpbs: this.leafBpb ? this.leafBpb.subarray(start, end) : null,
    };
  }

  async readLines(lineIds) {
    const src = this.getWikiSource?.();
    const out = [];
    for (const id of lineIds) {
      const art = this.getArticleByIndex(id);
      if (art && !art._hydrated && typeof src?.readRecordBytes === 'function') {
        try {
          await src.readRecordBytes(id, this);
        } catch {
          // Keep fallback label on read error
        }
      }
      const bpb = this.getBpbForArticleIndex(id);
      const leafId = this.getLeafIdForArticleIndex(id);
      out.push({
        lineId: id,
        text: art ? art.title : `Record #${id}`,
        article: art,
        bpb,
        leafId,
      });
    }
    return out;
  }

  /**
   * Returns up to `limit` representative articles for a node (exemplars first, then members).
   */
  async getNodeSampleArticles(nodeId, limit = 12) {
    const node = this.getNode(nodeId);
    if (!node) return [];
    const seen = new Set();
    const out = [];
    for (const ex of node.exemplar_line_ids || node.exemplars || []) {
      const idx = typeof ex === 'number' ? ex : ex.line_id;
      if (idx == null || seen.has(idx)) continue;
      const art = this.getArticleByIndex(idx);
      if (art) {
        seen.add(idx);
        out.push(art);
        if (out.length >= limit) return out;
      }
    }
    const { lineIds } = await this.getMembers(
      node.member_start ?? 0,
      Math.min(node.record_count ?? 0, limit * 4)
    );
    const step = Math.max(1, Math.floor(lineIds.length / Math.max(1, limit - out.length)));
    for (let i = 0; i < lineIds.length && out.length < limit; i += step) {
      const idx = lineIds[i];
      if (seen.has(idx)) continue;
      const art = this.getArticleByIndex(idx);
      if (art) {
        seen.add(idx);
        out.push(art);
      }
    }
    return out;
  }
}
