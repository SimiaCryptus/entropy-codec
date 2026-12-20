// Shared ActiveCodecStore — single source of truth for the active codec across
// the Top Bar, Explorer, Article Reader, Custom Codec Lab, and Codec Test Bench.

const MAX_NODE_CODEC_CACHE = 16;

export class ActiveCodecStore {
  constructor({ backend, wasm }) {
    this.backend = backend;
    this.wasm = wasm || backend;
    this.active = null; // { handle, id, name, source, info, ecdcBytes?, generation?, ownedByStore? }
    this.negative = null; // optional contrastive negative codec
    this._listeners = new Set();
    // LRU cache of loaded tree-node .ecdc codecs: nodeId (string) -> { handle, info, bytes, nodeId }
    this._nodeCache = new Map();
    this._nodeLoading = new Map();
  }

  setBackend(backend, wasm = null) {
    this.backend = backend;
    this.wasm = wasm || backend;
  }

  onChange(fn) {
    this._listeners.add(fn);
    return () => this._listeners.delete(fn);
  }

  _emit(reason = 'active') {
    for (const fn of this._listeners) {
      try {
        fn({ active: this.active, negative: this.negative, reason });
      } catch (err) {
        console.error('[ActiveCodecStore] listener error:', err);
      }
    }
  }

  getActive() {
    return this.active;
  }

  getNegative() {
    return this.negative;
  }

  _freeHandle(handle) {
    if (!handle || handle <= 0) return;
    // Never free a handle still referenced by active, negative, or node cache
    if (this.active?.handle === handle || this.negative?.handle === handle) return;
    for (const entry of this._nodeCache.values()) {
      if (entry.handle === handle) return;
    }
    if (this.wasm && typeof this.wasm.ecarFreeCodec === 'function') {
      try {
        this.wasm.ecarFreeCodec(handle);
      } catch {
        // ignore double-free
      }
    }
  }

  setActive(codecObj, { freePrevious = false } = {}) {
    const prev = this.active;
    this.active = codecObj || null;
    if (freePrevious && prev?.ownedByStore && prev.handle !== this.active?.handle) {
      this._freeHandle(prev.handle);
    }
    this._emit('active');
    return this.active;
  }

  setNegative(codecObj) {
    this.negative = codecObj || null;
    this._emit('negative');
    return this.negative;
  }

  clearActive() {
    this.setActive(null, { freePrevious: true });
  }

  async importEcdcBytes(
    ecdcBytes,
    { name = 'Imported Codec', source = 'imported', id = null, bpeBytes = null } = {}
  ) {
    const info = await this.backend.loadCodec(ecdcBytes, bpeBytes);
    const codec = {
      handle: info.handle,
      id: id || `${source}:${Date.now()}`,
      name,
      source,
      info,
      ecdcBytes: ecdcBytes instanceof Uint8Array ? ecdcBytes : new Uint8Array(ecdcBytes),
      ownedByStore: true,
    };
    return this.setActive(codec, { freePrevious: true });
  }

  async exportActiveEcdc() {
    if (!this.active) throw new Error('No active codec loaded');
    if (this.active.ecdcBytes && this.active.ecdcBytes.length > 0) {
      return this.active.ecdcBytes;
    }
    return this.backend.saveCodec(this.active.handle);
  }

  async exportActiveBpe() {
    if (!this.active) throw new Error('No active codec loaded');
    return this.backend.saveBpe(this.active.handle);
  }

  /**
   * Lazily loads (and LRU-caches) a tree node's compiled `.ecdc` model from `WikiTreeStore`.
   */
  async loadTreeNodeCodec(treeStore, nodeId) {
    const key = String(nodeId);
    if (this._nodeCache.has(key)) {
      const hit = this._nodeCache.get(key);
      // Refresh LRU position
      this._nodeCache.delete(key);
      this._nodeCache.set(key, hit);
      return hit;
    }
    if (this._nodeLoading.has(key)) {
      return this._nodeLoading.get(key);
    }
    const p = (async () => {
      const bytes = await treeStore.readNodeModelBytes(nodeId);
      const info = await this.wasm.loadCodec(bytes);
      const entry = {
        handle: info.handle,
        id: `tree-node:${key}`,
        nodeId: Number(nodeId),
        name: treeStore.getNodeLabel(Number(nodeId)),
        source: 'tree-node',
        info,
        ecdcBytes: bytes,
        ownedByStore: false,
      };
      this._nodeCache.set(key, entry);
      this._evictNodeCache();
      this._nodeLoading.delete(key);
      return entry;
    })();
    this._nodeLoading.set(key, p);
    try {
      return await p;
    } catch (err) {
      this._nodeLoading.delete(key);
      throw err;
    }
  }

  async activateTreeNodeCodec(treeStore, nodeId) {
    const entry = await this.loadTreeNodeCodec(treeStore, nodeId);
    return this.setActive(entry, { freePrevious: true });
  }

  _evictNodeCache() {
    while (this._nodeCache.size > MAX_NODE_CODEC_CACHE) {
      const oldestKey = this._nodeCache.keys().next().value;
      const oldest = this._nodeCache.get(oldestKey);
      this._nodeCache.delete(oldestKey);
      if (
        oldest &&
        this.active?.handle !== oldest.handle &&
        this.negative?.handle !== oldest.handle
      ) {
        this._freeHandle(oldest.handle);
      }
    }
  }

  clearNodeCache() {
    for (const entry of this._nodeCache.values()) {
      this._freeHandle(entry.handle);
    }
    this._nodeCache.clear();
    this._nodeLoading.clear();
  }
}
