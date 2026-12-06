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
    this.articles = [];       // [{ title, path, rawBytes, sfxBytes, codecId }]
    this.titleMap = new Map(); // normalized lowercase title -> article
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
        if (name.endsWith('.sfx')) {
          const title = titleFromPath(name);
          const art = { title, path: name, rawBytes: null, sfxBytes: entry.size, codecId: null };
          this.articles.push(art);
          this.titleMap.set(normalizeTitleKey(title), art);
        }
      }
    }

    return {
      articleCount: this.articles.length,
      codecCount: [...this.entries.keys()].filter((k) => k.startsWith('codecs/') && k.endsWith('.ecdc')).length,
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

  findByTitle(title) {
    return this.titleMap.get(normalizeTitleKey(title)) || null;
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

    if (onProgress) onProgress({ scanned: this.articles.length, offset: 1, totalSize: 1 });

    return {
      articleCount: this.articles.length,
      codecCount: this.manifest?.codecs?.length ?? 0,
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

  findByTitle(title) {
    return this.titleMap.get(normalizeTitleKey(title)) || null;
  }
}
