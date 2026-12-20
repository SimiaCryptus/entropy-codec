// Block-level .ltemb reader, zero-dependency Jacobi 3D PCA, streaming 3D t-SNE,
// and Three.js interactive 3D scatterplot controller for the Line-Tree Explorer.

import { bpbToColor } from './tree-viz.js';

const LTEMB_MAGIC = 'LTEM';
const LTEMB_HEADER_LEN = 32;

const CAT_PALETTE = [
  '#38bdf8',
  '#34d399',
  '#fbbf24',
  '#f472b6',
  '#a78bfa',
  '#fb7185',
  '#2dd4bf',
  '#facc15',
  '#60a5fa',
  '#c084fc',
  '#4ade80',
  '#f97316',
  '#22d3ee',
  '#e879f9',
  '#a3e635',
  '#ef4444',
  '#818cf8',
  '#14b8a6',
];

export function categoricalColor(idx) {
  return CAT_PALETTE[((idx % CAT_PALETTE.length) + CAT_PALETTE.length) % CAT_PALETTE.length];
}

/**
 * Block-level reader for `.ltemb` binary BPB embedding matrices.
 * Reads only the header + sampled rows via `BlockFileReader.readRange()`.
 */
export class LtembReader {
  /** @param {import('./block-reader.js').BlockFileReader} reader */
  constructor(reader) {
    this.reader = reader;
    this.header = null;
  }

  async open() {
    const hdr = await this.reader.readRange(0, LTEMB_HEADER_LEN);
    if (hdr.length < LTEMB_HEADER_LEN) throw new Error('Truncated .ltemb header');
    const magic = String.fromCharCode(hdr[0], hdr[1], hdr[2], hdr[3]);
    if (magic !== LTEMB_MAGIC) throw new Error(`Invalid .ltemb magic "${magic}"`);
    const dv = new DataView(hdr.buffer, hdr.byteOffset, hdr.byteLength);
    const version = dv.getUint16(4, true);
    if (version !== 1) throw new Error(`Unsupported .ltemb version ${version}`);
    const numLines = Number(dv.getBigUint64(8, true));
    const numCodecs = dv.getUint32(16, true);
    const fp = dv.getBigUint64(24, true).toString(16).padStart(16, '0');

    const idBytes = await this.reader.readRange(LTEMB_HEADER_LEN, numCodecs * 4);
    const idDv = new DataView(idBytes.buffer, idBytes.byteOffset, idBytes.byteLength);
    const leafNodeIds = new Array(numCodecs);
    for (let i = 0; i < numCodecs; i++) {
      leafNodeIds[i] = idDv.getUint32(i * 4, true);
    }

    this.header = {
      version,
      numLines,
      numCodecs,
      sourceFingerprint: fp,
      leafNodeIds,
      dataOffset: LTEMB_HEADER_LEN + numCodecs * 4,
      rowBytes: numCodecs * 4,
    };
    return this.header;
  }

  /**
   * Fetches BPB vectors for an array of `lineIds` using coalesced block reads.
   * Returns a flat `Float32Array` of shape `(lineIds.length, numCodecs)`.
   * @param {number[]} lineIds
   * @returns {Promise<Float32Array>}
   */
  async readRows(lineIds) {
    const { numCodecs, dataOffset, rowBytes } = this.header;
    const out = new Float32Array(lineIds.length * numCodecs);
    if (!lineIds.length || numCodecs === 0) return out;

    const indexed = lineIds.map((lineId, pos) => ({ lineId, pos }));
    indexed.sort((a, b) => a.lineId - b.lineId);

    const gapRows = Math.max(1, Math.floor((32 * 1024) / Math.max(4, rowBytes)));
    const maxBlockRows = Math.max(1, Math.floor((256 * 1024) / Math.max(4, rowBytes)));
    const blocks = [];
    for (const item of indexed) {
      const last = blocks[blocks.length - 1];
      if (
        last &&
        item.lineId <= last.endLine + gapRows &&
        item.lineId - last.startLine + 1 <= maxBlockRows
      ) {
        last.endLine = Math.max(last.endLine, item.lineId);
        last.items.push(item);
      } else {
        blocks.push({ startLine: item.lineId, endLine: item.lineId, items: [item] });
      }
    }

    await Promise.all(
      blocks.map(async (blk) => {
        const byteStart = dataOffset + blk.startLine * rowBytes;
        const byteLen = (blk.endLine - blk.startLine + 1) * rowBytes;
        const buf = await this.reader.readRange(byteStart, byteLen);
        const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
        for (const item of blk.items) {
          const relRowOff = (item.lineId - blk.startLine) * rowBytes;
          const dstOff = item.pos * numCodecs;
          for (let c = 0; c < numCodecs; c++) {
            out[dstOff + c] = dv.getFloat32(relRowOff + c * 4, true);
          }
        }
      })
    );
    return out;
  }
}

/**
 * Preprocesses a row-major (N x D) matrix.
 * @param {Float32Array} raw
 * @param {number} n
 * @param {number} d
 * @param {'row-centered' | 'zscore' | 'raw'} mode
 * @returns {Float64Array}
 */
export function preprocessMatrix(raw, n, d, mode = 'row-centered') {
  const X = new Float64Array(n * d);
  for (let i = 0; i < n * d; i++) X[i] = raw[i];

  if (mode === 'row-centered') {
    for (let i = 0; i < n; i++) {
      let mean = 0;
      const base = i * d;
      for (let j = 0; j < d; j++) mean += X[base + j];
      mean /= Math.max(1, d);
      for (let j = 0; j < d; j++) X[base + j] -= mean;
    }
  }

  for (let j = 0; j < d; j++) {
    let mean = 0;
    for (let i = 0; i < n; i++) mean += X[i * d + j];
    mean /= Math.max(1, n);
    let varSum = 0;
    for (let i = 0; i < n; i++) {
      const v = X[i * d + j] - mean;
      X[i * d + j] = v;
      varSum += v * v;
    }
    if (mode === 'zscore') {
      const std = Math.sqrt(varSum / Math.max(1, n - 1));
      if (std > 1e-9) {
        for (let i = 0; i < n; i++) X[i * d + j] /= std;
      }
    }
  }
  return X;
}

/**
 * Exact deterministic symmetric eigensolver via cyclic Jacobi rotations on a D x D matrix.
 */
function jacobiSymmetricEigen(A, d, maxSweeps = 40) {
  const M = Float64Array.from(A);
  const V = new Float64Array(d * d);
  for (let i = 0; i < d; i++) V[i * d + i] = 1.0;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < d; p++) {
      for (let q = p + 1; q < d; q++) {
        const apq = M[p * d + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOff) maxOff = absApq;
        if (absApq < 1e-12) continue;

        const app = M[p * d + p];
        const aqq = M[q * d + q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        M[p * d + p] = app - t * apq;
        M[q * d + q] = aqq + t * apq;
        M[p * d + q] = 0;
        M[q * d + p] = 0;

        for (let r = 0; r < d; r++) {
          if (r === p || r === q) continue;
          const arp = M[r * d + p];
          const arq = M[r * d + q];
          const nrp = c * arp - s * arq;
          const nrq = s * arp + c * arq;
          M[r * d + p] = nrp;
          M[p * d + r] = nrp;
          M[r * d + q] = nrq;
          M[q * d + r] = nrq;
        }
        for (let r = 0; r < d; r++) {
          const vrp = V[r * d + p];
          const vrq = V[r * d + q];
          V[r * d + p] = c * vrp - s * vrq;
          V[r * d + q] = s * vrp + c * vrq;
        }
      }
    }
    if (maxOff < 1e-10) break;
  }

  const order = Array.from({ length: d }, (_, i) => i).sort((a, b) => M[b * d + b] - M[a * d + a]);

  const eigenvalues = new Float64Array(d);
  const eigenvectors = new Float64Array(d * d);
  for (let k = 0; k < d; k++) {
    const src = order[k];
    eigenvalues[k] = Math.max(0, M[src * d + src]);
    let maxAbs = 0;
    let sign = 1;
    for (let r = 0; r < d; r++) {
      const val = V[r * d + src];
      if (Math.abs(val) > maxAbs) {
        maxAbs = Math.abs(val);
        sign = val >= 0 ? 1 : -1;
      }
    }
    for (let r = 0; r < d; r++) {
      eigenvectors[r * d + k] = V[r * d + src] * sign;
    }
  }
  return { eigenvalues, eigenvectors };
}

/**
 * Computes exact PCA on preprocessed (N x D) matrix `X`.
 */
export function computePca(X, n, d, numComponents = 3) {
  const k = Math.min(d, Math.max(1, numComponents));
  if (d === 0 || n === 0) {
    return { scores: new Float64Array(0), loadings: new Float64Array(0), varianceRatio: [], k: 0 };
  }
  const C = new Float64Array(d * d);
  const scale = 1 / Math.max(1, n - 1);
  for (let i = 0; i < n; i++) {
    const base = i * d;
    for (let p = 0; p < d; p++) {
      const xp = X[base + p];
      for (let q = p; q < d; q++) {
        C[p * d + q] += xp * X[base + q];
      }
    }
  }
  for (let p = 0; p < d; p++) {
    for (let q = p; q < d; q++) {
      const v = C[p * d + q] * scale;
      C[p * d + q] = v;
      C[q * d + p] = v;
    }
  }

  const { eigenvalues, eigenvectors } = jacobiSymmetricEigen(C, d);
  let totalVar = 0;
  for (let i = 0; i < d; i++) totalVar += eigenvalues[i];
  const varianceRatio = [];
  for (let c = 0; c < k; c++) {
    varianceRatio.push(totalVar > 1e-12 ? eigenvalues[c] / totalVar : 0);
  }

  const loadings = new Float64Array(d * k);
  for (let r = 0; r < d; r++) {
    for (let c = 0; c < k; c++) {
      loadings[r * k + c] = eigenvectors[r * d + c];
    }
  }

  const scores = new Float64Array(n * k);
  for (let i = 0; i < n; i++) {
    const xBase = i * d;
    const sBase = i * k;
    for (let c = 0; c < k; c++) {
      let sum = 0;
      for (let j = 0; j < d; j++) sum += X[xBase + j] * loadings[j * k + c];
      scores[sBase + c] = sum;
    }
  }

  return { scores, loadings, varianceRatio, k };
}

/**
 * Solves symmetric positive-definite `A x = b` via Cholesky `L L^T = A`.
 */
function choleskySolve(A, b, dim) {
  const L = new Float64Array(dim * dim);
  for (let i = 0; i < dim; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i * dim + j];
      for (let k = 0; k < j; k++) sum -= L[i * dim + k] * L[j * dim + k];
      if (i === j) {
        if (sum <= 1e-12) return null;
        L[i * dim + j] = Math.sqrt(sum);
      } else {
        L[i * dim + j] = sum / L[j * dim + j];
      }
    }
  }
  const y = new Float64Array(dim);
  for (let i = 0; i < dim; i++) {
    let sum = b[i];
    for (let k = 0; k < i; k++) sum -= L[i * dim + k] * y[k];
    y[i] = sum / L[i * dim + i];
  }
  const x = new Float64Array(dim);
  for (let i = dim - 1; i >= 0; i--) {
    let sum = y[i];
    for (let k = i + 1; k < dim; k++) sum -= L[k * dim + i] * x[k];
    x[i] = sum / L[i * dim + i];
  }
  return x;
}

/**
 * Evaluates 5-fold cross-validated split predictability on preprocessed matrix `X` (N x D)
 * with integer child class labels `labels` in `0..numClasses-1`.
 *
 * Returns `{ n, numClasses, baselineAcc, centroidAcc, linearAcc, macroF1, lift }` or `null`
 * if fewer than 2 classes have at least 2 samples.
 */
export function evaluateSplitPredictability(X, n, d, labels, numClasses, kFolds = 5) {
  if (n < 10 || d === 0 || numClasses < 2) return null;
  const classCounts = new Int32Array(numClasses);
  for (let i = 0; i < n; i++) {
    const c = labels[i];
    if (c >= 0 && c < numClasses) classCounts[c]++;
  }
  let activeClasses = 0;
  let maxCount = 0;
  for (let c = 0; c < numClasses; c++) {
    if (classCounts[c] >= 2) activeClasses++;
    if (classCounts[c] > maxCount) maxCount = classCounts[c];
  }
  if (activeClasses < 2) return null;

  const baselineAcc = maxCount / n;
  const folds = Math.max(2, Math.min(kFolds, n));

  // Deterministic permutation (xorshift32) for fold assignment
  const perm = new Int32Array(n);
  for (let i = 0; i < n; i++) perm[i] = i;
  let rng = (0x9e3779b9 ^ n) >>> 0;
  for (let i = n - 1; i > 0; i--) {
    rng ^= rng << 13;
    rng ^= rng >>> 17;
    rng ^= rng << 5;
    const j = (rng >>> 0) % (i + 1);
    const tmp = perm[i];
    perm[i] = perm[j];
    perm[j] = tmp;
  }
  const foldOf = new Int32Array(n);
  for (let pos = 0; pos < n; pos++) foldOf[perm[pos]] = pos % folds;

  const dim = d + 1;
  const lambda = 1.0;
  let centCorrect = 0;
  let linCorrect = 0;
  const tp = new Int32Array(numClasses);
  const fp = new Int32Array(numClasses);
  const fn = new Int32Array(numClasses);

  for (let f = 0; f < folds; f++) {
    const centroids = new Float64Array(numClasses * d);
    const counts = new Int32Array(numClasses);
    const gram = new Float64Array(dim * dim);
    const xty = new Float64Array(numClasses * dim);

    for (let i = 0; i < n; i++) {
      if (foldOf[i] === f) continue;
      const c = labels[i];
      counts[c]++;
      const base = i * d;
      const cBase = c * d;
      const yBase = c * dim;
      for (let a = 0; a < d; a++) {
        const va = X[base + a];
        centroids[cBase + a] += va;
        xty[yBase + a] += va;
        gram[a * dim + d] += va;
        for (let b = a; b < d; b++) {
          gram[a * dim + b] += va * X[base + b];
        }
      }
      gram[d * dim + d] += 1;
      xty[yBase + d] += 1;
    }

    for (let c = 0; c < numClasses; c++) {
      if (counts[c] > 0) {
        const inv = 1 / counts[c];
        for (let j = 0; j < d; j++) centroids[c * d + j] *= inv;
      }
    }
    for (let a = 0; a < dim; a++) {
      for (let b = a + 1; b < dim; b++) gram[b * dim + a] = gram[a * dim + b];
      gram[a * dim + a] += a < d ? lambda : 1e-6;
    }

    const weights = [];
    let ridgeOk = true;
    for (let c = 0; c < numClasses; c++) {
      const w = choleskySolve(gram, xty.subarray(c * dim, (c + 1) * dim), dim);
      if (!w) {
        ridgeOk = false;
        break;
      }
      weights.push(w);
    }

    for (let i = 0; i < n; i++) {
      if (foldOf[i] !== f) continue;
      const base = i * d;
      const truth = labels[i];

      let bestC = 0;
      let bestDist = Infinity;
      for (let c = 0; c < numClasses; c++) {
        if (counts[c] === 0) continue;
        let dist = 0;
        const cBase = c * d;
        for (let j = 0; j < d; j++) {
          const diff = X[base + j] - centroids[cBase + j];
          dist += diff * diff;
        }
        if (dist < bestDist) {
          bestDist = dist;
          bestC = c;
        }
      }
      if (bestC === truth) centCorrect++;

      let predLin = bestC;
      if (ridgeOk) {
        let bestS = -Infinity;
        for (let c = 0; c < numClasses; c++) {
          const w = weights[c];
          let s = w[d];
          for (let j = 0; j < d; j++) s += w[j] * X[base + j];
          if (s > bestS) {
            bestS = s;
            predLin = c;
          }
        }
      }
      if (predLin === truth) {
        linCorrect++;
        tp[truth]++;
      } else {
        fp[predLin]++;
        fn[truth]++;
      }
    }
  }

  let f1Sum = 0;
  let f1Classes = 0;
  for (let c = 0; c < numClasses; c++) {
    if (classCounts[c] === 0) continue;
    f1Classes++;
    const denom = 2 * tp[c] + fp[c] + fn[c];
    if (denom > 0) f1Sum += (2 * tp[c]) / denom;
  }

  const centroidAcc = centCorrect / n;
  const linearAcc = linCorrect / n;
  return {
    n,
    numClasses,
    baselineAcc,
    centroidAcc,
    linearAcc,
    macroF1: f1Classes > 0 ? f1Sum / f1Classes : 0,
    lift: linearAcc - baselineAcc,
  };
}

/**
 * Streaming, PCA-initialized 3D (or 2D) t-SNE runner (zero external dependencies).
 */
export class TsneRunner {
  /**
   * @param {Float64Array} X - Preprocessed (N x D) matrix
   * @param {number} n
   * @param {number} d
   * @param {{ dims?: number, perplexity?: number, learningRate?: number, maxIters?: number, init?: Float64Array }} [opts]
   */
  constructor(X, n, d, opts = {}) {
    this.n = n;
    this.dims = opts.dims ?? 3;
    this.perplexity = Math.min(opts.perplexity ?? 30, Math.max(5, Math.floor((n - 1) / 3)));
    this.lr = opts.learningRate ?? 150;
    this.maxIters = opts.maxIters ?? 260;
    this.iter = 0;
    this.kl = 0;

    // 1. Pairwise squared Euclidean distances
    const D2 = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      const bi = i * d;
      for (let j = i + 1; j < n; j++) {
        const bj = j * d;
        let s = 0;
        for (let c = 0; c < d; c++) {
          const diff = X[bi + c] - X[bj + c];
          s += diff * diff;
        }
        D2[i * n + j] = s;
        D2[j * n + i] = s;
      }
    }

    // 2. Binary-search Gaussian precisions beta_i to match target entropy log(perplexity)
    const P = new Float64Array(n * n);
    const targetH = Math.log(this.perplexity);
    const prow = new Float64Array(n);

    for (let i = 0; i < n; i++) {
      let lo = -Infinity;
      let hi = Infinity;
      let beta = 1.0;
      const rowOff = i * n;

      for (let tries = 0; tries < 40; tries++) {
        let sumP = 0;
        for (let j = 0; j < n; j++) {
          if (j === i) {
            prow[j] = 0;
            continue;
          }
          const v = Math.exp(-D2[rowOff + j] * beta);
          prow[j] = v;
          sumP += v;
        }
        if (sumP < 1e-12) sumP = 1e-12;
        let H = 0;
        for (let j = 0; j < n; j++) {
          const pj = prow[j] / sumP;
          prow[j] = pj;
          if (pj > 1e-12) H -= pj * Math.log(pj);
        }
        const diff = H - targetH;
        if (Math.abs(diff) < 1e-4) break;
        if (diff > 0) {
          lo = beta;
          beta = hi === Infinity ? beta * 2 : 0.5 * (beta + hi);
        } else {
          hi = beta;
          beta = lo === -Infinity ? beta * 0.5 : 0.5 * (beta + lo);
        }
      }
      for (let j = 0; j < n; j++) P[rowOff + j] = prow[j];
    }

    // 3. Symmetrize joint probabilities P_ij = (P_i|j + P_j|i) / (2N)
    const inv2N = 1 / Math.max(1, 2 * n);
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const sym = Math.max(1e-12, (P[i * n + j] + P[j * n + i]) * inv2N);
        P[i * n + j] = sym;
        P[j * n + i] = sym;
      }
      P[i * n + i] = 0;
    }
    this.P = P;

    // 4. Initialize Y (N x dims) from scaled 3D PCA (preserves global structure)
    const total = n * this.dims;
    this.Y = new Float64Array(total);
    if (opts.init && opts.init.length >= total) {
      let maxAbs = 1e-9;
      for (let i = 0; i < total; i++) {
        const a = Math.abs(opts.init[i]);
        if (a > maxAbs) maxAbs = a;
      }
      const s = 1e-2 / maxAbs;
      for (let i = 0; i < total; i++) this.Y[i] = opts.init[i] * s;
    } else {
      let seed = 42;
      const rand = () => {
        seed = (seed * 1664525 + 1013904223) >>> 0;
        return seed / 4294967296 - 0.5;
      };
      for (let i = 0; i < total; i++) this.Y[i] = rand() * 1e-3;
    }

    this.dY = new Float64Array(total);
    this.uY = new Float64Array(total);
    this.gains = new Float64Array(total).fill(1.0);
    this.Qnum = new Float64Array(n * n);
  }

  step() {
    const n = this.n;
    const dim = this.dims;
    const Y = this.Y;
    const P = this.P;
    const dY = this.dY;
    const uY = this.uY;
    const gains = this.gains;
    const Qnum = this.Qnum;

    const exag = this.iter < 60 ? 4.0 : 1.0;
    const momentum = this.iter < 80 ? 0.5 : 0.8;

    let sumQ = 0;
    for (let i = 0; i < n; i++) {
      const bi = i * dim;
      Qnum[i * n + i] = 0;
      for (let j = i + 1; j < n; j++) {
        const bj = j * dim;
        let dist2 = 0;
        for (let c = 0; c < dim; c++) {
          const diff = Y[bi + c] - Y[bj + c];
          dist2 += diff * diff;
        }
        const q = 1 / (1 + dist2);
        Qnum[i * n + j] = q;
        Qnum[j * n + i] = q;
        sumQ += 2 * q;
      }
    }
    if (sumQ < 1e-12) sumQ = 1e-12;

    dY.fill(0);
    let kl = 0;
    for (let i = 0; i < n; i++) {
      const bi = i * dim;
      const rowOff = i * n;
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const pij = P[rowOff + j] * exag;
        const qnum = Qnum[rowOff + j];
        const qij = Math.max(1e-12, qnum / sumQ);
        const mult = 4 * (pij - qij) * qnum;
        const bj = j * dim;
        for (let c = 0; c < dim; c++) {
          dY[bi + c] += mult * (Y[bi + c] - Y[bj + c]);
        }
        if (pij > 1e-12) kl += pij * Math.log(pij / qij);
      }
    }

    const means = new Float64Array(dim);
    const total = n * dim;
    for (let i = 0; i < total; i++) {
      const sameSign = dY[i] > 0 === uY[i] > 0;
      gains[i] = Math.max(0.01, sameSign ? gains[i] * 0.8 : gains[i] + 0.2);
      uY[i] = momentum * uY[i] - this.lr * gains[i] * dY[i];
      Y[i] += uY[i];
      means[i % dim] += Y[i];
    }
    for (let c = 0; c < dim; c++) means[c] /= Math.max(1, n);
    for (let i = 0; i < n; i++) {
      const bi = i * dim;
      for (let c = 0; c < dim; c++) Y[bi + c] -= means[c];
    }

    this.iter += 1;
    this.kl = kl;
    return this.iter < this.maxIters;
  }
}

/**
 * Interactive 3D Three.js Embeddings Tab controller managing .ltemb sources,
 * 3D PCA / 3D t-SNE projections, OrbitControls, 3D raycasting, and click-to-inspect.
 */
export class EmbeddingsViewController {
  constructor(opts) {
    this.canvas = opts.canvas;
    this.tooltipEl = opts.tooltipEl;
    this.legendEl = opts.legendEl;
    this.statusEl = opts.statusEl;
    this.probeEl = opts.probeEl || null;
    this.inspectorEl = opts.inspectorEl;
    this.getTree = opts.getTree;
    this.getSelectedNode = opts.getSelectedNode;
    this.getMapCache = opts.getMapCache;
    this.getDataReader = opts.getDataReader;
    this.getArticleLabel = opts.getArticleLabel || null;
    this.onOpenArticle = opts.onOpenArticle || null;
    this.onAddBasket = opts.onAddBasket || null;

    /** @type {Map<string, LtembReader>} */
    this.sources = new Map();
    this.activeSourceKey = null;

    this.method = 'pca'; // 'pca' | 'tsne'
    this.preprocess = 'row-centered';
    this.scope = 'subtree'; // 'subtree' | 'all'
    this.colorBy = 'children'; // 'children' | 'leaf' | 'bpb'
    this.sampleSize = 600;
    this.perplexity = 30;
    this.pcaAxes = [0, 1, 2];
    this.showLoadings = true;
    this.autoRotate = false;

    this.points = []; // [{ lineId, x, y, z, color, groupLabel, bpb, rawVec, dim }]
    this.pcaResult = null;
    this.tsneRunner = null;
    this.paused = false;

    // Three.js objects (lazy-initialized)
    this.THREE = null;
    this.renderer = null;
    this.scene = null;
    this.camera = null;
    this.controls = null;
    this.pointsMesh = null;
    this.loadingsGroup = null;
    this.hoverHalo = null;
    this.selectHalo = null;
    this.raycaster = null;
    this.pointerNdc = null;
    this.renderLoopId = null;
    this.resizeObs = null;

    this.hoveredIdx = -1;
    this.selectedIdx = -1;
    this.pointerDownPos = null;
  }

  async _ensureThree() {
    if (this.renderer) return true;
    try {
      const THREE = await import('three');
      const { OrbitControls } = await import('three/addons/controls/OrbitControls.js');
      this.THREE = THREE;

      this.renderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        antialias: true,
        alpha: false,
      });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.setClearColor(0x090d14, 1);

      this.scene = new THREE.Scene();

      const rect = this.canvas.parentElement?.getBoundingClientRect() || {
        width: 640,
        height: 420,
      };
      const w = Math.max(300, Math.floor(rect.width));
      const h = Math.max(260, Math.floor(rect.height));
      this.renderer.setSize(w, h, false);

      this.camera = new THREE.PerspectiveCamera(46, w / h, 0.05, 100);
      this.camera.position.set(2.2, 1.7, 2.5);

      this.controls = new OrbitControls(this.camera, this.renderer.domElement);
      this.controls.enableDamping = true;
      this.controls.dampingFactor = 0.08;
      this.controls.autoRotate = this.autoRotate;
      this.controls.autoRotateSpeed = 1.1;

      // Subtle floor grid + XYZ axes
      const grid = new THREE.GridHelper(2.4, 12, 0x26344d, 0x151e2e);
      grid.position.y = -1.05;
      this.scene.add(grid);

      const addAxis = (to, hex) => {
        const g = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(0, 0, 0),
          new THREE.Vector3(to[0], to[1], to[2]),
        ]);
        const m = new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity: 0.45 });
        this.scene.add(new THREE.Line(g, m));
      };
      addAxis([1.1, 0, 0], 0x38bdf8); // PC1 / X
      addAxis([0, 1.1, 0], 0x34d399); // PC2 / Y
      addAxis([0, 0, 1.1], 0xa78bfa); // PC3 / Z

      this.loadingsGroup = new THREE.Group();
      this.scene.add(this.loadingsGroup);

      // Hover & selection 3D wireframe halos
      const haloGeo = new THREE.SphereGeometry(0.036, 16, 12);
      this.hoverHalo = new THREE.Mesh(
        haloGeo,
        new THREE.MeshBasicMaterial({ color: 0xe2e8f0, wireframe: true })
      );
      this.hoverHalo.visible = false;
      this.scene.add(this.hoverHalo);

      this.selectHalo = new THREE.Mesh(
        new THREE.SphereGeometry(0.044, 16, 12),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8, wireframe: true })
      );
      this.selectHalo.visible = false;
      this.scene.add(this.selectHalo);

      this.raycaster = new THREE.Raycaster();
      this.pointerNdc = new THREE.Vector2();

      this._wireCanvasEvents();
      this._startRenderLoop();
      return true;
    } catch (err) {
      this.statusEl.textContent = `Failed to load Three.js: ${err.message}`;
      return false;
    }
  }

  _startRenderLoop() {
    if (this.renderLoopId !== null) return;
    const loop = () => {
      this.renderLoopId = requestAnimationFrame(loop);
      if (this.canvas.offsetParent === null) return; // hidden tab

      // Advance streaming 3D t-SNE if active and not paused
      if (
        this.method === 'tsne' &&
        !this.paused &&
        this.tsneRunner &&
        this.tsneRunner.iter < this.tsneRunner.maxIters
      ) {
        const steps = this.points.length > 500 ? 2 : 4;
        for (let s = 0; s < steps && this.tsneRunner.iter < this.tsneRunner.maxIters; s++) {
          this.tsneRunner.step();
        }
        this._normalizeCoordsToPoints(this.tsneRunner.Y);
        this._syncPointPositions();
        this.statusEl.textContent =
          `3D t-SNE (${this.points.length} pts, perp=${this.tsneRunner.perplexity}) · ` +
          `iter ${this.tsneRunner.iter}/${this.tsneRunner.maxIters} · KL=${this.tsneRunner.kl.toFixed(3)}`;
      }

      if (this.controls) {
        this.controls.autoRotate = this.autoRotate;
        this.controls.update();
      }
      if (this.renderer && this.scene && this.camera) {
        this.renderer.render(this.scene, this.camera);
      }
    };
    this.renderLoopId = requestAnimationFrame(loop);
  }

  setSources(sourceMap) {
    this.tsneRunner = null;
    this.sources = sourceMap;
    this.activeSourceKey = sourceMap.size > 0 ? sourceMap.keys().next().value : null;
    this.points = [];
    this.selectedIdx = -1;
    this.inspectorEl.hidden = true;
    this._clearScenePoints();
  }

  addSource(label, ltembReader) {
    this.sources.set(label, ltembReader);
    this.activeSourceKey = label;
  }

  stopAnimation() {
    this.paused = true;
  }

  toggleAutoRotate() {
    this.autoRotate = !this.autoRotate;
    if (this.controls) this.controls.autoRotate = this.autoRotate;
    return this.autoRotate;
  }

  resetView() {
    if (this.camera && this.controls) {
      this.camera.position.set(2.2, 1.7, 2.5);
      this.controls.target.set(0, 0, 0);
      this.controls.update();
    }
  }

  resize() {
    if (!this.renderer || !this.camera || !this.canvas.parentElement) return;
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(260, Math.floor(rect.height));
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  draw() {
    this._rebuildLoadings();
    this.resize();
  }

  _clearScenePoints() {
    if (this.pointsMesh && this.scene) {
      this.scene.remove(this.pointsMesh);
      this.pointsMesh.geometry.dispose();
      this.pointsMesh.material.dispose();
      this.pointsMesh = null;
    }
    if (this.hoverHalo) this.hoverHalo.visible = false;
    if (this.selectHalo) this.selectHalo.visible = false;
    if (this.loadingsGroup) {
      while (this.loadingsGroup.children.length) {
        this.loadingsGroup.remove(this.loadingsGroup.children[0]);
      }
    }
  }

  _buildPointCloud() {
    const THREE = this.THREE;
    if (!THREE || !this.scene) return;
    this._clearScenePoints();
    if (!this.points.length) return;

    const n = this.points.length;
    const positions = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);
    const alphas = new Float32Array(n);
    const tmpColor = new THREE.Color();

    for (let i = 0; i < n; i++) {
      const p = this.points[i];
      positions[i * 3] = p.x;
      positions[i * 3 + 1] = p.y;
      positions[i * 3 + 2] = p.z;
      tmpColor.set(p.color);
      colors[i * 3] = tmpColor.r;
      colors[i * 3 + 1] = tmpColor.g;
      colors[i * 3 + 2] = tmpColor.b;
      alphas[i] = p.dim ? 0.16 : 0.92;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
    geo.setAttribute('aAlpha', new THREE.BufferAttribute(alphas, 1));

    const ptSize = n > 1000 ? 11.0 : 14.5;
    const mat = new THREE.ShaderMaterial({
      uniforms: { uSize: { value: ptSize * Math.min(window.devicePixelRatio || 1, 2) } },
      vertexShader: `
        attribute vec3 aColor;
        attribute float aAlpha;
        varying vec3 vColor;
        varying float vAlpha;
        uniform float uSize;
        void main() {
          vColor = aColor;
          vAlpha = aAlpha;
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = clamp(uSize * (2.6 / max(0.35, -mvPosition.z)), 3.0, 22.0);
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: `
        varying vec3 vColor;
        varying float vAlpha;
        void main() {
          vec2 c = gl_PointCoord - vec2(0.5);
          float r2 = dot(c, c);
          if (r2 > 0.25) discard;
          float edge = smoothstep(0.25, 0.14, r2);
          gl_FragColor = vec4(vColor, vAlpha * edge);
        }
      `,
      transparent: true,
      depthWrite: false,
    });

    this.pointsMesh = new THREE.Points(geo, mat);
    this.scene.add(this.pointsMesh);
    this._rebuildLoadings();
  }

  _syncPointPositions() {
    if (!this.pointsMesh) return;
    const posAttr = this.pointsMesh.geometry.getAttribute('position');
    const arr = posAttr.array;
    for (let i = 0; i < this.points.length; i++) {
      const p = this.points[i];
      arr[i * 3] = p.x;
      arr[i * 3 + 1] = p.y;
      arr[i * 3 + 2] = p.z;
    }
    posAttr.needsUpdate = true;
    this.pointsMesh.geometry.computeBoundingSphere();

    if (this.selectedIdx >= 0 && this.selectHalo?.visible) {
      const sp = this.points[this.selectedIdx];
      this.selectHalo.position.set(sp.x, sp.y, sp.z);
    }
  }

  _makeTextSprite(text) {
    const THREE = this.THREE;
    const c = document.createElement('canvas');
    c.width = 128;
    c.height = 48;
    const ctx = c.getContext('2d');
    ctx.font = 'bold 24px ui-monospace, monospace';
    ctx.fillStyle = 'rgba(226, 232, 240, 0.92)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, 64, 24);
    const tex = new THREE.CanvasTexture(c);
    const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
    const spr = new THREE.Sprite(mat);
    spr.scale.set(0.28, 0.105, 1);
    return spr;
  }

  _rebuildLoadings() {
    const THREE = this.THREE;
    if (!THREE || !this.loadingsGroup) return;
    while (this.loadingsGroup.children.length) {
      this.loadingsGroup.remove(this.loadingsGroup.children[0]);
    }
    if (this.method !== 'pca' || !this.showLoadings || !this.pcaResult || this.pcaResult.k < 2) {
      return;
    }

    const { loadings, k, leafNodeIds } = this.pcaResult;
    const ax0 = Math.min(this.pcaAxes[0], k - 1);
    const ax1 = Math.min(this.pcaAxes[1], k - 1);
    const ax2 = k > 2 ? Math.min(this.pcaAxes[2], k - 1) : -1;

    const vecs = leafNodeIds.map((nid, idx) => {
      const lx = loadings[idx * k + ax0] || 0;
      const ly = loadings[idx * k + ax1] || 0;
      const lz = ax2 >= 0 ? loadings[idx * k + ax2] || 0 : 0;
      return { nid, lx, ly, lz, norm: Math.hypot(lx, ly, lz) };
    });
    vecs.sort((a, b) => b.norm - a.norm);
    const top = vecs.slice(0, 8);
    const maxNorm = Math.max(1e-6, top[0]?.norm || 1);

    const origin = new THREE.Vector3(0, 0, 0);
    for (const v of top) {
      const len = (v.norm / maxNorm) * 0.85;
      if (len < 0.05) continue;
      const dir = new THREE.Vector3(v.lx, v.ly, v.lz).normalize();
      const arrow = new THREE.ArrowHelper(dir, origin, len, 0xe2e8f0, 0.07, 0.04);
      this.loadingsGroup.add(arrow);
      const lbl = this._makeTextSprite(`#${v.nid}`);
      lbl.position.copy(dir.clone().multiplyScalar(len + 0.08));
      this.loadingsGroup.add(lbl);
    }
  }

  async recompute() {
    this.tsneRunner = null;
    this.selectedIdx = -1;
    this.hoveredIdx = -1;
    this.inspectorEl.hidden = true;

    const ok = await this._ensureThree();
    if (!ok) return;
    this.resize();
    requestAnimationFrame(() => this.resize());

    const reader = this.sources.get(this.activeSourceKey);
    const tree = this.getTree();
    const node = this.getSelectedNode();
    const mapCache = this.getMapCache();
    if (!reader || !tree || !node || !mapCache) {
      this.statusEl.textContent =
        'No .ltemb embedding matrix loaded. Use "Load .ltemb…" or build with --embeddings-out.';
      if (this.probeEl) this.probeEl.hidden = true;
      this.points = [];
      this._clearScenePoints();
      return;
    }
    if (!reader.header) await reader.open();

    const { numCodecs, leafNodeIds } = reader.header;
    this.statusEl.textContent = `Sampling up to ${this.sampleSize} records from ${this.scope === 'all' ? 'dataset' : `node #${node.id}`}…`;

    const rootNode = tree.nodes[0];
    const targetNode = this.scope === 'all' ? rootNode : node;
    const total = targetNode.record_count;
    const take = Math.min(total, this.sampleSize);
    const lineIds = [];
    const bpbs = [];
    const memberPositions = [];

    if (take === total) {
      const res = await mapCache.getMembers(targetNode.member_start, total);
      for (let i = 0; i < res.lineIds.length; i++) {
        lineIds.push(res.lineIds[i]);
        bpbs.push(res.bpbs[i]);
        memberPositions.push(targetNode.member_start + i);
      }
    } else {
      const stride = total / take;
      for (let i = 0; i < take; i++) {
        const pos = targetNode.member_start + Math.min(total - 1, Math.floor(i * stride));
        const res = await mapCache.getMembers(pos, 1);
        if (res.lineIds.length) {
          lineIds.push(res.lineIds[0]);
          bpbs.push(res.bpbs[0]);
          memberPositions.push(pos);
        }
      }
    }

    const t0 = performance.now();
    const rawMat = await reader.readRows(lineIds);
    const ioMs = (performance.now() - t0).toFixed(1);

    const nodeById = new Map(tree.nodes.map((n) => [n.id, n]));
    const leaves = tree.nodes.filter((n) => n.is_leaf);
    const childNodes = (node.children || []).map((cid) => nodeById.get(cid)).filter(Boolean);

    const findLeafForPos = (pos) => {
      let lo = 0;
      let hi = leaves.length - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        const lf = leaves[mid];
        if (pos < lf.member_start) hi = mid - 1;
        else if (pos >= lf.member_start + lf.record_count) lo = mid + 1;
        else return { leaf: lf, leafIdx: mid };
      }
      return { leaf: leaves[0], leafIdx: 0 };
    };

    const meta = memberPositions.map((pos, i) => {
      const { leaf, leafIdx } = findLeafForPos(pos);
      const inSelected = pos >= node.member_start && pos < node.member_start + node.record_count;
      let childIdx = -1;
      let childNode = null;
      if (inSelected && childNodes.length > 0) {
        for (let ci = 0; ci < childNodes.length; ci++) {
          const ch = childNodes[ci];
          if (pos >= ch.member_start && pos < ch.member_start + ch.record_count) {
            childIdx = ci;
            childNode = ch;
            break;
          }
        }
      }
      let bpb = bpbs[i];
      if (bpb === null || bpb === undefined) {
        let mn = Infinity;
        for (let c = 0; c < numCodecs; c++) {
          const v = rawMat[i * numCodecs + c];
          if (v < mn) mn = v;
        }
        bpb = Number.isFinite(mn) ? mn : 0;
      }
      return { lineId: lineIds[i], pos, inSelected, leaf, leafIdx, childIdx, childNode, bpb };
    });

    const X = preprocessMatrix(rawMat, lineIds.length, numCodecs, this.preprocess);
    this._updateProbeReadout(X, numCodecs, meta, childNodes);
    const maxAxis = Math.max(...this.pcaAxes, 2);
    const pcaDims = Math.min(numCodecs, this.method === 'tsne' ? 25 : Math.max(4, maxAxis + 1));
    const pca = computePca(X, lineIds.length, numCodecs, pcaDims);
    this.pcaResult = { ...pca, leafNodeIds };

    const bpbVals = meta.map((m) => m.bpb);
    const minBpb = Math.min(...bpbVals);
    const maxBpb = Math.max(...bpbVals);
    const legendEntries = new Map();

    this.points = meta.map((m, i) => {
      let color = '#64748b';
      let label = '';
      let dim = false;

      if (this.colorBy === 'bpb') {
        color = bpbToColor(m.bpb, minBpb, maxBpb);
        label = `${m.bpb.toFixed(2)} bpb`;
      } else if (this.colorBy === 'children' && childNodes.length > 0) {
        if (m.childIdx >= 0) {
          color = categoricalColor(m.childIdx);
          const tw = m.childNode.top_words?.[0]?.word;
          label = `Child #${m.childNode.id}${tw ? ` (${tw})` : ''}`;
          legendEntries.set(label, color);
        } else {
          color = '#475569';
          label = 'Outside selected node';
          dim = true;
        }
      } else {
        color = categoricalColor(m.leafIdx);
        const tw = m.leaf?.top_words?.[0]?.word;
        label = `Leaf #${m.leaf?.id ?? 0}${tw ? ` (${tw})` : ''}`;
        if (legendEntries.size < 14) legendEntries.set(label, color);
        if (this.scope === 'all' && !m.inSelected) dim = true;
      }

      return {
        lineId: m.lineId,
        x: 0,
        y: 0,
        z: 0,
        color,
        groupLabel: label,
        bpb: m.bpb,
        dim,
        rawVec: rawMat.subarray(i * numCodecs, (i + 1) * numCodecs),
      };
    });

    this._renderLegend(legendEntries, minBpb, maxBpb);

    if (this.method === 'pca') {
      const ax0 = Math.min(this.pcaAxes[0], Math.max(0, pca.k - 1));
      const ax1 = Math.min(this.pcaAxes[1], Math.max(0, pca.k - 1));
      const ax2 = pca.k > 2 ? Math.min(this.pcaAxes[2], pca.k - 1) : -1;
      const coords = new Float64Array(this.points.length * 3);
      for (let i = 0; i < this.points.length; i++) {
        coords[i * 3] = pca.scores[i * pca.k + ax0] || 0;
        coords[i * 3 + 1] = pca.k > 1 ? pca.scores[i * pca.k + ax1] || 0 : 0;
        coords[i * 3 + 2] = ax2 >= 0 ? pca.scores[i * pca.k + ax2] || 0 : 0;
      }
      this._normalizeCoordsToPoints(coords);
      this._buildPointCloud();

      const v0 = ((pca.varianceRatio[ax0] || 0) * 100).toFixed(1);
      const v1 = ((pca.varianceRatio[ax1] || 0) * 100).toFixed(1);
      const v2 = ax2 >= 0 ? ((pca.varianceRatio[ax2] || 0) * 100).toFixed(1) : '0.0';
      const sumV = (
        ((pca.varianceRatio[ax0] || 0) +
          (pca.varianceRatio[ax1] || 0) +
          (ax2 >= 0 ? pca.varianceRatio[ax2] || 0 : 0)) *
        100
      ).toFixed(1);
      this.statusEl.textContent =
        `3D PCA (${this.points.length} pts × ${numCodecs} codecs, ${ioMs} ms I/O) · ` +
        `PC${ax0 + 1}: ${v0}% · PC${ax1 + 1}: ${v1}% · PC${ax2 >= 0 ? ax2 + 1 : 3}: ${v2}% (${sumV}% var) · Drag to orbit, scroll to zoom`;
    } else {
      const init3d = new Float64Array(this.points.length * 3);
      for (let i = 0; i < this.points.length; i++) {
        init3d[i * 3] = pca.scores[i * pca.k] || 0;
        init3d[i * 3 + 1] = pca.k > 1 ? pca.scores[i * pca.k + 1] || 0 : 0;
        init3d[i * 3 + 2] = pca.k > 2 ? pca.scores[i * pca.k + 2] || 0 : 0;
      }
      this.tsneRunner = new TsneRunner(pca.scores, this.points.length, pca.k, {
        dims: 3,
        perplexity: this.perplexity,
        maxIters: 260,
        init: init3d,
      });
      this.paused = false;
      this._normalizeCoordsToPoints(this.tsneRunner.Y);
      this._buildPointCloud();
    }
  }

  _updateProbeReadout(X, d, meta, childNodes) {
    if (!this.probeEl) return;
    if (!childNodes || childNodes.length < 2) {
      this.probeEl.hidden = true;
      return;
    }
    // Extract rows belonging to the selected internal node's children.
    const idxList = [];
    const labels = [];
    for (let i = 0; i < meta.length; i++) {
      if (meta[i].childIdx >= 0) {
        idxList.push(i);
        labels.push(meta[i].childIdx);
      }
    }
    if (idxList.length < 10) {
      this.probeEl.hidden = true;
      return;
    }
    let subX = X;
    if (idxList.length !== meta.length) {
      subX = new Float64Array(idxList.length * d);
      for (let r = 0; r < idxList.length; r++) {
        const src = idxList[r] * d;
        subX.set(X.subarray(src, src + d), r * d);
      }
    }
    const res = evaluateSplitPredictability(subX, idxList.length, d, labels, childNodes.length, 5);
    if (!res) {
      this.probeEl.hidden = true;
      return;
    }
    const linPct = (res.linearAcc * 100).toFixed(1);
    const centPct = (res.centroidAcc * 100).toFixed(1);
    const basePct = (res.baselineAcc * 100).toFixed(1);
    const liftPct = (res.lift * 100).toFixed(1);
    const sign = res.lift >= 0 ? '+' : '';
    this.probeEl.hidden = false;
    this.probeEl.textContent = `Split predictability (5-fold CV): ${linPct}% linear · ${centPct}% centroid vs ${basePct}% baseline (${sign}${liftPct}% lift)`;
    this.probeEl.title = `5-fold CV predicting child split (${res.numClasses} children, n=${res.n} sampled, macro-F1 ${(res.macroF1 * 100).toFixed(1)}%) from current .ltemb basis`;
  }

  togglePause() {
    this.paused = !this.paused;
    return this.paused;
  }

  _normalizeCoordsToPoints(coords) {
    let minX = Infinity,
      maxX = -Infinity;
    let minY = Infinity,
      maxY = -Infinity;
    let minZ = Infinity,
      maxZ = -Infinity;
    for (let i = 0; i < this.points.length; i++) {
      const x = coords[i * 3];
      const y = coords[i * 3 + 1];
      const z = coords[i * 3 + 2];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
    const cx = 0.5 * (minX + maxX);
    const cy = 0.5 * (minY + maxY);
    const cz = 0.5 * (minZ + maxZ);
    const span = Math.max(1e-9, Math.max(maxX - minX, maxY - minY, maxZ - minZ));
    const inv = 1.9 / span;
    for (let i = 0; i < this.points.length; i++) {
      this.points[i].x = (coords[i * 3] - cx) * inv;
      this.points[i].y = (coords[i * 3 + 1] - cy) * inv;
      this.points[i].z = (coords[i * 3 + 2] - cz) * inv;
    }
  }

  _renderLegend(entries, minBpb, maxBpb) {
    if (this.colorBy === 'bpb') {
      this.legendEl.innerHTML =
        `<span class="legend-item"><span class="legend-swatch" style="background:${bpbToColor(minBpb, minBpb, maxBpb)}"></span>Low (${minBpb.toFixed(2)} bpb)</span>` +
        `<span class="legend-item"><span class="legend-swatch" style="background:${bpbToColor((minBpb + maxBpb) / 2, minBpb, maxBpb)}"></span>Mid</span>` +
        `<span class="legend-item"><span class="legend-swatch" style="background:${bpbToColor(maxBpb, minBpb, maxBpb)}"></span>High (${maxBpb.toFixed(2)} bpb)</span>`;
      return;
    }
    const items = [];
    for (const [label, color] of entries.entries()) {
      items.push(
        `<span class="legend-item"><span class="legend-swatch" style="background:${color}"></span>${label.replace(/</g, '&lt;')}</span>`
      );
    }
    this.legendEl.innerHTML = items.join('');
  }

  _pick3d(clientX, clientY) {
    if (!this.pointsMesh || !this.raycaster || !this.camera) return -1;
    const rect = this.canvas.getBoundingClientRect();
    this.pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    const camDist = this.camera.position.distanceTo(this.controls.target);
    this.raycaster.params.Points.threshold = Math.max(0.025, camDist * 0.018);
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const hits = this.raycaster.intersectObject(this.pointsMesh, false);
    if (!hits.length) return -1;
    return hits[0].index;
  }

  async _inspectPoint(idx) {
    const p = this.points[idx];
    const dataReader = this.getDataReader();
    const reader = this.sources.get(this.activeSourceKey);
    if (!p || !dataReader || !reader?.header) return;

    const [row] = await dataReader.readLines([p.lineId]);
    const ids = reader.header.leafNodeIds;
    const ranked = ids.map((nid, c) => ({ nid, bpb: p.rawVec[c] })).sort((a, b) => a.bpb - b.bpb);
    const topCodecs = ranked
      .slice(0, 6)
      .map(
        (r) =>
          `<span class="stat-pill">node #${r.nid}: <strong>${r.bpb.toFixed(2)} bpb</strong></span>`
      )
      .join('');

    const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    let bodyText = row?.text || '';
    if (bodyText.trimStart().startsWith('{')) {
      try {
        bodyText = JSON.stringify(JSON.parse(bodyText), null, 2);
      } catch {
        // keep raw
      }
    }
    if (bodyText.length > 1600) bodyText = bodyText.slice(0, 1600) + '\n… (truncated)';

    const art = row?.article || null;
    const titleLabel = art
      ? art.title
      : this.getArticleLabel?.(p.lineId) || `Article #${p.lineId.toLocaleString()}`;
    const actionBtns = art
      ? `<div class="inspector-actions" style="display:flex;gap:6px;flex-wrap:wrap">` +
        `<button type="button" class="btn-xs primary" id="btn-emb-open-article">Open Article</button>` +
        `<button type="button" class="btn-xs" id="btn-emb-add-pos">+ Pos Basket</button>` +
        `<button type="button" class="btn-xs btn-neg" id="btn-emb-add-neg">&minus; Neg Basket</button>` +
        `<button type="button" class="btn-xs" id="btn-close-emb-inspector">Close</button>` +
        `</div>`
      : `<button type="button" class="btn-xs" id="btn-close-emb-inspector">Close</button>`;

    this.inspectorEl.hidden = false;
    this.inspectorEl.innerHTML =
      `<div class="inspector-hdr">` +
      `<span><strong>${esc(titleLabel)}</strong> · ${esc(p.groupLabel)} · ${p.bpb.toFixed(2)} bpb</span>` +
      actionBtns +
      `</div>` +
      `<div class="inspector-codecs">${topCodecs}</div>`;
    this.resize();
    if (art) {
      this.inspectorEl.querySelector('#btn-emb-open-article')?.addEventListener('click', () => {
        this.onOpenArticle?.(art);
      });
      this.inspectorEl.querySelector('#btn-emb-add-pos')?.addEventListener('click', () => {
        this.onAddBasket?.(art, false);
      });
      this.inspectorEl.querySelector('#btn-emb-add-neg')?.addEventListener('click', () => {
        this.onAddBasket?.(art, true);
      });
    }
    this.inspectorEl.querySelector('#btn-close-emb-inspector')?.addEventListener('click', () => {
      this.inspectorEl.hidden = true;
      this.selectedIdx = -1;
      if (this.selectHalo) this.selectHalo.visible = false;
      this.resize();
    });
  }

  _wireCanvasEvents() {
    const c = this.canvas;
    if (!c) return;

    if (typeof ResizeObserver !== 'undefined' && c.parentElement) {
      this.resizeObs = new ResizeObserver(() => this.resize());
      this.resizeObs.observe(c.parentElement);
    }

    c.addEventListener('pointerdown', (e) => {
      this.pointerDownPos = { x: e.clientX, y: e.clientY };
    });

    c.addEventListener('pointermove', (e) => {
      if (e.buttons !== 0) {
        this.tooltipEl.hidden = true;
        return;
      }
      const hit = this._pick3d(e.clientX, e.clientY);
      this.hoveredIdx = hit;
      if (hit >= 0 && hit < this.points.length) {
        const p = this.points[hit];
        if (this.hoverHalo) {
          this.hoverHalo.position.set(p.x, p.y, p.z);
          this.hoverHalo.visible = true;
        }
        const rect = c.getBoundingClientRect();
        this.tooltipEl.hidden = false;
        this.tooltipEl.style.left = `${Math.min(rect.width - 200, e.clientX - rect.left + 12)}px`;
        this.tooltipEl.style.top = `${Math.max(8, e.clientY - rect.top - 28)}px`;
        const lbl = this.getArticleLabel ? this.getArticleLabel(p.lineId) : `#${p.lineId}`;
        this.tooltipEl.textContent = `${lbl} · ${p.groupLabel} · ${p.bpb.toFixed(2)} bpb`;
      } else {
        if (this.hoverHalo) this.hoverHalo.visible = false;
        this.tooltipEl.hidden = true;
      }
    });

    c.addEventListener('pointerleave', () => {
      this.tooltipEl.hidden = true;
      if (this.hoverHalo) this.hoverHalo.visible = false;
    });

    c.addEventListener('pointerup', (e) => {
      if (!this.pointerDownPos) return;
      const moved = Math.hypot(
        e.clientX - this.pointerDownPos.x,
        e.clientY - this.pointerDownPos.y
      );
      this.pointerDownPos = null;
      if (moved > 5) return; // orbit drag, not click
      const hit = this._pick3d(e.clientX, e.clientY);
      if (hit >= 0 && hit < this.points.length) {
        this.selectedIdx = hit;
        const p = this.points[hit];
        if (this.selectHalo) {
          this.selectHalo.position.set(p.x, p.y, p.z);
          this.selectHalo.visible = true;
        }
        this._inspectPoint(hit);
      }
    });
  }
}
