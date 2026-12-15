// JSONL auto-detection and field / distinct / top / sampled value tabulation.

const MAX_FLATTEN_DEPTH = 3;
const MAX_VALUE_PREVIEW_LEN = 72;

function classifyType(v) {
  if (v === null) return 'null';
  if (Array.isArray(v)) return 'arr';
  const t = typeof v;
  if (t === 'string') return 'str';
  if (t === 'number') return 'num';
  if (t === 'boolean') return 'bool';
  if (t === 'object') return 'obj';
  return t;
}

function formatScalarPreview(v, maxLen = MAX_VALUE_PREVIEW_LEN) {
  if (v === null) return 'null';
  if (typeof v === 'boolean' || typeof v === 'number') return String(v);
  if (typeof v === 'string') {
    const clean = v.replace(/\s+/g, ' ').trim();
    return clean.length > maxLen ? clean.slice(0, maxLen - 1) + '…' : clean;
  }
  if (Array.isArray(v)) {
    if (v.length === 0) return '[]';
    const preview = v
      .slice(0, 3)
      .map((item) => formatScalarPreview(item, 24))
      .join(', ');
    return `[${preview}${v.length > 3 ? `, …+${v.length - 3}` : ''}]`;
  }
  const keys = Object.keys(v);
  return `{${keys.slice(0, 3).join(', ')}${keys.length > 3 ? ', …' : ''}}`;
}

function flattenObject(obj, prefix, depth, visit) {
  for (const [k, v] of Object.entries(obj)) {
    const path = prefix ? `${prefix}.${k}` : k;
    if (v !== null && typeof v === 'object' && !Array.isArray(v) && depth < MAX_FLATTEN_DEPTH) {
      const subKeys = Object.keys(v);
      if (subKeys.length > 0 && subKeys.length <= 24) {
        flattenObject(v, path, depth + 1, visit);
        continue;
      }
    }
    visit(path, v);
  }
}

/**
 * Quickly checks whether an array of line texts is predominantly JSONL objects.
 * @param {string[]} texts
 * @returns {{ isJsonl: boolean, parsedCount: number, totalCount: number }}
 */
export function detectJsonl(texts) {
  let parsedCount = 0;
  const totalCount = texts.length;
  for (const raw of texts) {
    const t = raw.trimStart();
    if (!t.startsWith('{')) continue;
    try {
      const obj = JSON.parse(t);
      if (obj !== null && typeof obj === 'object' && !Array.isArray(obj)) {
        parsedCount += 1;
      }
    } catch {
      // Ignore non-JSON or truncated lines
    }
  }
  return {
    isJsonl: totalCount > 0 && parsedCount / totalCount >= 0.5,
    parsedCount,
    totalCount,
  };
}

/**
 * Profiles an array of line strings as JSONL, tabulating every field's:
 * - presence count & rate
 * - observed value types
 * - distinct value count (in sample)
 * - top frequent values (with counts & percentages)
 * - representative sampled values
 * - numeric min / median / max summary (when numeric values are present)
 *
 * @param {string[]} texts
 * @param {{ topK?: number, sampleK?: number }} [opts]
 */
export function profileJsonlLines(texts, opts = {}) {
  const topK = opts.topK ?? 6;
  const sampleK = opts.sampleK ?? 4;

  const totalLines = texts.length;
  let parsedLines = 0;
  let parseErrors = 0;

  /** @type {Map<string, { present: number, nonNull: number, types: Map<string, number>, valueCounts: Map<string, number>, samples: string[], sampleSet: Set<string>, nums: number[] }>} */
  const fieldMap = new Map();

  for (const raw of texts) {
    const t = raw.trimStart();
    if (!t.startsWith('{')) {
      parseErrors += 1;
      continue;
    }
    let obj;
    try {
      obj = JSON.parse(t);
    } catch {
      parseErrors += 1;
      continue;
    }
    if (obj === null || typeof obj !== 'object' || Array.isArray(obj)) {
      parseErrors += 1;
      continue;
    }
    parsedLines += 1;

    flattenObject(obj, '', 0, (path, val) => {
      let acc = fieldMap.get(path);
      if (!acc) {
        acc = {
          present: 0,
          nonNull: 0,
          types: new Map(),
          valueCounts: new Map(),
          samples: [],
          sampleSet: new Set(),
          nums: [],
        };
        fieldMap.set(path, acc);
      }
      acc.present += 1;
      const ty = classifyType(val);
      acc.types.set(ty, (acc.types.get(ty) || 0) + 1);

      if (val !== null && val !== undefined) {
        acc.nonNull += 1;
        if (typeof val === 'number' && Number.isFinite(val)) {
          acc.nums.push(val);
        }
      }

      const key = formatScalarPreview(val);
      acc.valueCounts.set(key, (acc.valueCounts.get(key) || 0) + 1);
      if (acc.samples.length < sampleK && !acc.sampleSet.has(key)) {
        acc.sampleSet.add(key);
        acc.samples.push(key);
      }
    });
  }

  const isJsonl = totalLines > 0 && parsedLines / totalLines >= 0.5;
  const denom = Math.max(1, parsedLines);

  const fields = [];
  for (const [name, acc] of fieldMap.entries()) {
    const distinctCount = acc.valueCounts.size;
    const sortedVals = Array.from(acc.valueCounts.entries()).sort((a, b) => {
      if (b[1] !== a[1]) return b[1] - a[1];
      return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
    });

    const topValues = sortedVals.slice(0, topK).map(([value, count]) => ({
      value,
      count,
      share: count / Math.max(1, acc.present),
    }));

    let numericStats = null;
    if (acc.nums.length > 0 && acc.nums.length >= acc.nonNull * 0.5) {
      acc.nums.sort((a, b) => a - b);
      const n = acc.nums.length;
      numericStats = {
        min: acc.nums[0],
        p50: acc.nums[Math.floor(n / 2)],
        max: acc.nums[n - 1],
      };
    }

    const types = Array.from(acc.types.entries())
      .sort((a, b) => b[1] - a[1])
      .map(([type, count]) => ({ type, count }));

    fields.push({
      name,
      present: acc.present,
      presenceRate: acc.present / denom,
      nonNull: acc.nonNull,
      distinctCount,
      isUniqueInSample: acc.present > 1 && distinctCount === acc.present,
      types,
      topValues,
      sampledValues: acc.samples,
      numericStats,
    });
  }

  fields.sort((a, b) => {
    if (b.present !== a.present) return b.present - a.present;
    return a.name.localeCompare(b.name);
  });

  return {
    isJsonl,
    totalLines,
    parsedLines,
    parseErrors,
    fields,
  };
}
