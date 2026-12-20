// Lightweight structured, level-gated browser logger for Entropy Codec Studio.
// Follows Cognotik Tools Standards §6.1.

export const LOG_LEVELS = Object.freeze(['debug', 'info', 'warn', 'error', 'silent']);

const LEVEL_RANK = {
  debug: 10,
  info: 20,
  warn: 30,
  error: 40,
  silent: 100,
};

const MAX_HISTORY = 300;
const STORAGE_KEY = 'ecdc-log-level';
const SECRET_KEY_RE = /token|secret|password|passwd|authorization|api[-_]?key|cookie|credential/i;

const history = [];
const listeners = new Set();

function detectInitialLevel() {
  try {
    if (typeof globalThis.location !== 'undefined') {
      const params = new URLSearchParams(globalThis.location.search);
      const qLevel = params.get('log') || (params.has('debug') ? 'debug' : null);
      if (qLevel && qLevel in LEVEL_RANK) return qLevel;
    }
  } catch {
    // Ignore URL parsing errors in non-standard environments
  }
  try {
    if (typeof globalThis.localStorage !== 'undefined') {
      const saved = globalThis.localStorage.getItem(STORAGE_KEY);
      if (saved && saved in LEVEL_RANK) return saved;
    }
  } catch {
    // Ignore restricted storage contexts
  }
  try {
    const host = globalThis.location?.hostname || '';
    if (host === 'localhost' || host === '127.0.0.1' || host === '[::1]') {
      return 'debug';
    }
  } catch {
    // Ignore
  }
  return 'info';
}

let currentLevel = detectInitialLevel();

export function getLogLevel() {
  return currentLevel;
}

export function setLogLevel(level) {
  if (!(level in LEVEL_RANK)) return;
  currentLevel = level;
  try {
    if (typeof globalThis.localStorage !== 'undefined') {
      globalThis.localStorage.setItem(STORAGE_KEY, level);
    }
  } catch {
    // Ignore storage write errors
  }
}

export function onLogEntry(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function getLogHistory() {
  return history;
}

export function clearLogHistory() {
  history.length = 0;
}

export function summarizeValue(val, depth = 0) {
  if (val === null || val === undefined) return val;
  if (typeof val === 'boolean' || typeof val === 'number') return val;
  if (typeof val === 'string') {
    return val.length > 160 ? `${val.slice(0, 120)}… (${val.length} chars)` : val;
  }
  if (val instanceof Uint8Array) {
    return `Uint8Array(${val.byteLength} bytes)`;
  }
  if (val instanceof ArrayBuffer) {
    return `ArrayBuffer(${val.byteLength} bytes)`;
  }
  if (val instanceof Error) {
    return {
      name: val.name,
      message: val.message,
      stack: val.stack,
    };
  }
  if (typeof val === 'object') {
    if (depth >= 2) {
      return Array.isArray(val) ? `Array(${val.length})` : '[Object]';
    }
    if (Array.isArray(val)) {
      if (val.length > 8) {
        return [
          ...val.slice(0, 6).map((v) => summarizeValue(v, depth + 1)),
          `…+${val.length - 6} more`,
        ];
      }
      return val.map((v) => summarizeValue(v, depth + 1));
    }
    const out = {};
    for (const [k, v] of Object.entries(val)) {
      out[k] = SECRET_KEY_RE.test(k) ? '[REDACTED]' : summarizeValue(v, depth + 1);
    }
    return out;
  }
  return String(val);
}

export function formatError(err) {
  if (err instanceof Error) {
    return {
      name: err.name || 'Error',
      message: err.message || String(err),
      stack: err.stack,
    };
  }
  return {
    name: 'Error',
    message: typeof err === 'string' ? err : String(err),
  };
}

function emit(level, scope, message, data) {
  const entry = {
    ts: new Date().toISOString(),
    level,
    scope,
    message,
    ...(data !== undefined ? { data: summarizeValue(data) } : {}),
  };

  history.push(entry);
  if (history.length > MAX_HISTORY) {
    history.splice(0, history.length - MAX_HISTORY);
  }

  for (const listener of listeners) {
    try {
      listener(entry);
    } catch {
      // Never let a listener break app execution
    }
  }

  if (LEVEL_RANK[level] < LEVEL_RANK[currentLevel]) return;

  const prefix = `[ecdc:${scope}]`;
  const fn =
    level === 'error'
      ? console.error
      : level === 'warn'
        ? console.warn
        : level === 'info'
          ? console.info
          : console.debug;

  if (entry.data !== undefined) {
    fn(prefix, message, entry.data);
  } else {
    fn(prefix, message);
  }
}

export function createLogger(scope) {
  return {
    debug: (message, data) => emit('debug', scope, message, data),
    info: (message, data) => emit('info', scope, message, data),
    warn: (message, data) => emit('warn', scope, message, data),
    error: (message, data) => emit('error', scope, message, data),
  };
}

export function buildDiagnosticsReport(context = {}) {
  const swState =
    typeof navigator !== 'undefined' && 'serviceWorker' in navigator
      ? navigator.serviceWorker.controller
        ? 'controlled'
        : 'registered-or-idle'
      : 'unsupported';

  const report = {
    app: 'entropy-codec-studio',
    generatedAt: new Date().toISOString(),
    url:
      typeof window !== 'undefined' ? window.location.origin + window.location.pathname : undefined,
    userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : undefined,
    online: typeof navigator !== 'undefined' ? navigator.onLine : undefined,
    serviceWorker: swState,
    logLevel: currentLevel,
    webAssembly: typeof WebAssembly !== 'undefined',
    context: summarizeValue(context),
    recentLogs: history.slice(-100),
  };
  return JSON.stringify(report, null, 2);
}

export function installGlobalErrorHandlers(scope = 'global') {
  const log = createLogger(scope);
  const onError = (event) => {
    log.error('Uncaught error', {
      message: event.message,
      filename: event.filename,
      lineno: event.lineno,
      colno: event.colno,
      error: event.error ? formatError(event.error) : undefined,
    });
  };
  const onRejection = (event) => {
    log.error('Unhandled promise rejection', formatError(event.reason));
  };
  globalThis.addEventListener?.('error', onError);
  globalThis.addEventListener?.('unhandledrejection', onRejection);
  return () => {
    globalThis.removeEventListener?.('error', onError);
    globalThis.removeEventListener?.('unhandledrejection', onRejection);
  };
}
