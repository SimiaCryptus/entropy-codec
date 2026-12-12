import { connectBackend } from './backend.js';
import { WasmBackend } from './wasm-bridge.js';
import {
  createLogger,
  getLogLevel,
  setLogLevel,
  buildDiagnosticsReport,
  installGlobalErrorHandlers,
} from './logger.js';

const log = createLogger('studio');
installGlobalErrorHandlers('global');

const PRESETS = {
  english:
    'The quick brown fox jumps over the lazy dog. Compressive mapping between prefix-free codes ' +
    'generalizes Huffman coding, n-gram Markov models, UTF-8 charsets, LLM tokenizers, and ' +
    'sort-preserving alphabetic trees. In information theory, Shannon entropy bounds the expected ' +
    'length of any prefix-free code. Higher-order Markov models capture local statistical structure ' +
    'and reduce conditional entropy. The quick brown fox jumps over the lazy dog again and again.',
  json:
    '{"event":"request","status":200,"method":"GET","path":"/api/v1/items","latency_ms":12}\n' +
    '{"event":"request","status":200,"method":"GET","path":"/api/v1/items","latency_ms":14}\n' +
    '{"event":"request","status":201,"method":"POST","path":"/api/v1/items","latency_ms":28}\n' +
    '{"event":"request","status":200,"method":"GET","path":"/api/v1/users","latency_ms":9}\n' +
    '{"event":"request","status":404,"method":"GET","path":"/api/v1/missing","latency_ms":4}\n',
  utf8:
    'Hello, world! こんにちは世界! Привет мир! 🦀🔥🚀 αβγδεζ ' +
    'Compressive UTF-8 prefix-free coding preserves Unicode scalar order: こんにちは, 世界, 漢字, 🦀!',
};

const textEnc = new TextEncoder();
const textDec = new TextDecoder();

let backend = null;
let activeCodec = null; // { handle, alphabet, order, strategy, sort_preserving, framing, ... }
let lastEncodedBytes = null;
let lastPlainLen = 0;
let lastHistogramContent = null;
let lastHistogramFormat = 'svg';
let lastGeneratedText = '';
let labModels = null; // { key, strategy, order, models: [{ code, name, handle }] }

const LAB_LANGUAGES = [
  {
    code: 'en',
    name: 'English',
    sample:
      'Software engineers debug performance bottlenecks by profiling memory allocations and verifying latency distributions.',
    corpus:
      'Information theory provides a rigorous mathematical framework for quantifying the statistical structure of natural language. When a code is constructed from an empirical n-gram Markov model, common character transitions receive short bit lengths while surprising transitions require longer sequences. Throughout modern computing, engineers rely on probabilistic language models for compression, indexing, search, and classification. Articles such as the, a, and an, prepositions like of, in, to, for, with, and on, and endings including -tion, -ing, -ment, -ness, and -ed shape everyday prose. Consonant clusters such as th, ch, sh, wh, and gh appear constantly, while vowel combinations like ea, ou, ai, and oo define the cadence of English paragraphs.',
  },
  {
    code: 'es',
    name: 'Spanish',
    sample:
      'Los ingenieros analizaron el rendimiento del sistema y comprobaron las respuestas del servidor bajo carga constante.',
    corpus:
      'La teoria de la informacion ofrece un marco matematico riguroso para medir la estructura estadistica del lenguaje natural. Cuando se construye un codigo a partir de un modelo de Markov de n-gramas, las transiciones frecuentes entre caracteres reciben longitudes cortas mientras que las secuencias poco habituales necesitan mas bits. En la informatica moderna, los ingenieros utilizan modelos probabilisticos para la compresion, la indexacion, la busqueda y la clasificacion automatica. Abundan articulos como el, la, los, las, un y una, preposiciones como de, en, por, para, con y sobre, y terminaciones como -cion, -mente, -ado, -ido, -ando y -iendo.',
  },
  {
    code: 'fr',
    name: 'French',
    sample:
      'Les ingenieurs ont analyse les performances du serveur et verifie la latence des requetes sous forte charge.',
    corpus:
      "La theorie de l'information fournit un cadre mathematique rigoureux pour quantifier la structure statistique des langues naturelles. Lorsqu'un code est construit a partir d'un modele de Markov a n-grammes, les transitions frequentes entre caracteres recoivent des longueurs courtes tandis que les sequences rares exigent davantage de bits. Dans l'informatique contemporaine, les ingenieurs s'appuient sur des modeles probabilistes pour la compression, l'indexation, la recherche et la classification. La prose francaise emploie constamment le, la, les, un, une, des, du, dans, pour, avec, sur, ainsi que les terminaisons -tion, -ment, -eur, -euse, -ique et -aient.",
  },
  {
    code: 'de',
    name: 'German',
    sample:
      'Die Ingenieure untersuchten die Leistungsengpaesse der Anwendung und prueften die Antwortzeiten unter realistischer Last.',
    corpus:
      'Die Informationstheorie liefert einen strengen mathematischen Rahmen zur Messung der statistischen Struktur natuerlicher Sprache. Wenn ein Code aus einem empirischen n-Gramm-Markov-Modell aufgebaut wird, erhalten haeufige Zeichenuebergaenge kurze Bitlaengen, waehrend seltene Kombinationen laengere Bitfolgen benoetigen. In der modernen Informatik nutzen Entwickler probabilistische Sprachmodelle fuer Kompression, Indexierung, Suche und automatische Klassifikation. In deutschen Texten treten Artikel wie der, die, das, ein, eine und den, Praepositionen wie von, mit, fuer, auf, aus, bei und ueber sowie Endungen wie -ung, -heit, -keit, -lich, -isch und Buchstabenfolgen wie sch, ch, ck, ei, ie, au, tz sehr haeufig auf.',
  },
  {
    code: 'it',
    name: 'Italian',
    sample:
      'Gli ingegneri hanno analizzato le prestazioni del sistema e verificato i tempi di risposta sotto carico elevato.',
    corpus:
      "La teoria dell'informazione fornisce un quadro matematico rigoroso per quantificare la struttura statistica del linguaggio naturale. Quando si costruisce un codice a partire da un modello di Markov a n-grammi, le transizioni frequenti tra caratteri ricevono lunghezze brevi mentre le sequenze rare richiedono piu bit. Nell'informatica moderna, gli ingegneri impiegano modelli probabilistici per la compressione, l'indicizzazione, la ricerca e la classificazione automatica. Nella prosa italiana ricorrono articoli come il, lo, la, gli, le, un e una, preposizioni come del, della, nel, nella, sul, con e per, terminazioni come -zione, -mente, -ato, -ito, -are e doppie consonanti come tt, ll, ss, nn, cc e pp.",
  },
  {
    code: 'pt',
    name: 'Portuguese',
    sample:
      'Os engenheiros analisaram o desempenho do servidor e verificaram os tempos de resposta durante picos de trafego.',
    corpus:
      'A teoria da informacao oferece um arcabouco matematico rigoroso para quantificar a estrutura estatistica da linguagem natural. Quando um codigo e construido a partir de um modelo de Markov de n-gramas, as transicoes mais frequentes entre caracteres recebem comprimentos curtos enquanto sequencias raras exigem mais bits. Na computacao moderna, engenheiros utilizam modelos probabilisticos para compressao, indexacao, busca e classificacao automatica. Na prosa em portugues aparecem artigos como o, a, os, as, um e uma, preposicoes como de, do, da, dos, das, em, no, na, para, por e com, alem de terminacoes como -cao, -mente, -ado, -ido, -ando, -endo e sequencias como nh, lh, ch, qu, ao e oe.',
  },
];

const $ = (id) => document.getElementById(id);

function toast(msg, isError = false) {
  const el = $('toast');
  el.textContent = msg;
  el.className = isError ? 'toast show error' : 'toast show';
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.remove('show'), 3200);
}

const SORTED_BASE64_ALPHABET =
  '-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz';

function toHex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join(' ');
}

function toSortedBase64(bytes) {
  let out = '';
  let i = 0;
  for (; i + 2 < bytes.length; i += 3) {
    const b0 = bytes[i];
    const b1 = bytes[i + 1];
    const b2 = bytes[i + 2];
    out += SORTED_BASE64_ALPHABET[b0 >> 2];
    out += SORTED_BASE64_ALPHABET[((b0 & 0x03) << 4) | (b1 >> 4)];
    out += SORTED_BASE64_ALPHABET[((b1 & 0x0f) << 2) | (b2 >> 6)];
    out += SORTED_BASE64_ALPHABET[b2 & 0x3f];
  }
  const rem = bytes.length - i;
  if (rem === 1) {
    const b0 = bytes[i];
    out += SORTED_BASE64_ALPHABET[b0 >> 2];
    out += SORTED_BASE64_ALPHABET[(b0 & 0x03) << 4];
  } else if (rem === 2) {
    const b0 = bytes[i];
    const b1 = bytes[i + 1];
    out += SORTED_BASE64_ALPHABET[b0 >> 2];
    out += SORTED_BASE64_ALPHABET[((b0 & 0x03) << 4) | (b1 >> 4)];
    out += SORTED_BASE64_ALPHABET[(b1 & 0x0f) << 2];
  }
  return out;
}

function renderEncodedDisplay() {
  if (!lastEncodedBytes) return;
  const fmt = $('encoded-format')?.value || 'hex';
  if (!lastEncodedBytes.length) {
    $('encoded-hex').textContent = '(empty)';
    return;
  }
  $('encoded-hex').textContent =
    fmt === 'sorted-base64' ? toSortedBase64(lastEncodedBytes) : toHex(lastEncodedBytes);
}

function renderMetrics(container, items) {
  container.innerHTML = items
    .map(
      ([label, value]) =>
        `<div class="metric"><div class="label">${label}</div><div class="value">${value}</div></div>`
    )
    .join('');
}

function updateCodecStatus(info) {
  activeCodec = info;
  $('btn-export-ecdc').disabled = !info;
  const bpeBtn = $('btn-export-bpe');
  if (bpeBtn) bpeBtn.hidden = !(info && info.has_bpe);
  if (!info) {
    $('codec-status').innerHTML =
      '<span>No active codec loaded yet. Train a model or import a <strong>.ecdc</strong> file.</span>';
    return;
  }
  const alphaLabel =
    info.alphabet === 'tokens'
      ? `LLM Byte-BPE (${info.bpe_vocab || 512})`
      : info.alphabet === 'words'
      ? `Words (${info.word_vocab || '?'} dict)`
      : info.alphabet;
  const stateLabel = info.neural
    ? `${info.neural.num_layers}L+${info.neural.attention_layers}A (${info.neural.param_count.toLocaleString()} params)`
    : `${info.num_states}`;
  $('codec-status').innerHTML =
    `<span>Active Codec <strong>#${info.handle}</strong></span>` +
    `<span>${info.neural ? 'Context' : 'Order'}: <strong>${info.order}</strong></span>` +
    `<span>Alphabet: <strong>${alphaLabel}</strong></span>` +
    `<span>Strategy: <strong>${info.strategy}</strong></span>` +
    (info.lz77
      ? `<span>LZ77: <strong>win=${info.lz77.window_size}, min=${info.lz77.min_match}</strong></span>`
      : '') +
    `<span>Sort-Preserving: <strong>${info.sort_preserving ? 'Yes' : 'No'}</strong></span>` +
    `<span>Framing: <strong>${info.framing}</strong></span>` +
    `<span>${info.neural ? 'Neural' : 'States'}: <strong>${stateLabel}</strong></span>`;

  const metrics = info.neural
    ? [
        [
          'Architecture',
          `${info.neural.num_layers} MLP + ${info.neural.attention_layers} Attn${
            info.neural.attention_layers ? ` (${info.neural.num_heads}h)` : ''
          }`,
        ],
        ['Context / Emb / Hid', `${info.neural.context_len} / ${info.neural.embed_dim} / ${info.neural.hidden_dim}`],
        ['Activation', info.neural.activation.toUpperCase()],
        ['Parameters', info.neural.param_count.toLocaleString()],
        ['Train Loss', `${info.neural.final_train_loss.toFixed(3)} bits/sym`],
        ['Sort-Preserving', info.sort_preserving ? 'Yes' : 'No'],
        ['.ecdc Size', `${info.serialized_bytes.toLocaleString()} B`],
        ['Runtime Memory', `${info.memory_bytes.toLocaleString()} B`],
      ]
    : [
        ['States', info.num_states],
        ['Markov Order', info.order],
        ['Max Code Len', `${info.max_code_len} bits`],
        ['Sort-Preserving', info.sort_preserving ? 'Yes' : 'No'],
        ['.ecdc Size', `${info.serialized_bytes.toLocaleString()} B`],
        ['Runtime Memory', `${info.memory_bytes.toLocaleString()} B`],
      ];
  if (info.alphabet === 'tokens' && info.bpe_vocab) {
    metrics.splice(2, 0, ['BPE Vocab', `${info.bpe_vocab} tokens`]);
  }
  if (info.alphabet === 'words' && info.word_vocab) {
    metrics.splice(2, 0, ['Word Dictionary', `${info.word_vocab.toLocaleString()} words`]);
  }
  if (info.lz77) {
    metrics.push([
      'LZ77 Window',
      `${info.lz77.window_size.toLocaleString()} (min ${info.lz77.min_match}, max ${info.lz77.max_match}, ${info.lz77.lazy_match ? 'lazy' : 'greedy'})`,
    ]);
  }
  renderMetrics($('inspect-metrics'), metrics);
}

const WORKBENCH_TABS = new Set(['train', 'codec', 'analyze', 'sort', 'bench', 'generate', 'classify', 'archive']);

function setAppMode(mode, { updateHash = true } = {}) {
  const isWorkbench = mode === 'workbench';
  const selector = $('mode-selector');
  const workbench = $('workbench-view');
  const wbActions = $('workbench-header-actions');
  if (selector) selector.hidden = isWorkbench;
  if (workbench) workbench.hidden = !isWorkbench;
  if (wbActions) wbActions.hidden = !isWorkbench;

  $('nav-home')?.classList.toggle('active', !isWorkbench);
  $('nav-workbench')?.classList.toggle('active', isWorkbench);

  if (updateHash) {
    const desiredHash = isWorkbench ? '#workbench' : '';
    if (window.location.hash !== desiredHash) {
      const nextUrl = window.location.pathname + window.location.search + desiredHash;
      history.pushState({ mode }, '', nextUrl);
    }
  }
}

function resolveInitialMode() {
  const params = new URLSearchParams(window.location.search);
  if (params.get('codec') || params.get('mode') === 'workbench') return 'workbench';
  const h = (window.location.hash || '').replace(/^#/, '').toLowerCase();
  if (h === 'workbench' || WORKBENCH_TABS.has(h)) return 'workbench';
  return 'home';
}

function setupModeNav() {
  $('nav-home')?.addEventListener('click', () => setAppMode('home'));
  $('nav-workbench')?.addEventListener('click', () => setAppMode('workbench'));
  $('card-workbench')?.addEventListener('click', () => setAppMode('workbench'));
  $('brand-home-link')?.addEventListener('click', (e) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
    e.preventDefault();
    setAppMode('home');
  });

  const syncFromLocation = () => {
    const mode = resolveInitialMode();
    setAppMode(mode, { updateHash: false });
    const h = (window.location.hash || '').replace(/^#/, '').toLowerCase();
    if (WORKBENCH_TABS.has(h)) {
      const tabBtn = document.querySelector(`.tab-btn[data-tab="${h}"]`);
      if (tabBtn) tabBtn.click();
    }
  };
  window.addEventListener('hashchange', syncFromLocation);
  window.addEventListener('popstate', syncFromLocation);
  syncFromLocation();
}

function setupTabs() {
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.panel').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      $(`tab-${btn.dataset.tab}`).classList.add('active');
    });
  });
}

async function handleTrain() {
  if (!backend) return;
  const corpusText = $('train-corpus').value;
  if (!corpusText.length) {
    toast('Corpus cannot be empty', true);
    return;
  }
  const strategy = $('opt-strategy').value;
  const trainOpts = {
    order: Number($('opt-order').value),
    max_states: Number($('opt-max-states').value),
    alphabet: $('opt-alphabet').value,
    strategy,
    framing: $('opt-framing').value,
  };
  if (strategy === 'neural') {
    trainOpts.neural = {
      num_layers: Number($('opt-nn-layers').value),
      attention_layers: Number($('opt-nn-attention').value),
      num_heads: Number($('opt-nn-heads').value),
      context_len: Number($('opt-nn-context').value),
      embed_dim: Number($('opt-nn-embed').value),
      hidden_dim: Number($('opt-nn-hidden').value),
      activation: $('opt-nn-activation').value,
      epochs: Number($('opt-nn-epochs').value),
      learning_rate: Number($('opt-nn-lr').value),
      batch_size: Number($('opt-nn-batch').value),
      weight_decay: Number($('opt-nn-wd').value),
      seed: Number($('opt-nn-seed').value),
    };
  } else if ($('opt-lz77')?.value === 'on') {
    trainOpts.lz77 = {
      window_size: Number($('opt-lz77-window').value),
      min_match: Number($('opt-lz77-min-match').value),
      max_match: Number($('opt-lz77-max-match').value),
      max_chain: Number($('opt-lz77-max-chain').value),
      lazy_match: $('opt-lz77-lazy').value !== '0',
    };
  }
  const btn = $('btn-train');
  const prevText = btn.textContent;
  if (strategy === 'neural') {
    btn.disabled = true;
    btn.textContent = 'Training Neural Network…';
    await new Promise((r) => setTimeout(r, 20));
  }
  try {
    const t0 = performance.now();
    const info = await backend.train(textEnc.encode(corpusText), trainOpts);
    const ms = performance.now() - t0;
    updateCodecStatus(info);
    if (info.neural) {
      toast(
        `Trained neural codec #${info.handle} (${info.neural.param_count.toLocaleString()} params, loss ${info.neural.final_train_loss.toFixed(3)} b/sym) in ${ms.toFixed(0)} ms`
      );
    } else {
      toast(`Trained codec #${info.handle} (${info.num_states} states)`);
    }
  } catch (err) {
    toast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = prevText;
  }
}

async function handleEncode() {
  if (!activeCodec) return toast('Train or import a codec first', true);
  const text = $('codec-plaintext').value;
  const bytes = textEnc.encode(text);
  const useEos = activeCodec.framing === 'eos_delimited';
  try {
    const { bytes: enc, symbolCount, elapsedMs } = await backend.encode(activeCodec.handle, bytes, useEos);
    lastEncodedBytes = enc;
    lastPlainLen =
      symbolCount ?? (activeCodec.alphabet === 'utf8' ? Array.from(text).length : bytes.length);
    renderEncodedDisplay();
    const ratio = enc.length > 0 ? (bytes.length / enc.length).toFixed(2) : '—';
    const summary = [
      ['Input Size', `${bytes.length} B`],
      ['Encoded Size', `${enc.length} B`],
      ['Ratio', `${ratio}x`],
      ['Latency', `${elapsedMs.toFixed(3)} ms`],
    ];
    if (activeCodec.alphabet === 'tokens') {
      summary.splice(1, 0, ['BPE Tokens', `${lastPlainLen} tok`]);
    } else if (activeCodec.alphabet === 'words') {
      summary.splice(1, 0, ['Word Tokens', `${lastPlainLen} words`]);
    }
    renderMetrics($('encode-summary'), summary);
    await handleEncodeHistogram(true);
  } catch (err) {
    toast(err.message, true);
  }
}

async function handleEncodeHistogram(silent = false) {
  if (!activeCodec) {
    if (!silent) toast('Train or import a codec first', true);
    return;
  }
  const text = $('codec-plaintext').value;
  const bytes = textEnc.encode(text);
  const format = $('histogram-format').value;
  try {
    const { content, elapsedMs } = await backend.encodeHistogram(activeCodec.handle, bytes, format);
    lastHistogramContent = content;
    lastHistogramFormat = format;
    $('btn-copy-histogram').disabled = false;
    $('btn-download-histogram').disabled = false;

    const container = $('histogram-output');
    if (format === 'svg') {
      container.innerHTML = `<div class="histogram-svg">${content}</div>`;
    } else if (format === 'json') {
      const pre = document.createElement('pre');
      pre.className = 'histogram-pre';
      try {
        pre.textContent = JSON.stringify(JSON.parse(content), null, 2);
      } catch {
        pre.textContent = content;
      }
      container.innerHTML = '';
      container.appendChild(pre);
    } else {
      const pre = document.createElement('pre');
      pre.className = 'histogram-pre';
      pre.textContent = content;
      container.innerHTML = '';
      container.appendChild(pre);
    }

    if (!silent) {
      toast(`Generated ${format.toUpperCase()} histogram in ${elapsedMs.toFixed(3)} ms`);
    }
  } catch (err) {
    toast(err.message, true);
  }
}

async function handleDecode() {
  if (!activeCodec || !lastEncodedBytes) {
    return toast('Encode something first', true);
  }
  const useEos = activeCodec.framing === 'eos_delimited';
  try {
    const { bytes: dec, elapsedMs } = await backend.decode(
      activeCodec.handle,
      lastEncodedBytes,
      lastPlainLen,
      useEos
    );
    const text = textDec.decode(dec);
    $('decoded-output').textContent = text;
    toast(`Decoded ${dec.length} bytes in ${elapsedMs.toFixed(3)} ms`);
  } catch (err) {
    toast(err.message, true);
  }
}

async function handleAnalyze() {
  if (!activeCodec) return toast('Train or import a codec first', true);
  const text = $('analyze-input').value;
  try {
    const res = await backend.analyze(activeCodec.handle, textEnc.encode(text));
    renderMetrics($('analyze-metrics'), [
      ['Symbols', res.symbol_count],
      ['Bits / Symbol', res.bits_per_symbol.toFixed(3)],
      ['Empirical H0', `${res.empirical_h0.toFixed(3)} b`],
      [`Empirical H${activeCodec.order}`, `${res.empirical_h_order.toFixed(3)} b`],
      ['Redundancy', `${res.redundancy_bits >= 0 ? '+' : ''}${res.redundancy_bits.toFixed(3)} b`],
      ['Compression', `${res.compression_ratio.toFixed(2)}x`],
    ]);

    const hm = $('surprisal-heatmap');
    const maxB = Math.max(res.max_bits || 8, 8);
    hm.innerHTML = '';
    for (const e of res.surprisal) {
      const span = document.createElement('span');
      span.className = 'hm-tok';
      const t = Math.min(1, Math.max(0, e.b / maxB));
      // Cool teal (low bits) -> warm amber -> hot crimson (high surprisal)
      const hue = Math.round(175 * (1 - t));
      span.style.background = `hsla(${hue}, 82%, 45%, 0.28)`;
      span.style.borderBottom = `2px solid hsla(${hue}, 85%, 58%, 0.8)`;
      let ch = '';
      if (typeof e.t === 'string') {
        ch = e.t.replace(/\n/g, '↵').replace(/\r/g, '␍').replace(/\t/g, '⇥');
        if (!ch.length) ch = `[${e.s}]`;
      } else if (activeCodec.alphabet === 'utf8') {
        ch = String.fromCodePoint(e.s);
      } else {
        ch = e.s >= 32 && e.s < 127 ? String.fromCharCode(e.s) : `\\x${e.s.toString(16).padStart(2, '0')}`;
      }
      span.textContent = ch;
      span.title =
        typeof e.t === 'string'
          ? e.oov === true
            ? `idx=${e.i} [OOV escape] (${JSON.stringify(e.t)}) state=${e.st} cost=${e.b} bits`
            : `idx=${e.i} tok=${e.s} (${JSON.stringify(e.t)}) state=${e.st} cost=${e.b} bits`
          : `idx=${e.i} sym=${e.s} state=${e.st} cost=${e.b} bits`;
      hm.appendChild(span);
    }
  } catch (err) {
    toast(err.message, true);
  }
}

async function handleSortCheck() {
  if (!activeCodec) return toast('Train or import a codec first', true);
  try {
    const res = await backend.sortCheck(activeCodec.handle, $('sort-keys').value);
    const banner = $('sort-banner');
    if (res.preserved) {
      banner.innerHTML =
        `<div class="banner ok">PASS — Exact lexicographical order preserved across all ${res.items.length} keys.</div>`;
    } else {
      const hint = !res.sort_preserving_strategy
        ? ' (Switch strategy to Garsia-Wachs, Gilbert-Moore, Arithmetic, or Range for sort-preservation.)'
        : !res.eos_framing
        ? ' (Enable EOS-Delimited framing for variable-length prefix pairs.)'
        : '';
      banner.innerHTML =
        `<div class="banner fail">FAIL — Encoded byte order differs from original key order.${hint}</div>`;
    }

    const tbody = $('sort-table-body');
    tbody.innerHTML = res.items
      .map(
        (it) =>
          `<tr>` +
          `<td>${it.key.replace(/</g, '&lt;')}</td>` +
          `<td style="color:var(--accent)">${it.hex}</td>` +
          `<td style="color:var(--accent)">${it.sorted_base64 ?? ''}</td>` +
          `<td>${it.bytes}</td>` +
          `<td>${it.orig_rank}</td>` +
          `<td style="color:${it.orig_rank === it.enc_rank ? 'var(--green)' : 'var(--red)'}">${it.enc_rank}</td>` +
          `</tr>`
      )
      .join('');
  } catch (err) {
    toast(err.message, true);
  }
}

async function handleBench() {
  if (!activeCodec) return toast('Train or import a codec first', true);
  const corpusBytes = textEnc.encode($('train-corpus').value);
  const iters = Math.max(1, Number($('bench-iters').value) || 100);
  const useEos = activeCodec.framing === 'eos_delimited';
  try {
    const res = await backend.bench(activeCodec.handle, corpusBytes, iters, useEos);
    renderMetrics($('bench-metrics'), [
      ['Backend', backend.mode === 'native' ? 'Native Rust' : 'WASM'],
      ['Encode Speed', `${res.encode_mb_s.toFixed(2)} MB/s`],
      ['Decode Speed', `${res.decode_mb_s.toFixed(2)} MB/s`],
      ['Compression', `${res.ratio.toFixed(2)}x`],
      ['Raw -> Encoded', `${res.raw_bytes} -> ${res.encoded_bytes} B`],
    ]);
  } catch (err) {
    toast(err.message, true);
  }
}

async function boot() {
  setupTabs();
  setupModeNav();
  $('train-corpus').value = PRESETS.english;

  document.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.preset;
      $('train-corpus').value = PRESETS[key];
      if (key === 'utf8') $('opt-alphabet').value = 'utf8';
      else $('opt-alphabet').value = 'bytes';
    });
  });

  $('opt-alphabet').addEventListener('change', () => {
    if ($('opt-alphabet').value === 'words' && Number($('opt-order').value) > 1) {
      $('opt-order').value = '0';
    }
  });

  $('btn-train').addEventListener('click', handleTrain);
  $('btn-encode').addEventListener('click', handleEncode);
  $('encoded-format')?.addEventListener('change', renderEncodedDisplay);
  $('btn-encode-histogram').addEventListener('click', () => handleEncodeHistogram(false));
  $('histogram-format').addEventListener('change', () => {
    if (activeCodec && lastHistogramContent !== null) {
      handleEncodeHistogram(true);
    }
  });
  $('btn-copy-histogram').addEventListener('click', async () => {
    if (lastHistogramContent === null) return;
    try {
      await navigator.clipboard.writeText(lastHistogramContent);
      toast(`Copied ${lastHistogramFormat.toUpperCase()} histogram to clipboard`);
    } catch {
      toast('Clipboard copy failed', true);
    }
  });
  $('btn-download-histogram').addEventListener('click', () => {
    if (lastHistogramContent === null) return;
    const mime =
      lastHistogramFormat === 'svg'
        ? 'image/svg+xml;charset=utf-8'
        : lastHistogramFormat === 'json'
        ? 'application/json;charset=utf-8'
        : 'text/plain;charset=utf-8';
    const blob = new Blob([lastHistogramContent], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `bit-length-histogram.${lastHistogramFormat}`;
    a.click();
    URL.revokeObjectURL(url);
    toast(`Downloaded bit-length-histogram.${lastHistogramFormat}`);
  });
  $('btn-decode').addEventListener('click', handleDecode);
  $('btn-roundtrip').addEventListener('click', async () => {
    await handleEncode();
    await handleDecode();
  });
  $('btn-analyze').addEventListener('click', handleAnalyze);
  $('btn-sort-check').addEventListener('click', handleSortCheck);
  $('btn-bench').addEventListener('click', handleBench);

  async function handleGenerate() {
    if (!activeCodec || !backend) return toast('Train or import a codec first', true);
    const symbols = Math.max(1, Math.min(8192, Number($('gen-symbols').value) || 256));
    const seed = Math.max(0, Number($('gen-seed').value) || 0);
    const stopOnEos = $('gen-stop-eos').value === '1';
    const source = $('gen-source').value;
    let randomBytes = null;
    if (source === 'crypto' && globalThis.crypto?.getRandomValues) {
      randomBytes = new Uint8Array(Math.max(256, symbols * 4 + 128));
      globalThis.crypto.getRandomValues(randomBytes);
    }
    try {
      const res = await backend.generate(activeCodec.handle, {
        symbols,
        seed,
        stopOnEos,
        randomBytes,
      });
      lastGeneratedText = res.text || '';
      $('btn-copy-generated').disabled = !lastGeneratedText.length;
      $('gen-output').textContent = lastGeneratedText || '(empty)';
      const spacedHex = (res.hex_bits || '').replace(/(.{2})/g, '$1 ').trim();
      $('gen-hex').textContent = spacedHex || '—';
      const avgBits = res.symbols > 0 ? (res.bits_consumed / res.symbols).toFixed(2) : '—';
      renderMetrics($('gen-metrics'), [
        ['Symbols', res.symbols],
        ['Output Bytes', `${res.bytes} B`],
        ['Random Bits Used', `${res.bits_consumed} b`],
        ['Avg Bits / Sym', `${avgBits} b`],
        ['Hit EOS', res.hit_eos ? 'Yes' : 'No'],
        ['Latency', `${(res.elapsedMs ?? 0).toFixed(3)} ms`],
      ]);
    } catch (err) {
      toast(err.message, true);
    }
  }

  $('btn-generate').addEventListener('click', handleGenerate);
  $('btn-generate-random').addEventListener('click', () => {
    const nextSeed = Math.floor(Math.random() * 0xffffffff);
    $('gen-seed').value = String(nextSeed);
    $('gen-source').value = 'seed';
    handleGenerate();
  });
  $('btn-copy-generated').addEventListener('click', async () => {
    if (!lastGeneratedText) return;
    try {
      await navigator.clipboard.writeText(lastGeneratedText);
      toast('Copied generated output to clipboard');
    } catch {
      toast('Clipboard write failed', true);
    }
  });

  $('btn-load-corpus-file').addEventListener('click', () => $('corpus-file-input').click());
  $('corpus-file-input').addEventListener('change', async (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    $('train-corpus').value = await file.text();
    toast(`Loaded ${file.name} (${file.size} bytes)`);
  });

  $('btn-import-ecdc').addEventListener('click', () => $('import-ecdc-input').click());
  $('import-ecdc-input').addEventListener('change', async (ev) => {
    const file = ev.target.files?.[0];
    if (!file || !backend) return;
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const info = await backend.loadCodec(bytes);
      updateCodecStatus(info);
      toast(`Imported ${file.name} as codec #${info.handle}`);
    } catch (err) {
      toast(err.message, true);
    }
  });

  $('btn-export-ecdc').addEventListener('click', async () => {
    if (!activeCodec || !backend) return;
    try {
      const bytes = await backend.saveCodec(activeCodec.handle);
      const blob = new Blob([bytes], { type: 'application/octet-stream' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `codec-order${activeCodec.order}-${activeCodec.strategy}.ecdc`;
      a.click();
      URL.revokeObjectURL(url);
      toast(`Exported ${bytes.length} bytes (.ecdc)`);
    } catch (err) {
      toast(err.message, true);
    }
  });

  $('btn-export-bpe')?.addEventListener('click', async () => {
    if (!activeCodec || !activeCodec.has_bpe || !backend) return;
    try {
      const bytes = await backend.saveBpe(activeCodec.handle);
      const blob = new Blob([bytes], { type: 'text/plain;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `codec-order${activeCodec.order}-bpe${activeCodec.bpe_vocab || 512}.bpe.txt`;
      a.click();
      URL.revokeObjectURL(url);
      toast(`Exported ${bytes.length} bytes (.bpe.txt)`);
    } catch (err) {
      toast(err.message, true);
    }
  });

  // Language Classification Lab handlers
  async function ensureLabModels(forceRetrain = false) {
    const strategy = $('lab-strategy').value;
    const order = Number($('lab-order').value) || 0;
    const key = `${strategy}:${order}`;
    if (!forceRetrain && labModels && labModels.key === key) {
      return labModels;
    }
    $('lab-model-status').textContent = `Training 6 ${strategy} (k=${order}) language codecs…`;
    const t0 = performance.now();
    const models = [];
    for (const lang of LAB_LANGUAGES) {
      const info = await backend.train(textEnc.encode(lang.corpus), {
        order,
        max_states: 256,
        alphabet: 'bytes',
        strategy,
        framing: 'eos_delimited',
      });
      models.push({ code: lang.code, name: lang.name, handle: info.handle });
    }
    const elapsed = performance.now() - t0;
    labModels = { key, strategy, order, models };
    $('lab-model-status').textContent =
      `Ready: 6 ${strategy} codecs (k=${order}) trained in ${elapsed.toFixed(1)} ms`;
    return labModels;
  }

  async function handleLabClassify(forceRetrain = false) {
    const text = $('lab-input').value.trim();
    if (!text) return toast('Enter text to classify', true);
    try {
      const suite = await ensureLabModels(forceRetrain);
      const bytes = textEnc.encode(text);
      const t0 = performance.now();
      const scores = [];
      for (const m of suite.models) {
        const { content: jsonText } = await backend.encodeHistogram(m.handle, bytes, 'json');
        const hist = JSON.parse(jsonText);
        scores.push({
          code: m.code,
          name: m.name,
          handle: m.handle,
          mean_bits: hist.mean_bits,
          total_bits: hist.total_bits,
          total_tokens: hist.total_tokens,
        });
      }
      scores.sort((a, b) => a.mean_bits - b.mean_bits);
      const elapsedMs = performance.now() - t0;

      const winner = scores[0];
      const runnerUp = scores[1];
      const margin = runnerUp.mean_bits - winner.mean_bits;
      const maxMean = scores[scores.length - 1].mean_bits;
      const minMean = winner.mean_bits;

      $('lab-banner').innerHTML =
        `<div class="banner ok">Predicted: <strong>${winner.name} (${winner.code.toUpperCase()})</strong>` +
        ` — ${winner.mean_bits.toFixed(3)} bits/token (margin +${margin.toFixed(3)} b/tok over ${runnerUp.name})</div>`;

      renderMetrics($('lab-metrics'), [
        ['Predicted Language', `${winner.name} (${winner.code.toUpperCase()})`],
        ['Winning Mean', `${winner.mean_bits.toFixed(3)} b/tok`],
        ['Runner-Up Margin', `+${margin.toFixed(3)} b/tok`],
        ['Strategy / Order', `${suite.strategy} (k=${suite.order})`],
        ['6-Model Latency', `${elapsedMs.toFixed(2)} ms`],
      ]);

      $('lab-ranking-body').innerHTML = scores
        .map((s, idx) => {
          const delta = s.mean_bits - minMean;
          const pct = maxMean > minMean ? 25 + ((s.mean_bits - minMean) / (maxMean - minMean)) * 75 : 50;
          const barColor = idx === 0 ? 'var(--green)' : idx === 1 ? 'var(--accent)' : 'var(--amber)';
          return (
            `<tr>` +
            `<td>#${idx + 1}</td>` +
            `<td><strong>${s.name}</strong> <span style="color:var(--muted)">(${s.code})</span></td>` +
            `<td style="font-family:var(--mono);color:${idx === 0 ? 'var(--green)' : 'var(--text)'}">${s.mean_bits.toFixed(3)}</td>` +
            `<td style="font-family:var(--mono)">${s.total_bits}</td>` +
            `<td style="font-family:var(--mono);color:${idx === 0 ? 'var(--green)' : 'var(--muted)'}">${idx === 0 ? 'WINNER' : `+${delta.toFixed(3)}`}</td>` +
            `<td style="min-width:140px"><div style="height:8px;border-radius:4px;background:var(--surface-2);overflow:hidden"><div style="width:${pct.toFixed(1)}%;height:100%;background:${barColor}"></div></div></td>` +
            `</tr>`
          );
        })
        .join('');

      const [winSvg, runSvg] = await Promise.all([
        backend.encodeHistogram(winner.handle, bytes, 'svg'),
        backend.encodeHistogram(runnerUp.handle, bytes, 'svg'),
      ]);
      $('lab-hist-winner-title').textContent = `Winner: ${winner.name} (${winner.mean_bits.toFixed(3)} b/tok)`;
      $('lab-hist-winner').innerHTML = winSvg.content;
      $('lab-hist-runnerup-title').textContent = `Runner-Up: ${runnerUp.name} (${runnerUp.mean_bits.toFixed(3)} b/tok)`;
      $('lab-hist-runnerup').innerHTML = runSvg.content;
      toast(`Classified as ${winner.name} (+${margin.toFixed(3)} b/tok margin) in ${elapsedMs.toFixed(1)} ms`);
    } catch (err) {
      toast(err.message, true);
    }
  }

  document.querySelectorAll('[data-lab-sample]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const code = btn.dataset.labSample;
      const entry = LAB_LANGUAGES.find((l) => l.code === code);
      if (entry) $('lab-input').value = entry.sample;
    });
  });
  const syncNeuralPanel = () => {
    const isNeural = $('opt-strategy').value === 'neural';
    const panel = $('neural-config-panel');
    if (panel) panel.hidden = !isNeural;
    const orderInput = $('opt-order');
    const statesInput = $('opt-max-states');
    if (orderInput) orderInput.disabled = isNeural;
    if (statesInput) statesInput.disabled = isNeural;
    const attnSel = $('opt-nn-attention');
    const headsSel = $('opt-nn-heads');
    if (attnSel && headsSel) {
      headsSel.disabled = attnSel.value === '0';
    }
    const lzSel = $('opt-lz77');
    const lzPanel = $('lz77-config-panel');
    if (lzSel) {
      lzSel.disabled = isNeural;
      if (lzPanel) lzPanel.hidden = isNeural || lzSel.value !== 'on';
    }
  };
  $('opt-strategy').addEventListener('change', syncNeuralPanel);
  const nnAttnSel = $('opt-nn-attention');
  if (nnAttnSel) nnAttnSel.addEventListener('change', syncNeuralPanel);
  const lz77Sel = $('opt-lz77');
  if (lz77Sel) lz77Sel.addEventListener('change', syncNeuralPanel);
  syncNeuralPanel();

  const LZ77_PRESETS = {
    small: { window: 4096, min: 4, max: 128, chain: 16, lazy: '1' },
    default: { window: 32768, min: 4, max: 258, chain: 32, lazy: '1' },
    fast: { window: 16384, min: 4, max: 258, chain: 8, lazy: '0' },
    max: { window: 65536, min: 3, max: 512, chain: 64, lazy: '1' },
  };
  document.querySelectorAll('[data-lz77-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = LZ77_PRESETS[btn.dataset.lz77Preset];
      if (!p) return;
      $('opt-lz77').value = 'on';
      $('opt-lz77-window').value = String(p.window);
      $('opt-lz77-min-match').value = String(p.min);
      $('opt-lz77-max-match').value = String(p.max);
      $('opt-lz77-max-chain').value = String(p.chain);
      $('opt-lz77-lazy').value = p.lazy;
      syncNeuralPanel();
      toast(`Applied LZ77 preset: ${btn.textContent}`);
    });
  });

  const NN_PRESETS = {
    'tiny-mlp': { layers: 1, attn: 0, heads: 1, ctx: 4, emb: 8, hid: 24, act: 'relu', lr: 0.015, epochs: 6, batch: 32 },
    'fast-mlp': { layers: 2, attn: 0, heads: 1, ctx: 6, emb: 12, hid: 32, act: 'gelu', lr: 0.012, epochs: 6, batch: 32 },
    'small-attention': { layers: 2, attn: 1, heads: 2, ctx: 6, emb: 16, hid: 48, act: 'gelu', lr: 0.01, epochs: 6, batch: 32 },
    'deep-attention': { layers: 3, attn: 1, heads: 4, ctx: 8, emb: 24, hid: 64, act: 'silu', lr: 0.008, epochs: 8, batch: 32 },
  };
  document.querySelectorAll('[data-nn-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = NN_PRESETS[btn.dataset.nnPreset];
      if (!p) return;
      $('opt-nn-layers').value = String(p.layers);
      $('opt-nn-attention').value = String(p.attn);
      $('opt-nn-heads').value = String(p.heads);
      $('opt-nn-context').value = String(p.ctx);
      $('opt-nn-embed').value = String(p.emb);
      $('opt-nn-hidden').value = String(p.hid);
      $('opt-nn-activation').value = p.act;
      $('opt-nn-lr').value = String(p.lr);
      $('opt-nn-epochs').value = String(p.epochs);
      $('opt-nn-batch').value = String(p.batch);
      syncNeuralPanel();
      toast(`Applied neural preset: ${btn.textContent}`);
    });
  });

  $('btn-lab-classify').addEventListener('click', () => handleLabClassify(false));
  $('btn-lab-retrain').addEventListener('click', () => handleLabClassify(true));

  // Tab 8: Archive (.ecar)
  initEcarTab();
  initMultiCodecTab();
  $('lab-strategy').addEventListener('change', () => {
    if (labModels) handleLabClassify(false);
  });
  $('lab-order').addEventListener('change', () => {
    if (labModels) handleLabClassify(false);
  });

  let libraryCodecs = [];

  async function loadCodecFromUrl(url, label, sample, bpeUrl = null) {
    if (!backend) return false;
    const fetches = [fetch(url)];
    if (bpeUrl) fetches.push(fetch(bpeUrl));
    const [res, bpeRes] = await Promise.all(fetches);
    if (!res.ok) throw new Error(`Failed to fetch codec (${res.status}): ${url}`);
    const bytes = new Uint8Array(await res.arrayBuffer());
    let bpeBytes = null;
    if (bpeRes) {
      if (!bpeRes.ok) throw new Error(`Failed to fetch BPE merges (${bpeRes.status}): ${bpeUrl}`);
      bpeBytes = new Uint8Array(await bpeRes.arrayBuffer());
    }
    const info = await backend.loadCodec(bytes, bpeBytes);
    updateCodecStatus(info);
    if (sample) {
      $('codec-plaintext').value = sample;
      $('analyze-input').value = sample;
    }
    toast(`Loaded ${label || url} (#${info.handle}, ${info.num_states} states)`);
    return true;
  }

  async function initPrebuiltLibrary() {
    const sel = $('prebuilt-codec-select');
    if (!sel) return;
    try {
      const res = await fetch('./library/catalog.json');
      if (!res.ok) return;
      const catalog = await res.json();
      if (!Array.isArray(catalog.codecs) || !catalog.codecs.length) return;
      libraryCodecs = catalog.codecs.filter(
        (c) =>
          !c.encoding ||
          c.encoding === 'bytes' ||
          c.encoding === 'utf8' ||
          c.encoding === 'bpe-tokens' ||
          c.encoding === 'words'
      );
      const groups = [
        ['neural', 'Neural Network Models'],
        ['human-language', 'Human Languages'],
        ['computer-language', 'Computer Languages'],
        ['structured-data', 'Structured Data & Docs'],
        ['domain-specific', 'Domain-Specific'],
      ];
      const codecRelUrl = (c) => `library/${c.codec.rel_path || `${c.id}/${c.codec.file}`}`;
      const bpeRelUrl = (c) =>
        c.tokenizer?.merges_rel_path ? `library/${c.tokenizer.merges_rel_path}` : null;
      const groupedHtml = groups
        .map(([cat, label]) => {
          const items = libraryCodecs.filter((c) => (c.category || 'general') === cat);
          if (!items.length) return '';
          const opts = items
            .map((c) => {
              const depthTag = c.depth ? ` · n=${c.depth}` : '';
              return `<option value="${codecRelUrl(c)}">${c.name}${depthTag} (${c.efficacy.compression_ratio.toFixed(2)}x)</option>`;
            })
            .join('');
          return `<optgroup label="${label}">${opts}</optgroup>`;
        })
        .join('');
      sel.innerHTML = '<option value="">Prebuilt Codecs…</option>' + groupedHtml;
      sel.hidden = false;
      sel.addEventListener('change', async () => {
        const relUrl = sel.value;
        if (!relUrl) return;
        const entry = libraryCodecs.find((c) => codecRelUrl(c) === relUrl);
        try {
          const label = entry ? `${entry.name}${entry.depth ? ` (n=${entry.depth})` : ''}` : relUrl;
          const bpeRel = entry ? bpeRelUrl(entry) : null;
          await loadCodecFromUrl(`./${relUrl}`, label, entry?.sample, bpeRel ? `./${bpeRel}` : null);
        } catch (err) {
          toast(err.message, true);
        }
      });
    } catch {
      // Optional static library not present on this host.
    }
  }

  const badge = $('backend-badge');
  try {
    backend = await connectBackend();
    const health = await backend.health();
    const libraryPromise = initPrebuiltLibrary();
    if (backend.mode === 'native') {
      badge.className = 'badge native';
      badge.textContent = '⚡ Native Server';
    } else {
      badge.className = 'badge wasm';
      badge.textContent = '🕸️ WebAssembly';
    }
    log.info('Backend connected', { mode: backend.mode, version: health?.version });
    registerServiceWorker(backend.mode);

    await libraryPromise;
    const urlParams = new URLSearchParams(window.location.search);
    const requestedCodec = urlParams.get('codec');
    const requestedBpe = urlParams.get('bpe');
    if (requestedCodec && !/^[a-z]+:/i.test(requestedCodec) && !requestedCodec.startsWith('//')) {
      const normalized = requestedCodec.replace(/^\.?\//, '');
      const entry = libraryCodecs.find(
        (c) => `library/${c.codec.rel_path || `${c.id}/${c.codec.file}`}` === normalized
      );
      let bpeUrl = null;
      if (requestedBpe && !/^[a-z]+:/i.test(requestedBpe) && !requestedBpe.startsWith('//')) {
        bpeUrl = `./${requestedBpe.replace(/^\.?\//, '')}`;
      } else if (entry?.tokenizer?.merges_rel_path) {
        bpeUrl = `./library/${entry.tokenizer.merges_rel_path}`;
      }
      try {
        const label = entry ? `${entry.name}${entry.depth ? ` (n=${entry.depth})` : ''}` : normalized;
        await loadCodecFromUrl(`./${normalized}`, label, entry?.sample, bpeUrl);
        const sel = $('prebuilt-codec-select');
        if (sel && entry) sel.value = normalized;
      } catch (err) {
        toast(err.message, true);
        await handleTrain();
      }
    } else if (backend.mode === 'native' && health.preloaded_codec) {
      updateCodecStatus(health.preloaded_codec);
    } else {
      await handleTrain();
    }
  } catch (err) {
    badge.className = 'badge err';
    badge.textContent = 'Backend Unavailable';
    log.error('Backend initialization failed', err);
    toast(err.message, true);
  }
}

let ecarWasmInstance = null;
let ecarQueuedEntries = []; // [{ name, data: Uint8Array, exec: false }]
let ecarLoadedArchive = null; // { bytes: Uint8Array, info }

async function getEcarWasm() {
  if (backend && backend.mode === 'wasm' && typeof backend.ecarPack === 'function') {
    return backend;
  }
  if (!ecarWasmInstance) {
    ecarWasmInstance = await WasmBackend.init('./ecdc.wasm');
  }
  return ecarWasmInstance;
}

function fmtBytes(n) {
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)} MB`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} KB`;
  return `${n} B`;
}

function renderEcarEntriesTable(archiveBytes, info) {
  const tbody = $('ecar-entries-body');
  const entries = info.entries || [];
  const totalPayload = entries.reduce((s, e) => s + e.data_len, 0);
  const totalRawNames = entries.reduce((s, e) => s + e.name.length, 0);
  const totalEncNames = entries.reduce((s, e) => s + e.enc_name_len, 0);
  const overhead = archiveBytes.length - totalPayload;
  const equivTar = totalPayload + entries.length * 768;
  const saved = Math.max(0, equivTar - archiveBytes.length);

  $('ecar-open-metrics').innerHTML =
    `<div class="metric"><div class="label">Files</div><div class="val">${entries.length.toLocaleString()}</div></div>` +
    `<div class="metric"><div class="label">Archive Size</div><div class="val">${fmtBytes(archiveBytes.length)}</div></div>` +
    `<div class="metric"><div class="label">Name Codec</div><div class="val">${fmtBytes(info.name_codec_len)}</div></div>` +
    `<div class="metric"><div class="label">Name Ratio</div><div class="val">${totalEncNames > 0 ? (totalRawNames / totalEncNames).toFixed(2) : '1.00'}&times;</div></div>` +
    `<div class="metric"><div class="label">Overhead / File</div><div class="val">${entries.length ? (overhead / entries.length).toFixed(1) : '0'} B</div></div>` +
    `<div class="metric"><div class="label">Est. Saved vs tar</div><div class="val">${fmtBytes(saved)}</div></div>`;

  const slice = entries.slice(0, 500);
  tbody.innerHTML = slice
    .map(
      (e, idx) =>
        `<tr>` +
        `<td><code>${escapeHtml(e.name)}</code></td>` +
        `<td><code>${e.exec ? '-rwxr-xr-x' : '-rw-r--r--'}</code></td>` +
        `<td>${e.enc_name_len} B <span style="color:var(--muted)">(${e.name.length} B raw)</span></td>` +
        `<td>${fmtBytes(e.data_len)}</td>` +
        `<td><button class="btn" data-ecar-dl="${idx}" style="padding:3px 9px;font-size:0.78rem">Extract</button></td>` +
        `</tr>`
    )
    .join('');

  if (entries.length > slice.length) {
    tbody.innerHTML += `<tr><td colspan="5" style="color:var(--muted)">Showing first ${slice.length} of ${entries.length.toLocaleString()} entries.</td></tr>`;
  }

  tbody.querySelectorAll('[data-ecar-dl]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const e = entries[Number(btn.dataset.ecarDl)];
      if (!e || !ecarLoadedArchive) return;
      const chunk = ecarLoadedArchive.bytes.subarray(e.data_offset, e.data_offset + e.data_len);
      const blob = new Blob([chunk], { type: 'application/octet-stream' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = e.name.split('/').pop() || 'file';
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1500);
    });
  });
}

function initEcarTab() {
  const addFilesInput = $('ecar-pack-files');
  const addFolderInput = $('ecar-pack-folder');
  const openInput = $('ecar-open-input');
  if (!addFilesInput) return;

  async function queueFileList(fileList) {
    for (const file of Array.from(fileList || [])) {
      const name = (file.webkitRelativePath || file.name).replace(/^\/+/, '');
      const data = new Uint8Array(await file.arrayBuffer());
      ecarQueuedEntries.push({ name, data, exec: false });
    }
    const total = ecarQueuedEntries.reduce((s, e) => s + e.data.length, 0);
    $('ecar-pack-status').textContent =
      ecarQueuedEntries.length > 0
        ? `${ecarQueuedEntries.length.toLocaleString()} files queued (${fmtBytes(total)} payload).`
        : 'No files queued yet.';
    $('btn-ecar-pack').disabled = ecarQueuedEntries.length === 0;
  }

  $('btn-ecar-add-files').addEventListener('click', () => addFilesInput.click());
  $('btn-ecar-add-folder').addEventListener('click', () => addFolderInput.click());
  addFilesInput.addEventListener('change', async (e) => {
    await queueFileList(e.target.files);
    e.target.value = '';
  });
  addFolderInput.addEventListener('change', async (e) => {
    await queueFileList(e.target.files);
    e.target.value = '';
  });

  $('btn-ecar-clear').addEventListener('click', () => {
    ecarQueuedEntries = [];
    $('ecar-pack-status').textContent = 'No files queued yet.';
    $('ecar-pack-metrics').innerHTML = '';
    $('btn-ecar-pack').disabled = true;
  });

  $('btn-ecar-pack').addEventListener('click', async () => {
    if (!ecarQueuedEntries.length) return;
    try {
      const wasm = await getEcarWasm();
      const order = Number($('ecar-order').value) || 2;
      const maxStates = Number($('ecar-max-states').value) || 256;
      const strategy = $('ecar-strategy').value || 'huffman';
      const outName = ($('ecar-out-name').value || 'archive.ecar').trim();

      const t0 = performance.now();
      const archiveBytes = wasm.ecarPack(ecarQueuedEntries, { order, maxStates, strategy });
      const ms = performance.now() - t0;
      const info = wasm.ecarList(archiveBytes);
      ecarLoadedArchive = { bytes: archiveBytes, info };

      const totalPayload = ecarQueuedEntries.reduce((s, e) => s + e.data.length, 0);
      const equivTar = totalPayload + ecarQueuedEntries.length * 768;
      $('ecar-pack-metrics').innerHTML =
        `<div class="metric"><div class="label">Packed Size</div><div class="val">${fmtBytes(archiveBytes.length)}</div></div>` +
        `<div class="metric"><div class="label">Est. tar Size</div><div class="val">${fmtBytes(equivTar)}</div></div>` +
        `<div class="metric"><div class="label">Name Codec</div><div class="val">${fmtBytes(info.name_codec_len)}</div></div>` +
        `<div class="metric"><div class="label">Pack Time</div><div class="val">${ms.toFixed(1)} ms</div></div>`;

      $('ecar-open-status').textContent = `Packed ${outName} (${fmtBytes(archiveBytes.length)})`;
      renderEcarEntriesTable(archiveBytes, info);

      const blob = new Blob([archiveBytes], { type: 'application/octet-stream' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = outName.endsWith('.ecar') ? outName : `${outName}.ecar`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
      toast(`Packed ${ecarQueuedEntries.length} files into ${outName}`);
    } catch (err) {
      toast(err.message, true);
    }
  });

  $('btn-ecar-open').addEventListener('click', () => openInput.click());
  openInput.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const wasm = await getEcarWasm();
      const bytes = new Uint8Array(await file.arrayBuffer());
      const info = wasm.ecarList(bytes);
      ecarLoadedArchive = { bytes, info };
      $('ecar-open-status').textContent = `${file.name} (${fmtBytes(bytes.length)})`;
      renderEcarEntriesTable(bytes, info);
      toast(`Loaded ${file.name} (${info.entries.length.toLocaleString()} entries)`);
    } catch (err) {
      toast(err.message, true);
    }
  });
}

// ---------------------------------------------------------------------------
// Tab 9: Multi-Codec Lab (PCA + Joint Optimizer + Orthogonal LZ77 + Masked EM)
// ---------------------------------------------------------------------------
function initMultiCodecTab() {
  const bankFilesInput = $('mc-bank-files');
  if (!bankFilesInput) return;

  let mcBank = []; // [{ name, handle }]
  let mcResultHandle = null;

  function updateBankUi() {
    const hasBank = mcBank.length >= 2;
    $('mc-bank-status').textContent = mcBank.length
      ? `${mcBank.length} codecs loaded: ${mcBank.map((c) => c.name).join(', ')}`
      : 'No candidate codecs loaded yet.';
    $('btn-mc-pca').disabled = mcBank.length < 1;
    $('btn-mc-optimize').disabled = !hasBank;
    $('btn-mc-em').disabled = !hasBank;
    $('btn-mc-download').disabled = mcResultHandle == null;
  }

  function renderStatsAndPca(stats, pca) {
    if (stats && Array.isArray(stats.codecs)) {
      const sorted = [...stats.codecs].sort((a, b) => a.total_bits - b.total_bits);
      $('mc-stats-body').innerHTML = sorted
        .map((c) => {
          const name = mcBank[c.index]?.name || `codec_${c.index}`;
          return (
            `<tr>` +
            `<td>${escapeHtml(name)}</td>` +
            `<td>${c.total_bits.toFixed(1)}</td>` +
            `<td>${c.bits_per_byte.toFixed(3)}</td>` +
            `<td>${(c.oracle_share * 100).toFixed(1)}%</td>` +
            `<td>${c.unique_win_bits.toFixed(1)}</td>` +
            `</tr>`
          );
        })
        .join('');
    }
    if (pca && Array.isArray(pca.explained_variance_ratio)) {
      $('mc-pca-summary').textContent =
        `Preprocess: ${pca.preprocess} | Window: ${pca.window_size} | ` +
        `Samples: ${pca.num_samples} | Effective Dim (95% var): ${pca.effective_dim_95}`;
      $('mc-pca-bars').innerHTML = pca.explained_variance_ratio
        .slice(0, 6)
        .map((r, idx) => {
          const pct = (r * 100).toFixed(1);
          const cum = ((pca.cumulative_variance[idx] || 0) * 100).toFixed(1);
          return (
            `<div style="margin-bottom:6px;font-size:0.82rem">` +
            `<div style="display:flex;justify-content:space-between"><span>PC${idx + 1}</span><span>${pct}% (cum ${cum}%)</span></div>` +
            `<div style="height:8px;background:var(--border);border-radius:4px;overflow:hidden">` +
            `<div style="height:100%;width:${Math.min(100, r * 100).toFixed(1)}%;background:var(--accent)"></div>` +
            `</div></div>`
          );
        })
        .join('');
    }
  }

  $('btn-mc-demo').addEventListener('click', async () => {
    try {
      const wasm = await getEcarWasm();
      const enc = new TextEncoder();
      const prose = 'The quick brown fox jumps over the lazy dog in the quiet sunlit meadow. '.repeat(24);
      const json = '{"service":"edge","region":"us-east-1","status":200,"ok":true}\n'.repeat(24);
      const code = 'pub fn decode_segment(buf: &[u8]) -> Result<usize, Error> { Ok(buf.len()) }\n'.repeat(24);

      const hProse = await wasm.train(enc.encode(prose), { order: 2, max_states: 256, alphabet: 'bytes', strategy: 'range', framing: 'eos_delimited' });
      const hJson = await wasm.train(enc.encode(json), { order: 2, max_states: 256, alphabet: 'bytes', strategy: 'range', framing: 'eos_delimited' });
      const hCode = await wasm.train(enc.encode(code), { order: 2, max_states: 256, alphabet: 'bytes', strategy: 'range', framing: 'eos_delimited' });

      mcBank = [
        { name: 'prose-o2-range', handle: hProse.handle },
        { name: 'json-o2-range', handle: hJson.handle },
        { name: 'code-o2-range', handle: hCode.handle },
      ];
      mcResultHandle = null;
      const mixed = (prose.slice(0, 160) + json.slice(0, 160) + code.slice(0, 160)).repeat(3);
      $('mc-input').value = mixed;
      updateBankUi();
      toast('Trained 3-regime demo bank (prose, json, code)');
    } catch (err) {
      toast(err.message, true);
    }
  });

  $('btn-mc-load').addEventListener('click', () => bankFilesInput.click());
  bankFilesInput.addEventListener('change', async (e) => {
    try {
      const wasm = await getEcarWasm();
      for (const f of Array.from(e.target.files || [])) {
        const bytes = new Uint8Array(await f.arrayBuffer());
        const info = await wasm.loadCodec(bytes);
        mcBank.push({ name: f.name, handle: info.handle });
      }
      e.target.value = '';
      updateBankUi();
      toast(`Loaded ${mcBank.length} candidate codecs`);
    } catch (err) {
      toast(err.message, true);
    }
  });

  $('btn-mc-clear').addEventListener('click', () => {
    mcBank = [];
    mcResultHandle = null;
    $('mc-metrics').innerHTML = '';
    $('mc-stats-body').innerHTML =
      '<tr><td colspan="5" style="color:var(--muted)">Run Bank PCA or Optimize Interleaving to view per-codec stats.</td></tr>';
    $('mc-pca-summary').textContent = 'Run Bank PCA or Optimize Interleaving to inspect explained variance.';
    $('mc-pca-bars').innerHTML = '';
    updateBankUi();
  });

  $('btn-mc-pca').addEventListener('click', async () => {
    try {
      const wasm = await getEcarWasm();
      const inputBytes = new TextEncoder().encode($('mc-input').value || '');
      if (!inputBytes.length) return toast('Enter mixed-regime input text first', true);
      const res = await wasm.bankAnalyze(
        mcBank.map((c) => c.handle),
        inputBytes,
        {
          pcaPreprocess: $('mc-pca-prep').value,
          pcaWindow: Number($('mc-pca-win').value) || 16,
        }
      );
      renderStatsAndPca(res.stats, res.pca);
      $('mc-metrics').innerHTML =
        `<div class="metric"><div class="label">Input</div><div class="val">${fmtBytes(inputBytes.length)}</div></div>` +
        `<div class="metric"><div class="label">Oracle Bits</div><div class="val">${res.stats.oracle_total_bits.toFixed(1)}</div></div>` +
        `<div class="metric"><div class="label">PCA Eff. Dim (95%)</div><div class="val">${res.pca.effective_dim_95}</div></div>`;
      toast('Bank PCA complete');
    } catch (err) {
      toast(err.message, true);
    }
  });

  $('btn-mc-optimize').addEventListener('click', async () => {
    try {
      const wasm = await getEcarWasm();
      const inputBytes = new TextEncoder().encode($('mc-input').value || '');
      if (!inputBytes.length) return toast('Enter mixed-regime input text first', true);
      const t0 = performance.now();
      const res = await wasm.interleaveOptimize(
        mcBank.map((c) => c.handle),
        inputBytes,
        {
          maxK: Number($('mc-max-k').value) || 3,
          lz77: $('mc-lz77').checked,
        }
      );
      const ms = performance.now() - t0;
      mcResultHandle = res.winner === 'interleaved' ? res.handle : null;
      updateBankUi();
      renderStatsAndPca(res.stats, res.pca);

      const chosenNames = (res.codec_indices || []).map((i) => mcBank[i]?.name || `#${i}`).join(' → ');
      $('mc-metrics').innerHTML =
        `<div class="metric"><div class="label">Winner</div><div class="val">${res.winner}${res.lz77 ? ' + LZ77' : ''}</div></div>` +
        `<div class="metric"><div class="label">Best Single</div><div class="val">${fmtBytes(res.best_single_bytes)}</div></div>` +
        `<div class="metric"><div class="label">Optimized</div><div class="val">${fmtBytes(res.encoded_bytes)}</div></div>` +
        `<div class="metric"><div class="label">Saved</div><div class="val">${res.net_savings_bytes} B</div></div>` +
        `<div class="metric"><div class="label">Mixture (.ecmc)</div><div class="val">${res.mixture_bytes != null ? fmtBytes(res.mixture_bytes) : '—'}</div></div>` +
        `<div class="metric"><div class="label">Time</div><div class="val">${ms.toFixed(1)} ms</div></div>`;
      toast(`Optimal scheme: ${chosenNames} (${res.encoded_bytes} B)`);
    } catch (err) {
      toast(err.message, true);
    }
  });

  $('btn-mc-em').addEventListener('click', async () => {
    try {
      const wasm = await getEcarWasm();
      const trainBytes = new TextEncoder().encode($('mc-input').value || '');
      if (!trainBytes.length) return toast('Enter training text first', true);
      const t0 = performance.now();
      const res = await wasm.emTrain(
        mcBank.map((c) => c.handle),
        trainBytes,
        {
          order: 2,
          maxStates: 256,
          strategy: 'range',
          mode: $('mc-em-mode').value,
          iters: Number($('mc-em-iters').value) || 4,
          lz77: $('mc-lz77').checked,
        }
      );
      const ms = performance.now() - t0;
      if (res.handle > 0) mcResultHandle = res.handle;
      updateBankUi();
      const saved = res.initial_val_bytes - res.best_val_bytes;
      $('mc-metrics').innerHTML =
        `<div class="metric"><div class="label">EM Mode</div><div class="val">${$('mc-em-mode').value}</div></div>` +
        `<div class="metric"><div class="label">Seed Bytes</div><div class="val">${fmtBytes(res.initial_val_bytes)}</div></div>` +
        `<div class="metric"><div class="label">Evolved Bytes</div><div class="val">${fmtBytes(res.best_val_bytes)}</div></div>` +
        `<div class="metric"><div class="label">Saved</div><div class="val">${saved} B</div></div>` +
        `<div class="metric"><div class="label">Iters</div><div class="val">${res.history.length}</div></div>` +
        `<div class="metric"><div class="label">Time</div><div class="val">${ms.toFixed(1)} ms</div></div>`;
      toast(`EM training complete (${res.initial_val_bytes} B → ${res.best_val_bytes} B)`);
    } catch (err) {
      toast(err.message, true);
    }
  });

  $('btn-mc-download').addEventListener('click', async () => {
    if (mcResultHandle == null) return;
    try {
      const wasm = await getEcarWasm();
      const bytes = await wasm.saveCodec(mcResultHandle);
      const blob = new Blob([bytes], { type: 'application/octet-stream' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'optimized-interleaved.ecic';
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
      toast(`Downloaded optimized-interleaved.ecic (${fmtBytes(bytes.length)})`);
    } catch (err) {
      toast(err.message, true);
    }
  });
}

function initAboutAndChrome() {
  const aboutBtn = $('btn-about');
  const aboutDialog = $('about-dialog');
  const aboutClose = $('btn-about-close');
  const logLevelSel = $('about-log-level');
  const copyDiagBtn = $('btn-copy-diagnostics');
  const runtimeInfoEl = $('about-runtime-info');
  const docsMenu = $('docs-menu');
  const installBtn = $('btn-install-pwa');

  let deferredInstallPrompt = null;
  if (installBtn) {
    window.addEventListener('beforeinstallprompt', (e) => {
      e.preventDefault();
      deferredInstallPrompt = e;
      installBtn.hidden = false;
      log.debug('PWA install prompt ready');
    });
    installBtn.addEventListener('click', async () => {
      if (!deferredInstallPrompt) return;
      deferredInstallPrompt.prompt();
      const choice = await deferredInstallPrompt.userChoice;
      log.info('PWA install prompt outcome', { outcome: choice?.outcome });
      deferredInstallPrompt = null;
      installBtn.hidden = true;
    });
    window.addEventListener('appinstalled', () => {
      deferredInstallPrompt = null;
      installBtn.hidden = true;
      log.info('PWA installed');
    });
  }

  if (docsMenu) {
    document.addEventListener('click', (e) => {
      if (docsMenu.open && !docsMenu.contains(e.target)) {
        docsMenu.open = false;
      }
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && docsMenu.open) {
        docsMenu.open = false;
      }
    });
  }

  function refreshRuntimeInfo() {
    if (!runtimeInfoEl) return;
    const mode = backend ? backend.mode : 'connecting';
    const codecLabel = activeCodec
      ? `${activeCodec.strategy} (order=${activeCodec.order}, ${activeCodec.alphabet})`
      : 'none';
    const pwa =
      typeof navigator !== 'undefined' && navigator.serviceWorker?.controller
        ? 'offline-ready'
        : 'online';
    runtimeInfoEl.textContent = `Backend: ${mode} · Active codec: ${codecLabel} · PWA: ${pwa}`;
  }

  if (logLevelSel) {
    logLevelSel.value = getLogLevel();
    logLevelSel.addEventListener('change', () => {
      setLogLevel(logLevelSel.value);
      log.info('Log level changed', { level: logLevelSel.value });
      toast(`Log level set to ${logLevelSel.value}`);
    });
  }

  if (copyDiagBtn) {
    copyDiagBtn.addEventListener('click', async () => {
      const report = buildDiagnosticsReport({
        version: '0.1.0',
        backendMode: backend?.mode || null,
        activeCodec: activeCodec
          ? {
              alphabet: activeCodec.alphabet,
              order: activeCodec.order,
              strategy: activeCodec.strategy,
              framing: activeCodec.framing,
              sort_preserving: activeCodec.sort_preserving,
            }
          : null,
      });
      try {
        await navigator.clipboard.writeText(report);
        toast('Diagnostics copied to clipboard');
      } catch {
        const ta = document.createElement('textarea');
        ta.value = report;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        ta.remove();
        toast('Diagnostics copied to clipboard');
      }
    });
  }

  if (aboutBtn && aboutDialog) {
    aboutBtn.addEventListener('click', () => {
      refreshRuntimeInfo();
      if (logLevelSel) logLevelSel.value = getLogLevel();
      aboutDialog.showModal();
    });
    aboutClose?.addEventListener('click', () => aboutDialog.close());
    aboutDialog.addEventListener('click', (e) => {
      if (e.target === aboutDialog) aboutDialog.close();
    });
    aboutDialog.addEventListener('close', () => {
      aboutBtn.focus();
    });
  }
}

function registerServiceWorker(mode) {
  // Do not register SW when running on the local native ecdc ui server
  if (mode === 'native') return;
  if (typeof navigator === 'undefined' || !('serviceWorker' in navigator)) return;
  if (window.location.protocol !== 'https:' && window.location.hostname !== 'localhost' && window.location.hostname !== '127.0.0.1') {
    return;
  }
  navigator.serviceWorker
    .register('./sw.js')
    .then((reg) => log.debug('Service worker registered', { scope: reg.scope }))
    .catch((err) => log.warn('Service worker registration failed', err));
}

initAboutAndChrome();
boot();
