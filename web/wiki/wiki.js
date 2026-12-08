// ecdc Wiki Reader — WebAssembly Wikipedia & .ecdc.tar Browser

import { ExplodedUrlSource, createLocalArchiveSource } from './tar-reader.js';
import { WasmSfxDecoder } from './sfx-decoder.js';
import { wikitextToMarkdown } from './wikitext.js';
import { CodecLibraryManager } from './codec-library.js';
import { ArticleParetoController } from './article-pareto.js';
import { ArticleHistogramController } from './article-histogram.js';
import { CustomCodecWorkshop } from './custom-codec.js';

const DEFAULT_ARCHIVE_URL = './data';

const $ = (id) => document.getElementById(id);

let decoder = null;
let library = null;
let paretoCtrl = null;
let histogramCtrl = null;
let workshopCtrl = null;
let source = null;
let currentArticle = null;
let navHistory = [];
let navIndex = -1;
let viewMode = 'rendered'; // 'rendered' | 'raw' | 'pareto' | 'histogram'
let workshopOpen = false;
let sidebarFilterQuery = '';
let sidebarDisplayLimit = 200;
const SIDEBAR_PAGE_SIZE = 200;

function toast(msg, ms = 3200) {
  const el = $('toast');
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.hidden = true; }, ms);
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function renderMarkdownToHtml(md) {
  if (window.marked && typeof window.marked.parse === 'function') {
    return window.marked.parse(md, { gfm: true, breaks: false });
  }
  // Minimal zero-dependency fallback if marked.js CDN is unreachable offline
  return md
    .split(/\n\n+/)
    .map((block) => {
      const h = block.match(/^(#{2,6})\s+(.+)$/);
      if (h) return `<h${h[1].length}>${escapeHtml(h[2])}</h${h[1].length}>`;
      return `<p>${escapeHtml(block)
        .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
        .replace(/\*([^*]+)\*/g, '<em>$1</em>')
        .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2">$1</a>')}</p>`;
    })
    .join('\n');
}

function showProgress(label, frac) {
  $('progress-box').hidden = false;
  $('progress-label').textContent = label;
  $('progress-fill').style.width = `${Math.max(2, Math.min(100, frac * 100)).toFixed(1)}%`;
}

function hideProgress() {
  $('progress-box').hidden = true;
}

function updateNavButtons() {
  const hasArticles = !!source && source.articles.length > 0;
  $('btn-back').disabled = navIndex <= 0;
  $('btn-fwd').disabled = navIndex < 0 || navIndex >= navHistory.length - 1;
  $('btn-random').disabled = !hasArticles;
  $('search-input').disabled = !hasArticles;
  $('sidebar-article-filter').disabled = !hasArticles;
  $('btn-custom-codec').disabled = !hasArticles;
  $('btn-sidebar-workshop').disabled = !hasArticles;
}

function syncBasketUi() {
  const count = workshopCtrl?.getBasketCount() ?? 0;
  const negCount = workshopCtrl?.getNegativeCount() ?? 0;
  const custom = workshopCtrl?.getCustomCodec();
  const negCodec = workshopCtrl?.getNegativeCodec();
  const countStr = negCount > 0 ? `+${count} / -${negCount}` : String(count);
  $('topbar-basket-badge').textContent = custom ? `v${custom.generation} · ${countStr}` : countStr;
  $('btn-custom-codec').classList.toggle('active', workshopOpen);
  $('sidebar-codec-status').textContent = custom
    ? negCodec
      ? `v${custom.generation} / -v${negCodec.generation}`
      : `v${custom.generation} Active`
    : negCodec
    ? `-v${negCodec.generation} Neg`
    : 'Idle';
  const listSummary =
    negCount > 0
      ? `${count} positive · ${negCount} negative`
      : `${count} article${count === 1 ? '' : 's'} in shopping list.`;
  $('sidebar-basket-summary').innerHTML = custom
    ? `<strong>${escapeHtml(custom.name)}</strong> (v${custom.generation})<br/>${listSummary}`
    : listSummary;

  if (currentArticle) {
    const inBasket = workshopCtrl?.hasArticle(currentArticle);
    const inNeg = workshopCtrl?.hasNegative(currentArticle);
    const btn = $('btn-article-basket');
    btn.textContent = inBasket ? '✓ In Basket' : '+ Basket';
    btn.classList.toggle('primary', !!inBasket);
    const negBtn = $('btn-article-negative');
    if (negBtn) {
      negBtn.textContent = inNeg ? '✓ In Neg' : '− Neg';
      negBtn.classList.toggle('active-neg', !!inNeg);
    }
  }

  // Sync sidebar list + / ✓ and - / ⊘ buttons
  document.querySelectorAll('#article-list .li-basket-btn').forEach((btn) => {
    const idx = Number(btn.dataset.idx);
    const art = source?.articles?.[idx];
    const inB = art ? workshopCtrl?.hasArticle(art) : false;
    btn.textContent = inB ? '✓' : '+';
    btn.classList.toggle('in-basket', !!inB);
  });
  document.querySelectorAll('#article-list .li-neg-btn').forEach((btn) => {
    const idx = Number(btn.dataset.idx);
    const art = source?.articles?.[idx];
    const inN = art ? workshopCtrl?.hasNegative(art) : false;
    btn.textContent = inN ? '✓' : '−';
    btn.classList.toggle('in-neg', !!inN);
  });
}

function showWorkshop(open = true) {
  workshopOpen = open;
  $('custom-codec-view').hidden = !open;
  if (open) {
    $('welcome-view').hidden = true;
    $('article-view').hidden = true;
    workshopCtrl?.setHasActiveArticle(!!currentArticle);
    workshopCtrl?.render();
    $('drop-zone').scrollTop = 0;
  } else {
    $('article-view').hidden = !currentArticle;
    $('welcome-view').hidden = !!currentArticle;
  }
  syncBasketUi();
}

function renderSidebarList(limit = sidebarDisplayLimit) {
  const ul = $('article-list');
  if (!source) {
    ul.innerHTML = '';
    $('article-count-badge').textContent = '0';
    return;
  }

  const articles = source.articles;
  const total = articles.length;
  const trimmed = sidebarFilterQuery.trim().toLowerCase();
  const terms = trimmed ? trimmed.split(/\s+/).filter(Boolean) : [];

  const matchedIndices = [];
  let totalMatches = 0;

  if (terms.length === 0) {
    totalMatches = total;
    const cap = Math.min(limit, total);
    for (let i = 0; i < cap; i++) matchedIndices.push(i);
  } else {
    // Search all in-memory article names; prioritize prefix matches of the first term
    const prefixHits = [];
    const substringHits = [];
    const firstTerm = terms[0];
    for (let i = 0; i < total; i++) {
      const a = articles[i];
      const lower = a._titleLower ?? (a._titleLower = String(a.title || '').toLowerCase());
      let ok = true;
      for (let t = 0; t < terms.length; t++) {
        if (!lower.includes(terms[t])) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      totalMatches++;
      if (lower.startsWith(firstTerm)) {
        if (prefixHits.length < limit) prefixHits.push(i);
      } else if (prefixHits.length + substringHits.length < limit) {
        substringHits.push(i);
      }
    }
    for (let i = 0; i < prefixHits.length && matchedIndices.length < limit; i++) {
      matchedIndices.push(prefixHits[i]);
    }
    for (let i = 0; i < substringHits.length && matchedIndices.length < limit; i++) {
      matchedIndices.push(substringHits[i]);
    }
  }

  $('article-count-badge').textContent = terms.length
    ? `${totalMatches.toLocaleString()} / ${total.toLocaleString()}`
    : total.toLocaleString();

  if (matchedIndices.length === 0) {
    ul.innerHTML = `<li class="li-more-row muted">No articles match "${escapeHtml(sidebarFilterQuery.trim())}"</li>`;
    return;
  }

  const html = new Array(matchedIndices.length);
  for (let k = 0; k < matchedIndices.length; k++) {
    const idx = matchedIndices[k];
    const a = articles[idx];
    const inB = workshopCtrl?.hasArticle(a);
    const inN = workshopCtrl?.hasNegative(a);
    html[k] = `<li data-idx="${idx}" title="${escapeHtml(a.title)}">` +
      `<span class="li-title">${escapeHtml(a.title)}</span>` +
      `<span class="li-actions">` +
      `<button type="button" class="li-basket-btn${inB ? ' in-basket' : ''}" data-idx="${idx}" title="Toggle in positive sample collection">${inB ? '✓' : '+'}</button>` +
      `<button type="button" class="li-neg-btn${inN ? ' in-neg' : ''}" data-idx="${idx}" title="Toggle in negative sample collection">${inN ? '✓' : '−'}</button>` +
      `</span>` +
      `</li>`;
  }

  if (totalMatches > matchedIndices.length) {
    const remaining = totalMatches - matchedIndices.length;
    html.push(
      `<li class="li-more-row"><button type="button" class="btn small" id="btn-sidebar-more">Show ${Math.min(SIDEBAR_PAGE_SIZE, remaining)} more (${remaining.toLocaleString()} left)</button></li>`
    );
  }

  ul.innerHTML = html.join('');
}

function setupSidebarArticleList() {
  const ul = $('article-list');
  const filterInput = $('sidebar-article-filter');

  ul.addEventListener('click', (e) => {
    const moreBtn = e.target.closest('#btn-sidebar-more');
    if (moreBtn) {
      sidebarDisplayLimit += SIDEBAR_PAGE_SIZE;
      renderSidebarList(sidebarDisplayLimit);
      return;
    }
    const basketBtn = e.target.closest('.li-basket-btn');
    if (basketBtn) {
      e.stopPropagation();
      const art = source?.articles?.[Number(basketBtn.dataset.idx)];
      if (!art || !workshopCtrl) return;
      const added = workshopCtrl.toggleArticle(art);
      toast(added ? `Added "${art.title}" to positive samples` : `Removed "${art.title}" from positive samples`, 2000);
      return;
    }
    const negBtn = e.target.closest('.li-neg-btn');
    if (negBtn) {
      e.stopPropagation();
      const art = source?.articles?.[Number(negBtn.dataset.idx)];
      if (!art || !workshopCtrl) return;
      const added = workshopCtrl.toggleNegative(art);
      toast(added ? `Added "${art.title}" to negative samples` : `Removed "${art.title}" from negative samples`, 2000);
      return;
    }
    const li = e.target.closest('li[data-idx]');
    if (!li) return;
    const art = source?.articles?.[Number(li.dataset.idx)];
    if (art) openArticle(art, true);
  });

  let debounceTimer = null;
  filterInput.addEventListener('input', () => {
    sidebarFilterQuery = filterInput.value;
    sidebarDisplayLimit = SIDEBAR_PAGE_SIZE;
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => {
      renderSidebarList(sidebarDisplayLimit);
      ul.scrollTop = 0;
    }, 60);
  });

  filterInput.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && filterInput.value) {
      filterInput.value = '';
      sidebarFilterQuery = '';
      sidebarDisplayLimit = SIDEBAR_PAGE_SIZE;
      renderSidebarList(sidebarDisplayLimit);
      ul.scrollTop = 0;
    }
  });
}

async function activateSource(newSource, { silentOnMissing = false } = {}) {
  try {
    showProgress(`Opening ${newSource.label}…`, 0.05);
    const info = await newSource.open(({ scanned, offset, totalSize }) => {
      const pct = totalSize > 0 ? offset / totalSize : 1;
      showProgress(
        `Indexing ${newSource.label}: ${scanned.toLocaleString()} entries (${(pct * 100).toFixed(0)}%)…`,
        pct
      );
    });
    source = newSource;
    decoder.clearCache();
    workshopCtrl?.resetForNewSource();
    workshopOpen = false;
    $('custom-codec-view').hidden = true;
    navHistory = [];
    navIndex = -1;
    currentArticle = null;
    sidebarFilterQuery = '';
    sidebarDisplayLimit = SIDEBAR_PAGE_SIZE;
    $('sidebar-article-filter').value = '';

    const ratioStr = info.manifest?.payload_ratio
      ? ` &middot; ${info.manifest.payload_ratio.toFixed(2)}× ratio`
      : '';
    const redirStr = info.redirectCount
      ? ` &middot; ${info.redirectCount.toLocaleString()} redirects`
      : '';
    $('source-info').innerHTML =
      `<strong>${escapeHtml(newSource.label)}</strong><br/>` +
      `${info.articleCount.toLocaleString()} articles &middot; ${info.codecCount} codecs${redirStr}${ratioStr}`;

    renderSidebarList();
    updateNavButtons();
    hideProgress();
    toast(`Loaded ${info.articleCount.toLocaleString()} articles from ${newSource.label}`);

    // If URL hash already targets an article (or redirect), open it; otherwise open first non-redirect article
    const hashTarget = parseArticleHash();
    if (hashTarget) {
      const resolved = source.resolveTitle
        ? source.resolveTitle(hashTarget)
        : { article: source.findByTitle(hashTarget), redirectedFrom: null };
      if (resolved?.article) {
        await openArticle(resolved.article, true, { redirectedFrom: resolved.redirectedFrom });
        return;
      }
    }
    if (source.articles.length > 0) {
      const firstSubstantial =
        source.articles.find((a) => (a.rawBytes ?? 999) > 400) || source.articles[0];
      await openArticle(firstSubstantial, true);
    }
  } catch (err) {
    hideProgress();
    if (silentOnMissing && (err.status === 404 || err.status === 403)) {
      return;
    }
    toast(`Error: ${err.message}`, 5000);
    console.error(err);
  }
}

function parseArticleHash() {
  const h = window.location.hash || '';
  if (h.startsWith('#article/')) {
    return decodeURIComponent(h.slice('#article/'.length)).replace(/_/g, ' ');
  }
  return null;
}

async function openArticle(article, pushHistory = true, { redirectedFrom = null } = {}) {
  if (!source || !decoder) return;
  currentArticle = article;
  if (pushHistory) {
    navHistory = navHistory.slice(0, navIndex + 1);
    navHistory.push(article);
    navIndex = navHistory.length - 1;
  }
  updateNavButtons();

  $('welcome-view').hidden = true;
  $('custom-codec-view').hidden = true;
  workshopOpen = false;
  $('article-view').hidden = false;
  $('article-title').textContent = article.title;
  $('article-telemetry').innerHTML = `<span>Decoding via ecdc.wasm&hellip;</span>`;
  syncBasketUi();

  // Update hash without triggering redundant hashchange reload
  const desiredHash = '#article/' + encodeURIComponent(article.title.replace(/\s+/g, '_'));
  if (window.location.hash !== desiredHash) {
    history.replaceState(null, '', desiredHash);
  }

  try {
    const res = await decoder.decodeArticle(source, article);
    const ratio = res.rawBytes / Math.max(1, res.sfxBytes);

    $('article-telemetry').innerHTML =
      `<span>Raw: <strong>${res.rawBytes.toLocaleString()} B</strong></span>` +
      `<span>.sfx: <strong>${res.sfxBytes.toLocaleString()} B</strong> (${ratio.toFixed(2)}×)</span>` +
      `<span>Codec: <strong>${escapeHtml(res.codecId)}</strong></span>` +
      `<span>WASM Decode: <strong>${res.decodeMs.toFixed(2)} ms</strong></span>`;

    $('article-raw').textContent = res.text;

    const isMarkdownFile = article.path.toLowerCase().endsWith('.md.sfx') || article.title.toLowerCase().endsWith('.md');
    let parsed;
    if (isMarkdownFile) {
      parsed = { isRedirect: false, redirectTarget: null, markdown: res.text, categories: [], infobox: [] };
    } else {
      parsed = wikitextToMarkdown(res.text);
    }

    const redirEl = $('redirect-banner');
    if (redirectedFrom) {
      redirEl.hidden = false;
      redirEl.innerHTML = `Redirected from <strong>${escapeHtml(redirectedFrom)}</strong>.`;
    } else if (parsed.isRedirect && parsed.redirectTarget) {
      const targetArt = source.findByTitle(parsed.redirectTarget);
      redirEl.hidden = false;
      redirEl.innerHTML = targetArt
        ? `This page redirects to <a href="#article/${encodeURIComponent(parsed.redirectTarget.replace(/\s+/g, '_'))}">${escapeHtml(parsed.redirectTarget)}</a>.`
        : `Redirects to <strong>${escapeHtml(parsed.redirectTarget)}</strong> (not present in this archive subset).`;
    } else {
      redirEl.hidden = true;
    }

    $('article-body').innerHTML = renderMarkdownToHtml(parsed.markdown);

    const ibEl = $('article-infobox');
    if (parsed.infobox && parsed.infobox.length > 0) {
      ibEl.hidden = false;
      ibEl.innerHTML =
        `<h4>Infobox</h4><table>` +
        parsed.infobox
          .map(
            ([k, v]) =>
              `<tr><th>${escapeHtml(k)}</th><td>${renderMarkdownToHtml(v).replace(/^<p>|<\/p>\n?$/g, '')}</td></tr>`
          )
          .join('') +
        `</table>`;
    } else {
      ibEl.hidden = true;
    }

    const catEl = $('article-categories');
    if (parsed.categories && parsed.categories.length > 0) {
      catEl.hidden = false;
      catEl.innerHTML =
        `<span class="muted" style="font-size:0.76rem">Categories:</span>` +
        parsed.categories.map((c) => `<span class="cat-chip">${escapeHtml(c)}</span>`).join('');
    } else {
      catEl.hidden = true;
    }

    const articleCtx = {
      key: `${source.label}|${article.path}|${res.rawBytes}`,
      title: article.title,
      bytes: res.bytes,
      archiveCodec: res.codecHandle
        ? {
            id: res.codecId,
            handle: res.codecHandle,
            info: res.codecInfo,
            ecdcBytesLen: res.codecEcdcBytesLen,
          }
        : null,
    };
    paretoCtrl?.setArticle(articleCtx);
    histogramCtrl?.setArticle(articleCtx);

    syncViewMode();
    $('drop-zone').scrollTop = 0;
  } catch (err) {
    $('article-telemetry').innerHTML = `<span style="color:#f87171">Decode error: ${escapeHtml(err.message)}</span>`;
    console.error(err);
  }
}

function syncViewMode() {
  const isRendered = viewMode === 'rendered';
  const isRaw = viewMode === 'raw';
  const isPareto = viewMode === 'pareto';
  const isHistogram = viewMode === 'histogram';

  $('article-content-grid').hidden = isPareto || isHistogram;
  $('article-body').hidden = !isRendered;
  $('article-raw').hidden = !isRaw;
  $('article-pareto-panel').hidden = !isPareto;
  $('article-histogram-panel').hidden = !isHistogram;

  const tabs = [
    ['btn-view-rendered', isRendered],
    ['btn-view-raw', isRaw],
    ['btn-view-pareto', isPareto],
    ['btn-view-histogram', isHistogram],
  ];
  for (const [id, active] of tabs) {
    const el = $(id);
    el.classList.toggle('active', active);
    el.setAttribute('aria-selected', active ? 'true' : 'false');
  }

  if (isPareto) {
    paretoCtrl?.onShow();
  } else if (isHistogram) {
    histogramCtrl?.onShow();
  }
}

function setupSearch() {
  const input = $('search-input');
  const drop = $('search-results');
  let matches = [];
  let activeIdx = -1;

  function closeDrop() {
    drop.hidden = true;
    activeIdx = -1;
  }

  function renderDrop() {
    if (!matches.length) {
      drop.innerHTML = `<div class="search-item"><span class="muted">No matching articles</span></div>`;
      drop.hidden = false;
      return;
    }
    drop.innerHTML = matches
      .map(
        (a, i) =>
          `<div class="search-item${i === activeIdx ? ' active' : ''}" data-i="${i}">` +
          `<span>${escapeHtml(a.title)}</span>` +
          `<span class="meta">${a.sfxBytes ? `${(a.sfxBytes / 1024).toFixed(1)} KB` : ''}</span>` +
          `</div>`
      )
      .join('');
    drop.hidden = false;
    drop.querySelectorAll('.search-item[data-i]').forEach((el) => {
      el.addEventListener('mousedown', (e) => {
        e.preventDefault();
        const art = matches[Number(el.dataset.i)];
        if (art) {
          openArticle(art, true);
          input.value = '';
          closeDrop();
        }
      });
    });
  }

  input.addEventListener('input', () => {
    const q = input.value.trim().toLowerCase();
    if (!q || !source) {
      closeDrop();
      return;
    }
    const prefix = [];
    const substr = [];
    for (const a of source.articles) {
      const t = a.title.toLowerCase();
      if (t.startsWith(q)) prefix.push(a);
      else if (t.includes(q)) substr.push(a);
      if (prefix.length >= 25 && substr.length >= 25) break;
    }
    matches = [...prefix, ...substr].slice(0, 25);
    activeIdx = matches.length ? 0 : -1;
    renderDrop();
  });

  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown' && matches.length) {
      e.preventDefault();
      activeIdx = (activeIdx + 1) % matches.length;
      renderDrop();
    } else if (e.key === 'ArrowUp' && matches.length) {
      e.preventDefault();
      activeIdx = (activeIdx - 1 + matches.length) % matches.length;
      renderDrop();
    } else if (e.key === 'Enter' && activeIdx >= 0 && matches[activeIdx]) {
      e.preventDefault();
      openArticle(matches[activeIdx], true);
      input.value = '';
      closeDrop();
    } else if (e.key === 'Escape') {
      closeDrop();
    }
  });

  input.addEventListener('blur', () => setTimeout(closeDrop, 120));

  document.addEventListener('keydown', (e) => {
    const tag = document.activeElement?.tagName;
    if (
      e.key === '/' &&
      document.activeElement !== input &&
      tag !== 'INPUT' &&
      tag !== 'TEXTAREA' &&
      tag !== 'SELECT' &&
      !e.metaKey &&
      !e.ctrlKey
    ) {
      if (!input.disabled) {
        e.preventDefault();
        input.focus();
      }
    }
  });
}

async function pickLocalTar() {
  if (window.showOpenFilePicker) {
    try {
      const [fh] = await window.showOpenFilePicker({
        types: [
          {
            description: 'ecdc archive (.ecar / .tar)',
            accept: { 'application/octet-stream': ['.ecar', '.tar'] },
          },
        ],
        multiple: false,
      });
      const file = await fh.getFile();
      await activateSource(await createLocalArchiveSource(file, decoder.wasm));
      return;
    } catch (err) {
      if (err.name === 'AbortError') return;
    }
  }
  $('tar-file-input').click();
}

async function init() {
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }

  try {
    decoder = await WasmSfxDecoder.init('../ecdc.wasm');
    library = new CodecLibraryManager(decoder.wasm);
    const getArchiveCodecs = () => (source?.listArchiveCodecs ? source.listArchiveCodecs() : []);
    const loadArchiveCodec = (codecPath) =>
      source ? decoder.loadArchiveCodec(source, codecPath) : Promise.resolve(null);

    workshopCtrl = new CustomCodecWorkshop({
      rootEl: $('custom-codec-view'),
      wasm: decoder.wasm,
      decoder,
      getSource: () => source,
      onOpenArticle: (art) => openArticle(art, true),
      onBasketChanged: () => syncBasketUi(),
      onCodecChanged: () => {
        syncBasketUi();
        paretoCtrl?.invalidateCustom();
        histogramCtrl?.invalidateCustom();
      },
      toast,
    });
    workshopCtrl.setBackButtonHandler(() => showWorkshop(false));

    paretoCtrl = new ArticleParetoController({
      rootEl: $('article-pareto-panel'),
      library,
      wasm: decoder.wasm,
      getCustomCodec: () => workshopCtrl?.getCustomCodec() ?? null,
      getArchiveCodecs,
      loadArchiveCodec,
      onInspectHistogram: (codecIds) => {
        viewMode = 'histogram';
        syncViewMode();
        histogramCtrl.selectCodecIds(codecIds);
      },
    });
    histogramCtrl = new ArticleHistogramController({
      rootEl: $('article-histogram-panel'),
      library,
      wasm: decoder.wasm,
      getCustomCodec: () => workshopCtrl?.getCustomCodec() ?? null,
      getArchiveCodecs,
      loadArchiveCodec,
      getParetoTopIds: (limit) => paretoCtrl.getParetoTopIds(limit),
    });
    const b = $('wasm-badge');
    b.textContent = 'ecdc.wasm Ready';
    b.classList.add('ready');
  } catch (err) {
    $('wasm-badge').textContent = 'WASM Error';
    toast(`Failed to initialize ecdc.wasm: ${err.message}`, 6000);
    return;
  }

  setupSearch();
  setupSidebarArticleList();

  // Wire buttons
  $('btn-open-tar').addEventListener('click', pickLocalTar);
  $('welcome-pick-tar').addEventListener('click', pickLocalTar);
  $('modal-pick-tar').addEventListener('click', () => {
    $('source-dialog').close();
    pickLocalTar();
  });

  $('tar-file-input').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (file) await activateSource(await createLocalArchiveSource(file, decoder.wasm));
    e.target.value = '';
  });

  $('btn-open-url').addEventListener('click', () => $('source-dialog').showModal());
  $('btn-source-modal').addEventListener('click', () => $('source-dialog').showModal());

  $('welcome-load-url').addEventListener('click', () => {
    const u = $('url-input').value.trim();
    if (u) activateSource(new ExplodedUrlSource(u));
  });
  $('modal-load-url').addEventListener('click', () => {
    const u = $('modal-url-input').value.trim();
    $('source-dialog').close();
    if (u) activateSource(new ExplodedUrlSource(u));
  });

  $('btn-back').addEventListener('click', () => {
    if (navIndex > 0) {
      navIndex--;
      openArticle(navHistory[navIndex], false);
    }
  });
  $('btn-fwd').addEventListener('click', () => {
    if (navIndex < navHistory.length - 1) {
      navIndex++;
      openArticle(navHistory[navIndex], false);
    }
  });
  $('btn-random').addEventListener('click', () => {
    if (!source || !source.articles.length) return;
    const art = source.articles[Math.floor(Math.random() * source.articles.length)];
    openArticle(art, true);
  });

  $('btn-view-rendered').addEventListener('click', () => {
    viewMode = 'rendered';
    syncViewMode();
  });
  $('btn-view-raw').addEventListener('click', () => {
    viewMode = 'raw';
    syncViewMode();
  });
  $('btn-view-pareto').addEventListener('click', () => {
    viewMode = 'pareto';
    syncViewMode();
  });
  $('btn-view-histogram').addEventListener('click', () => {
    viewMode = 'histogram';
    syncViewMode();
  });

  $('btn-article-basket').addEventListener('click', () => {
    if (!currentArticle || !workshopCtrl) return;
    const added = workshopCtrl.toggleArticle(currentArticle);
    toast(
      added
        ? `Added "${currentArticle.title}" to positive samples`
        : `Removed "${currentArticle.title}" from positive samples`,
      2000
    );
  });

  $('btn-article-negative').addEventListener('click', () => {
    if (!currentArticle || !workshopCtrl) return;
    const added = workshopCtrl.toggleNegative(currentArticle);
    toast(
      added
        ? `Added "${currentArticle.title}" to negative samples`
        : `Removed "${currentArticle.title}" from negative samples`,
      2000
    );
  });

  $('btn-custom-codec').addEventListener('click', () => {
    showWorkshop(!workshopOpen);
  });
  $('btn-sidebar-workshop').addEventListener('click', () => {
    showWorkshop(true);
  });

  // In-app wikilink hash navigation (resolves redirects.json transparently)
  window.addEventListener('hashchange', () => {
    if (!source) return;
    const target = parseArticleHash();
    if (!target) return;
    const resolved = source.resolveTitle
      ? source.resolveTitle(target)
      : { article: source.findByTitle(target), redirectedFrom: null };
    if (resolved?.article) {
      openArticle(resolved.article, true, { redirectedFrom: resolved.redirectedFrom });
    } else {
      toast(`Article "${target}" is not in this archive`);
    }
  });

  // Drag & drop local .ecdc.tar anywhere on main pane
  const dz = $('drop-zone');
  dz.addEventListener('dragover', (e) => {
    e.preventDefault();
    dz.classList.add('drag-over');
  });
  dz.addEventListener('dragleave', () => dz.classList.remove('drag-over'));
  dz.addEventListener('drop', async (e) => {
    e.preventDefault();
    dz.classList.remove('drag-over');
    const file = e.dataTransfer?.files?.[0];
    if (file) await activateSource(await createLocalArchiveSource(file, decoder.wasm));
  });

  // Auto-load ?src=<url> if provided, otherwise load the default deployed exploded archive (./data)
  const srcParam = new URLSearchParams(window.location.search).get('src');
  if (srcParam) {
    $('url-input').value = srcParam;
    $('modal-url-input').value = srcParam;
    await activateSource(new ExplodedUrlSource(srcParam));
  } else {
    $('url-input').value = DEFAULT_ARCHIVE_URL;
    $('modal-url-input').value = DEFAULT_ARCHIVE_URL;
    await activateSource(new ExplodedUrlSource(DEFAULT_ARCHIVE_URL), { silentOnMissing: true });
  }
}

init();
