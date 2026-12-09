// ecdc Wiki Reader — WebAssembly Wikipedia & .ecdc.tar Browser

import { ExplodedUrlSource, createLocalArchiveSource } from './tar-reader.js';
import { WasmSfxDecoder } from './sfx-decoder.js';
import { wikitextToMarkdown, articleHash, parseArticleFromUrl } from './wikitext.js';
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
  $('btn-custom-codec').disabled = !hasArticles;
}

function syncBasketUi() {
  const count = workshopCtrl?.getBasketCount() ?? 0;
  const negCount = workshopCtrl?.getNegativeCount() ?? 0;
  const custom = workshopCtrl?.getCustomCodec();
  const countStr = negCount > 0 ? `+${count} / -${negCount}` : String(count);
  $('topbar-basket-badge').textContent = custom ? `v${custom.generation} · ${countStr}` : countStr;
  $('btn-custom-codec').classList.toggle('active', workshopOpen);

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
}

function showWorkshop(open = true, { updateUrl = true } = {}) {
  workshopOpen = open;
  $('custom-codec-view').hidden = !open;
  if (open) {
    $('welcome-view').hidden = true;
    $('article-view').hidden = true;
    workshopCtrl?.setHasActiveArticle(!!currentArticle);
    workshopCtrl?.render();
    $('drop-zone').scrollTop = 0;
    document.title = 'Custom Codec Workshop — ecdc Wiki Explorer';
    if (updateUrl && window.location.hash !== '#workshop') {
      const nextUrl = window.location.pathname + window.location.search + '#workshop';
      history.pushState({ view: 'workshop' }, '', nextUrl);
    }
  } else {
    $('article-view').hidden = !currentArticle;
    $('welcome-view').hidden = !!currentArticle;
    if (currentArticle) {
      document.title = `${currentArticle.title} — ecdc Wiki Explorer`;
      if (updateUrl) {
        const desiredHash = articleHash(currentArticle.title);
        if (window.location.hash !== desiredHash) {
          const nextUrl = window.location.pathname + window.location.search + desiredHash;
          history.pushState({ view: 'article', title: currentArticle.title }, '', nextUrl);
        }
      }
    }
  }
  syncBasketUi();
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
    if (typeof source.loadCompressedRedirects === 'function') {
      info.redirectCount = await source.loadCompressedRedirects(decoder);
    }
    workshopCtrl?.resetForNewSource();
    workshopOpen = false;
    $('custom-codec-view').hidden = true;
    navHistory = [];
    navIndex = -1;
    currentArticle = null;

    const ratioStr = info.manifest?.payload_ratio
      ? ` &middot; ${info.manifest.payload_ratio.toFixed(2)}× ratio`
      : '';
    const redirStr = info.redirectCount
      ? ` &middot; ${info.redirectCount.toLocaleString()} redirects`
      : '';
    const sourceInfoEl = $('source-info');
    if (sourceInfoEl) {
      sourceInfoEl.innerHTML =
        `<strong>${escapeHtml(newSource.label)}</strong><br/>` +
        `${info.articleCount.toLocaleString()} articles &middot; ${info.codecCount} codecs${redirStr}${ratioStr}`;
    }
    const sourceBadge = $('source-badge');
    if (sourceBadge) {
      sourceBadge.textContent = `${info.articleCount.toLocaleString()} articles`;
      sourceBadge.title = `${newSource.label} (${info.articleCount.toLocaleString()} articles, ${info.codecCount} codecs)`;
      sourceBadge.hidden = false;
    }

    updateNavButtons();
    hideProgress();
    toast(`Loaded ${info.articleCount.toLocaleString()} articles from ${newSource.label}`);

    // If URL targets an article (or redirect), open it; otherwise open first non-redirect article
    const urlTarget = parseArticleFromUrl();
    if (urlTarget) {
      const resolved = source.resolveTitle
        ? source.resolveTitle(urlTarget)
        : { article: source.findByTitle(urlTarget), redirectedFrom: null };
      if (resolved?.article) {
        await openArticle(resolved.article, true, {
          redirectedFrom: resolved.redirectedFrom,
          replaceUrl: true,
        });
        return;
      }
    }
    if (window.location.hash === '#workshop') {
      showWorkshop(true, { updateUrl: false });
      return;
    }
    if (source.articles.length > 0) {
      const firstSubstantial =
        source.articles.find((a) => (a.rawBytes ?? 999) > 400) || source.articles[0];
      await openArticle(firstSubstantial, true, { replaceUrl: true });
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

async function openArticle(
  article,
  pushHistory = true,
  { redirectedFrom = null, updateUrl = true, replaceUrl = false } = {}
) {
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
  document.title = `${article.title} — ecdc Wiki Explorer`;
  syncBasketUi();

  // Keep URL synchronized with the currently viewed article
  const desiredHash = articleHash(article.title);
  if (updateUrl) {
    const cleanParams = new URLSearchParams(window.location.search);
    cleanParams.delete('article');
    const qs = cleanParams.toString();
    const desiredUrl = window.location.pathname + (qs ? `?${qs}` : '') + desiredHash;
    if (window.location.hash !== desiredHash || window.location.search !== (qs ? `?${qs}` : '')) {
      if (pushHistory && !replaceUrl) {
        history.pushState({ view: 'article', title: article.title }, '', desiredUrl);
      } else {
        history.replaceState({ view: 'article', title: article.title }, '', desiredUrl);
      }
    }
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
        ? `This page redirects to <a href="${articleHash(parsed.redirectTarget)}">${escapeHtml(parsed.redirectTarget)}</a>.`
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
      .map((a, i) => {
        const inB = workshopCtrl?.hasArticle(a);
        const inN = workshopCtrl?.hasNegative(a);
        return (
          `<div class="search-item${i === activeIdx ? ' active' : ''}" data-i="${i}">` +
          `<a class="search-item-main" href="${articleHash(a.title)}" data-i="${i}">${escapeHtml(a.title)}</a>` +
          `<span class="search-item-right">` +
          `<span class="meta">${a.sfxBytes ? `${(a.sfxBytes / 1024).toFixed(1)} KB` : ''}</span>` +
          `<button type="button" class="li-basket-btn${inB ? ' in-basket' : ''}" data-i="${i}" title="Toggle in positive sample collection">${inB ? '✓' : '+'}</button>` +
          `<button type="button" class="li-neg-btn${inN ? ' in-neg' : ''}" data-i="${i}" title="Toggle in negative sample collection">${inN ? '✓' : '−'}</button>` +
          `</span>` +
          `</div>`
        );
      })
      .join('');
    drop.hidden = false;
    drop.querySelectorAll('.search-item[data-i]').forEach((el) => {
      el.addEventListener('mousedown', (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
        const posBtn = e.target.closest('.li-basket-btn');
        if (posBtn) {
          e.preventDefault();
          const art = matches[Number(posBtn.dataset.i)];
          if (art && workshopCtrl) {
            const added = workshopCtrl.toggleArticle(art);
            toast(added ? `Added "${art.title}" to positive samples` : `Removed "${art.title}" from positive samples`, 2000);
            renderDrop();
          }
          return;
        }
        const negBtn = e.target.closest('.li-neg-btn');
        if (negBtn) {
          e.preventDefault();
          const art = matches[Number(negBtn.dataset.i)];
          if (art && workshopCtrl) {
            const added = workshopCtrl.toggleNegative(art);
            toast(added ? `Added "${art.title}" to negative samples` : `Removed "${art.title}" from negative samples`, 2000);
            renderDrop();
          }
          return;
        }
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
      renderMarkdown: renderMarkdownToHtml,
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

  // Wire buttons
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

  // Intercept normal left-clicks on any #article/... link so navigation works reliably
  // even when clicking a link to the currently-hashed article (e.g., from workshop or popup),
  // while preserving middle-click / Ctrl+click / Cmd+click / right-click Copy Link.
  document.addEventListener('click', (e) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
    const link = e.target.closest('a[href^="#article/"]');
    if (!link || !source) return;
    const href = link.getAttribute('href') || '';
    let target = '';
    try {
      target = decodeURIComponent(href.slice('#article/'.length)).replace(/_/g, ' ').trim();
    } catch {
      target = href.slice('#article/'.length).replace(/_/g, ' ').trim();
    }
    if (!target) return;
    e.preventDefault();
    const resolved = source.resolveTitle
      ? source.resolveTitle(target)
      : { article: source.findByTitle(target), redirectedFrom: null };
    if (resolved?.article) {
      openArticle(resolved.article, true, { redirectedFrom: resolved.redirectedFrom });
    } else {
      toast(`Article "${target}" is not in this archive`);
    }
  });

  // In-app URL navigation (supports browser back/forward and manual hash changes)
  const syncFromUrl = () => {
    if (!source) return;
    if (window.location.hash === '#workshop') {
      if (!workshopOpen) showWorkshop(true, { updateUrl: false });
      return;
    }
    const target = parseArticleFromUrl();
    if (!target) return;
    if (!workshopOpen && currentArticle && currentArticle.title.toLowerCase() === target.toLowerCase()) {
      return;
    }
    const resolved = source.resolveTitle
      ? source.resolveTitle(target)
      : { article: source.findByTitle(target), redirectedFrom: null };
    if (resolved?.article) {
      openArticle(resolved.article, false, {
        redirectedFrom: resolved.redirectedFrom,
        updateUrl: false,
      });
    } else {
      toast(`Article "${target}" is not in this archive`);
    }
  };
  window.addEventListener('hashchange', syncFromUrl);
  window.addEventListener('popstate', syncFromUrl);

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
