// Unified Wikipedia Entropy Codec Studio Coordinator
// Integrates: Wikipedia Archive Reader + Entropy Line-Tree + 3D BPB Embeddings
// + Custom Contrastive Codec Lab + Codec Test Bench (Utility Workbench Tabs 2–9).

import { connectBackend } from './backend.js';
import { WasmBackend } from './wasm-bridge.js';
import { ActiveCodecStore } from './active-codec-store.js';
import { HttpTreeFolder, LocalTreeFolder, WikiTreeStore } from './tree/wiki-tree-store.js';
import { DatasetFolderSource, detectFolderManifest } from './data/corpus-source.js';
import {
  renderTreeList,
  renderIcicleChart,
  formatBytes,
  formatCount,
  bpbToColor,
} from './tree/tree-viz.js';
import { LtembReader, EmbeddingsViewController } from './tree/embeddings-view.js';
import { ExplodedUrlSource, createLocalArchiveSource } from './wiki/tar-reader.js';
import { WasmSfxDecoder } from './wiki/sfx-decoder.js';
import { wikitextToMarkdown } from './wiki/wikitext.js';
import { CodecLibraryManager, escHtml, fmtBytes } from './wiki/codec-library.js';
import { ArticleSurprisalController } from './wiki/article-surprisal.js';
import { ArticleParetoController } from './wiki/article-pareto.js';
import { ArticleHistogramController } from './wiki/article-histogram.js';
import { CustomCodecWorkshop } from './wiki/custom-codec.js';
import { BenchController } from './bench/bench-controller.js';
import { createLogger, getLogLevel, setLogLevel, buildDiagnosticsReport } from './logger.js';

const log = createLogger('studio');
const $ = (id) => document.getElementById(id);
const textDec = new TextDecoder('utf-8');

const DEFAULT_WIKI_URL = './wiki/data';
const PAGE_SIZE = 50;

const LAYOUT_STORAGE_KEY = 'ecdc.layout.v1';
const DEFAULT_SIDEBAR_WIDTH = 310;
const MIN_SIDEBAR_WIDTH = 180;
const MAX_SIDEBAR_WIDTH = 520;
const MOBILE_LAYOUT_QUERY = '(max-width: 960px)';

const layoutState = {
  sidebarCollapsed: false,
  sidebarWidth: DEFAULT_SIDEBAR_WIDTH,
};

const state = {
  backend: null,
  wasm: null,
  decoder: null,
  codecStore: null,
  library: null,
  wikiSource: null,
  treeStore: null,
  articleIndexByPath: new Map(), // article.path -> index in wikiSource.articles
  workspace: 'explorer', // 'explorer' | 'article' | 'lab' | 'bench'
  selectedNodeId: 0,
  expandedSet: new Set([0]),
  vizMode: 'tree', // 'tree' | 'icicle'
  icicleSizeBy: 'records',
  treeFilter: '',
  expTab: 'articles', // 'articles' | 'exemplars' | 'outliers' | 'embeddings'
  expPage: 0,
  expPageFilter: '',
  currentArticle: null, // { article, decodedBytes, sfxBytes, codecPath, codecId, leafId }
  articleTab: 'rendered', // 'rendered' | 'raw' | 'surprisal' | 'pareto' | 'histogram'
};

let embCtrl = null;
let surprisalCtrl = null;
let paretoCtrl = null;
let histogramCtrl = null;
let workshopCtrl = null;
let benchCtrl = null;
let wikiDemoLoadPromise = null;

function ensureWikiDemoLoaded() {
  if (state.wikiSource || state.treeStore) return Promise.resolve();
  if (!wikiDemoLoadPromise) {
    wikiDemoLoadPromise = activateWikiSource(new ExplodedUrlSource(DEFAULT_WIKI_URL), {
      silentOnMissing: true,
      isReferenceDemo: true,
    }).finally(() => {
      wikiDemoLoadPromise = null;
    });
  }
  return wikiDemoLoadPromise;
}

function toast(msg, isError = false) {
  const el = $('toast');
  if (!el) return;
  el.textContent = msg;
  el.style.borderColor = isError ? 'var(--red)' : 'var(--accent)';
  el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(
    () => {
      el.hidden = true;
    },
    isError ? 4600 : 3000
  );
}

function showProgress(label, frac) {
  const wrap = $('progress-bar-wrap');
  if (!wrap) return;
  wrap.hidden = false;
  $('progress-label').textContent = label;
  $('progress-fill').style.width = `${Math.max(3, Math.min(100, frac * 100)).toFixed(1)}%`;
}

function hideProgress() {
  const wrap = $('progress-bar-wrap');
  if (wrap) wrap.hidden = true;
}

function renderMarkdownToHtml(md) {
  if (window.marked && typeof window.marked.parse === 'function') {
    return window.marked.parse(md, { gfm: true, breaks: false });
  }
  return md
    .split(/\n\n+/)
    .map((block) => {
      const h = block.match(/^(#{2,6})\s+(.+)$/);
      if (h) return `<h${h[1].length}>${escHtml(h[2])}</h${h[1].length}>`;
      return `<p>${escHtml(block)}</p>`;
    })
    .join('\n');
}

// --- Layout Persistence & Resizable Sidebar ---

function isMobileLayout() {
  return typeof window !== 'undefined' && window.matchMedia(MOBILE_LAYOUT_QUERY).matches;
}

function getMaxSidebarWidth() {
  const vw = window.innerWidth || 1280;
  return Math.max(MIN_SIDEBAR_WIDTH, Math.min(MAX_SIDEBAR_WIDTH, Math.floor(vw * 0.45)));
}

function clampSidebarWidth(width) {
  const n = typeof width === 'number' && Number.isFinite(width) ? width : DEFAULT_SIDEBAR_WIDTH;
  return Math.round(Math.min(Math.max(n, MIN_SIDEBAR_WIDTH), getMaxSidebarWidth()));
}

function loadLayoutState() {
  try {
    const raw = localStorage.getItem(LAYOUT_STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (typeof parsed !== 'object' || parsed === null) return;
    if (typeof parsed.sidebarCollapsed === 'boolean') {
      layoutState.sidebarCollapsed = parsed.sidebarCollapsed;
    }
    if (typeof parsed.sidebarWidth === 'number' && Number.isFinite(parsed.sidebarWidth)) {
      layoutState.sidebarWidth = parsed.sidebarWidth;
    }
  } catch {
    try {
      localStorage.removeItem(LAYOUT_STORAGE_KEY);
    } catch {
      // Storage unavailable
    }
  }
}

function saveLayoutState() {
  try {
    localStorage.setItem(
      LAYOUT_STORAGE_KEY,
      JSON.stringify({
        version: 1,
        sidebarCollapsed: layoutState.sidebarCollapsed,
        sidebarWidth: Math.round(layoutState.sidebarWidth),
      })
    );
  } catch {
    // Storage unavailable or quota exceeded
  }
}

function applyLayoutState({ persist = false } = {}) {
  const shell = $('studio-shell');
  const toggleBtn = $('btn-toggle-sidebar');
  const splitter = $('sidebar-splitter');
  const mobile = isMobileLayout();
  const maxW = getMaxSidebarWidth();
  const clampedWidth = clampSidebarWidth(layoutState.sidebarWidth);

  if (shell) {
    shell.classList.toggle('sidebar-collapsed', layoutState.sidebarCollapsed);
    shell.style.setProperty('--sidebar-width', `${clampedWidth}px`);
  }
  if (toggleBtn) {
    const expanded = !layoutState.sidebarCollapsed;
    toggleBtn.setAttribute('aria-expanded', String(expanded));
    toggleBtn.title = expanded ? 'Collapse Tree Sidebar' : 'Expand Tree Sidebar';
  }
  if (splitter) {
    splitter.hidden = layoutState.sidebarCollapsed || mobile;
    splitter.setAttribute('aria-valuemin', String(MIN_SIDEBAR_WIDTH));
    splitter.setAttribute('aria-valuemax', String(maxW));
    splitter.setAttribute('aria-valuenow', String(clampedWidth));
  }
  if (persist) {
    saveLayoutState();
  }
}

function resetLayout() {
  layoutState.sidebarCollapsed = false;
  layoutState.sidebarWidth = DEFAULT_SIDEBAR_WIDTH;
  applyLayoutState({ persist: true });
  const docsMenu = $('docs-menu');
  if (docsMenu) docsMenu.open = false;
  setTimeout(() => embCtrl?.resize(), 50);
  toast('Layout reset to default');
}

function initLayoutControls() {
  loadLayoutState();
  applyLayoutState({ persist: false });

  const toggleBtn = $('btn-toggle-sidebar');
  if (toggleBtn) {
    toggleBtn.addEventListener('click', () => {
      const sidebar = $('studio-sidebar');
      const nextCollapsed = !layoutState.sidebarCollapsed;
      const hadFocus = nextCollapsed && sidebar && sidebar.contains(document.activeElement);
      layoutState.sidebarCollapsed = nextCollapsed;
      applyLayoutState({ persist: true });
      if (hadFocus) toggleBtn.focus();
      setTimeout(() => embCtrl?.resize(), 50);
    });
  }

  $('btn-reset-layout')?.addEventListener('click', () => resetLayout());

  const splitter = $('sidebar-splitter');
  if (splitter) {
    splitter.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || isMobileLayout() || layoutState.sidebarCollapsed) return;
      e.preventDefault();
      splitter.setPointerCapture(e.pointerId);
      const startX = e.clientX;
      const baseWidth = clampSidebarWidth(layoutState.sidebarWidth);
      splitter.classList.add('is-active');
      document.body.classList.add('is-resizing');

      const onMove = (ev) => {
        layoutState.sidebarWidth = clampSidebarWidth(baseWidth + (ev.clientX - startX));
        applyLayoutState({ persist: false });
      };
      const onEnd = () => {
        splitter.removeEventListener('pointermove', onMove);
        splitter.removeEventListener('pointerup', onEnd);
        splitter.removeEventListener('pointercancel', onEnd);
        splitter.classList.remove('is-active');
        document.body.classList.remove('is-resizing');
        layoutState.sidebarWidth = clampSidebarWidth(layoutState.sidebarWidth);
        applyLayoutState({ persist: true });
        setTimeout(() => embCtrl?.resize(), 30);
      };

      splitter.addEventListener('pointermove', onMove);
      splitter.addEventListener('pointerup', onEnd);
      splitter.addEventListener('pointercancel', onEnd);
    });

    splitter.addEventListener('keydown', (e) => {
      if (isMobileLayout() || layoutState.sidebarCollapsed) return;
      const step = e.shiftKey ? 64 : 16;
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        layoutState.sidebarWidth = clampSidebarWidth(
          clampSidebarWidth(layoutState.sidebarWidth) + step
        );
        applyLayoutState({ persist: true });
        setTimeout(() => embCtrl?.resize(), 30);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        layoutState.sidebarWidth = clampSidebarWidth(
          clampSidebarWidth(layoutState.sidebarWidth) - step
        );
        applyLayoutState({ persist: true });
        setTimeout(() => embCtrl?.resize(), 30);
      } else if (e.key === 'Enter') {
        e.preventDefault();
        layoutState.sidebarWidth = DEFAULT_SIDEBAR_WIDTH;
        applyLayoutState({ persist: true });
        setTimeout(() => embCtrl?.resize(), 30);
      }
    });

    splitter.addEventListener('dblclick', () => {
      if (isMobileLayout() || layoutState.sidebarCollapsed) return;
      layoutState.sidebarWidth = DEFAULT_SIDEBAR_WIDTH;
      applyLayoutState({ persist: true });
      setTimeout(() => embCtrl?.resize(), 30);
    });
  }

  let resizeRaf = 0;
  window.addEventListener('resize', () => {
    if (resizeRaf) return;
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = 0;
      applyLayoutState({ persist: false });
    });
  });
}

// --- Workspace & URL Routing ---

function setWorkspace(ws, { pushHash = true, focusTab = false } = {}) {
  state.workspace = ws;
  document.querySelectorAll('[data-ws]').forEach((btn) => {
    const isActive = btn.dataset.ws === ws;
    btn.classList.toggle('active', isActive);
    btn.setAttribute('aria-selected', String(isActive));
    btn.tabIndex = isActive ? 0 : -1;
    if (isActive && focusTab) btn.focus();
  });
  for (const id of ['explorer', 'article', 'lab', 'bench']) {
    const panel = $(`ws-${id}`);
    if (!panel) continue;
    const isActive = ws === id;
    panel.hidden = !isActive;
    panel.classList.toggle('active', isActive);
  }

  if ((ws === 'explorer' || ws === 'article') && !state.wikiSource && !state.treeStore) {
    void ensureWikiDemoLoaded();
  }
  if (ws === 'explorer' && state.expTab === 'embeddings') {
    setTimeout(() => embCtrl?.resize(), 30);
  }
  if (ws === 'lab') {
    workshopCtrl?.setHasActiveArticle(!!state.currentArticle);
    workshopCtrl?.render();
  }
  if (pushHash) syncUrlHash();
}

function syncUrlHash() {
  const p = new URLSearchParams();
  p.set('view', state.workspace);
  if (state.workspace === 'explorer') {
    p.set('node', String(state.selectedNodeId));
    if (state.expTab !== 'articles') p.set('sub', state.expTab);
  } else if (state.workspace === 'article' && state.currentArticle) {
    p.set('title', state.currentArticle.article.title);
    if (state.articleTab !== 'rendered') p.set('tab', state.articleTab);
  } else if (state.workspace === 'bench' && benchCtrl) {
    p.set('tab', benchCtrl.activeSubTab);
  }
  const next = `#${p.toString()}`;
  if (window.location.hash !== next) {
    history.replaceState(null, '', next);
  }
}

function applyHashFromUrl() {
  const raw = (window.location.hash || '').replace(/^#/, '');
  if (!raw) return;
  if (raw === 'workbench') {
    setWorkspace('bench', { pushHash: false });
    return;
  }
  if (raw === 'workshop') {
    setWorkspace('lab', { pushHash: false });
    return;
  }
  if (!raw.includes('=')) {
    // Legacy `#Article_Title` link
    const title = decodeURIComponent(raw).replace(/_/g, ' ');
    openArticleByTitle(title);
    return;
  }
  const p = new URLSearchParams(raw);
  const view = p.get('view') || 'explorer';
  if (p.has('node')) {
    const nid = Number(p.get('node'));
    if (Number.isFinite(nid)) selectTreeNode(nid, { switchView: false });
  }
  if (p.has('sub')) setExplorerTab(p.get('sub'));
  if (view === 'article' && p.get('title')) {
    openArticleByTitle(p.get('title'), { tab: p.get('tab') || 'rendered' });
    return;
  }
  if (view === 'bench' && p.get('tab') && benchCtrl) {
    benchCtrl.setSubTab(p.get('tab'));
  }
  setWorkspace(view, { pushHash: false });
}

// --- Active Codec Pill & Library Sync ---

function syncActiveCodecUi() {
  const act = state.codecStore?.getActive();
  const pill = $('active-codec-pill');
  const exportBtn = $('btn-export-ecdc');
  if (!act) {
    pill.textContent = 'No codec';
    pill.classList.remove('ready');
    exportBtn.disabled = true;
  } else {
    const tag = act.generation ? `v${act.generation}` : act.source;
    pill.textContent = `${act.name} (${tag})`;
    pill.classList.add('ready');
    exportBtn.disabled = false;
  }
  syncBasketBadges();
}

function syncBasketBadges() {
  const pos = workshopCtrl?.getBasketCount() ?? 0;
  const neg = workshopCtrl?.getNegativeCount() ?? 0;
  const custom = workshopCtrl?.getCustomCodec();
  const countStr = neg > 0 ? `+${pos}/-${neg}` : String(pos);
  $('topbar-basket-badge').textContent = custom ? `v${custom.generation}·${countStr}` : countStr;

  if (state.currentArticle) {
    const art = state.currentArticle.article;
    const inPos = workshopCtrl?.hasArticle(art);
    const inNeg = workshopCtrl?.hasNegative(art);
    const btnPos = $('btn-article-basket');
    const btnNeg = $('btn-article-negative');
    btnPos.textContent = inPos ? '✓ Pos' : '+ Pos';
    btnPos.classList.toggle('primary', !!inPos);
    btnNeg.textContent = inNeg ? '✓ Neg' : '− Neg';
    btnNeg.classList.toggle('active-neg', !!inNeg);
  }
}

// --- Tree Sidebar & Explorer ---

function renderTreeSidebar() {
  const container = $('tree-container');
  const ts = state.treeStore;
  if (!ts?.tree) {
    container.innerHTML =
      `<div class="empty-hint" style="margin:10px">` +
      `No Wikipedia tree overlay loaded yet.<br/><br/>` +
      `Build it with <code>./scripts/build-wiki-tree.sh</code> or attach a local <code>tree/</code> folder via <strong>Source…</strong>.` +
      `</div>`;
    return;
  }
  if (state.vizMode === 'tree') {
    renderTreeList(
      container,
      ts.tree,
      state.selectedNodeId,
      state.expandedSet,
      state.treeFilter,
      (id) => selectTreeNode(id, { switchView: true }),
      (id) => {
        if (state.expandedSet.has(id)) state.expandedSet.delete(id);
        else state.expandedSet.add(id);
        renderTreeSidebar();
      }
    );
  } else {
    renderIcicleChart(container, ts.tree, state.selectedNodeId, state.icicleSizeBy, (id) =>
      selectTreeNode(id, { switchView: true })
    );
  }
}

function expandPathToNode(nodeId) {
  const ts = state.treeStore;
  if (!ts) return;
  for (const anc of ts.getAncestors(nodeId)) {
    state.expandedSet.add(anc.id);
  }
}

function selectTreeNode(nodeId, { switchView = false } = {}) {
  const ts = state.treeStore;
  if (!ts?.getNode(nodeId)) return;
  state.selectedNodeId = nodeId;
  state.expPage = 0;
  expandPathToNode(nodeId);
  renderTreeSidebar();
  renderExplorerNodeHeader();
  if (state.expTab === 'embeddings') {
    embCtrl?.recompute();
  } else {
    renderExplorerArticleList();
  }
  if (switchView) setWorkspace('explorer');
  else syncUrlHash();
}

function renderExplorerNodeHeader() {
  const ts = state.treeStore;
  const node = ts?.getNode(state.selectedNodeId);
  const bcEl = $('node-breadcrumb');
  const titleEl = $('node-title');
  const statsEl = $('node-stats-row');
  const wordsEl = $('node-words-row');

  if (!node) {
    bcEl.innerHTML = '';
    titleEl.textContent = 'Wikipedia Archive (No Tree Overlay)';
    statsEl.innerHTML = state.wikiSource
      ? `<span class="stat-pill">${state.wikiSource.articles.length.toLocaleString()} articles indexed</span>`
      : '';
    wordsEl.innerHTML = '';
    $('btn-node-seed-pos').disabled = true;
    $('btn-node-seed-neg').disabled = true;
    $('btn-node-load-codec').disabled = true;
    return;
  }

  const ancestors = ts.getAncestors(node.id);
  bcEl.innerHTML = ancestors
    .map(
      (a, idx) =>
        `<button type="button" class="crumb-btn" data-crumb-node="${a.id}">${escHtml(
          a.id === 0 ? 'Root' : `#${a.id}`
        )}</button>${idx < ancestors.length - 1 ? '<span>&rsaquo;</span>' : ''}`
    )
    .join('');
  bcEl.querySelectorAll('[data-crumb-node]').forEach((b) => {
    b.addEventListener('click', () => selectTreeNode(Number(b.dataset.crumbNode)));
  });

  titleEl.textContent = ts.getNodeLabel(node.id);
  const bpb = node.codec?.bpb ?? node.bpb ?? node.mean_bpb ?? 0;
  const isLeaf = !node.children || node.children.length === 0;
  statsEl.innerHTML =
    `<span class="stat-pill">${isLeaf ? 'Leaf' : 'Branch'} · depth ${node.depth ?? 0}</span>` +
    `<span class="stat-pill">${formatCount(node.record_count ?? 0)} articles</span>` +
    `<span class="stat-pill">${formatBytes(node.raw_bytes ?? 0)}</span>` +
    `<span class="stat-pill" style="border-color:${bpbToColor(bpb)}">${bpb.toFixed(2)} bpb</span>`;

  const words = (node.top_words || []).slice(0, 14);
  wordsEl.innerHTML = words
    .map((w) => `<span class="word-chip">${escHtml(typeof w === 'string' ? w : w.word)}</span>`)
    .join('');

  $('btn-node-seed-pos').disabled = !state.wikiSource;
  $('btn-node-seed-neg').disabled = !state.wikiSource;
  $('btn-node-load-codec').disabled = !ts.hasNodeModel(node.id);
}

function setExplorerTab(tab) {
  state.expTab = tab;
  document.querySelectorAll('[data-exp-tab]').forEach((b) => {
    b.classList.toggle('active', b.dataset.expTab === tab);
  });
  const isEmb = tab === 'embeddings';
  $('exp-article-list').hidden = isEmb;
  $('exp-pagination').hidden = isEmb || tab !== 'articles';
  $('exp-filter-wrap').hidden = isEmb;
  $('exp-embeddings-panel').hidden = !isEmb;

  if (isEmb) {
    embCtrl?.recompute();
    setTimeout(() => embCtrl?.resize(), 30);
  } else {
    renderExplorerArticleList();
  }
  syncUrlHash();
}

async function renderExplorerArticleList() {
  const listEl = $('exp-article-list');
  const src = state.wikiSource;
  const ts = state.treeStore;

  if (!src) {
    listEl.innerHTML = '<div class="empty-hint">Loading Wikipedia archive…</div>';
    return;
  }

  let rows = []; // [{ article, bpb, idx }]
  let totalCount = 0;

  if (!ts?.tree) {
    // Fallback without tree overlay: paginate index.json directly
    totalCount = src.articles.length;
    const start = state.expPage * PAGE_SIZE;
    const end = Math.min(totalCount, start + PAGE_SIZE);
    for (let i = start; i < end; i++) {
      rows.push({ article: src.articles[i], bpb: null, idx: i });
    }
  } else {
    const node = ts.getNode(state.selectedNodeId);
    if (!node) return;

    if (state.expTab === 'exemplars' || state.expTab === 'outliers') {
      const items =
        state.expTab === 'exemplars'
          ? node.exemplar_line_ids || node.exemplars || []
          : node.outlier_line_ids || node.outliers || [];
      totalCount = items.length;
      for (const item of items) {
        const idx = typeof item === 'number' ? item : item.line_id;
        const bpb = typeof item === 'object' ? item.bpb : ts.getBpbForArticleIndex(idx);
        const art = ts.getArticleByIndex(idx);
        if (art) rows.push({ article: art, bpb, idx });
      }
    } else {
      totalCount = node.record_count ?? 0;
      const startOffset = (node.member_start ?? 0) + state.expPage * PAGE_SIZE;
      const count = Math.min(PAGE_SIZE, Math.max(0, totalCount - state.expPage * PAGE_SIZE));
      const { lineIds, bpbs } = await ts.getMembers(startOffset, count);
      for (let i = 0; i < lineIds.length; i++) {
        const idx = lineIds[i];
        const art = ts.getArticleByIndex(idx);
        if (art) rows.push({ article: art, bpb: bpbs ? bpbs[i] : null, idx });
      }
    }
  }

  const filter = state.expPageFilter.trim().toLowerCase();
  if (typeof src.readRecordBytes === 'function') {
    await Promise.all(
      rows.map(async (r) => {
        if (!r.article._hydrated) {
          try {
            await src.readRecordBytes(r.idx, ts);
          } catch {
            // Keep fallback title
          }
        }
      })
    );
  }
  if (filter) {
    rows = rows.filter((r) => r.article.title.toLowerCase().includes(filter));
  }

  const unit = isWikiMode() ? 'articles' : 'records';
  const totalPages = Math.max(1, Math.ceil(totalCount / PAGE_SIZE));
  $('page-info').textContent =
    `Page ${state.expPage + 1} / ${totalPages} (${totalCount.toLocaleString()} ${unit})`;
  $('btn-prev-page').disabled = state.expPage <= 0;
  $('btn-next-page').disabled = state.expPage + 1 >= totalPages;

  if (!rows.length) {
    listEl.innerHTML = `<div class="empty-hint">No ${unit} match this view/filter.</div>`;
    return;
  }

  listEl.innerHTML = rows
    .map((r, i) => {
      const art = r.article;
      const bpbStr = r.bpb != null ? ` · ${r.bpb.toFixed(2)} bpb` : '';
      const szStr = art.sfxBytes
        ? fmtBytes(art.sfxBytes)
        : art.rawBytes
          ? fmtBytes(art.rawBytes)
          : '';
      const inPos = workshopCtrl?.hasArticle(art);
      const inNeg = workshopCtrl?.hasNegative(art);
      return `<div class="exp-art-row">
        <div class="exp-art-main">
          <a class="exp-art-title" data-open-idx="${i}">${escHtml(art.title)}</a>
          <div class="exp-art-meta">${escHtml(szStr)}${escHtml(bpbStr)}${art.codecId ? ` · ${escHtml(art.codecId)}` : ''}</div>
        </div>
        <div class="exp-art-actions">
          <button type="button" class="btn small ${inPos ? 'primary' : ''}" data-pos-idx="${i}">${inPos ? '✓ Pos' : '+ Pos'}</button>
          <button type="button" class="btn small btn-neg ${inNeg ? 'active-neg' : ''}" data-neg-idx="${i}">${inNeg ? '✓ Neg' : '− Neg'}</button>
        </div>
      </div>`;
    })
    .join('');

  listEl.querySelectorAll('[data-open-idx]').forEach((a) => {
    a.addEventListener('click', (e) => {
      e.preventDefault();
      openArticle(rows[Number(a.dataset.openIdx)].article);
    });
  });
  listEl.querySelectorAll('[data-pos-idx]').forEach((b) => {
    b.addEventListener('click', () => {
      const art = rows[Number(b.dataset.posIdx)].article;
      workshopCtrl?.toggleArticle(art);
      renderExplorerArticleList();
    });
  });
  listEl.querySelectorAll('[data-neg-idx]').forEach((b) => {
    b.addEventListener('click', () => {
      const art = rows[Number(b.dataset.negIdx)].article;
      workshopCtrl?.toggleNegative(art);
      renderExplorerArticleList();
    });
  });
}

// --- Article Reader ---

function setArticleTab(tab) {
  state.articleTab = tab;
  $('btn-view-rendered').classList.toggle('active', tab === 'rendered');
  $('btn-view-raw').classList.toggle('active', tab === 'raw');
  $('btn-view-surprisal').classList.toggle('active', tab === 'surprisal');
  $('btn-view-pareto').classList.toggle('active', tab === 'pareto');
  $('btn-view-histogram').classList.toggle('active', tab === 'histogram');

  const isDoc = tab === 'rendered' || tab === 'raw';
  $('article-content-grid').hidden = !isDoc;
  $('article-body').hidden = tab !== 'rendered';
  $('article-raw').hidden = tab !== 'raw';
  $('article-surprisal-panel').hidden = tab !== 'surprisal';
  $('article-pareto-panel').hidden = tab !== 'pareto';
  $('article-histogram-panel').hidden = tab !== 'histogram';

  if (tab === 'surprisal') surprisalCtrl?.analyze();
  if (tab === 'pareto') paretoCtrl?.render();
  if (tab === 'histogram') histogramCtrl?.render();
  syncUrlHash();
}

function isWikiMode() {
  const fmt = state.wikiSource?.recordFormat;
  if (fmt) return fmt === 'wikitext';
  return (
    state.wikiSource?.kind === 'url' ||
    state.wikiSource?.kind === 'tar' ||
    state.wikiSource?.kind === 'ecar'
  );
}

function syncDatasetChrome() {
  const wiki = isWikiMode();
  const count = state.wikiSource?.articles?.length ?? 0;
  const label = state.wikiSource?.label || 'Entropy Codec Studio';
  const nounSing = wiki ? 'Article' : 'Record';
  const nounPlur = wiki ? 'Articles' : 'Records';

  const isPathLike = !label || label.startsWith('./') || label.startsWith('/');
  document.title =
    state.wikiSource && !isPathLike ? `ecdc — ${label}` : 'ecdc — Entropy Codec Studio';
  if ($('nav-ws-article')) $('nav-ws-article').textContent = nounSing;
  if ($('exp-tab-records')) $('exp-tab-records').textContent = nounPlur;
  if ($('emb-scope-all-opt')) {
    $('emb-scope-all-opt').textContent = wiki ? 'Scope: Whole Wikipedia' : 'Scope: Whole Dataset';
  }
  if ($('search-input')) {
    $('search-input').placeholder = count
      ? `Search ${count.toLocaleString()} ${nounPlur.toLowerCase()} (press /)…`
      : `Search ${nounPlur.toLowerCase()} (press /)…`;
  }
  if ($('record-empty-title')) $('record-empty-title').textContent = `No ${nounSing} Selected`;
  if ($('btn-empty-random')) $('btn-empty-random').textContent = `Open Random ${nounSing}`;

  const banner = $('demo-banner');
  if (banner) {
    const dismissed = sessionStorage.getItem('ecdc_demo_banner_dismissed') === '1';
    banner.hidden = !(state.wikiSource?.isReferenceDemo && !dismissed);
  }
}

async function decodeArticlePayload(article) {
  if (!state.wikiSource) throw new Error('Dataset not ready');
  if (typeof state.wikiSource.decodeRecord === 'function') {
    return state.wikiSource.decodeRecord(article, state.treeStore);
  }
  if (!state.decoder) throw new Error('Archive decoder not ready');
  return state.decoder.decodeArticle(state.wikiSource, article);
}

async function openArticleByTitle(title, { tab = 'rendered' } = {}) {
  if (!state.wikiSource) return;
  const resolved = state.wikiSource.resolveTitle
    ? state.wikiSource.resolveTitle(title)
    : { article: state.wikiSource.findByTitle?.(title), redirectedFrom: null };
  if (!resolved?.article) {
    toast(`Article not found: "${title}"`, true);
    return;
  }
  await openArticle(resolved.article, { redirectedFrom: resolved.redirectedFrom, tab });
}

async function openArticle(article, { redirectedFrom = null, tab = 'rendered' } = {}) {
  if (!article || !state.wikiSource) return;
  setWorkspace('article');
  $('article-empty').hidden = true;
  $('article-view').hidden = false;
  $('article-title').textContent = article.title;
  $('article-telemetry').textContent = 'Decoding in WebAssembly…';

  try {
    const t0 = performance.now();
    const dec = await decodeArticlePayload(article);
    const dt = performance.now() - t0;
    const artIdx = state.articleIndexByPath.get(article.path);
    const leafId = state.treeStore ? state.treeStore.getLeafIdForArticleIndex(artIdx) : -1;

    state.currentArticle = {
      article,
      decodedBytes: dec.bytes,
      sfxBytes: dec.sfxBytes ?? article.sfxBytes ?? 0,
      codecPath: dec.codecPath || null,
      codecId: dec.codecId || article.codecId || null,
      leafId,
    };

    // Highlight leaf in sidebar & render Tree Breadcrumb
    const bcEl = $('article-breadcrumb');
    if (state.treeStore && leafId >= 0) {
      const anc = state.treeStore.getAncestors(leafId);
      bcEl.innerHTML = anc
        .map(
          (a, idx) =>
            `<button type="button" class="crumb-btn" data-art-crumb="${a.id}">${escHtml(
              a.id === 0 ? 'Root' : state.treeStore.getNodeLabel(a.id)
            )}</button>${idx < anc.length - 1 ? '<span>&rsaquo;</span>' : ''}`
        )
        .join('');
      bcEl.querySelectorAll('[data-art-crumb]').forEach((b) => {
        b.addEventListener('click', () =>
          selectTreeNode(Number(b.dataset.artCrumb), { switchView: true })
        );
      });
      state.selectedNodeId = leafId;
      expandPathToNode(leafId);
      renderTreeSidebar();
    } else {
      bcEl.innerHTML = '';
    }

    const ratio = dec.sfxBytes > 0 ? dec.bytes.length / dec.sfxBytes : 0;
    $('article-telemetry').textContent =
      dec.sfxBytes > 0
        ? `${fmtBytes(dec.bytes.length)} raw · ${fmtBytes(dec.sfxBytes)} compressed (${ratio.toFixed(2)}×)` +
          (state.currentArticle.codecId ? ` · codec: ${state.currentArticle.codecId}` : '') +
          ` · ${dt.toFixed(1)} ms`
        : `${fmtBytes(dec.bytes.length)} raw` +
          (leafId >= 0 ? ` · cluster #${leafId}` : '') +
          ` · ${dt.toFixed(1)} ms`;

    const redirEl = $('redirect-banner');
    if (redirectedFrom) {
      redirEl.textContent = `Redirected from "${redirectedFrom}"`;
      redirEl.hidden = false;
    } else {
      redirEl.hidden = true;
    }

    const rawText = textDec.decode(dec.bytes);
    $('article-raw').textContent = rawText;

    const bodyEl = $('article-body');
    const ibEl = $('article-infobox');
    const catEl = $('article-categories');
    const fmt = state.wikiSource.recordFormat || (isWikiMode() ? 'wikitext' : 'text');

    if (fmt === 'wikitext') {
      const parsed = wikitextToMarkdown(rawText);
      bodyEl.innerHTML = renderMarkdownToHtml(parsed.markdown);
      bodyEl.querySelectorAll('a[href^="#"]').forEach((a) => {
        a.addEventListener('click', (e) => {
          e.preventDefault();
          const target = decodeURIComponent(a.getAttribute('href').slice(1)).replace(/_/g, ' ');
          openArticleByTitle(target);
        });
      });

      if (parsed.infobox && parsed.infobox.length) {
        ibEl.innerHTML =
          `<h3>${escHtml(article.title)}</h3><table>` +
          parsed.infobox
            .map(([k, v]) => `<tr><th>${escHtml(k)}</th><td>${escHtml(v)}</td></tr>`)
            .join('') +
          `</table>`;
        ibEl.hidden = false;
      } else {
        ibEl.hidden = true;
      }

      if (parsed.categories && parsed.categories.length) {
        catEl.innerHTML =
          `<strong>Categories:</strong> ` +
          parsed.categories.map((c) => `<span class="stat-pill">${escHtml(c)}</span>`).join(' ');
        catEl.hidden = false;
      } else {
        catEl.hidden = true;
      }
    } else if (fmt === 'jsonl' || fmt === 'json') {
      catEl.hidden = true;
      try {
        const obj = JSON.parse(rawText);
        bodyEl.innerHTML = `<pre class="record-pre">${escHtml(JSON.stringify(obj, null, 2))}</pre>`;
        if (obj && typeof obj === 'object' && !Array.isArray(obj)) {
          const rows = Object.entries(obj)
            .slice(0, 24)
            .map(([k, v]) => {
              const val = typeof v === 'object' && v !== null ? JSON.stringify(v) : String(v ?? '');
              const shortVal = val.length > 80 ? `${val.slice(0, 77)}…` : val;
              return `<tr><th>${escHtml(k)}</th><td>${escHtml(shortVal)}</td></tr>`;
            })
            .join('');
          ibEl.innerHTML = `<h3>Fields</h3><table>${rows}</table>`;
          ibEl.hidden = !rows;
        } else {
          ibEl.hidden = true;
        }
      } catch {
        bodyEl.innerHTML = `<pre class="record-pre">${escHtml(rawText)}</pre>`;
        ibEl.hidden = true;
      }
    } else if (fmt === 'markdown') {
      bodyEl.innerHTML = renderMarkdownToHtml(rawText);
      ibEl.hidden = true;
      catEl.hidden = true;
    } else {
      bodyEl.innerHTML = `<pre class="record-pre">${escHtml(rawText)}</pre>`;
      ibEl.hidden = true;
      catEl.hidden = true;
    }

    const artAnalysisPayload = {
      key: article.path,
      title: article.title,
      bytes: dec.bytes,
      leafId,
      archiveCodecPath: state.currentArticle.codecPath,
      archiveCodecId: state.currentArticle.codecId,
    };
    surprisalCtrl?.setArticle(artAnalysisPayload);
    paretoCtrl?.setArticle(artAnalysisPayload);
    histogramCtrl?.setArticle(artAnalysisPayload);

    syncBasketBadges();
    setArticleTab(tab);
  } catch (err) {
    $('article-telemetry').textContent = `Decode error: ${err.message}`;
    toast(`Failed to decode "${article.title}": ${err.message}`, true);
  }
}

// --- Source Loading (Wiki Archive + Tree Overlay) ---

async function activateDatasetFolder(folder, { label = null, silentOnMissing = false } = {}) {
  try {
    const src = new DatasetFolderSource(folder, { label });
    showProgress(`Opening ${src.label}…`, 0.15);
    const info = await src.open();
    state.wikiSource = src;
    state.currentArticle = null;
    state.articleIndexByPath.clear();
    for (let i = 0; i < src.articles.length; i++) {
      state.articleIndexByPath.set(src.articles[i].path, i);
    }

    $('search-input').disabled = !src.articles.length;
    $('btn-random').disabled = !src.articles.length;
    $('source-badge').textContent = `${info.articleCount.toLocaleString()} records`;
    $('source-badge').hidden = false;
    $('source-info').innerHTML =
      `<strong>${escHtml(src.label)}</strong><br/>` +
      `${info.articleCount.toLocaleString()} records · format: ${escHtml(src.recordFormat)}` +
      (info.codecCount ? ` · ${info.codecCount} node codecs` : '');

    workshopCtrl?.resetForNewSource();
    syncDatasetChrome();
    await activateTreeOverlay(folder, { silent: false });
    hideProgress();
    return true;
  } catch (err) {
    hideProgress();
    if (!silentOnMissing) toast(`Dataset load failed: ${err.message}`, true);
    log.warn('Dataset load failed', { error: err.message });
    return false;
  }
}

async function activateWikiSource(
  newSource,
  { treeFolder = null, silentOnMissing = false, isReferenceDemo = false } = {}
) {
  try {
    newSource.isReferenceDemo = isReferenceDemo;
    newSource.recordFormat = newSource.recordFormat || 'wikitext';
    showProgress(`Opening ${newSource.label}…`, 0.1);
    const info = await newSource.open(({ scanned, offset, totalSize }) => {
      const pct = totalSize > 0 ? offset / totalSize : 0.6;
      showProgress(`Indexing ${newSource.label}: ${scanned.toLocaleString()} entries…`, pct);
    });
    state.wikiSource = newSource;
    state.currentArticle = null;
    state.decoder.clearCache();
    if (typeof newSource.loadCompressedRedirects === 'function') {
      info.redirectCount = await newSource.loadCompressedRedirects(state.decoder);
    }

    state.articleIndexByPath.clear();
    for (let i = 0; i < newSource.articles.length; i++) {
      state.articleIndexByPath.set(newSource.articles[i].path, i);
    }

    $('search-input').disabled = !newSource.articles.length;
    $('btn-random').disabled = !newSource.articles.length;
    $('source-badge').textContent = `${info.articleCount.toLocaleString()} articles`;
    $('source-badge').hidden = false;
    $('source-info').innerHTML =
      `<strong>${escHtml(newSource.label)}</strong><br/>` +
      `${info.articleCount.toLocaleString()} articles · ${info.codecCount} codecs` +
      (info.redirectCount ? ` · ${info.redirectCount.toLocaleString()} redirects` : '');

    workshopCtrl?.resetForNewSource();
    syncDatasetChrome();

    // Attempt to load Tree Overlay automatically
    if (treeFolder) {
      await activateTreeOverlay(treeFolder);
    } else if (newSource.kind === 'url') {
      const treeUrl = newSource.baseUrl.replace(/\/+$/, '') + '/tree';
      await activateTreeOverlay(new HttpTreeFolder(treeUrl), { silent: true });
    } else {
      state.treeStore = null;
      renderTreeSidebar();
      renderExplorerNodeHeader();
      renderExplorerArticleList();
    }

    hideProgress();
    toast(`Loaded ${info.articleCount.toLocaleString()} Wikipedia articles`);
  } catch (err) {
    hideProgress();
    if (!silentOnMissing) toast(`Archive load failed: ${err.message}`, true);
    log.warn('Archive load failed', { error: err.message });
  }
}

async function activateTreeOverlay(folder, { silent = false } = {}) {
  try {
    const store = new WikiTreeStore(folder, () => state.wikiSource);
    const summary = await store.open();
    state.treeStore = store;
    state.selectedNodeId = 0;
    state.expandedSet = new Set([0]);
    state.expPage = 0;

    // Populate embedding selector
    embCtrl.setSources(new Map(store.embeddings));
    syncEmbSourceSelect();

    const unit = isWikiMode() ? 'articles' : 'records';
    $('source-badge').textContent =
      `${summary.articleCount.toLocaleString()} ${unit} · ${summary.leafCount} clusters`;
    renderTreeSidebar();
    renderExplorerNodeHeader();
    renderExplorerArticleList();
    if (!silent) {
      const dsName = store.manifest?.name || 'Entropy tree';
      toast(
        `Loaded ${dsName} (${summary.leafCount} leaves, ${summary.embeddingCount} embeddings, ${summary.modelCount} node codecs)`
      );
    }
  } catch (err) {
    state.treeStore = null;
    renderTreeSidebar();
    renderExplorerNodeHeader();
    renderExplorerArticleList();
    if (!silent) toast(`Tree overlay failed: ${err.message}`, true);
    log.info('No tree overlay found at default path', { error: err.message });
  }
}

function syncEmbSourceSelect() {
  const sel = $('emb-source-select');
  sel.innerHTML = '';
  if (!embCtrl?.sources.size) {
    sel.innerHTML = '<option value="">No .ltemb loaded</option>';
    return;
  }
  for (const key of embCtrl.sources.keys()) {
    const opt = document.createElement('option');
    opt.value = key;
    opt.textContent = key;
    if (key === embCtrl.activeSourceKey) opt.selected = true;
    sel.appendChild(opt);
  }
}

// --- Search ---

function bindSearch() {
  const input = $('search-input');
  const drop = $('search-results');

  const renderHits = () => {
    const q = input.value.trim().toLowerCase();
    if (!q || !state.wikiSource) {
      drop.hidden = true;
      return;
    }
    const arts = state.wikiSource.articles;
    const prefix = [];
    const sub = [];
    for (let i = 0; i < arts.length && prefix.length + sub.length < 30; i++) {
      const lower = arts[i].title.toLowerCase();
      if (lower.startsWith(q)) prefix.push({ art: arts[i], idx: i });
      else if (lower.includes(q)) sub.push({ art: arts[i], idx: i });
    }
    const hits = [...prefix, ...sub].slice(0, 20);
    if (!hits.length) {
      drop.innerHTML = '<div class="search-item muted">No matching articles</div>';
      drop.hidden = false;
      return;
    }
    drop.innerHTML = hits
      .map((h, i) => {
        const leafId = state.treeStore ? state.treeStore.getLeafIdForArticleIndex(h.idx) : -1;
        const clusterBadge =
          leafId >= 0
            ? `<button type="button" class="crumb-btn" data-hit-leaf="${leafId}">${escHtml(state.treeStore.getNodeLabel(leafId))}</button>`
            : '';
        return `<div class="search-item" data-hit-idx="${i}">
          <span>${escHtml(h.art.title)}</span>
          <span style="display:flex;gap:6px;align-items:center">${clusterBadge}</span>
        </div>`;
      })
      .join('');
    drop.hidden = false;

    drop.querySelectorAll('[data-hit-leaf]').forEach((b) => {
      b.addEventListener('click', (e) => {
        e.stopPropagation();
        drop.hidden = true;
        selectTreeNode(Number(b.dataset.hitLeaf), { switchView: true });
      });
    });
    drop.querySelectorAll('[data-hit-idx]').forEach((row) => {
      row.addEventListener('click', () => {
        drop.hidden = true;
        openArticle(hits[Number(row.dataset.hitIdx)].art);
      });
    });
  };

  input.addEventListener('input', renderHits);
  input.addEventListener('focus', renderHits);
  document.addEventListener('click', (e) => {
    if (!drop.contains(e.target) && e.target !== input) drop.hidden = true;
  });
  document.addEventListener('keydown', (e) => {
    if (
      e.key === '/' &&
      document.activeElement?.tagName !== 'INPUT' &&
      document.activeElement?.tagName !== 'TEXTAREA'
    ) {
      e.preventDefault();
      input.focus();
      input.select();
    }
  });
}

// --- Bootstrap ---

async function boot() {
  try {
    state.backend = await connectBackend();
    state.wasm =
      state.backend.mode === 'wasm' ? state.backend : await WasmBackend.init('./ecdc.wasm');
    const badge = $('backend-badge');
    badge.textContent = state.backend.mode === 'native' ? 'Native + WASM' : 'WASM';
    badge.classList.add('ready');
  } catch (err) {
    $('backend-badge').textContent = 'WASM Error';
    toast(err.message, true);
    return;
  }

  state.decoder = new WasmSfxDecoder(state.wasm);
  state.codecStore = new ActiveCodecStore({ backend: state.backend, wasm: state.wasm });
  state.codecStore.onChange(() => syncActiveCodecUi());

  state.library = new CodecLibraryManager(state.wasm);
  state.library
    .ensureCatalog()
    .then(() => {
      const entries = state.library.codecs || [];
      if (!entries.length) return;
      const sel = $('prebuilt-codec-select');
      sel.hidden = false;
      for (const e of entries.slice(0, 80)) {
        const opt = document.createElement('option');
        opt.value = e.id;
        opt.textContent = e.name || e.id;
        sel.appendChild(opt);
      }
    })
    .catch(() => {});

  // Embeddings controller
  embCtrl = new EmbeddingsViewController({
    canvas: $('emb-canvas'),
    tooltipEl: $('emb-tooltip'),
    legendEl: $('emb-legend'),
    statusEl: $('emb-status'),
    probeEl: $('emb-probe'),
    inspectorEl: $('emb-inspector'),
    getTree: () => state.treeStore?.tree || null,
    getSelectedNode: () => state.treeStore?.getNode(state.selectedNodeId) || null,
    getMapCache: () => state.treeStore,
    getDataReader: () => state.treeStore,
    getArticleLabel: (lineId) =>
      state.treeStore?.getArticleByIndex(lineId)?.title || `Article #${lineId}`,
    onOpenArticle: (art) => openArticle(art),
    onAddBasket: (art, isNeg) => {
      if (isNeg) workshopCtrl?.addNegative(art);
      else workshopCtrl?.addArticle(art);
      toast(`Added "${art.title}" to ${isNeg ? 'Negative' : 'Positive'} basket`);
    },
  });

  // Article inspection controllers
  surprisalCtrl = new ArticleSurprisalController({
    rootEl: $('article-surprisal-panel'),
    wasm: state.wasm,
    codecStore: state.codecStore,
    getTreeStore: () => state.treeStore,
    getArchiveSource: () => state.wikiSource,
    loadArchiveCodec: (path) => state.decoder.loadArchiveCodec(state.wikiSource, path),
  });

  paretoCtrl = new ArticleParetoController({
    rootEl: $('article-pareto-panel'),
    library: state.library,
    wasm: state.wasm,
    getCustomCodec: () => state.codecStore.getActive(),
    getArchiveCodecs: () => state.wikiSource?.getCodecList?.() || [],
    loadArchiveCodec: (path) => state.decoder.loadArchiveCodec(state.wikiSource, path),
  });

  histogramCtrl = new ArticleHistogramController({
    rootEl: $('article-histogram-panel'),
    library: state.library,
    wasm: state.wasm,
    getParetoTopIds: () => paretoCtrl?.getTopCodecIds?.() || [],
    getCustomCodec: () => state.codecStore.getActive(),
    getArchiveCodecs: () => state.wikiSource?.getCodecList?.() || [],
    loadArchiveCodec: (path) => state.decoder.loadArchiveCodec(state.wikiSource, path),
  });

  // Custom Codec Workshop
  workshopCtrl = new CustomCodecWorkshop({
    rootEl: $('custom-codec-view'),
    wasm: state.wasm,
    decoder: state.decoder,
    getSource: () => state.wikiSource,
    onOpenArticle: (art) => openArticle(art),
    onBasketChanged: () => syncBasketBadges(),
    onCodecChanged: (codec) => {
      if (codec) {
        state.codecStore.setActive({
          handle: codec.handle,
          id: codec.id,
          name: codec.name,
          source: 'custom',
          info: codec.info,
          ecdcBytes: codec.ecdcBytes || null,
          generation: codec.generation,
          ownedByStore: false,
        });
      }
      syncBasketBadges();
    },
    onNegativeCodecChanged: (neg) => {
      state.codecStore.setNegative(
        neg ? { handle: neg.handle, name: neg.name, info: neg.info } : null
      );
    },
    onOpenTestBench: () => setWorkspace('bench'),
    onSeedFromTreeNode: async (isSiblingNeg) => {
      if (!state.treeStore) return toast('Load a Wikipedia tree overlay first.', true);
      const targetNode = isSiblingNeg
        ? state.treeStore.getSiblingNode(state.selectedNodeId) ||
          state.treeStore.getNode(state.selectedNodeId)
        : state.treeStore.getNode(state.selectedNodeId);
      if (!targetNode) return;
      const samples = await state.treeStore.getNodeSampleArticles(targetNode.id, 12);
      for (const art of samples) {
        if (isSiblingNeg) workshopCtrl.addNegative(art);
        else workshopCtrl.addArticle(art);
      }
      toast(
        `Seeded ${samples.length} articles from ${state.treeStore.getNodeLabel(targetNode.id)} into ${isSiblingNeg ? 'Negative' : 'Positive'} basket`
      );
    },
    renderMarkdown: renderMarkdownToHtml,
    toast: (m) => toast(m),
  });
  workshopCtrl.setBackButtonHandler(() => setWorkspace('article'));

  // Codec Test Bench
  benchCtrl = new BenchController({
    rootEl: $('bench-view'),
    backend: state.backend,
    wasm: state.wasm,
    codecStore: state.codecStore,
    getTreeStore: () => state.treeStore,
    getCurrentArticle: () => state.currentArticle,
    getSelectedNodeId: () => state.selectedNodeId,
    getBasketArticles: () => [...(workshopCtrl?.basket?.values() || [])],
    decodeArticle: (art) => decodeArticlePayload(art),
    onSelectTreeNode: (nid) => selectTreeNode(nid, { switchView: true }),
    toast,
  });

  bindUiEvents();
  bindSearch();
  initAboutAndPwa();

  // Auto-discover dataset in priority order:
  // 1. Explicit `?dataset=<url>` query param
  // 2. Native `ecdc ui --dataset <dir>` server mount (`/api/dataset`)
  // 3. Co-located static export bundle (`./manifest.json`)
  // 4. Hosted Wikipedia reference demo (`./wiki/data`)
  let loaded = false;
  const qs = new URLSearchParams(window.location.search);
  const queryDataset = qs.get('dataset');
  if (queryDataset) {
    loaded = await activateDatasetFolder(new HttpTreeFolder(queryDataset));
  }
  if (!loaded && state.backend?.mode === 'native') {
    try {
      const res = await fetch('/api/dataset');
      if (res.ok) {
        const dsInfo = await res.json();
        if (dsInfo?.mounted) {
          loaded = await activateDatasetFolder(new HttpTreeFolder(dsInfo.baseUrl || '/dataset'));
        }
      }
    } catch {
      // Fall through
    }
  }
  if (!loaded && window.location.hostname !== 'ecdc.cognotik.com') {
    try {
      const probeFolder = new HttpTreeFolder('.');
      const detected = await detectFolderManifest(probeFolder);
      if (detected.kind === 'dataset') {
        loaded = await activateDatasetFolder(probeFolder, { silentOnMissing: true });
      }
    } catch {
      // No root manifest.json; fall back to Wikipedia reference demo
    }
  }
  const isWikiPath = /^\/wiki(?:\/|$)/i.test(window.location.pathname);
  const rawHash = (window.location.hash || '').replace(/^#/, '');
  const hashParams = rawHash.includes('=') ? new URLSearchParams(rawHash) : null;
  const hashView = hashParams ? hashParams.get('view') : null;
  const wantsWikiOnBoot =
    isWikiPath ||
    (!qs.has('codec') &&
      Boolean(rawHash) &&
      (hashView === 'explorer' ||
        hashView === 'article' ||
        (!rawHash.includes('=') && rawHash !== 'workbench' && rawHash !== 'workshop')));
  if (!loaded && wantsWikiOnBoot) {
    await ensureWikiDemoLoaded();
  } else if (!loaded && !rawHash) {
    setWorkspace('bench', { pushHash: false });
  }
  applyHashFromUrl();
  window.addEventListener('hashchange', () => applyHashFromUrl());
}

function bindUiEvents() {
  initLayoutControls();

  // Workspace nav (WAI-ARIA tablist)
  const wsTabs = [...document.querySelectorAll('.workspace-nav [role="tab"][data-ws]')];
  wsTabs.forEach((btn) => {
    btn.addEventListener('click', () => setWorkspace(btn.dataset.ws));
  });
  const wsTablist = document.querySelector('.workspace-nav[role="tablist"]');
  if (wsTablist && wsTabs.length) {
    wsTablist.addEventListener('keydown', (e) => {
      const idx = wsTabs.indexOf(document.activeElement);
      if (idx < 0) return;
      let nextIdx = -1;
      if (e.key === 'ArrowRight') nextIdx = (idx + 1) % wsTabs.length;
      else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + wsTabs.length) % wsTabs.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = wsTabs.length - 1;
      if (nextIdx >= 0) {
        e.preventDefault();
        setWorkspace(wsTabs[nextIdx].dataset.ws, { focusTab: true });
      }
    });
  }

  // Sidebar visualization controls
  $('btn-viz-tree').addEventListener('click', () => {
    state.vizMode = 'tree';
    $('btn-viz-tree').classList.add('active');
    $('btn-viz-icicle').classList.remove('active');
    $('icicle-controls').hidden = true;
    renderTreeSidebar();
  });
  $('btn-viz-icicle').addEventListener('click', () => {
    state.vizMode = 'icicle';
    $('btn-viz-icicle').classList.add('active');
    $('btn-viz-tree').classList.remove('active');
    $('icicle-controls').hidden = false;
    renderTreeSidebar();
  });
  $('icicle-size-select').addEventListener('change', (e) => {
    state.icicleSizeBy = e.target.value;
    renderTreeSidebar();
  });
  $('tree-filter-input').addEventListener('input', (e) => {
    state.treeFilter = e.target.value;
    renderTreeSidebar();
  });

  // Explorer tabs & pagination
  document.querySelectorAll('[data-exp-tab]').forEach((btn) => {
    btn.addEventListener('click', () => setExplorerTab(btn.dataset.expTab));
  });
  $('exp-page-filter').addEventListener('input', (e) => {
    state.expPageFilter = e.target.value;
    renderExplorerArticleList();
  });
  $('btn-prev-page').addEventListener('click', () => {
    if (state.expPage > 0) {
      state.expPage--;
      renderExplorerArticleList();
    }
  });
  $('btn-next-page').addEventListener('click', () => {
    state.expPage++;
    renderExplorerArticleList();
  });

  // Node quick actions
  $('btn-node-seed-pos').addEventListener('click', async () => {
    if (!state.treeStore) return;
    const samples = await state.treeStore.getNodeSampleArticles(state.selectedNodeId, 12);
    for (const art of samples) workshopCtrl.addArticle(art);
    toast(`Added ${samples.length} exemplars from #${state.selectedNodeId} to Positive basket`);
  });
  $('btn-node-seed-neg').addEventListener('click', async () => {
    if (!state.treeStore) return;
    const samples = await state.treeStore.getNodeSampleArticles(state.selectedNodeId, 12);
    for (const art of samples) workshopCtrl.addNegative(art);
    toast(`Added ${samples.length} exemplars from #${state.selectedNodeId} to Negative basket`);
  });
  $('btn-node-load-codec').addEventListener('click', async () => {
    if (!state.treeStore) return;
    try {
      const entry = await state.codecStore.activateTreeNodeCodec(
        state.treeStore,
        state.selectedNodeId
      );
      toast(`Loaded Tree Node Codec: ${entry.name}`);
    } catch (err) {
      toast(err.message, true);
    }
  });

  // Embeddings toolbar
  $('emb-source-select').addEventListener('change', (e) => {
    embCtrl.activeSourceKey = e.target.value;
    embCtrl.recompute();
  });
  $('btn-load-ltemb').addEventListener('click', () => $('ltemb-file-input').click());
  $('ltemb-file-input').addEventListener('change', async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    try {
      const reader = new LtembReader({
        async readRange(off, len) {
          return new Uint8Array(await f.slice(off, Math.min(f.size, off + len)).arrayBuffer());
        },
      });
      await reader.open();
      embCtrl.addSource(f.name, reader);
      syncEmbSourceSelect();
      embCtrl.recompute();
    } catch (err) {
      toast(err.message, true);
    } finally {
      e.target.value = '';
    }
  });
  $('btn-emb-pca').addEventListener('click', () => {
    embCtrl.method = 'pca';
    $('btn-emb-pca').classList.add('active');
    $('btn-emb-tsne').classList.remove('active');
    $('emb-pca-axes').hidden = false;
    $('emb-perp-select').hidden = true;
    $('btn-emb-pause').hidden = true;
    embCtrl.recompute();
  });
  $('btn-emb-tsne').addEventListener('click', () => {
    embCtrl.method = 'tsne';
    $('btn-emb-tsne').classList.add('active');
    $('btn-emb-pca').classList.remove('active');
    $('emb-pca-axes').hidden = true;
    $('emb-perp-select').hidden = false;
    $('btn-emb-pause').hidden = false;
    embCtrl.recompute();
  });
  $('emb-preprocess-select').addEventListener('change', (e) => {
    embCtrl.preprocess = e.target.value;
    embCtrl.recompute();
  });
  $('emb-scope-select').addEventListener('change', (e) => {
    embCtrl.scope = e.target.value;
    embCtrl.recompute();
  });
  $('emb-color-select').addEventListener('change', (e) => {
    embCtrl.colorBy = e.target.value;
    embCtrl.recompute();
  });
  $('emb-sample-select').addEventListener('change', (e) => {
    embCtrl.sampleSize = Number(e.target.value);
    embCtrl.recompute();
  });
  $('emb-pca-axes').addEventListener('change', (e) => {
    embCtrl.pcaAxes = e.target.value.split(',').map(Number);
    embCtrl.recompute();
  });
  $('emb-perp-select').addEventListener('change', (e) => {
    embCtrl.perplexity = Number(e.target.value);
    embCtrl.recompute();
  });
  $('btn-emb-pause').addEventListener('click', () => {
    embCtrl.paused = !embCtrl.paused;
    $('btn-emb-pause').textContent = embCtrl.paused ? 'Resume' : 'Pause';
  });
  $('btn-emb-rotate').addEventListener('click', () => {
    const active = embCtrl.toggleAutoRotate();
    $('btn-emb-rotate').classList.toggle('primary', active);
  });
  $('btn-emb-reset').addEventListener('click', () => embCtrl.resetView());
  $('emb-loadings-toggle').addEventListener('change', (e) => {
    embCtrl.showLoadings = e.target.checked;
    embCtrl.draw();
  });

  // Article Reader buttons
  $('btn-view-rendered').addEventListener('click', () => setArticleTab('rendered'));
  $('btn-view-raw').addEventListener('click', () => setArticleTab('raw'));
  $('btn-view-surprisal').addEventListener('click', () => setArticleTab('surprisal'));
  $('btn-view-pareto').addEventListener('click', () => setArticleTab('pareto'));
  $('btn-view-histogram').addEventListener('click', () => setArticleTab('histogram'));
  $('btn-article-basket').addEventListener('click', () => {
    if (state.currentArticle) workshopCtrl.toggleArticle(state.currentArticle.article);
  });
  $('btn-article-negative').addEventListener('click', () => {
    if (state.currentArticle) workshopCtrl.toggleNegative(state.currentArticle.article);
  });
  $('btn-article-to-bench').addEventListener('click', () => setWorkspace('bench'));

  const openRandom = () => {
    if (!state.wikiSource?.articles.length) return;
    const idx = Math.floor(Math.random() * state.wikiSource.articles.length);
    openArticle(state.wikiSource.articles[idx]);
  };
  $('btn-random').addEventListener('click', openRandom);
  $('btn-empty-random').addEventListener('click', openRandom);

  // Top bar codec I/O & library picker
  $('prebuilt-codec-select').addEventListener('change', async (e) => {
    const id = e.target.value;
    if (!id) return;
    try {
      const meta = state.library.byId.get(id);
      if (!meta) throw new Error(`Library codec not found: ${id}`);
      const cRes = await fetch(state.library.codecUrl(meta));
      if (!cRes.ok) throw new Error(`HTTP ${cRes.status} loading ${id}`);
      const bytes = new Uint8Array(await cRes.arrayBuffer());
      let bpeBytes = null;
      const bUrl = state.library.bpeUrl(meta);
      if (bUrl) {
        const bRes = await fetch(bUrl);
        if (bRes.ok) bpeBytes = new Uint8Array(await bRes.arrayBuffer());
      }
      await state.codecStore.importEcdcBytes(bytes, {
        name: meta.name || id,
        source: 'library',
        id,
        bpeBytes,
      });
      toast(`Loaded library codec: ${meta.name || id}`);
    } catch (err) {
      toast(err.message, true);
    } finally {
      e.target.value = '';
    }
  });

  $('btn-import-ecdc').addEventListener('click', () => $('import-ecdc-input').click());
  $('import-ecdc-input').addEventListener('change', async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    try {
      const bytes = new Uint8Array(await f.arrayBuffer());
      await state.codecStore.importEcdcBytes(bytes, {
        name: f.name.replace(/\.ecdc$/i, ''),
        source: 'imported',
      });
      toast(`Imported ${f.name} (${fmtBytes(bytes.length)})`);
    } catch (err) {
      toast(err.message, true);
    } finally {
      e.target.value = '';
    }
  });

  $('btn-export-ecdc').addEventListener('click', async () => {
    try {
      const bytes = await state.codecStore.exportActiveEcdc();
      const act = state.codecStore.getActive();
      const slug = (act?.name || 'codec').toLowerCase().replace(/[^a-z0-9]+/g, '-');
      const blob = new Blob([bytes], { type: 'application/octet-stream' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `${slug}.ecdc`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1500);
      toast(`Exported ${slug}.ecdc (${fmtBytes(bytes.length)})`);
    } catch (err) {
      toast(err.message, true);
    }
  });

  // Source modal
  const dlg = $('source-dialog');
  $('btn-source-modal').addEventListener('click', () => dlg.showModal());
  $('modal-load-url').addEventListener('click', async () => {
    const url = $('modal-url-input').value.trim();
    if (!url) return;
    dlg.close();
    try {
      const folder = new HttpTreeFolder(url);
      const detected = await detectFolderManifest(folder);
      if (detected.kind === 'dataset') {
        await activateDatasetFolder(folder);
        return;
      }
    } catch {
      // Not a generic dataset manifest; try ExplodedUrlSource
    }
    await activateWikiSource(new ExplodedUrlSource(url));
  });
  $('modal-load-wiki-demo')?.addEventListener('click', async () => {
    dlg.close();
    await activateWikiSource(new ExplodedUrlSource(DEFAULT_WIKI_URL), { isReferenceDemo: true });
  });
  $('modal-pick-tar').addEventListener('click', () => {
    dlg.close();
    $('tar-file-input').click();
  });
  $('modal-pick-tree').addEventListener('click', () => {
    dlg.close();
    $('tree-folder-input').click();
  });
  $('tar-file-input').addEventListener('change', async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    try {
      const src = await createLocalArchiveSource(f, state.wasm);
      await activateWikiSource(src);
    } catch (err) {
      toast(err.message, true);
    } finally {
      e.target.value = '';
    }
  });
  $('tree-folder-input').addEventListener('change', async (e) => {
    if (!e.target.files?.length) return;
    const folder = new LocalTreeFolder(e.target.files);
    try {
      const detected = await detectFolderManifest(folder);
      if (detected.kind === 'dataset') {
        await activateDatasetFolder(folder);
      } else {
        await activateTreeOverlay(folder);
      }
    } catch {
      await activateTreeOverlay(folder);
    }
    e.target.value = '';
  });

  // Onboarding / Agent Kit modal & Reference Demo banner
  const kitDlg = $('kit-dialog');
  $('btn-kit-modal')?.addEventListener('click', () => kitDlg?.showModal());
  $('btn-kit-close')?.addEventListener('click', () => kitDlg?.close());
  $('btn-kit-open-folder')?.addEventListener('click', () => {
    kitDlg?.close();
    $('tree-folder-input').click();
  });
  $('btn-copy-install')?.addEventListener('click', async () => {
    const text = $('kit-cmd-install')?.textContent?.trim() || '';
    if (text) {
      await navigator.clipboard.writeText(text);
      toast('Copied install.sh command');
    }
  });
  $('btn-copy-analyze')?.addEventListener('click', async () => {
    const text = $('kit-cmd-analyze')?.textContent?.trim() || '';
    if (text) {
      await navigator.clipboard.writeText(text);
      toast('Copied ecdc-analyze.mjs commands');
    }
  });
  $('btn-demo-analyze')?.addEventListener('click', () => kitDlg?.showModal());
  $('btn-demo-dismiss')?.addEventListener('click', () => {
    sessionStorage.setItem('ecdc_demo_banner_dismissed', '1');
    if ($('demo-banner')) $('demo-banner').hidden = true;
  });
}

function initAboutAndPwa() {
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }
  const aboutDlg = $('about-dialog');
  $('btn-about').addEventListener('click', () => {
    const act = state.codecStore?.getActive();
    $('about-runtime-info').textContent =
      `Backend: ${state.backend?.mode || 'wasm'} · Articles: ${state.wikiSource?.articles.length ?? 0} · Active: ${act ? act.name : 'none'}`;
    aboutDlg.showModal();
  });
  $('btn-about-close').addEventListener('click', () => aboutDlg.close());
  $('about-log-level').value = getLogLevel();
  $('about-log-level').addEventListener('change', (e) => setLogLevel(e.target.value));
  $('btn-copy-diagnostics').addEventListener('click', async () => {
    const rep = buildDiagnosticsReport({
      version: '0.2.0',
      backendMode: state.backend?.mode || 'wasm',
    });
    await navigator.clipboard.writeText(rep);
    toast('Diagnostics copied');
  });
}

boot();
