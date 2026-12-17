// Interactive Static-Site Line-Tree Explorer controller.

import {
  HttpFolderSource,
  LocalFolderSource,
  StaticBundleStore,
} from './static-reader.js';
import {
  renderTreeList,
  renderIcicleChart,
  formatBytes,
  formatCount,
  bpbToColor,
} from './tree-viz.js';
import { detectJsonl, profileJsonlLines } from './jsonl-profiler.js';
import { LtembReader, EmbeddingsViewController } from './embeddings-view.js';

const $ = (id) => document.getElementById(id);

const state = {
  store: null,
  manifest: null,
  tree: null,
  nodeById: new Map(),
  catalog: [],           // optional datasets.json entries
  activeManifestUrl: null,
  modelLoaders: new Map(),
  wasmBridge: null,
  wasmCodecCache: new Map(),
  selectedId: 0,
  expandedSet: new Set([0]),
  vizMode: 'tree',       // 'tree' | 'icicle'
  icicleSizeBy: 'records',
  memberTab: 'all',      // 'all' | 'fields' | 'embeddings' | 'exemplars' | 'outliers'
  viewFormat: 'auto',    // 'auto' | 'raw' | 'json' | 'surprisal'
  page: 0,
  pageSize: 50,
  highlightWord: null,
  treeFilter: '',
  pageFilter: '',
  currentRows: [],
  isJsonlDataset: false,
  fieldsSampleSize: 250,
  fieldsFilter: '',
  fieldsSort: 'presence',
  fieldsProfileCache: new Map(),
};

const embCtrl = new EmbeddingsViewController({
  canvas: $('emb-canvas'),
  tooltipEl: $('emb-tooltip'),
  legendEl: $('emb-legend'),
  statusEl: $('emb-status'),
  probeEl: $('emb-probe'),
  inspectorEl: $('emb-inspector'),
  getTree: () => state.tree,
  getSelectedNode: () => state.nodeById.get(state.selectedId),
  getMapCache: () => state.store,
  getDataReader: () => state.store,
});

function syncEmbeddingSourceSelect() {
  const sel = $('emb-source-select');
  sel.innerHTML = '';
  if (!embCtrl.sources.size) {
    const opt = document.createElement('option');
    opt.value = '';
    opt.textContent = 'No .ltemb loaded';
    sel.appendChild(opt);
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

let suppressUrlWrite = false;

function readUrlState() {
  const raw = (window.location.hash || '').replace(/^#/, '');
  const p = new URLSearchParams(raw);
  const intOr = (k, def) => {
    const v = parseInt(p.get(k), 10);
    return Number.isFinite(v) ? v : def;
  };
  return {
    node: intOr('node', 0),
    tab: p.get('tab') || 'all',
    viz: p.get('viz') || 'tree',
    icicleSize: p.get('icicleSize') || 'records',
    page: Math.max(0, intOr('page', 0)),
    fmt: p.get('fmt') || 'auto',
    q: p.get('q') || '',
    fSort: p.get('fSort') || 'presence',
    fSample: intOr('fSample', 250),
    embSrc: p.get('embSrc') || '',
    embMethod: p.get('embMethod') || 'pca',
    embPre: p.get('embPre') || 'row-centered',
    embScope: p.get('embScope') || 'subtree',
    embColor: p.get('embColor') || 'children',
    embPts: intOr('embPts', 600),
    embAxes: p.get('embAxes') || '0,1,2',
    embPerp: intOr('embPerp', 30),
  };
}

function writeUrlState(push = false) {
  if (suppressUrlWrite || !state.tree) return;
  const p = new URLSearchParams();
  p.set('node', String(state.selectedId));
  if (state.memberTab !== 'all') p.set('tab', state.memberTab);
  if (state.vizMode !== 'tree') p.set('viz', state.vizMode);
  if (state.vizMode === 'icicle' && state.icicleSizeBy !== 'records') {
    p.set('icicleSize', state.icicleSizeBy);
  }
  if (state.memberTab === 'all' && state.page > 0) p.set('page', String(state.page));
  if (state.viewFormat !== 'auto') p.set('fmt', state.viewFormat);
  if (state.pageFilter) p.set('q', state.pageFilter);
  if (state.memberTab === 'fields') {
    if (state.fieldsSort !== 'presence') p.set('fSort', state.fieldsSort);
    if (state.fieldsSampleSize !== 250) p.set('fSample', String(state.fieldsSampleSize));
  }
  if (state.memberTab === 'embeddings') {
    if (embCtrl.activeSourceKey) p.set('embSrc', embCtrl.activeSourceKey);
    p.set('embMethod', embCtrl.method);
    if (embCtrl.preprocess !== 'row-centered') p.set('embPre', embCtrl.preprocess);
    if (embCtrl.scope !== 'subtree') p.set('embScope', embCtrl.scope);
    if (embCtrl.colorBy !== 'children') p.set('embColor', embCtrl.colorBy);
    if (embCtrl.sampleSize !== 600) p.set('embPts', String(embCtrl.sampleSize));
    if (embCtrl.method === 'pca') p.set('embAxes', embCtrl.pcaAxes.join(','));
    if (embCtrl.method === 'tsne') p.set('embPerp', String(embCtrl.perplexity));
  }
  const nextHash = `#${p.toString()}`;
  if (window.location.hash === nextHash) return;
  if (push) {
    history.pushState(null, '', nextHash);
  } else {
    history.replaceState(null, '', nextHash);
  }
}

function syncControlsFromState() {
  $('btn-viz-tree').classList.toggle('active', state.vizMode === 'tree');
  $('btn-viz-icicle').classList.toggle('active', state.vizMode === 'icicle');
  $('icicle-size-select').value = state.icicleSizeBy;
  $('view-format-select').value = state.viewFormat;
  $('page-filter-input').value = state.pageFilter;
  $('fields-sort-select').value = state.fieldsSort;
  $('fields-sample-select').value = String(state.fieldsSampleSize);

  $('btn-emb-pca').classList.toggle('active', embCtrl.method === 'pca');
  $('btn-emb-tsne').classList.toggle('active', embCtrl.method === 'tsne');
  $('emb-pca-axes').hidden = embCtrl.method !== 'pca';
  $('emb-loadings-wrap').hidden = embCtrl.method !== 'pca';
  $('emb-perp-select').hidden = embCtrl.method !== 'tsne';
  $('btn-emb-pause').hidden = embCtrl.method !== 'tsne';
  $('emb-preprocess-select').value = embCtrl.preprocess;
  $('emb-scope-select').value = embCtrl.scope;
  $('emb-color-select').value = embCtrl.colorBy;
  $('emb-sample-select').value = String(embCtrl.sampleSize);
  $('emb-pca-axes').value = embCtrl.pcaAxes.join(',');
  $('emb-perp-select').value = String(embCtrl.perplexity);
  syncEmbeddingSourceSelect();
}

async function applyUrlState() {
  if (!state.tree) return;
  const u = readUrlState();
  suppressUrlWrite = true;
  try {
    state.vizMode = u.viz === 'icicle' ? 'icicle' : 'tree';
    state.icicleSizeBy = u.icicleSize === 'bytes' ? 'bytes' : 'records';
    state.viewFormat = ['auto', 'raw', 'json', 'surprisal'].includes(u.fmt) ? u.fmt : 'auto';
    state.pageFilter = u.q;
    state.fieldsSort = ['presence', 'distinct-asc', 'distinct-desc', 'name'].includes(u.fSort)
      ? u.fSort
      : 'presence';
    state.fieldsSampleSize = [100, 250, 1000].includes(u.fSample) ? u.fSample : 250;

    embCtrl.method = u.embMethod === 'tsne' ? 'tsne' : 'pca';
    embCtrl.preprocess = ['row-centered', 'zscore', 'raw'].includes(u.embPre)
      ? u.embPre
      : 'row-centered';
    embCtrl.scope = u.embScope === 'all' ? 'all' : 'subtree';
    embCtrl.colorBy = ['children', 'leaf', 'bpb'].includes(u.embColor) ? u.embColor : 'children';
    embCtrl.sampleSize = [300, 600, 1200, 2000].includes(u.embPts) ? u.embPts : 600;
    embCtrl.pcaAxes = u.embAxes.split(',').map((n) => parseInt(n, 10) || 0);
    if (embCtrl.pcaAxes.length < 3) embCtrl.pcaAxes = [0, 1, 2];
    embCtrl.perplexity = [15, 30, 50].includes(u.embPerp) ? u.embPerp : 30;
    if (u.embSrc && embCtrl.sources.has(u.embSrc)) {
      embCtrl.activeSourceKey = u.embSrc;
    }

    const validTabs = ['all', 'fields', 'embeddings', 'exemplars', 'outliers'];
    state.memberTab = validTabs.includes(u.tab) ? u.tab : 'all';
    if (state.memberTab === 'fields') {
      state.isJsonlDataset = true;
      $('tab-fields').hidden = false;
    }

    const targetNodeId = state.nodeById.has(u.node) ? u.node : 0;
    state.selectedId = targetNodeId;
    state.page = u.page;

    let cur = state.nodeById.get(targetNodeId)?.parent_id;
    while (cur !== null && cur !== undefined) {
      state.expandedSet.add(cur);
      cur = state.nodeById.get(cur)?.parent_id;
    }

    syncControlsFromState();
    renderHierarchy();
    renderNodeStats(state.nodeById.get(targetNodeId));
    await loadAndRenderMembers();
  } finally {
    suppressUrlWrite = false;
  }
}

function setStatus(msg, kind = 'info') {
  const el = $('status-banner');
  el.textContent = msg;
  el.className = `status-banner status-${kind}`;
  el.hidden = !msg;
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function highlightTextHtml(text, word) {
  const esc = escapeHtml(text);
  if (!word) return esc;
  const safeWord = word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  try {
    return esc.replace(new RegExp(`(${safeWord})`, 'gi'), '<mark>$1</mark>');
  } catch {
    return esc;
  }
}

async function ensureWasm() {
  if (state.wasmBridge) return state.wasmBridge;
  try {
    const mod = await import('../wasm-bridge.js');
    if (mod.WasmBackend) {
      const wb = new mod.WasmBackend('../ecdc.wasm');
      await wb.init();
      state.wasmBridge = wb;
      return wb;
    }
  } catch {
    // WASM is optional; gracefully ignore if unavailable.
  }
  return null;
}

async function getNodeWasmHandle(node) {
  if (!node?.codec?.model_file) return null;
  if (state.wasmCodecCache.has(node.id)) return state.wasmCodecCache.get(node.id);
  const loader = state.modelLoaders.get(node.codec.model_file);
  if (!loader) return null;
  const wb = await ensureWasm();
  if (!wb || typeof wb.importCodec !== 'function') return null;
  try {
    const bytes = await loader();
    const res = await wb.importCodec(bytes);
    if (res && res.handle) {
      state.wasmCodecCache.set(node.id, res.handle);
      return res.handle;
    }
  } catch {
    return null;
  }
  return null;
}

async function activateBundle(store) {
  const tree = store.tree;
  const manifest = store.manifest;
  if (!tree || tree.format !== 'ecdc-line-tree') {
    throw new Error('Bundle tree.ltree.json is not a valid ecdc-line-tree file.');
  }

  const modelLoaders = new Map();
  if (manifest.models_dir) {
    for (const n of tree.nodes || []) {
      const mfile = n.codec?.model_file || `${manifest.models_dir}/node-${n.id}.ecdc`;
      modelLoaders.set(mfile, () => store.readModelBytes(mfile));
      if (n.codec?.model_file && n.codec.model_file !== mfile) {
        modelLoaders.set(n.codec.model_file, () => store.readModelBytes(mfile));
      }
    }
  }

  const ltembReaders = new Map();
  for (const emb of manifest.embeddings || []) {
    if (!emb?.file) continue;
    const label = emb.num_codecs ? `${emb.name} (${emb.num_codecs}d)` : emb.name || emb.file;
    ltembReaders.set(label, new LtembReader(store.openEmbeddingReader(emb.file)));
  }

  state.store = store;
  state.manifest = manifest;
  state.tree = tree;
  state.nodeById = store.nodeById;
  state.modelLoaders = modelLoaders;
  state.wasmCodecCache.clear();
  state.selectedId = 0;
  state.expandedSet = new Set([0]);
  if (tree.nodes[0]?.children) {
    for (const cid of tree.nodes[0].children) state.expandedSet.add(cid);
  }
  state.page = 0;
  state.memberTab = 'all';
  state.highlightWord = null;
  state.isJsonlDataset =
    manifest.leaf_ext === 'jsonl' || tree.config?.extractor === 'jsonl';
  state.fieldsProfileCache.clear();
  $('tab-fields').hidden = !state.isJsonlDataset;

  embCtrl.setSources(ltembReaders);
  syncEmbeddingSourceSelect();

  setStatus('', 'info');
  $('empty-state').hidden = true;
  $('workspace-grid').hidden = false;
  renderHeaderSummary();
  if (window.location.hash && window.location.hash.length > 1) {
    await applyUrlState();
  } else {
    renderHierarchy();
    await selectNode(0, false);
  }
}

function renderHeaderSummary() {
  const t = state.tree;
  const m = state.manifest;
  if (!t) return;
  const s = t.summary || {};
  const title = m?.name || t.source?.filename || 'Dataset';
  const desc = m?.description ? ` — ${escapeHtml(m.description)}` : '';
  const ratio = s.tree_leaf_bpb > 0 ? (s.root_bpb / s.tree_leaf_bpb).toFixed(2) : '1.00';
  $('dataset-meta').innerHTML =
    `<strong>${escapeHtml(title)}</strong>${desc} · ` +
    `${(t.source?.line_count || 0).toLocaleString()} lines · ` +
    `${s.leaf_count} leaves (depth ${s.max_depth_reached}) · ` +
    `Root <strong>${(s.root_bpb || 0).toFixed(2)}</strong> &rarr; Leaves <strong>${(s.tree_leaf_bpb || 0).toFixed(2)} bpb</strong> (${ratio}&times;)`;
}

function renderHierarchy() {
  const container = $('tree-container');
  if (state.vizMode === 'icicle') {
    $('icicle-controls').hidden = false;
    renderIcicleChart(container, state.tree, state.selectedId, state.icicleSizeBy, (id) => {
      selectNode(id);
    });
  } else {
    $('icicle-controls').hidden = true;
    renderTreeList(
      container,
      state.tree,
      state.selectedId,
      state.expandedSet,
      state.treeFilter,
      (id) => selectNode(id),
      (id) => {
        if (state.expandedSet.has(id)) state.expandedSet.delete(id);
        else state.expandedSet.add(id);
        renderHierarchy();
      }
    );
  }
}

async function selectNode(nodeId, pushUrl = true) {
  const node = state.nodeById.get(nodeId);
  if (!node) return;
  state.selectedId = nodeId;
  state.page = 0;
  state.highlightWord = null;

  // Ensure ancestors are expanded
  let cur = node.parent_id;
  while (cur !== null && cur !== undefined) {
    state.expandedSet.add(cur);
    cur = state.nodeById.get(cur)?.parent_id;
  }

  writeUrlState(pushUrl);
  renderHierarchy();
  renderNodeStats(node);
  await loadAndRenderMembers();
}

function renderNodeStats(node) {
  const totalLines = Math.max(1, state.tree.source.line_count);
  const share = ((100 * node.record_count) / totalLines).toFixed(2);
  const parent = node.parent_id !== null ? state.nodeById.get(node.parent_id) : null;
  const deltaBpb = parent ? node.codec.bpb - parent.codec.bpb : 0;

  $('node-title').textContent =
    `${node.is_leaf ? 'Leaf' : 'Subtree'} #${node.id} · depth ${node.depth}`;

  const badges = [
    `<span class="stat-pill"><strong>${node.record_count.toLocaleString()}</strong> lines (${share}%)</span>`,
    `<span class="stat-pill"><strong>${formatBytes(node.raw_bytes)}</strong></span>`,
    `<span class="stat-pill"><strong>${node.codec.bpb.toFixed(2)} bpb</strong> (${node.codec.compression_ratio.toFixed(2)}&times;)</span>`,
    `<span class="stat-pill">Model <strong>${formatBytes(node.codec.model_bytes)}</strong></span>`,
    `<span class="stat-pill">Line len p50 <strong>${node.line_bytes.p50} B</strong> (min ${node.line_bytes.min}, p95 ${node.line_bytes.p95}, max ${node.line_bytes.max})</span>`,
  ];
  if (parent) {
    const sign = deltaBpb <= 0 ? '' : '+';
    badges.push(
      `<span class="stat-pill ${deltaBpb <= 0 ? 'good' : 'warn'}">vs parent: <strong>${sign}${deltaBpb.toFixed(2)} bpb</strong></span>`
    );
  }
  if (node.split) {
    badges.push(
      `<span class="stat-pill">EM: <strong>${node.split.em_iterations} iters</strong> · MDL &Delta; <strong>${formatCount(Math.round(node.split.mdl_delta_bits))} bits</strong></span>`
    );
  }
  $('node-stats-row').innerHTML = badges.join('');

  // Top discriminative words
  const wordsEl = $('node-words-row');
  wordsEl.innerHTML = '';
  const words = node.top_words || [];
  if (words.length) {
    const lbl = document.createElement('span');
    lbl.className = 'words-label';
    lbl.textContent = 'Top words:';
    wordsEl.appendChild(lbl);
    for (const w of words) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = `word-chip${state.highlightWord === w.word ? ' active' : ''}`;
      chip.textContent = `${w.word} (${Math.round(w.freq * 100)}%)`;
      chip.title = `Frequency: ${(w.freq * 100).toFixed(1)}%, Lift vs parent: ${w.lift.toFixed(2)}x`;
      chip.addEventListener('click', () => {
        state.highlightWord = state.highlightWord === w.word ? null : w.word;
        renderNodeStats(node);
        renderMemberRows(state.currentRows);
      });
      wordsEl.appendChild(chip);
    }
  }

  // Update tab counts
  $('tab-all').textContent = `All Members (${node.record_count.toLocaleString()})`;
  $('tab-exemplars').textContent = `Exemplars (${(node.exemplar_line_ids || []).length})`;
  $('tab-outliers').textContent = `Outliers (${(node.outlier_line_ids || []).length})`;
  $('tab-fields').hidden = !state.isJsonlDataset;
  for (const t of ['all', 'fields', 'embeddings', 'exemplars', 'outliers']) {
    $(`tab-${t}`).classList.toggle('active', state.memberTab === t);
  }
  $('member-filter-controls').hidden =
    state.memberTab === 'fields' || state.memberTab === 'embeddings';
}

async function loadAndRenderFieldsTab() {
  const node = state.nodeById.get(state.selectedId);
  if (!node || !state.store) return;

  embCtrl.stopAnimation();
  $('member-list').hidden = true;
  $('pagination-bar').hidden = true;
  $('embeddings-panel').hidden = true;
  $('fields-panel').hidden = false;

  const cacheKey = `${node.id}:${state.fieldsSampleSize}`;
  let profile = state.fieldsProfileCache.get(cacheKey);
  if (!profile) {
    $('fields-summary').textContent = 'Sampling leaf JSONL files for field tabulation…';
    $('fields-table-wrap').innerHTML = '';

    const t0 = performance.now();
    const lines = await state.store.sampleNodeLines(node, state.fieldsSampleSize);
    const elapsed = (performance.now() - t0).toFixed(1);
    profile = profileJsonlLines(lines);
    profile.elapsedMs = elapsed;
    profile.nodeRecordCount = node.record_count;
    state.fieldsProfileCache.set(cacheKey, profile);
  }

  renderFieldsTable(profile);
}

function renderFieldsTable(profile) {
  const summaryEl = $('fields-summary');
  const wrapEl = $('fields-table-wrap');
  if (!profile) return;

  const pctSampled =
    profile.nodeRecordCount > 0
      ? ((100 * profile.totalLines) / profile.nodeRecordCount).toFixed(1)
      : '100.0';
  summaryEl.innerHTML =
    `<strong>${profile.fields.length}</strong> fields tabulated from ` +
    `<strong>${profile.parsedLines.toLocaleString()}</strong> / ${profile.totalLines.toLocaleString()} ` +
    `sampled JSONL records (${pctSampled}% of node` +
    `${profile.parseErrors > 0 ? `, ${profile.parseErrors} non-JSON` : ''}` +
    `${profile.elapsedMs ? ` · ${profile.elapsedMs} ms` : ''})`;

  const q = state.fieldsFilter.trim().toLowerCase();
  let rows = profile.fields;
  if (q) {
    rows = rows.filter(
      (f) =>
        f.name.toLowerCase().includes(q) ||
        f.topValues.some((v) => v.value.toLowerCase().includes(q)) ||
        f.sampledValues.some((v) => v.toLowerCase().includes(q))
    );
  }

  rows = [...rows];
  if (state.fieldsSort === 'name') {
    rows.sort((a, b) => a.name.localeCompare(b.name));
  } else if (state.fieldsSort === 'distinct-asc') {
    rows.sort((a, b) => a.distinctCount - b.distinctCount || b.present - a.present);
  } else if (state.fieldsSort === 'distinct-desc') {
    rows.sort((a, b) => b.distinctCount - a.distinctCount || b.present - a.present);
  } else {
    rows.sort((a, b) => b.present - a.present || a.name.localeCompare(b.name));
  }

  if (!rows.length) {
    wrapEl.innerHTML = `<div class="empty-rows">No matching JSONL fields.</div>`;
    return;
  }

  const table = document.createElement('table');
  table.className = 'fields-table';
  table.innerHTML = `
    <thead>
      <tr>
        <th>Field</th>
        <th>Presence</th>
        <th>Types</th>
        <th>Distinct (Sample)</th>
        <th>Top Values / Sampled Values</th>
      </tr>
    </thead>
    <tbody></tbody>
  `;
  const tbody = table.querySelector('tbody');

  for (const f of rows) {
    const tr = document.createElement('tr');
    const pct = Math.round(f.presenceRate * 100);
    const typeBadges = f.types
      .map((t) => `<span class="type-badge" title="${t.count} records">${escapeHtml(t.type)}</span>`)
      .join('');
    const uniqueBadge = f.isUniqueInSample ? `<span class="unique-tag">unique</span>` : '';

    const tdName = document.createElement('td');
    tdName.className = 'field-name';
    tdName.textContent = f.name;
    tr.appendChild(tdName);

    const tdPres = document.createElement('td');
    tdPres.innerHTML =
      `<div class="presence-bar-wrap">` +
      `<div class="presence-bar"><span style="width:${pct}%"></span></div>` +
      `<span>${pct}% (${f.present})</span>` +
      `</div>`;
    tr.appendChild(tdPres);

    const tdType = document.createElement('td');
    tdType.innerHTML = typeBadges;
    tr.appendChild(tdType);

    const tdDist = document.createElement('td');
    tdDist.className = 'distinct-cell';
    tdDist.innerHTML = `${f.distinctCount.toLocaleString()}${uniqueBadge}`;
    tr.appendChild(tdDist);

    const tdVals = document.createElement('td');
    const chipsWrap = document.createElement('div');
    chipsWrap.className = 'val-chips';

    const showTop = !f.isUniqueInSample && f.topValues.some((v) => v.count > 1);
    const items = showTop
      ? f.topValues.map((v) => ({ value: v.value, count: v.count, share: v.share }))
      : f.sampledValues.map((v) => ({ value: v, count: null, share: null }));

    for (const item of items) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'val-chip';
      btn.title = item.count !== null
        ? `${item.value} (${item.count} · ${Math.round(item.share * 100)}%) — click to filter members`
        : `${item.value} — click to filter members`;
      const cntHtml =
        item.count !== null
          ? `<span class="val-cnt">${item.count} (${Math.round(item.share * 100)}%)</span>`
          : '';
      btn.innerHTML = `${escapeHtml(item.value)}${cntHtml}`;
      btn.addEventListener('click', async () => {
        state.memberTab = 'all';
        state.page = 0;
        state.pageFilter = item.value.replace(/…$/, '');
        state.highlightWord = state.pageFilter;
        $('page-filter-input').value = state.pageFilter;
        renderNodeStats(state.nodeById.get(state.selectedId));
        await loadAndRenderMembers();
      });
      chipsWrap.appendChild(btn);
    }
    tdVals.appendChild(chipsWrap);

    if (f.numericStats) {
      const numEl = document.createElement('div');
      numEl.className = 'num-summary';
      numEl.textContent = `min: ${f.numericStats.min} · p50: ${f.numericStats.p50} · max: ${f.numericStats.max}`;
      tdVals.appendChild(numEl);
    }

    tr.appendChild(tdVals);
    tbody.appendChild(tr);
  }

  wrapEl.innerHTML = '';
  wrapEl.appendChild(table);
}

async function loadAndRenderMembers() {
  const node = state.nodeById.get(state.selectedId);
  if (!node || !state.store) return;

  if (state.memberTab === 'fields') {
    await loadAndRenderFieldsTab();
    return;
  }
  if (state.memberTab === 'embeddings') {
    $('fields-panel').hidden = true;
    $('member-list').hidden = true;
    $('pagination-bar').hidden = true;
    $('embeddings-panel').hidden = false;
    await embCtrl.recompute();
    return;
  }

  embCtrl.stopAnimation();
  $('fields-panel').hidden = true;
  $('embeddings-panel').hidden = true;
  $('member-list').hidden = false;
  $('pagination-bar').hidden = false;

  const t0 = performance.now();
  let rows = [];
  let totalItems = 0;

  if (state.memberTab === 'exemplars') {
    const ids = node.exemplar_line_ids || [];
    totalItems = ids.length;
    rows = await state.store.readLinesByIds(ids);
  } else if (state.memberTab === 'outliers') {
    const ids = node.outlier_line_ids || [];
    totalItems = ids.length;
    rows = await state.store.readLinesByIds(ids);
  } else {
    const start = state.page * state.pageSize;
    const pageRes = await state.store.getNodePage(node, start, state.pageSize);
    totalItems = pageRes.total;
    rows = pageRes.rows;
  }
  const elapsed = (performance.now() - t0).toFixed(1);

  const totalPages = Math.max(1, Math.ceil(totalItems / state.pageSize));
  $('page-info').textContent =
    state.memberTab === 'all'
      ? `Page ${state.page + 1} / ${totalPages} (${totalItems.toLocaleString()} records)`
      : `${totalItems} records`;
  $('btn-prev-page').disabled = state.memberTab !== 'all' || state.page <= 0;
  $('btn-next-page').disabled = state.memberTab !== 'all' || state.page + 1 >= totalPages;

  state.currentRows = rows;
  if (!state.isJsonlDataset && rows.length > 0) {
    const probe = detectJsonl(rows.slice(0, 20).map((r) => r.text));
    if (probe.isJsonl || state.tree?.config?.extractor === 'jsonl') {
      state.isJsonlDataset = true;
      $('tab-fields').hidden = false;
    }
  }
  $('io-stats').textContent =
    `Loaded ${rows.length} lines in ${elapsed} ms (${state.store._leafCache.size} leaf file(s) cached)`;

  await renderMemberRows(rows);
}

async function renderMemberRows(rows) {
  const listEl = $('member-list');
  listEl.innerHTML = '';

  const q = state.pageFilter.trim().toLowerCase();
  const filtered = q
    ? rows.filter((r) => r.text.toLowerCase().includes(q) || String(r.lineId).includes(q))
    : rows;

  if (!filtered.length) {
    listEl.innerHTML = `<div class="empty-rows">No matching records on this page.</div>`;
    return;
  }

  let wasmHandle = null;
  if (state.viewFormat === 'surprisal') {
    wasmHandle = await getNodeWasmHandle(state.nodeById.get(state.selectedId));
  }

  const frag = document.createDocumentFragment();
  for (const row of filtered) {
    const card = document.createElement('article');
    card.className = 'member-card';

    const hdr = document.createElement('div');
    hdr.className = 'member-hdr';
    const bpbBadge =
      row.bpb !== null && row.bpb !== undefined
        ? `<span class="member-bpb" style="color:${bpbToColor(row.bpb)}">${row.bpb.toFixed(2)} bpb</span>`
        : '';
    const leafBadge =
      row.leafId !== undefined && row.leafId !== null
        ? `<span class="member-shard" title="From leaves/node-${row.leafId}.jsonl">leaf #${row.leafId}</span>`
        : '';
    hdr.innerHTML =
      `<span class="member-id">#${row.lineId.toLocaleString()}</span>` +
      `${leafBadge}` +
      `${bpbBadge}` +
      `<span class="member-bytes">${formatBytes(row.text.length)}</span>` +
      `<span class="member-hdr-spacer"></span>`;

    const btnCopy = document.createElement('button');
    btnCopy.type = 'button';
    btnCopy.className = 'btn-xs';
    btnCopy.textContent = 'Copy';
    btnCopy.addEventListener('click', () => {
      navigator.clipboard?.writeText(row.text).catch(() => {});
      btnCopy.textContent = 'Copied';
      setTimeout(() => (btnCopy.textContent = 'Copy'), 900);
    });
    hdr.appendChild(btnCopy);
    card.appendChild(hdr);

    const body = document.createElement('div');
    body.className = 'member-body';

    if (state.viewFormat === 'surprisal' && wasmHandle && state.wasmBridge?.analyze) {
      try {
        const bytes = new TextEncoder().encode(row.text.slice(0, 2048));
        const analysis = await state.wasmBridge.analyze(wasmHandle, bytes, true);
        if (analysis?.surprisal?.entries?.length) {
          const spans = analysis.surprisal.entries
            .map((e) => {
              const ch = escapeHtml(String.fromCharCode(e.symbol));
              const col = bpbToColor(e.surprisal_bits, 0.2, 7.0);
              return `<span style="background:${col}33;border-bottom:2px solid ${col}" title="${e.surprisal_bits.toFixed(2)} bits">${ch}</span>`;
            })
            .join('');
          body.innerHTML = `<pre class="line-pre">${spans}</pre>`;
        } else {
          body.innerHTML = `<pre class="line-pre">${highlightTextHtml(row.text, state.highlightWord)}</pre>`;
        }
      } catch {
        body.innerHTML = `<pre class="line-pre">${highlightTextHtml(row.text, state.highlightWord)}</pre>`;
      }
    } else if (state.viewFormat === 'json' || (state.viewFormat === 'auto' && row.text.trimStart().startsWith('{'))) {
      try {
        const parsed = JSON.parse(row.text);
        const pretty = JSON.stringify(parsed, null, 2);
        body.innerHTML = `<pre class="line-pre json-pre">${highlightTextHtml(pretty, state.highlightWord)}</pre>`;
      } catch {
        body.innerHTML = `<pre class="line-pre">${highlightTextHtml(row.text, state.highlightWord)}</pre>`;
      }
    } else {
      body.innerHTML = `<pre class="line-pre">${highlightTextHtml(row.text, state.highlightWord)}</pre>`;
    }

    card.appendChild(body);
    frag.appendChild(card);
  }
  listEl.appendChild(frag);
}

async function exportSelectedSubtree() {
  const node = state.nodeById.get(state.selectedId);
  if (!node || !state.store) return;

  const suggestedName = `node-${node.id}-${node.record_count}lines.${state.manifest?.leaf_ext || 'jsonl'}`;
  setStatus(`Exporting ${node.record_count.toLocaleString()} lines from node #${node.id}…`, 'info');
  try {
    const blob = await state.store.exportSubtreeBlob(node);
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = suggestedName;
    a.click();
    URL.revokeObjectURL(url);
    setStatus(`Downloaded ${suggestedName} (${formatBytes(blob.size)}).`, 'info');
  } catch (err) {
    setStatus(`Export failed: ${err.message}`, 'error');
  }
}

async function loadFromManifestUrl(manifestOrDirUrl) {
  let url = String(manifestOrDirUrl || '').trim();
  if (!url) return;
  let baseDir;
  let manifestFile = 'manifest.json';
  if (url.endsWith('.json')) {
    const resolved = new URL(url, window.location.href);
    const parts = resolved.pathname.split('/');
    manifestFile = parts.pop() || 'manifest.json';
    resolved.pathname = parts.join('/') + '/';
    baseDir = resolved.toString();
  } else {
    baseDir = url.endsWith('/') ? url : `${url}/`;
  }
  state.activeManifestUrl = new URL(manifestFile, new URL(baseDir, window.location.href)).toString();
  const source = new HttpFolderSource(baseDir);
  const store = await StaticBundleStore.load(source, manifestFile);
  await activateBundle(store);
}

async function loadFromLocalFolder(fileList) {
  const source = new LocalFolderSource(fileList);
  if (!source.has('manifest.json')) {
    throw new Error(
      'Selected folder does not contain manifest.json. Run `ecdc line-tree export` first.'
    );
  }
  const store = await StaticBundleStore.load(source, 'manifest.json');
  await activateBundle(store);
}

async function autoLoadManifest() {
  const params = new URLSearchParams(window.location.search);
  const explicitManifest = params.get('manifest') || params.get('dir');
  const explicitDatasetId = params.get('dataset');

  // 1. Check optional multi-dataset catalog `./datasets.json` (for static AWS showcase sites)
  try {
    const res = await fetch('./datasets.json');
    if (res.ok) {
      const cat = await res.json();
      const list = Array.isArray(cat) ? cat : cat?.datasets;
      if (Array.isArray(list) && list.length > 0) {
        state.catalog = list;
        const sel = $('dataset-select');
        sel.innerHTML = '';
        for (const ds of list) {
          const opt = document.createElement('option');
          opt.value = ds.manifest;
          opt.textContent = ds.name || ds.id || ds.manifest;
          sel.appendChild(opt);
        }
        sel.hidden = false;
        if (!explicitManifest) {
          const chosen =
            (explicitDatasetId && list.find((d) => d.id === explicitDatasetId)) || list[0];
          sel.value = chosen.manifest;
          await loadFromManifestUrl(chosen.manifest);
          return;
        }
      }
    }
  } catch {
    // No datasets.json catalog present.
  }

  // 2. Explicit ?manifest=... or ?dir=... query parameter
  if (explicitManifest) {
    try {
      await loadFromManifestUrl(explicitManifest);
      return;
    } catch (err) {
      setStatus(`Failed to load "${explicitManifest}": ${err.message}`, 'error');
      return;
    }
  }

  // 3. Self-contained static bundle (`./manifest.json`) or local `ecdc line-tree serve` (`/dataset/manifest.json`)
  for (const candidate of ['./manifest.json', '/dataset/manifest.json']) {
    try {
      const probe = await fetch(candidate);
      if (probe.ok) {
        await loadFromManifestUrl(candidate);
        return;
      }
    } catch {
      // try next candidate
    }
  }
}

function wireEvents() {
  $('btn-open-folder').addEventListener('click', () => $('folder-input').click());
  $('folder-input').addEventListener('change', async (e) => {
    const files = e.target.files;
    if (!files || !files.length) return;
    try {
      await loadFromLocalFolder(files);
    } catch (err) {
      setStatus(err.message, 'error');
    }
  });

  $('btn-load-url').addEventListener('click', async () => {
    const url = window.prompt(
      'Enter URL to an exported folder or manifest.json (e.g. ./datasets/emails/manifest.json):',
      state.activeManifestUrl || './manifest.json'
    );
    if (!url) return;
    try {
      await loadFromManifestUrl(url);
      const next = new URL(window.location.href);
      next.searchParams.set('manifest', url);
      window.history.replaceState(null, '', next.toString());
    } catch (err) {
      setStatus(`Failed to load manifest: ${err.message}`, 'error');
    }
  });

  $('dataset-select').addEventListener('change', async (e) => {
    const manifestUrl = e.target.value;
    if (!manifestUrl) return;
    try {
      const ds = state.catalog.find((d) => d.manifest === manifestUrl);
      const next = new URL(window.location.href);
      if (ds?.id) {
        next.searchParams.set('dataset', ds.id);
        next.searchParams.delete('manifest');
      } else {
        next.searchParams.set('manifest', manifestUrl);
      }
      next.hash = '';
      window.history.pushState(null, '', next.toString());
      await loadFromManifestUrl(manifestUrl);
    } catch (err) {
      setStatus(`Failed to switch dataset: ${err.message}`, 'error');
    }
  });

  $('btn-viz-tree').addEventListener('click', () => {
    state.vizMode = 'tree';
    $('btn-viz-tree').classList.add('active');
    $('btn-viz-icicle').classList.remove('active');
    writeUrlState(false);
    renderHierarchy();
  });
  $('btn-viz-icicle').addEventListener('click', () => {
    state.vizMode = 'icicle';
    $('btn-viz-icicle').classList.add('active');
    $('btn-viz-tree').classList.remove('active');
    writeUrlState(false);
    renderHierarchy();
  });
  $('icicle-size-select').addEventListener('change', (e) => {
    state.icicleSizeBy = e.target.value;
    writeUrlState(false);
    renderHierarchy();
  });

  $('tree-filter-input').addEventListener('input', (e) => {
    state.treeFilter = e.target.value;
    renderHierarchy();
  });

  for (const tab of ['all', 'fields', 'embeddings', 'exemplars', 'outliers']) {
    $(`tab-${tab}`).addEventListener('click', async () => {
      state.memberTab = tab;
      state.page = 0;
      writeUrlState(true);
      renderNodeStats(state.nodeById.get(state.selectedId));
      await loadAndRenderMembers();
    });
  }

  // Embeddings viewer controls
  $('btn-load-ltemb').addEventListener('click', () => $('ltemb-file-input').click());
  $('ltemb-file-input').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const rangeReader = {
        async readRange(offset, length) {
          const end = Math.min(file.size, offset + length);
          if (offset >= end) return new Uint8Array(0);
          return new Uint8Array(await file.slice(offset, end).arrayBuffer());
        },
      };
      const lr = new LtembReader(rangeReader);
      await lr.open();
      embCtrl.addSource(file.name, lr);
      syncEmbeddingSourceSelect();
      writeUrlState(false);
      if (state.memberTab === 'embeddings') await embCtrl.recompute();
    } catch (err) {
      setStatus(`Failed to open .ltemb: ${err.message}`, 'error');
    }
  });
  $('emb-source-select').addEventListener('change', async (e) => {
    embCtrl.activeSourceKey = e.target.value;
    writeUrlState(false);
    if (state.memberTab === 'embeddings') await embCtrl.recompute();
  });
  $('btn-emb-pca').addEventListener('click', async () => {
    embCtrl.method = 'pca';
    $('btn-emb-pca').classList.add('active');
    $('btn-emb-tsne').classList.remove('active');
    $('emb-pca-axes').hidden = false;
    $('emb-loadings-wrap').hidden = false;
    $('emb-perp-select').hidden = true;
    $('btn-emb-pause').hidden = true;
    writeUrlState(true);
    if (state.memberTab === 'embeddings') await embCtrl.recompute();
  });
  $('btn-emb-tsne').addEventListener('click', async () => {
    embCtrl.method = 'tsne';
    $('btn-emb-tsne').classList.add('active');
    $('btn-emb-pca').classList.remove('active');
    $('emb-pca-axes').hidden = true;
    $('emb-loadings-wrap').hidden = true;
    $('emb-perp-select').hidden = false;
    $('btn-emb-pause').hidden = false;
    $('btn-emb-pause').textContent = 'Pause';
    writeUrlState(true);
    if (state.memberTab === 'embeddings') await embCtrl.recompute();
  });
  $('emb-preprocess-select').addEventListener('change', async (e) => {
    embCtrl.preprocess = e.target.value;
    writeUrlState(false);
    if (state.memberTab === 'embeddings') await embCtrl.recompute();
  });
  $('emb-scope-select').addEventListener('change', async (e) => {
    embCtrl.scope = e.target.value;
    writeUrlState(false);
    if (state.memberTab === 'embeddings') await embCtrl.recompute();
  });
  $('emb-color-select').addEventListener('change', async (e) => {
    embCtrl.colorBy = e.target.value;
    writeUrlState(false);
    if (state.memberTab === 'embeddings') await embCtrl.recompute();
  });
  $('emb-sample-select').addEventListener('change', async (e) => {
    embCtrl.sampleSize = parseInt(e.target.value, 10) || 600;
    writeUrlState(false);
    if (state.memberTab === 'embeddings') await embCtrl.recompute();
  });
  $('emb-pca-axes').addEventListener('change', async (e) => {
    embCtrl.pcaAxes = e.target.value.split(',').map((n) => parseInt(n, 10) || 0);
    writeUrlState(false);
    if (state.memberTab === 'embeddings') await embCtrl.recompute();
  });
  $('emb-perp-select').addEventListener('change', async (e) => {
    embCtrl.perplexity = parseInt(e.target.value, 10) || 30;
    writeUrlState(false);
    if (state.memberTab === 'embeddings') await embCtrl.recompute();
  });
  $('emb-loadings-toggle').addEventListener('change', (e) => {
    embCtrl.showLoadings = e.target.checked;
    embCtrl.draw();
  });
  $('btn-emb-pause').addEventListener('click', () => {
    const paused = embCtrl.togglePause();
    $('btn-emb-pause').textContent = paused ? 'Resume' : 'Pause';
  });
  $('btn-emb-rotate').addEventListener('click', () => {
    const rotating = embCtrl.toggleAutoRotate();
    $('btn-emb-rotate').classList.toggle('primary', rotating);
  });
  $('btn-emb-reset').addEventListener('click', () => embCtrl.resetView());
  window.addEventListener('resize', () => {
    if (state.memberTab === 'embeddings') embCtrl.resize();
  });

  $('fields-filter-input').addEventListener('input', (e) => {
    state.fieldsFilter = e.target.value;
    const key = `${state.selectedId}:${state.fieldsSampleSize}`;
    renderFieldsTable(state.fieldsProfileCache.get(key));
  });
  $('fields-sort-select').addEventListener('change', (e) => {
    state.fieldsSort = e.target.value;
    writeUrlState(false);
    const key = `${state.selectedId}:${state.fieldsSampleSize}`;
    renderFieldsTable(state.fieldsProfileCache.get(key));
  });
  $('fields-sample-select').addEventListener('change', async (e) => {
    state.fieldsSampleSize = parseInt(e.target.value, 10) || 250;
    writeUrlState(false);
    if (state.memberTab === 'fields') {
      await loadAndRenderFieldsTab();
    }
  });

  $('view-format-select').addEventListener('change', async (e) => {
    state.viewFormat = e.target.value;
    writeUrlState(false);
    await renderMemberRows(state.currentRows);
  });

  $('page-filter-input').addEventListener('input', async (e) => {
    state.pageFilter = e.target.value;
    writeUrlState(false);
    await renderMemberRows(state.currentRows);
  });

  $('btn-prev-page').addEventListener('click', async () => {
    if (state.page > 0) {
      state.page -= 1;
      writeUrlState(true);
      await loadAndRenderMembers();
    }
  });
  $('btn-next-page').addEventListener('click', async () => {
    state.page += 1;
    writeUrlState(true);
    await loadAndRenderMembers();
  });
  $('btn-export-subtree').addEventListener('click', exportSelectedSubtree);

  // Restore view state on browser Back/Forward or manual hash edits
  window.addEventListener('popstate', () => {
    if (state.tree) applyUrlState();
  });
  window.addEventListener('hashchange', () => {
    if (state.tree && !suppressUrlWrite) applyUrlState();
  });
}

wireEvents();
autoLoadManifest();
