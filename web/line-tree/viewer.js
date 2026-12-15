// Interactive Line-Tree Explorer controller.

import {
  BrowserFileReader,
  HttpRangeReader,
  MultiFileBlockReader,
  IndexPageCache,
  MapPageCache,
  DataBlockReader,
  computeDatasetFingerprint,
} from './block-reader.js';
import {
  renderTreeList,
  renderIcicleChart,
  formatBytes,
  formatCount,
  bpbToColor,
} from './tree-viz.js';
import { detectJsonl, profileJsonlLines } from './jsonl-profiler.js';

const $ = (id) => document.getElementById(id);

const state = {
  tree: null,
  nodeById: new Map(),
  sourceReader: null,
  indexCache: null,
  mapCache: null,
  dataReader: null,
  modelLoaders: new Map(), // "models/node-0.ecdc" -> async () => Uint8Array
  wasmBridge: null,
  wasmCodecCache: new Map(), // nodeId -> wasm handle
  selectedId: 0,
  expandedSet: new Set([0]),
  vizMode: 'tree',       // 'tree' | 'icicle'
  icicleSizeBy: 'records',
  memberTab: 'all',      // 'all' | 'fields' | 'exemplars' | 'outliers'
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
  fieldsProfileCache: new Map(), // `${nodeId}:${sampleSize}` -> profile
};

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

async function activateDataset({ treeJson, sourceReader, indexReader, mapReader, modelLoaders }) {
  const tree = typeof treeJson === 'string' ? JSON.parse(treeJson) : treeJson;
  if (!tree || tree.format !== 'ecdc-line-tree') {
    throw new Error('Selected file is not a valid ecdc-line-tree .ltree.json');
  }

  const indexCache = new IndexPageCache(indexReader);
  const idxHdr = await indexCache.open();

  // Verify source file size & fingerprint against index/tree
  if (sourceReader.size !== idxHdr.sourceFileSize) {
    setStatus(
      `Warning: source file size (${sourceReader.size}) differs from .ltidx (${idxHdr.sourceFileSize}).`,
      'warn'
    );
  } else {
    const actualFp = await computeDatasetFingerprint(sourceReader);
    if (actualFp !== idxHdr.sourceFingerprint) {
      setStatus(
        `Warning: source fingerprint (${actualFp}) differs from .ltidx (${idxHdr.sourceFingerprint}).`,
        'warn'
      );
    } else {
      setStatus('', 'info');
    }
  }

  let mapCache;
  if (tree.assignments?.storage === 'inline' && Array.isArray(tree.assignments.inline_leaf_order)) {
    mapCache = new MapPageCache({
      leafOrder: tree.assignments.inline_leaf_order,
      leafBpb: tree.assignments.inline_leaf_bpb || null,
    });
  } else if (mapReader) {
    mapCache = new MapPageCache(mapReader);
  } else {
    throw new Error(
      `Tree requires external assignment map "${tree.assignments?.file || '.ltmap'}", which was not provided.`
    );
  }
  await mapCache.open();

  const dataReader = new DataBlockReader(sourceReader, indexCache);

  state.tree = tree;
  state.nodeById = new Map(tree.nodes.map((n) => [n.id, n]));
  state.sourceReader = sourceReader;
  state.indexCache = indexCache;
  state.mapCache = mapCache;
  state.dataReader = dataReader;
  state.modelLoaders = modelLoaders || new Map();
  state.wasmCodecCache.clear();
  state.selectedId = 0;
  state.expandedSet = new Set([0]);
  if (tree.nodes[0]?.children) {
    for (const cid of tree.nodes[0].children) state.expandedSet.add(cid);
  }
  state.page = 0;
  state.memberTab = 'all';
  state.highlightWord = null;
  state.isJsonlDataset = false;
  state.fieldsProfileCache.clear();
  $('tab-fields').hidden = true;

  $('empty-state').hidden = true;
  $('workspace-grid').hidden = false;
  renderHeaderSummary();
  renderHierarchy();
  await selectNode(0);
}

function renderHeaderSummary() {
  const t = state.tree;
  if (!t) return;
  const s = t.summary || {};
  const ratio = s.tree_leaf_bpb > 0 ? (s.root_bpb / s.tree_leaf_bpb).toFixed(2) : '1.00';
  $('dataset-meta').innerHTML =
    `<strong>${escapeHtml(t.source.filename)}</strong> ` +
    `(${t.source.line_count.toLocaleString()} lines · ${formatBytes(t.source.file_size)}) · ` +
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

async function selectNode(nodeId) {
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
  for (const t of ['all', 'fields', 'exemplars', 'outliers']) {
    $(`tab-${t}`).classList.toggle('active', state.memberTab === t);
  }
}

async function loadAndRenderFieldsTab() {
  const node = state.nodeById.get(state.selectedId);
  if (!node || !state.dataReader) return;

  $('member-list').hidden = true;
  $('pagination-bar').hidden = true;
  $('fields-panel').hidden = false;

  const cacheKey = `${node.id}:${state.fieldsSampleSize}`;
  let profile = state.fieldsProfileCache.get(cacheKey);
  if (!profile) {
    $('fields-summary').textContent = 'Sampling records for JSONL field tabulation…';
    $('fields-table-wrap').innerHTML = '';

    const n = node.record_count;
    const take = Math.min(n, state.fieldsSampleSize);
    const lineIds = [];
    if (take === n) {
      const res = await state.mapCache.getMembers(node.member_start, n);
      lineIds.push(...res.lineIds);
    } else {
      const stride = n / take;
      const positions = [];
      for (let i = 0; i < take; i++) {
        positions.push(node.member_start + Math.min(n - 1, Math.floor(i * stride)));
      }
      // Fetch member line IDs in small slices via MapPageCache
      for (const pos of positions) {
        const res = await state.mapCache.getMembers(pos, 1);
        if (res.lineIds.length) lineIds.push(res.lineIds[0]);
      }
    }

    const t0 = performance.now();
    // Read full lines (so multi-KB JSON objects parse cleanly)
    const rows = await state.dataReader.readLines(lineIds, { full: true });
    const elapsed = (performance.now() - t0).toFixed(1);
    profile = profileJsonlLines(rows.map((r) => r.text));
    profile.elapsedMs = elapsed;
    profile.nodeRecordCount = n;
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
  if (!node || !state.dataReader) return;

  if (state.memberTab === 'fields') {
    await loadAndRenderFieldsTab();
    return;
  }

  $('fields-panel').hidden = true;
  $('member-list').hidden = false;
  $('pagination-bar').hidden = false;

  let lineIds = [];
  let bpbs = [];
  let totalItems = 0;

  if (state.memberTab === 'exemplars') {
    lineIds = node.exemplar_line_ids || [];
    bpbs = new Array(lineIds.length).fill(null);
    totalItems = lineIds.length;
  } else if (state.memberTab === 'outliers') {
    lineIds = node.outlier_line_ids || [];
    bpbs = new Array(lineIds.length).fill(null);
    totalItems = lineIds.length;
  } else {
    totalItems = node.record_count;
    const start = state.page * state.pageSize;
    const count = Math.min(state.pageSize, Math.max(0, totalItems - start));
    const res = await state.mapCache.getMembers(node.member_start + start, count);
    lineIds = res.lineIds;
    bpbs = res.bpbs;
  }

  const totalPages = Math.max(1, Math.ceil(totalItems / state.pageSize));
  $('page-info').textContent =
    state.memberTab === 'all'
      ? `Page ${state.page + 1} / ${totalPages} (${totalItems.toLocaleString()} records)`
      : `${totalItems} records`;
  $('btn-prev-page').disabled = state.memberTab !== 'all' || state.page <= 0;
  $('btn-next-page').disabled = state.memberTab !== 'all' || state.page + 1 >= totalPages;

  const t0 = performance.now();
  const rows = await state.dataReader.readLines(lineIds);
  const elapsed = (performance.now() - t0).toFixed(1);
  for (let i = 0; i < rows.length; i++) {
    rows[i].bpb = bpbs[i];
  }
  state.currentRows = rows;
  if (!state.isJsonlDataset && rows.length > 0) {
    const probe = detectJsonl(rows.slice(0, 20).map((r) => r.text));
    if (probe.isJsonl || state.tree?.config?.extractor === 'jsonl' || state.tree?.source?.filename?.endsWith('.jsonl')) {
      state.isJsonlDataset = true;
      $('tab-fields').hidden = false;
    }
  }
  $('io-stats').textContent =
    `Fetched ${rows.length} lines in ${elapsed} ms (${state.sourceReader.readCalls || 0} block reads, ${formatBytes(state.sourceReader.bytesRead || 0)} total)`;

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
    let shardBadge = '';
    const filesMeta = state.tree?.source?.files;
    if (Array.isArray(filesMeta) && filesMeta.length > 1) {
      const sh = filesMeta.find(
        (f) => row.lineId >= f.line_start && row.lineId < f.line_start + f.line_count
      );
      if (sh) {
        const localLine = row.lineId - sh.line_start + 1;
        shardBadge = `<span class="member-shard" title="${escapeHtml(sh.filename)}:${localLine}">${escapeHtml(sh.filename)}:${localLine}</span>`;
      }
    }
    hdr.innerHTML =
      `<span class="member-id">#${row.lineId.toLocaleString()}</span>` +
      `${shardBadge}` +
      `${bpbBadge}` +
      `<span class="member-bytes">${formatBytes(row.rawLength)} @ ${row.offset.toLocaleString()}</span>`;

    if (row.truncated) {
      const btnFull = document.createElement('button');
      btnFull.type = 'button';
      btnFull.className = 'btn-xs';
      btnFull.textContent = 'Load full line';
      btnFull.addEventListener('click', async () => {
        const [fullRow] = await state.dataReader.readLines([row.lineId], { full: true });
        row.text = fullRow.text;
        row.bytes = fullRow.bytes;
        row.truncated = false;
        await renderMemberRows(state.currentRows);
      });
      hdr.appendChild(btnFull);
    }
    card.appendChild(hdr);

    const body = document.createElement('div');
    body.className = 'member-body';

    if (state.viewFormat === 'surprisal' && wasmHandle && state.wasmBridge?.analyze) {
      try {
        const analysis = await state.wasmBridge.analyze(wasmHandle, row.bytes.subarray(0, 2048), true);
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
  if (!node || !state.dataReader) return;

  const suggestedName = `node-${node.id}-${node.record_count}lines.jsonl`;
  let writable = null;
  const chunks = [];

  if (window.showSaveFilePicker) {
    try {
      const fh = await window.showSaveFilePicker({ suggestedName });
      writable = await fh.createWritable();
    } catch (err) {
      if (err.name === 'AbortError') return;
    }
  }

  const batchSize = 500;
  const nl = new Uint8Array([10]);
  for (let offset = 0; offset < node.record_count; offset += batchSize) {
    const count = Math.min(batchSize, node.record_count - offset);
    const { lineIds } = await state.mapCache.getMembers(node.member_start + offset, count);
    const rows = await state.dataReader.readLines(lineIds, { full: true });
    for (const r of rows) {
      if (writable) {
        await writable.write(r.bytes);
        await writable.write(nl);
      } else {
        chunks.push(r.bytes, nl);
      }
    }
  }

  if (writable) {
    await writable.close();
    setStatus(`Exported ${node.record_count.toLocaleString()} lines to ${suggestedName}.`, 'info');
  } else {
    const blob = new Blob(chunks, { type: 'application/x-ndjson' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = suggestedName;
    a.click();
    URL.revokeObjectURL(url);
  }
}

async function loadFromFileList(files, extraModelLoaders = new Map()) {
  const byName = new Map();
  for (const f of files) {
    byName.set(f.name, f);
  }
  const treeFile = files.find((f) => f.name.endsWith('.ltree.json'));
  if (!treeFile) {
    throw new Error('Could not find a .ltree.json file in the selected files/folder.');
  }
  const treeText = await treeFile.text();
  const tree = JSON.parse(treeText);

  const idxName = tree.source?.index_file;
  const idxFile = (idxName && byName.get(idxName)) || files.find((f) => f.name.endsWith('.ltidx'));
  if (!idxFile) {
    throw new Error(`Missing .ltidx index file (expected "${idxName || '*.ltidx'}").`);
  }

  const filesMeta = tree.source?.files;
  let sourceReader;
  if (Array.isArray(filesMeta) && filesMeta.length > 1) {
    const shards = [];
    for (const fm of filesMeta) {
      const f = byName.get(fm.filename);
      if (!f) {
        throw new Error(`Missing source shard "${fm.filename}" listed in .ltree.json`);
      }
      shards.push({
        reader: new BrowserFileReader(f),
        offsetStart: fm.offset_start,
        size: fm.file_size,
        filename: fm.filename,
      });
    }
    sourceReader = new MultiFileBlockReader(shards, tree.source.filename || 'dataset');
  } else {
    const srcName = tree.source?.filename;
    const srcFile =
      (srcName && byName.get(srcName)) ||
      files.find(
        (f) =>
          !f.name.endsWith('.ltree.json') &&
          !f.name.endsWith('.ltidx') &&
          !f.name.endsWith('.ltmap') &&
          !f.name.endsWith('.ecdc')
      );
    if (!srcFile) {
      throw new Error(`Missing source data file (expected "${srcName || 'source'}").`);
    }
    sourceReader = new BrowserFileReader(srcFile);
  }

  const mapName = tree.assignments?.file;
  const mapFile = (mapName && byName.get(mapName)) || files.find((f) => f.name.endsWith('.ltmap'));

  await activateDataset({
    treeJson: tree,
    sourceReader,
    indexReader: new BrowserFileReader(idxFile),
    mapReader: mapFile ? new BrowserFileReader(mapFile) : null,
    modelLoaders: extraModelLoaders,
  });
}

async function openFolder() {
  if (!window.showDirectoryPicker) {
    $('file-input').click();
    return;
  }
  try {
    const dirHandle = await window.showDirectoryPicker({ mode: 'read' });
    const files = [];
    const modelLoaders = new Map();
    for await (const [name, handle] of dirHandle.entries()) {
      if (handle.kind === 'file') {
        files.push(await handle.getFile());
      } else if (handle.kind === 'directory' && name === 'models') {
        for await (const [mname, mhandle] of handle.entries()) {
          if (mhandle.kind === 'file' && mname.endsWith('.ecdc')) {
            modelLoaders.set(`models/${mname}`, async () => {
              const f = await mhandle.getFile();
              return new Uint8Array(await f.arrayBuffer());
            });
          }
        }
      }
    }
    await loadFromFileList(files, modelLoaders);
  } catch (err) {
    if (err.name !== 'AbortError') setStatus(err.message, 'error');
  }
}

async function tryAutoLoadFromServer() {
  try {
    const res = await fetch('/api/manifest');
    if (!res.ok) return;
    const { files } = await res.json();
    if (!Array.isArray(files) || !files.length) return;
    const treeName = files.find((f) => f.endsWith('.ltree.json'));
    if (!treeName) return;

    const treeRes = await fetch(`/data/${encodeURIComponent(treeName)}`);
    if (!treeRes.ok) return;
    const tree = await treeRes.json();

    const idxName = tree.source?.index_file || files.find((f) => f.endsWith('.ltidx'));
    const srcName = tree.source?.filename;
    const mapName = tree.assignments?.file || files.find((f) => f.endsWith('.ltmap'));
    if (!idxName || !srcName) return;

    let sourceReader;
    const filesMeta = tree.source?.files;
    if (Array.isArray(filesMeta) && filesMeta.length > 1) {
      const shards = await Promise.all(
        filesMeta.map(async (fm) => ({
          reader: await HttpRangeReader.open(`/data/${encodeURIComponent(fm.filename)}`, fm.filename),
          offsetStart: fm.offset_start,
          size: fm.file_size,
          filename: fm.filename,
        }))
      );
      sourceReader = new MultiFileBlockReader(shards, tree.source.filename || 'dataset');
    } else {
      sourceReader = await HttpRangeReader.open(`/data/${encodeURIComponent(srcName)}`, srcName);
    }
    const indexReader = await HttpRangeReader.open(`/data/${encodeURIComponent(idxName)}`, idxName);
    const mapReader =
      tree.assignments?.storage === 'external-ltmap' && mapName
        ? await HttpRangeReader.open(`/data/${encodeURIComponent(mapName)}`, mapName)
        : null;

    const modelLoaders = new Map();
    for (const n of tree.nodes || []) {
      if (n.codec?.model_file) {
        const mf = n.codec.model_file;
        modelLoaders.set(mf, async () => {
          const r = await fetch(`/data/${mf}`);
          return new Uint8Array(await r.arrayBuffer());
        });
      }
    }

    await activateDataset({ treeJson: tree, sourceReader, indexReader, mapReader, modelLoaders });
  } catch {
    // Not running under `ecdc line-tree serve`; stay in local picker mode.
  }
}

function wireEvents() {
  $('btn-open-folder').addEventListener('click', openFolder);
  $('btn-open-files').addEventListener('click', () => $('file-input').click());
  $('file-input').addEventListener('change', async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    try {
      await loadFromFileList(files);
    } catch (err) {
      setStatus(err.message, 'error');
    }
  });

  // Drag-and-drop support
  document.body.addEventListener('dragover', (e) => {
    e.preventDefault();
    document.body.classList.add('drag-over');
  });
  document.body.addEventListener('dragleave', () => {
    document.body.classList.remove('drag-over');
  });
  document.body.addEventListener('drop', async (e) => {
    e.preventDefault();
    document.body.classList.remove('drag-over');
    const files = Array.from(e.dataTransfer?.files || []);
    if (!files.length) return;
    try {
      await loadFromFileList(files);
    } catch (err) {
      setStatus(err.message, 'error');
    }
  });

  $('btn-viz-tree').addEventListener('click', () => {
    state.vizMode = 'tree';
    $('btn-viz-tree').classList.add('active');
    $('btn-viz-icicle').classList.remove('active');
    renderHierarchy();
  });
  $('btn-viz-icicle').addEventListener('click', () => {
    state.vizMode = 'icicle';
    $('btn-viz-icicle').classList.add('active');
    $('btn-viz-tree').classList.remove('active');
    renderHierarchy();
  });
  $('icicle-size-select').addEventListener('change', (e) => {
    state.icicleSizeBy = e.target.value;
    renderHierarchy();
  });

  $('tree-filter-input').addEventListener('input', (e) => {
    state.treeFilter = e.target.value;
    renderHierarchy();
  });

  for (const tab of ['all', 'fields', 'exemplars', 'outliers']) {
    $(`tab-${tab}`).addEventListener('click', async () => {
      state.memberTab = tab;
      state.page = 0;
      renderNodeStats(state.nodeById.get(state.selectedId));
      await loadAndRenderMembers();
    });
  }

  $('fields-filter-input').addEventListener('input', (e) => {
    state.fieldsFilter = e.target.value;
    const key = `${state.selectedId}:${state.fieldsSampleSize}`;
    renderFieldsTable(state.fieldsProfileCache.get(key));
  });
  $('fields-sort-select').addEventListener('change', (e) => {
    state.fieldsSort = e.target.value;
    const key = `${state.selectedId}:${state.fieldsSampleSize}`;
    renderFieldsTable(state.fieldsProfileCache.get(key));
  });
  $('fields-sample-select').addEventListener('change', async (e) => {
    state.fieldsSampleSize = parseInt(e.target.value, 10) || 250;
    if (state.memberTab === 'fields') {
      await loadAndRenderFieldsTab();
    }
  });

  $('view-format-select').addEventListener('change', async (e) => {
    state.viewFormat = e.target.value;
    await renderMemberRows(state.currentRows);
  });

  $('page-filter-input').addEventListener('input', async (e) => {
    state.pageFilter = e.target.value;
    await renderMemberRows(state.currentRows);
  });

  $('btn-prev-page').addEventListener('click', async () => {
    if (state.page > 0) {
      state.page -= 1;
      await loadAndRenderMembers();
    }
  });
  $('btn-next-page').addEventListener('click', async () => {
    state.page += 1;
    await loadAndRenderMembers();
  });
  $('btn-export-subtree').addEventListener('click', exportSelectedSubtree);
}

wireEvents();
tryAutoLoadFromServer();
