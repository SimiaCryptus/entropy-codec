// Collapsible tree list & interactive Icicle / Treemap hierarchy visualizations.

/**
 * Maps bits-per-byte (bpb) to a smooth HSL color (green = low entropy, amber = medium, red = high).
 * @param {number} bpb
 * @param {number} minBpb
 * @param {number} maxBpb
 */
export function bpbToColor(bpb, minBpb = 0.5, maxBpb = 4.5) {
  const span = Math.max(0.25, maxBpb - minBpb);
  const t = Math.max(0, Math.min(1, (bpb - minBpb) / span));
  // Hue: 150 (emerald) -> 42 (amber) -> 4 (red)
  const hue = Math.round(150 * (1 - t) + 4 * t);
  return `hsl(${hue}, 68%, 42%)`;
}

export function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function formatCount(n) {
  if (n < 1000) return String(n);
  if (n < 1e6) return `${(n / 1e3).toFixed(1)}k`;
  return `${(n / 1e6).toFixed(2)}M`;
}

/**
 * Renders the collapsible hierarchical tree list into `container`.
 */
export function renderTreeList(
  container,
  tree,
  selectedId,
  expandedSet,
  filterText,
  onSelect,
  onToggle
) {
  container.innerHTML = '';
  if (!tree || !tree.nodes || !tree.nodes.length) return;

  const nodeById = new Map(tree.nodes.map((n) => [n.id, n]));
  const totalRecords = Math.max(1, tree.nodes[0].record_count);
  const bpbs = tree.nodes.map((n) => n.codec?.bpb ?? 0);
  const minBpb = Math.min(...bpbs);
  const maxBpb = Math.max(...bpbs);
  const q = (filterText || '').trim().toLowerCase();

  // Compute which nodes match the filter (or have a matching descendant)
  const matchesSubtree = new Set();
  if (q) {
    const check = (id) => {
      const n = nodeById.get(id);
      if (!n) return false;
      const words = (n.top_words || []).map((w) => w.word.toLowerCase());
      const seeds = (n.split?.seed_words || []).map((w) => w.toLowerCase());
      let ok =
        String(n.id) === q || words.some((w) => w.includes(q)) || seeds.some((w) => w.includes(q));
      for (const cid of n.children || []) {
        if (check(cid)) ok = true;
      }
      if (ok) matchesSubtree.add(id);
      return ok;
    };
    check(0);
  }

  const frag = document.createDocumentFragment();

  const walk = (id) => {
    const n = nodeById.get(id);
    if (!n) return;
    if (q && !matchesSubtree.has(id)) return;

    const row = document.createElement('div');
    row.className = `tree-row${n.id === selectedId ? ' selected' : ''}${n.is_leaf ? ' is-leaf' : ''}`;
    row.style.paddingLeft = `${8 + n.depth * 16}px`;
    row.dataset.nodeId = String(n.id);

    const toggleBtn = document.createElement('button');
    toggleBtn.type = 'button';
    toggleBtn.className = 'tree-toggle';
    if (n.is_leaf) {
      toggleBtn.textContent = '•';
      toggleBtn.disabled = true;
    } else {
      const isOpen = expandedSet.has(n.id) || Boolean(q);
      toggleBtn.textContent = isOpen ? '▾' : '▸';
      toggleBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        onToggle(n.id);
      });
    }
    row.appendChild(toggleBtn);

    const dot = document.createElement('span');
    dot.className = 'bpb-dot';
    dot.style.background = bpbToColor(n.codec?.bpb ?? 0, minBpb, maxBpb);
    dot.title = `${(n.codec?.bpb ?? 0).toFixed(2)} bpb`;
    row.appendChild(dot);

    const label = document.createElement('span');
    label.className = 'tree-label';
    const topW = (n.top_words || [])
      .slice(0, 2)
      .map((w) => w.word)
      .join(', ');
    label.textContent = n.depth === 0 ? `Root` : topW || `Cluster #${n.id}`;
    row.appendChild(label);

    const meta = document.createElement('span');
    meta.className = 'tree-meta';
    const pct = ((100 * n.record_count) / totalRecords).toFixed(1);
    meta.textContent = `${formatCount(n.record_count)} (${pct}%) · ${(n.codec?.bpb ?? 0).toFixed(2)}`;
    row.appendChild(meta);

    row.addEventListener('click', () => onSelect(n.id));
    frag.appendChild(row);

    if (!n.is_leaf && (expandedSet.has(n.id) || Boolean(q))) {
      for (const cid of n.children || []) {
        walk(cid);
      }
    }
  };

  walk(0);
  container.appendChild(frag);
}

/**
 * Renders an interactive SVG Icicle partition chart sized by `sizeBy` ('records' | 'bytes')
 * and colored by bits-per-byte.
 */
export function renderIcicleChart(container, tree, selectedId, sizeBy, onSelect) {
  container.innerHTML = '';
  if (!tree || !tree.nodes || !tree.nodes.length) return;

  const nodeById = new Map(tree.nodes.map((n) => [n.id, n]));
  const maxDepth = Math.max(1, ...tree.nodes.map((n) => n.depth));
  const bpbs = tree.nodes.map((n) => n.codec?.bpb ?? 0);
  const minBpb = Math.min(...bpbs);
  const maxBpb = Math.max(...bpbs);

  const width = Math.max(260, container.clientWidth || 320);
  const rowH = 34;
  const height = (maxDepth + 1) * rowH + 8;

  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.setAttribute('class', 'icicle-svg');
  svg.style.width = '100%';
  svg.style.height = `${height}px`;

  const weightOf = (n) =>
    sizeBy === 'bytes' ? Math.max(1, n.raw_bytes) : Math.max(1, n.record_count);

  const drawNode = (id, x, w) => {
    const n = nodeById.get(id);
    if (!n || w < 1) return;
    const y = n.depth * rowH + 4;
    const g = document.createElementNS(svgNS, 'g');
    g.style.cursor = 'pointer';

    const rect = document.createElementNS(svgNS, 'rect');
    rect.setAttribute('x', String(x + 0.5));
    rect.setAttribute('y', String(y));
    rect.setAttribute('width', String(Math.max(1, w - 1)));
    rect.setAttribute('height', String(rowH - 2));
    rect.setAttribute('rx', '3');
    rect.setAttribute('fill', bpbToColor(n.codec?.bpb ?? 0, minBpb, maxBpb));
    rect.setAttribute('fill-opacity', n.id === selectedId ? '1.0' : '0.78');
    rect.setAttribute('stroke', n.id === selectedId ? '#ffffff' : '#0b0f17');
    rect.setAttribute('stroke-width', n.id === selectedId ? '2' : '1');
    g.appendChild(rect);

    const title = document.createElementNS(svgNS, 'title');
    const words = (n.top_words || [])
      .slice(0, 4)
      .map((tw) => tw.word)
      .join(', ');
    title.textContent = `Node #${n.id} (depth ${n.depth})\n${n.record_count.toLocaleString()} lines · ${formatBytes(n.raw_bytes)}\n${(n.codec?.bpb ?? 0).toFixed(2)} bpb\nWords: ${words}`;
    g.appendChild(title);

    if (w > 46) {
      const txt = document.createElementNS(svgNS, 'text');
      txt.setAttribute('x', String(x + 5));
      txt.setAttribute('y', String(y + 19));
      txt.setAttribute('fill', '#ffffff');
      txt.setAttribute('font-size', '11');
      txt.setAttribute('font-family', 'var(--sans)');
      const lbl = n.depth === 0 ? 'Root' : n.top_words?.[0]?.word || `#${n.id}`;
      const maxChars = Math.max(2, Math.floor((w - 10) / 6.5));
      txt.textContent = lbl.length > maxChars ? lbl.slice(0, maxChars - 1) + '…' : lbl;
      g.appendChild(txt);
    }

    g.addEventListener('click', () => onSelect(n.id));
    svg.appendChild(g);

    if (n.children && n.children.length) {
      const totalW = n.children.reduce((acc, cid) => acc + weightOf(nodeById.get(cid)), 0);
      let cx = x;
      for (const cid of n.children) {
        const cw = (w * weightOf(nodeById.get(cid))) / totalW;
        drawNode(cid, cx, cw);
        cx += cw;
      }
    }
  };

  drawNode(0, 0, width);
  container.appendChild(svg);
}
