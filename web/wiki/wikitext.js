// Lightweight MediaWiki wikitext -> Markdown converter for rendering with `marked.js`.

export function articleHash(target) {
  const encoded = encodeURIComponent(
    String(target || '')
      .trim()
      .replace(/\s+/g, '_')
  )
    .replace(/\(/g, '%28')
    .replace(/\)/g, '%29');
  return '#article/' + encoded;
}

export function parseArticleFromUrl(loc = window.location) {
  const h = loc?.hash || '';
  if (h.startsWith('#article/')) {
    try {
      return decodeURIComponent(h.slice('#article/'.length)).replace(/_/g, ' ').trim() || null;
    } catch {
      return h.slice('#article/'.length).replace(/_/g, ' ').trim() || null;
    }
  }
  const q = new URLSearchParams(loc?.search || '').get('article');
  if (q) {
    return q.replace(/_/g, ' ').trim() || null;
  }
  return null;
}

function encodeWikiTarget(target) {
  return articleHash(target);
}

function stripBalancedTemplates(text, onInfobox) {
  let out = '';
  let i = 0;
  const n = text.length;
  while (i < n) {
    if (text[i] === '{' && text[i + 1] === '{') {
      let depth = 1;
      const start = i;
      i += 2;
      while (i < n && depth > 0) {
        if (text[i] === '{' && text[i + 1] === '{') {
          depth++;
          i += 2;
        } else if (text[i] === '}' && text[i + 1] === '}') {
          depth--;
          i += 2;
        } else {
          i++;
        }
      }
      const body = text.slice(start + 2, i - 2).trim();
      const lower = body.toLowerCase();
      if (lower.startsWith('infobox')) {
        const rows = [];
        for (const line of body.split('\n')) {
          const m = line.match(/^\s*\|\s*([^=|\n]{1,40})\s*=\s*(.+)$/);
          if (m) {
            const k = m[1].trim().replace(/_/g, ' ');
            const v = m[2].trim();
            if (v && !v.startsWith('{{') && rows.length < 18) {
              rows.push([k, v]);
            }
          }
        }
        if (rows.length && onInfobox) onInfobox(rows);
      } else if (lower.startsWith('quote|') || lower.startsWith('blockquote|')) {
        const parts = body.split('|').slice(1);
        const q = parts[0]?.replace(/^text=/i, '').trim();
        if (q) out += `\n> ${q}\n`;
      } else if (lower.startsWith('lang-') || lower.startsWith('lang|')) {
        const parts = body.split('|');
        const txt = parts[parts.length - 1]?.trim();
        if (txt) out += `*${txt}*`;
      } else if (lower.startsWith('convert|')) {
        const parts = body.split('|');
        if (parts.length >= 3) out += `${parts[1]} ${parts[2]}`;
      } else if (lower.startsWith('main|') || lower.startsWith('see also|')) {
        const target = body.split('|')[1]?.trim();
        if (target) out += `\n*See also: [${target}](${encodeWikiTarget(target)})*\n`;
      }
      // Other templates (citations, navboxes, etc.) are omitted for clean reading
      continue;
    }
    out += text[i++];
  }
  return out;
}

/**
 * Converts MediaWiki wikitext into clean Markdown suitable for `marked.parse()`.
 */
export function wikitextToMarkdown(rawWikitext) {
  const src = String(rawWikitext || '').replace(/\r\n/g, '\n');

  // 1. Detect #REDIRECT [[Target]]
  const redir = src.match(/^\s*#REDIRECT\s*\[\[([^\]|#]+)(?:#[^\]]*)?(?:\|[^\]]*)?\]\]/i);
  if (redir) {
    const target = redir[1].trim();
    return {
      isRedirect: true,
      redirectTarget: target,
      markdown: `> **Redirect** &rarr; [${target}](${encodeWikiTarget(target)})`,
      categories: [],
      infobox: [],
    };
  }

  let s = src;

  // 2. Remove HTML comments and __TOC__ / magic words
  s = s.replace(/<!--[\s\S]*?-->/g, '');
  s = s.replace(/__[A-Z]+__/g, '');

  // 3. Extract [[Category:...]] links
  const categories = [];
  s = s.replace(/\[\[Category:([^\]|]+)(?:\|[^\]]*)?\]\]/gi, (_, cat) => {
    const name = cat.trim();
    if (name && !categories.includes(name)) categories.push(name);
    return '';
  });

  // 4. Remove File:/Image: embeds (keep captions concise or omit)
  s = s.replace(/\[\[(?:File|Image):[^[\]]*(?:\[\[[^[\]]*\]\][^[\]]*)*\]\]/gi, '');

  // 5. Convert <syntaxhighlight> / <source> / <pre> / <math>
  s = s.replace(
    /<(?:syntaxhighlight|source)(?:\s+lang=["']?([^"'\s>]+)["']?)?[^>]*>([\s\S]*?)<\/(?:syntaxhighlight|source)>/gi,
    (_, lang, code) => `\n\`\`\`${lang || ''}\n${code.trim()}\n\`\`\`\n`
  );
  s = s.replace(/<pre[^>]*>([\s\S]*?)<\/pre>/gi, (_, code) => `\n\`\`\`\n${code.trim()}\n\`\`\`\n`);
  s = s.replace(/<math[^>]*>([\s\S]*?)<\/math>/gi, (_, expr) => `\`${expr.trim()}\``);

  // 6. Collapse <ref>...</ref> into compact superscript footnote markers
  let refCount = 0;
  s = s.replace(/<ref[^>]*\/>/gi, '');
  s = s.replace(/<ref[^>]*>[\s\S]*?<\/ref>/gi, () => {
    refCount++;
    return `<sup>[${refCount}]</sup>`;
  });

  // 7. Strip/transform {{templates}} and capture infobox rows
  let infobox = [];
  s = stripBalancedTemplates(s, (rows) => {
    if (!infobox.length) infobox = rows;
  });

  // 8. Strip simple wiki tables {| ... |} that clutter prose
  s = s.replace(/\{\|[\s\S]*?\|\}/g, '\n*(table omitted — switch to Raw Wikitext to view)*\n');

  // 9. Lists (*, **, #, ##) and definition lists (; / :) — MUST run before headings (#) and bold (**)
  s = s.replace(/^(\*+)\s*/gm, (_, stars) => `${'  '.repeat(stars.length - 1)}- `);
  s = s.replace(/^(#+)\s*/gm, (_, hashes) => `${'  '.repeat(hashes.length - 1)}1. `);
  s = s.replace(/^;\s*(.+)$/gm, '**$1**');
  s = s.replace(/^:\s*(.+)$/gm, '> $1');

  // 10. Headings: == H2 == .. ====== H6 ======
  s = s.replace(/^(={2,6})\s*(.+?)\s*\1\s*$/gm, (_, eq, title) => {
    return `${'#'.repeat(eq.length)} ${title.trim()}`;
  });

  // 11. Bold / Italic
  s = s.replace(/'''''([^'\n]+)'''''/g, '***$1***');
  s = s.replace(/'''([^'\n]+)'''/g, '**$1**');
  s = s.replace(/''([^'\n]+)''/g, '*$1*');

  // 12. Internal Wikilinks: [[Target|Label]] and [[Target]]
  s = s.replace(/\[\[([^\]|#]+)(?:#([^\]|]*))?\|([^\]]+)\]\]/g, (_, target, _sec, label) => {
    return `[${label.trim()}](${encodeWikiTarget(target)})`;
  });
  s = s.replace(/\[\[([^\]|#]+)(?:#([^\]]*))?\]\]/g, (_, target) => {
    const t = target.trim();
    return `[${t}](${encodeWikiTarget(t)})`;
  });

  // 13. External links: [https://... Label] and [https://...]
  s = s.replace(/\[(https?:\/\/[^\s\]]+)\s+([^\]]+)\]/g, '[$2]($1)');
  s = s.replace(/\[(https?:\/\/[^\s\]]+)\]/g, '<$1>');

  // 14. Clean up excessive blank lines
  s = s.replace(/\n{3,}/g, '\n\n').trim();

  // Clean wikilinks inside captured infobox values too
  infobox = infobox.map(([k, v]) => [
    k,
    v
      .replace(
        /\[\[([^\]|#]+)(?:#[^\]|]*)?\|([^\]]+)\]\]/g,
        (_, t, l) => `[${l.trim()}](${encodeWikiTarget(t)})`
      )
      .replace(/\[\[([^\]|#]+)(?:#[^\]]*)?\]\]/g, (_, t) => `[${t.trim()}](${encodeWikiTarget(t)})`)
      .replace(/'''([^']+)'''/g, '**$1**')
      .replace(/''([^']+)''/g, '*$1*')
      .replace(/<[^>]+>/g, ' ')
      .trim(),
  ]);

  return {
    isRedirect: false,
    redirectTarget: null,
    markdown: s,
    categories,
    infobox,
  };
}
