//! Pluggable word-set extraction for line-tree seed clustering.
//!
//! Each line is transformed into a **set** of distinct tokens (presence/absence only).

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;

/// Word extraction strategy for converting a line into a set of tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WordExtractor {
    /// Maximal runs of `[A-Za-z0-9_]+` (equivalent to `(?<!\w)(\w+)`).
    AsciiWord {
        lowercase: bool,
        min_len: usize,
        max_len: usize,
        drop_numeric: bool,
    },
    /// Maximal runs of Unicode alphanumeric + `_`.
    UnicodeWord {
        lowercase: bool,
        min_len: usize,
        max_len: usize,
        drop_numeric: bool,
    },
    /// Zero-dependency JSONL structural extractor (`k:<key>`, `t:<key>:<type>`,
    /// and `v:<key>=<val>` for short scalar values). Falls back to `AsciiWord` on non-JSON lines.
    Jsonl { max_scalar_len: usize },
    /// Splits on any byte contained in `delims`.
    Delimiter { delims: Vec<u8>, max_len: usize },
    /// Overlapping `n`-byte shingles (automatic fallback when word extraction yields 0 features).
    ByteShingles { n: usize },
}

impl Default for WordExtractor {
    fn default() -> Self {
        Self::AsciiWord {
            lowercase: false,
            min_len: 2,
            max_len: 64,
            drop_numeric: true,
        }
    }
}

impl WordExtractor {
    pub fn ascii_default() -> Self {
        Self::default()
    }

    pub fn jsonl_default() -> Self {
        Self::Jsonl { max_scalar_len: 32 }
    }

    pub fn shingles(n: usize) -> Self {
        Self::ByteShingles { n: n.max(2).min(8) }
    }

    pub fn label(&self) -> String {
        match self {
            Self::AsciiWord { .. } => String::from("ascii-word"),
            Self::UnicodeWord { .. } => String::from("unicode-word"),
            Self::Jsonl { .. } => String::from("jsonl"),
            Self::Delimiter { .. } => String::from("delim"),
            Self::ByteShingles { n } => alloc::format!("shingle:{}", n),
        }
    }

    /// Extracts the deduplicated set of word tokens from `line` into `out`.
    pub fn extract_into(&self, line: &[u8], out: &mut BTreeSet<Vec<u8>>) {
        out.clear();
        match self {
            Self::AsciiWord {
                lowercase,
                min_len,
                max_len,
                drop_numeric,
            } => extract_ascii_words(line, *lowercase, *min_len, *max_len, *drop_numeric, out),
            Self::UnicodeWord {
                lowercase,
                min_len,
                max_len,
                drop_numeric,
            } => extract_unicode_words(line, *lowercase, *min_len, *max_len, *drop_numeric, out),
            Self::Jsonl { max_scalar_len } => {
                if !extract_jsonl_tokens(line, *max_scalar_len, out) {
                    extract_ascii_words(line, false, 2, 64, true, out);
                }
            }
            Self::Delimiter { delims, max_len } => {
                extract_delim_words(line, delims, *max_len, out);
            }
            Self::ByteShingles { n } => {
                let n = (*n).max(2);
                if line.len() >= n {
                    for w in line.windows(n) {
                        out.insert(w.to_vec());
                    }
                } else if !line.is_empty() {
                    out.insert(line.to_vec());
                }
            }
        }
    }

    /// Convenience helper returning a new `BTreeSet<Vec<u8>>`.
    pub fn extract(&self, line: &[u8]) -> BTreeSet<Vec<u8>> {
        let mut out = BTreeSet::new();
        self.extract_into(line, &mut out);
        out
    }
}

#[inline]
fn is_ascii_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn extract_ascii_words(
    line: &[u8],
    lowercase: bool,
    min_len: usize,
    max_len: usize,
    drop_numeric: bool,
    out: &mut BTreeSet<Vec<u8>>,
) {
    let mut i = 0;
    let n = line.len();
    while i < n {
        if !is_ascii_word_byte(line[i]) {
            i += 1;
            continue;
        }
        let start = i;
        let mut all_digits = true;
        while i < n && is_ascii_word_byte(line[i]) {
            if !line[i].is_ascii_digit() {
                all_digits = false;
            }
            i += 1;
        }
        let len = i - start;
        if len < min_len || len > max_len || (drop_numeric && all_digits) {
            continue;
        }
        let slice = &line[start..i];
        if lowercase {
            let mut v = Vec::with_capacity(len);
            for &b in slice {
                v.push(b.to_ascii_lowercase());
            }
            out.insert(v);
        } else {
            out.insert(slice.to_vec());
        }
    }
}

fn extract_unicode_words(
    line: &[u8],
    lowercase: bool,
    min_len: usize,
    max_len: usize,
    drop_numeric: bool,
    out: &mut BTreeSet<Vec<u8>>,
) {
    let Ok(text) = core::str::from_utf8(line) else {
        extract_ascii_words(line, lowercase, min_len, max_len, drop_numeric, out);
        return;
    };
    let mut cur = String::new();
    let mut char_count = 0usize;
    let mut all_numeric = true;

    let flush = |cur: &mut String,
                 char_count: &mut usize,
                 all_numeric: &mut bool,
                 out: &mut BTreeSet<Vec<u8>>| {
        if *char_count >= min_len
            && *char_count <= max_len
            && !(drop_numeric && *all_numeric)
        {
            out.insert(cur.as_bytes().to_vec());
        }
        cur.clear();
        *char_count = 0;
        *all_numeric = true;
    };

    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            if !ch.is_numeric() {
                all_numeric = false;
            }
            if lowercase {
                for lc in ch.to_lowercase() {
                    cur.push(lc);
                }
            } else {
                cur.push(ch);
            }
            char_count += 1;
        } else if char_count > 0 {
            flush(&mut cur, &mut char_count, &mut all_numeric, out);
        }
    }
    if char_count > 0 {
        flush(&mut cur, &mut char_count, &mut all_numeric, out);
    }
}

fn extract_delim_words(
    line: &[u8],
    delims: &[u8],
    max_len: usize,
    out: &mut BTreeSet<Vec<u8>>,
) {
    let mut start = 0;
    for (i, &b) in line.iter().enumerate() {
        if delims.contains(&b) {
            if i > start && (i - start) <= max_len {
                out.insert(line[start..i].to_vec());
            }
            start = i + 1;
        }
    }
    if line.len() > start && (line.len() - start) <= max_len {
        out.insert(line[start..].to_vec());
    }
}

/// Lightweight zero-dependency JSONL structural tokenizer.
/// Emits `k:<key>`, `t:<key>:<type>`, and `v:<key>=<val>` (for short scalars).
/// Accepts truncated JSON prefixes (e.g., when capped by `seed_max_line_bytes`),
/// returning `true` as long as the line starts with `{` and at least one token was extracted.
fn extract_jsonl_tokens(line: &[u8], max_scalar_len: usize, out: &mut BTreeSet<Vec<u8>>) -> bool {
    let mut i = skip_ws(line, 0);
    if i >= line.len() || line[i] != b'{' {
        return false;
    }
    let mut prefix: Vec<Vec<u8>> = Vec::new();
    let _ = scan_json_object(line, &mut i, &mut prefix, max_scalar_len, 0, out);
    !out.is_empty()
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn parse_json_string(b: &[u8], i: &mut usize) -> Option<Vec<u8>> {
    if *i >= b.len() || b[*i] != b'"' {
        return None;
    }
    *i += 1;
    let mut s = Vec::new();
    while *i < b.len() {
        let c = b[*i];
        *i += 1;
        if c == b'"' {
            return Some(s);
        }
        if c == b'\\' {
            if *i >= b.len() {
                return None;
            }
            let esc = b[*i];
            *i += 1;
            match esc {
                b'"' | b'\\' | b'/' => s.push(esc),
                b'n' => s.push(b'\n'),
                b'r' => s.push(b'\r'),
                b't' => s.push(b'\t'),
                _ => s.push(esc),
            }
        } else {
            s.push(c);
        }
    }
    None
}

fn make_key_path(prefix: &[Vec<u8>], key: &[u8]) -> Vec<u8> {
    let mut path = Vec::new();
    for p in prefix {
        path.extend_from_slice(p);
        path.push(b'.');
    }
    path.extend_from_slice(key);
    path
}

fn emit_prefixed(tag: &[u8], key_path: &[u8], suffix: Option<(&[u8], &[u8])>, out: &mut BTreeSet<Vec<u8>>) {
    let mut tok = Vec::with_capacity(tag.len() + key_path.len() + 16);
    tok.extend_from_slice(tag);
    tok.extend_from_slice(key_path);
    if let Some((sep, val)) = suffix {
        tok.extend_from_slice(sep);
        tok.extend_from_slice(val);
    }
    out.insert(tok);
}

fn scan_json_object(
    b: &[u8],
    i: &mut usize,
    prefix: &mut Vec<Vec<u8>>,
    max_scalar_len: usize,
    depth: usize,
    out: &mut BTreeSet<Vec<u8>>,
) -> bool {
    if depth > 6 || *i >= b.len() || b[*i] != b'{' {
        return false;
    }
    *i += 1;
    *i = skip_ws(b, *i);
    if *i < b.len() && b[*i] == b'}' {
        *i += 1;
        return true;
    }
    while *i < b.len() {
        *i = skip_ws(b, *i);
        let Some(key) = parse_json_string(b, i) else {
            return false;
        };
        *i = skip_ws(b, *i);
        if *i >= b.len() || b[*i] != b':' {
            return false;
        }
        *i += 1;
        *i = skip_ws(b, *i);
        if *i >= b.len() {
            return false;
        }
        let key_path = make_key_path(prefix, &key);
        emit_prefixed(b"k:", &key_path, None, out);

        match b[*i] {
            b'"' => {
                emit_prefixed(b"t:", &key_path, Some((b":", b"str")), out);
                let Some(val) = parse_json_string(b, i) else {
                    return false;
                };
                if !val.is_empty() && val.len() <= max_scalar_len {
                    emit_prefixed(b"v:", &key_path, Some((b"=", &val)), out);
                }
            }
            b'{' => {
                emit_prefixed(b"t:", &key_path, Some((b":", b"obj")), out);
                prefix.push(key);
                let ok = scan_json_object(b, i, prefix, max_scalar_len, depth + 1, out);
                prefix.pop();
                if !ok {
                    return false;
                }
            }
            b'[' => {
                emit_prefixed(b"t:", &key_path, Some((b":", b"arr")), out);
                if !skip_json_value(b, i, depth + 1) {
                    return false;
                }
            }
            b't' | b'f' => {
                emit_prefixed(b"t:", &key_path, Some((b":", b"bool")), out);
                let start = *i;
                while *i < b.len() && b[*i].is_ascii_alphabetic() {
                    *i += 1;
                }
                emit_prefixed(b"v:", &key_path, Some((b"=", &b[start..*i])), out);
            }
            b'n' => {
                emit_prefixed(b"t:", &key_path, Some((b":", b"null")), out);
                while *i < b.len() && b[*i].is_ascii_alphabetic() {
                    *i += 1;
                }
            }
            b'-' | b'0'..=b'9' => {
                emit_prefixed(b"t:", &key_path, Some((b":", b"num")), out);
                let start = *i;
                while *i < b.len()
                    && (b[*i].is_ascii_digit() || matches!(b[*i], b'-' | b'+' | b'.' | b'e' | b'E'))
                {
                    *i += 1;
                }
                let slice = &b[start..*i];
                if slice.len() <= 6 && !slice.contains(&b'.') {
                    emit_prefixed(b"v:", &key_path, Some((b"=", slice)), out);
                }
            }
            _ => return false,
        }

        *i = skip_ws(b, *i);
        if *i >= b.len() {
            return false;
        }
        if b[*i] == b',' {
            *i += 1;
        } else if b[*i] == b'}' {
            *i += 1;
            return true;
        } else {
            return false;
        }
    }
    false
}

fn skip_json_value(b: &[u8], i: &mut usize, depth: usize) -> bool {
    if depth > 16 || *i >= b.len() {
        return false;
    }
    *i = skip_ws(b, *i);
    if *i >= b.len() {
        return false;
    }
    match b[*i] {
        b'"' => parse_json_string(b, i).is_some(),
        b'{' | b'[' => {
            let open = b[*i];
            let close = if open == b'{' { b'}' } else { b']' };
            let mut nest = 1usize;
            *i += 1;
            while *i < b.len() && nest > 0 {
                match b[*i] {
                    b'"' => {
                        if parse_json_string(b, i).is_none() {
                            return false;
                        }
                    }
                    c if c == open => {
                        nest += 1;
                        *i += 1;
                    }
                    c if c == close => {
                        nest -= 1;
                        *i += 1;
                    }
                    _ => *i += 1,
                }
            }
            nest == 0
        }
        _ => {
            while *i < b.len() && !matches!(b[*i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                *i += 1;
            }
            true
        }
    }
}
