//! Codec-library oracle manifest loader for `ecar optimize --seed-library`.
//!
//! Loads pre-trained codecs from a local or remote `manifest.json` (or `catalog.json` / directory)
//! strictly as read-only initialization oracles for Stage 1 EM seeding. External library models
//! are **never** embedded into the `.ecar` archive — every archive remains 100% self-contained
//! and independent.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use entropy_codec::{AlphabetKind, ByteBpeTokenizer, CompiledCodec};

/// Single entry parsed from a seed-oracle `manifest.json` (or `catalog.json`).
#[derive(Debug, Clone)]
pub struct OracleManifestEntry {
    pub id: String,
    pub domain: String,
    pub category: String,
    pub encoding: String,
    pub strategy: String,
    #[allow(dead_code)]
    pub order: usize,
    pub path: String,
    pub bpe_path: Option<String>,
}

/// Parsed oracle manifest (`library/manifest.json` or `library/catalog.json`).
#[derive(Debug, Clone)]
pub struct OracleManifest {
    pub base_url: String,
    pub oracles: Vec<OracleManifestEntry>,
}

/// Loaded read-only initialization oracle ready for fast surprisal scoring.
pub struct LoadedOracle {
    #[allow(dead_code)]
    pub id: String,
    pub domain: String,
    #[allow(dead_code)]
    pub category: String,
    pub codec: CompiledCodec,
    pub bpe: Option<ByteBpeTokenizer>,
}

// ---------------------------------------------------------------------------
// Zero-dependency RFC 8259 JSON parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            JsonVal::Num(n) if *n >= 0.0 => Some(*n as usize),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(map) => map.get(key),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "Unexpected EOF while parsing JSON".to_string())?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonVal::Str),
            b't' => self.expect_lit(b"true", JsonVal::Bool(true)),
            b'f' => self.expect_lit(b"false", JsonVal::Bool(false)),
            b'n' => self.expect_lit(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(format!(
                "Unexpected JSON byte '{}' at offset {}",
                b as char, self.pos
            )),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("Invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("Expected JSON object key at offset {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!(
                    "Expected ':' after key '{key}' at offset {}",
                    self.pos
                ));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "Expected ',' or '}}' in JSON object at offset {}",
                        self.pos
                    ))
                }
            }
        }
        Ok(JsonVal::Obj(map))
    }

    fn parse_array(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(arr));
        }
        loop {
            let val = self.parse_value()?;
            arr.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "Expected ',' or ']' in JSON array at offset {}",
                        self.pos
                    ))
                }
            }
        }
        Ok(JsonVal::Arr(arr))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err("Unterminated JSON string escape".to_string());
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err("Truncated \\uXXXX escape in JSON string".to_string());
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| "Invalid UTF-8 in \\u escape".to_string())?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| format!("Invalid hex in \\u{hex}"))?;
                            self.pos += 4;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                        other => out.push(other as char),
                    }
                }
                _ => {
                    // Decode UTF-8 char starting at pos - 1
                    let start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| format!("Invalid UTF-8 in JSON string at offset {start}"))?;
                    let ch = s.chars().next().unwrap();
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "Invalid UTF-8 in JSON number".to_string())?;
        let n: f64 = s
            .parse()
            .map_err(|_| format!("Invalid JSON number '{s}'"))?;
        Ok(JsonVal::Num(n))
    }
}

/// Parses either a dedicated `library/manifest.json` (`oracles` array) or a full
/// `library/catalog.json` (`codecs` array, automatically deduplicating per `(encoding, domain)`
/// and excluding slow neural codecs).
pub fn parse_oracle_manifest_json(json_str: &str) -> Result<OracleManifest, String> {
    let mut parser = JsonParser::new(json_str);
    let root = parser.parse_value()?;
    let base_url = root
        .get("base_url")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string();

    if let Some(arr) = root.get("oracles").and_then(JsonVal::as_array) {
        let mut oracles = Vec::with_capacity(arr.len());
        for item in arr {
            let id = item
                .get("id")
                .and_then(JsonVal::as_str)
                .ok_or("Manifest oracle entry missing 'id'")?
                .to_string();
            let path = item
                .get("path")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| format!("Manifest oracle '{id}' missing 'path'"))?
                .to_string();
            let domain = item
                .get("domain")
                .and_then(JsonVal::as_str)
                .unwrap_or(&id)
                .to_string();
            let category = item
                .get("category")
                .and_then(JsonVal::as_str)
                .unwrap_or("domain-specific")
                .to_string();
            let encoding = item
                .get("encoding")
                .and_then(JsonVal::as_str)
                .unwrap_or("bytes")
                .to_string();
            let strategy = item
                .get("strategy")
                .and_then(JsonVal::as_str)
                .unwrap_or("range")
                .to_string();
            let order = item.get("order").and_then(JsonVal::as_usize).unwrap_or(2);
            let bpe_path = item
                .get("bpe_path")
                .and_then(JsonVal::as_str)
                .map(|s| s.to_string());
            oracles.push(OracleManifestEntry {
                id,
                domain,
                category,
                encoding,
                strategy,
                order,
                path,
                bpe_path,
            });
        }
        return Ok(OracleManifest { base_url, oracles });
    }

    // Fallback: parse `library/catalog.json` (`codecs` array) and select one fast Markov oracle per (encoding, domain)
    if let Some(arr) = root.get("codecs").and_then(JsonVal::as_array) {
        let mut grouped: BTreeMap<
            (String, String),
            ((usize, usize, usize, String), OracleManifestEntry),
        > = BTreeMap::new();
        for item in arr {
            let strategy = item
                .get("strategy")
                .and_then(JsonVal::as_str)
                .unwrap_or("range");
            if strategy == "neural" {
                continue;
            }
            let Some(id) = item.get("id").and_then(JsonVal::as_str) else {
                continue;
            };
            let encoding = item
                .get("encoding")
                .and_then(JsonVal::as_str)
                .unwrap_or("bytes")
                .to_string();
            let category = item
                .get("category")
                .and_then(JsonVal::as_str)
                .unwrap_or("domain-specific")
                .to_string();
            let order = item.get("depth").and_then(JsonVal::as_usize).unwrap_or(2);
            let codec_obj = item.get("codec");
            let path = codec_obj
                .and_then(|c| c.get("rel_path"))
                .and_then(JsonVal::as_str)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("{id}/{id}.ecdc"));
            let nbytes = codec_obj
                .and_then(|c| c.get("bytes"))
                .and_then(JsonVal::as_usize)
                .unwrap_or(0);
            let bpe_path = item
                .get("bpe")
                .and_then(|b| b.get("rel_path"))
                .and_then(JsonVal::as_str)
                .map(|s| s.to_string());
            let corpus_file = item
                .get("training")
                .and_then(|t| t.get("corpus_file"))
                .and_then(JsonVal::as_str)
                .unwrap_or("");
            let domain = corpus_file_to_domain(corpus_file, id);
            let strat_rank = match strategy {
                "range" => 0,
                "arithmetic" => 1,
                "huffman" => 2,
                "fuzzy_huffman" => 3,
                "garsia_wachs" => 4,
                "gilbert_moore" => 5,
                _ => 99,
            };
            let rank = (strat_rank, order.abs_diff(3), nbytes, id.to_string());
            let key = (encoding.clone(), domain.clone());
            let entry = OracleManifestEntry {
                id: id.to_string(),
                domain,
                category,
                encoding,
                strategy: strategy.to_string(),
                order,
                path,
                bpe_path,
            };
            let replace = grouped.get(&key).map(|(r, _)| rank < *r).unwrap_or(true);
            if replace {
                grouped.insert(key, (rank, entry));
            }
        }
        let oracles = grouped.into_values().map(|(_, e)| e).collect();
        return Ok(OracleManifest { base_url, oracles });
    }

    Err("JSON manifest must contain either an 'oracles' or 'codecs' array".to_string())
}

fn corpus_file_to_domain(corpus_file: &str, fallback_id: &str) -> String {
    match corpus_file {
        "english.txt" => "english".to_string(),
        "spanish.txt" => "spanish".to_string(),
        "french.txt" => "french".to_string(),
        "german.txt" => "german".to_string(),
        "multilingual_utf8.txt" => "multilingual-utf8".to_string(),
        "rust.rs" => "rust".to_string(),
        "javascript.js" => "javascript".to_string(),
        "web_markup.html" => "html".to_string(),
        "logs.jsonl" => "json".to_string(),
        "telemetry.csv" => "csv".to_string(),
        "markdown.md" => "markdown".to_string(),
        "dna.txt" => "dna".to_string(),
        "emails.txt" => "email".to_string(),
        "postal_addresses.txt" => "postal".to_string(),
        "urls.txt" => "urls".to_string(),
        "" => fallback_id.to_string(),
        other => Path::new(other)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(fallback_id)
            .to_string(),
    }
}

fn default_cache_dir() -> PathBuf {
    if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("ecar").join("library");
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".cache")
                .join("ecar")
                .join("library");
        }
    }
    env::temp_dir().join("ecar-library-cache")
}

fn is_http_url(s: &str) -> bool {
    s.starts_with("http://") || s.starts_with("https://")
}

fn url_parent_dir(url: &str) -> String {
    let trimmed = url.split('?').next().unwrap_or(url);
    if let Some(idx) = trimmed.rfind('/') {
        trimmed[..=idx].to_string()
    } else {
        format!("{trimmed}/")
    }
}

fn join_url(base: &str, rel: &str) -> String {
    if is_http_url(rel) {
        return rel.to_string();
    }
    let b = base.trim_end_matches('/');
    let r = rel.trim_start_matches('/');
    format!("{b}/{r}")
}

fn fetch_url_cached(url: &str, cache_path: &Path) -> Result<Vec<u8>, String> {
    if cache_path.is_file() {
        return fs::read(cache_path)
            .map_err(|e| format!("Failed reading cached '{}': {e}", cache_path.display()));
    }
    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating cache dir '{}': {e}", parent.display()))?;
    }
    let tmp_path = cache_path.with_extension("part");
    let status = Command::new("curl")
        .args(["-fsSL", "--retry", "2", "-o"])
        .arg(&tmp_path)
        .arg(url)
        .status()
        .map_err(|e| format!("Failed to invoke curl for '{url}': {e}"))?;
    if !status.success() {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("curl failed downloading '{url}' (exit {status})"));
    }
    fs::rename(&tmp_path, cache_path).map_err(|e| {
        format!(
            "Failed finalizing cache file '{}': {e}",
            cache_path.display()
        )
    })?;
    fs::read(cache_path)
        .map_err(|e| format!("Failed reading downloaded '{}': {e}", cache_path.display()))
}

fn load_resource_bytes(
    rel_or_url: &str,
    local_root: Option<&Path>,
    remote_base: Option<&str>,
    cache_dir: &Path,
) -> Result<Vec<u8>, String> {
    if is_http_url(rel_or_url) {
        let safe_name = rel_or_url
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect::<String>();
        return fetch_url_cached(rel_or_url, &cache_dir.join(safe_name));
    }
    if let Some(root) = local_root {
        let p = if Path::new(rel_or_url).is_absolute() {
            PathBuf::from(rel_or_url)
        } else {
            root.join(rel_or_url)
        };
        if p.is_file() {
            return fs::read(&p)
                .map_err(|e| format!("Failed reading oracle file '{}': {e}", p.display()));
        }
    }
    if let Some(base) = remote_base {
        if !base.is_empty() {
            let full_url = join_url(base, rel_or_url);
            let cache_path = cache_dir.join(rel_or_url.trim_start_matches('/'));
            return fetch_url_cached(&full_url, &cache_path);
        }
    }
    Err(format!(
        "Oracle asset '{rel_or_url}' not found locally or remotely"
    ))
}

fn parse_bpe_merges_text(text: &str) -> Option<ByteBpeTokenizer> {
    let mut merges = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let a: u32 = parts.next()?.parse().ok()?;
        let b: u32 = parts.next()?.parse().ok()?;
        merges.push((a, b));
    }
    ByteBpeTokenizer::from_merges(&merges).ok()
}

fn sanitize_domain_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "oracle".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Loads read-only initialization oracles from a local manifest, catalog, directory, `.ecdc` file,
/// or remote `http(s)://` manifest URL.
///
/// Prefers `bytes` Markov oracles (which score any raw plaintext document fast and cover all
/// domains regardless of the archive's target `--input-coder`), falling back to other encodings
/// only if no `bytes` oracles exist in the manifest.
pub fn load_seed_oracles(
    source: &str,
    cache_dir_override: Option<&Path>,
    quiet: bool,
) -> Result<Vec<LoadedOracle>, String> {
    let cache_dir = cache_dir_override
        .map(PathBuf::from)
        .unwrap_or_else(default_cache_dir);

    // 1. Remote HTTP(S) manifest URL
    if is_http_url(source) {
        let manifest_cache = cache_dir.join("manifest.json");
        // Always refresh remote manifest? Fetch into a temp file and update cache.
        let _ = fs::remove_file(&manifest_cache);
        let raw = fetch_url_cached(source, &manifest_cache)?;
        let text = String::from_utf8(raw)
            .map_err(|_| format!("Remote manifest '{source}' is not valid UTF-8"))?;
        let manifest = parse_oracle_manifest_json(&text)?;
        let remote_base = if !manifest.base_url.is_empty() {
            manifest.base_url.clone()
        } else {
            url_parent_dir(source)
        };
        return load_from_manifest(&manifest, None, Some(&remote_base), &cache_dir, quiet);
    }

    let path = Path::new(source);
    if !path.exists() {
        return Err(format!("Seed library source '{}' does not exist", source));
    }

    // 2. Local directory: look for manifest.json -> catalog.json -> direct *.ecdc scan
    if path.is_dir() {
        let manifest_p = path.join("manifest.json");
        if manifest_p.is_file() {
            let text = fs::read_to_string(&manifest_p)
                .map_err(|e| format!("Failed reading '{}': {e}", manifest_p.display()))?;
            let manifest = parse_oracle_manifest_json(&text)?;
            let remote_base = if !manifest.base_url.is_empty() {
                Some(manifest.base_url.as_str())
            } else {
                None
            };
            return load_from_manifest(&manifest, Some(path), remote_base, &cache_dir, quiet);
        }
        let catalog_p = path.join("catalog.json");
        if catalog_p.is_file() {
            let text = fs::read_to_string(&catalog_p)
                .map_err(|e| format!("Failed reading '{}': {e}", catalog_p.display()))?;
            let manifest = parse_oracle_manifest_json(&text)?;
            return load_from_manifest(&manifest, Some(path), None, &cache_dir, quiet);
        }
        return load_from_ecdc_dir(path, quiet);
    }

    // 3. Single `.ecdc` file
    if path.extension().and_then(|e| e.to_str()) == Some("ecdc") {
        let raw = fs::read(path)
            .map_err(|e| format!("Failed reading oracle codec '{}': {e}", path.display()))?;
        let codec = CompiledCodec::from_bytes(&raw)
            .map_err(|e| format!("Failed decoding oracle codec '{}': {e}", path.display()))?;
        if codec.neural_model().is_some() {
            return Err(format!(
                "Oracle '{}' is a neural model; Markov codecs are required for fast pool seeding",
                path.display()
            ));
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("oracle")
            .to_string();
        let bpe_candidate = path.with_extension("bpe.txt");
        let bpe = if bpe_candidate.is_file() {
            let txt = fs::read_to_string(&bpe_candidate).ok();
            txt.and_then(|t| parse_bpe_merges_text(&t))
        } else {
            None
        };
        return Ok(vec![LoadedOracle {
            domain: sanitize_domain_label(&stem),
            id: stem,
            category: "custom".to_string(),
            codec,
            bpe,
        }]);
    }

    // 4. Local JSON manifest or catalog file
    let text = fs::read_to_string(path)
        .map_err(|e| format!("Failed reading manifest '{}': {e}", path.display()))?;
    let manifest = parse_oracle_manifest_json(&text)?;
    let local_root = path.parent().filter(|p| !p.as_os_str().is_empty());
    let remote_base = if !manifest.base_url.is_empty() {
        Some(manifest.base_url.as_str())
    } else {
        None
    };
    load_from_manifest(&manifest, local_root, remote_base, &cache_dir, quiet)
}

fn load_from_manifest(
    manifest: &OracleManifest,
    local_root: Option<&Path>,
    remote_base: Option<&str>,
    cache_dir: &Path,
    quiet: bool,
) -> Result<Vec<LoadedOracle>, String> {
    let has_bytes = manifest
        .oracles
        .iter()
        .any(|o| o.encoding == "bytes" && o.strategy != "neural");

    let mut loaded = Vec::new();
    for entry in &manifest.oracles {
        if entry.strategy == "neural" {
            continue;
        }
        if has_bytes && entry.encoding != "bytes" {
            continue;
        }
        let raw = match load_resource_bytes(&entry.path, local_root, remote_base, cache_dir) {
            Ok(b) => b,
            Err(e) => {
                if !quiet {
                    eprintln!("  [library] skipping oracle '{}': {e}", entry.id);
                }
                continue;
            }
        };
        let codec = match CompiledCodec::from_bytes(&raw) {
            Ok(c) => c,
            Err(e) => {
                if !quiet {
                    eprintln!("  [library] skipping invalid oracle '{}': {e}", entry.id);
                }
                continue;
            }
        };
        if codec.neural_model().is_some() {
            continue;
        }
        let bpe = if let Some(ref bp) = entry.bpe_path {
            load_resource_bytes(bp, local_root, remote_base, cache_dir)
                .ok()
                .and_then(|b| String::from_utf8(b).ok())
                .and_then(|t| parse_bpe_merges_text(&t))
        } else {
            None
        };
        if matches!(codec.alphabet(), AlphabetKind::Tokens { .. }) && bpe.is_none() {
            continue;
        }
        loaded.push(LoadedOracle {
            id: entry.id.clone(),
            domain: sanitize_domain_label(&entry.domain),
            category: entry.category.clone(),
            codec,
            bpe,
        });
    }
    if loaded.is_empty() {
        return Err(
            "No compatible Markov initialization oracles could be loaded from manifest".to_string(),
        );
    }
    Ok(loaded)
}

fn load_from_ecdc_dir(dir: &Path, quiet: bool) -> Result<Vec<LoadedOracle>, String> {
    let mut paths: Vec<PathBuf> = Vec::new();
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("Failed reading directory '{}': {e}", dir.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("ecdc") {
            paths.push(p);
        } else if p.is_dir() {
            if let Ok(sub) = fs::read_dir(&p) {
                for se in sub.flatten() {
                    let sp = se.path();
                    if sp.is_file() && sp.extension().and_then(|e| e.to_str()) == Some("ecdc") {
                        paths.push(sp);
                    }
                }
            }
        }
    }
    paths.sort();
    let mut loaded = Vec::new();
    for p in paths {
        let Ok(raw) = fs::read(&p) else {
            continue;
        };
        let Ok(codec) = CompiledCodec::from_bytes(&raw) else {
            continue;
        };
        if codec.neural_model().is_some() || codec.alphabet() != AlphabetKind::Bytes {
            continue;
        }
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("oracle")
            .to_string();
        loaded.push(LoadedOracle {
            domain: sanitize_domain_label(&stem),
            id: stem,
            category: "directory".to_string(),
            codec,
            bpe: None,
        });
    }
    if loaded.is_empty() && !quiet {
        eprintln!(
            "  [library] warning: no byte-alphabet Markov .ecdc oracles found in '{}'",
            dir.display()
        );
    }
    if loaded.is_empty() {
        return Err(format!(
            "No compatible .ecdc oracles found in '{}'",
            dir.display()
        ));
    }
    Ok(loaded)
}
