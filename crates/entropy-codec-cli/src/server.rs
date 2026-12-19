use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use entropy_codec::{
    evaluate_codec_bytes, evaluate_codec_symbols, evaluate_codec_words, trace_surprisal,
    trace_word_surprisal, AlphabetKind, ByteBpeTokenizer, CodeStrategy, CodecConfig, CompiledCodec,
    Framing, HistogramFormat, Lz77Config, MarkovConfig, MarkovTrainer, NeuralActivation,
    NeuralConfig, Tokenizer, WordDictionary,
};

include!(concat!(env!("OUT_DIR"), "/embedded_web_assets.rs"));

/// Return all embedded `web/` assets (`(rel_path, mime, bytes)`) for static bundling (`--copy-ui`).
pub fn all_embedded_web_assets() -> &'static [(&'static str, &'static str, &'static [u8])] {
    EMBEDDED_WEB_FILES
}

#[derive(Clone, Debug)]
pub struct UiServerConfig {
    pub host: String,
    pub port: u16,
    pub preload_codec: Option<String>,
    pub dataset_dir: Option<PathBuf>,
    pub source_dir: Option<PathBuf>,
    pub web_dir: Option<PathBuf>,
}

impl Default for UiServerConfig {
    fn default() -> Self {
        Self {
            host: String::from("127.0.0.1"),
            port: 7878,
            preload_codec: None,
            dataset_dir: None,
            source_dir: None,
            web_dir: None,
        }
    }
}

#[derive(Clone)]
struct ServerMount {
    dataset_dir: Option<PathBuf>,
    source_dir: Option<PathBuf>,
    web_dir: Option<PathBuf>,
}

#[derive(Clone)]
struct CodecEntry {
    codec: CompiledCodec,
    bpe: Option<ByteBpeTokenizer>,
}

struct ServerState {
    next_handle: i32,
    codecs: BTreeMap<i32, CodecEntry>,
    preloaded_handle: Option<i32>,
}

fn parse_bpe_merges(text: &str) -> Result<ByteBpeTokenizer, String> {
    let mut merges = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let a: u32 = parts
            .next()
            .ok_or_else(|| format!("invalid BPE merge on line {}", lineno + 1))?
            .parse()
            .map_err(|_| format!("invalid token ID on line {}", lineno + 1))?;
        let b: u32 = parts
            .next()
            .ok_or_else(|| format!("invalid BPE merge on line {}", lineno + 1))?
            .parse()
            .map_err(|_| format!("invalid token ID on line {}", lineno + 1))?;
        merges.push((a, b));
    }
    ByteBpeTokenizer::from_merges(&merges).map_err(|e| e.to_string())
}

fn format_bpe_merges(bpe: &ByteBpeTokenizer) -> String {
    let mut out =
        String::from("# entropy-codec ByteBpeTokenizer merges (left right -> 256 + line_idx)\n");
    for &(a, b) in bpe.merges() {
        let _ = writeln!(out, "{} {}", a, b);
    }
    out
}

#[allow(dead_code)]
pub fn run_ui_server(host: &str, port: u16, preload_codec: Option<&str>) -> Result<(), String> {
    run_ui_server_with_config(UiServerConfig {
        host: host.to_string(),
        port,
        preload_codec: preload_codec.map(|s| s.to_string()),
        ..UiServerConfig::default()
    })
}

pub fn run_ui_server_with_config(cfg: UiServerConfig) -> Result<(), String> {
    let mut initial = ServerState {
        next_handle: 1,
        codecs: BTreeMap::new(),
        preloaded_handle: None,
    };

    if let Some(ref path) = cfg.preload_codec {
        let raw = fs::read(path).map_err(|e| format!("failed to read '{}': {}", path, e))?;
        let codec = CompiledCodec::from_bytes(&raw).map_err(|e| e.to_string())?;
        let bpe = path
            .strip_suffix(".ecdc")
            .map(|stem| format!("{}.bpe.txt", stem))
            .and_then(|bpe_path| fs::read_to_string(&bpe_path).ok())
            .and_then(|text| parse_bpe_merges(&text).ok());
        let h = initial.next_handle;
        initial.next_handle += 1;
        initial.codecs.insert(h, CodecEntry { codec, bpe });
        initial.preloaded_handle = Some(h);
        eprintln!("Preloaded codec '{}' as handle #{}", path, h);
    }

    if let Some(ref ds) = cfg.dataset_dir {
        if !ds.is_dir() {
            return Err(format!("dataset directory not found: {}", ds.display()));
        }
    }

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("failed to bind {}: {}", addr, e))?;
    let bound_addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| addr.clone());
    let state = Arc::new(Mutex::new(initial));
    let mount = Arc::new(ServerMount {
        dataset_dir: cfg.dataset_dir.clone(),
        source_dir: cfg.source_dir.clone(),
        web_dir: cfg.web_dir.clone(),
    });

    eprintln!("ecdc native UI server listening at http://{}", bound_addr);
    if let Some(ref ds) = cfg.dataset_dir {
        if let Some(ref sd) = cfg.source_dir {
            eprintln!(
                "Mounted dataset: {} (source: {})",
                ds.display(),
                sd.display()
            );
        } else {
            eprintln!("Mounted dataset: {}", ds.display());
        }
    }
    eprintln!("Press Ctrl+C to stop.");

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        let st = Arc::clone(&state);
        let mt = Arc::clone(&mount);
        thread::spawn(move || {
            let _ = handle_connection(stream, st, mt);
        });
    }
    Ok(())
}

fn handle_connection(
    mut stream: TcpStream,
    state: Arc<Mutex<ServerState>>,
    mount: Arc<ServerMount>,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_response(&mut stream, 400, "text/plain", b"Bad Request", &[]);
    }
    let method = parts[0];
    let target = parts[1];

    let mut content_length = 0usize;
    let mut range_header: Option<String> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("range") {
                range_header = Some(v.trim().to_string());
            }
        }
    }

    // Cap body at 64 MiB for safety
    if content_length > 64 * 1024 * 1024 {
        return write_response(&mut stream, 413, "text/plain", b"Payload Too Large", &[]);
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    let (path, query_str) = target.split_once('?').unwrap_or((target, ""));
    let params = parse_query(query_str);
    let is_head = method == "HEAD";

    // Mounted dataset endpoints (GET / HEAD with Range support)
    if matches!(method, "GET" | "HEAD") {
        if path == "/api/dataset" {
            let json = build_dataset_api_json(&mount);
            return write_response_maybe_head(
                &mut stream,
                200,
                "application/json; charset=utf-8",
                json.as_bytes(),
                &[],
                is_head,
            );
        }
        if path == "/api/manifest" {
            let json = build_legacy_manifest_json(&mount);
            return write_response_maybe_head(
                &mut stream,
                200,
                "application/json; charset=utf-8",
                json.as_bytes(),
                &[],
                is_head,
            );
        }
        if let Some(sub) = path.strip_prefix("/dataset/") {
            return serve_dataset_file(&mut stream, &mount, sub, range_header.as_deref(), is_head);
        }
        if let Some(sub) = path.strip_prefix("/data/") {
            if get_embedded_asset(path).is_none() {
                return serve_dataset_file(
                    &mut stream,
                    &mount,
                    sub,
                    range_header.as_deref(),
                    is_head,
                );
            }
        }
    }

    match (method, path) {
        ("GET", "/api/health") => {
            let st = state.lock().unwrap();
            let preloaded = match st.preloaded_handle {
                Some(h) => st
                    .codecs
                    .get(&h)
                    .map(|c| inspect_json(h, c))
                    .unwrap_or_else(|| "null".to_string()),
                None => "null".to_string(),
            };
            let json = format!(
                "{{\"mode\":\"native\",\"version\":\"0.1.0\",\"threads\":true,\"dataset_mounted\":{},\"preloaded_codec\":{}}}",
                mount.dataset_dir.is_some(),
                preloaded
            );
            write_response(&mut stream, 200, "application/json", json.as_bytes(), &[])
        }
        ("POST", "/api/train") => match api_train(&state, &params, &body) {
            Ok(json) => write_response(&mut stream, 200, "application/json", json.as_bytes(), &[]),
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("POST", "/api/load") => match api_load(&state, &body) {
            Ok(json) => write_response(&mut stream, 200, "application/json", json.as_bytes(), &[]),
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("POST", "/api/attach-bpe") => match api_attach_bpe(&state, &params, &body) {
            Ok(json) => write_response(&mut stream, 200, "application/json", json.as_bytes(), &[]),
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("GET", "/api/save") => match api_save(&state, &params) {
            Ok(bytes) => write_response(&mut stream, 200, "application/octet-stream", &bytes, &[]),
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("GET", "/api/save-bpe") => match api_save_bpe(&state, &params) {
            Ok(text) => write_response(
                &mut stream,
                200,
                "text/plain; charset=utf-8",
                text.as_bytes(),
                &[],
            ),
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("GET", "/api/inspect") => match api_inspect(&state, &params) {
            Ok(json) => write_response(&mut stream, 200, "application/json", json.as_bytes(), &[]),
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("POST", "/api/encode") => match api_encode(&state, &params, &body) {
            Ok((bytes, sym_count, elapsed_us)) => {
                let hdr = format!("{}", elapsed_us);
                let sym_hdr = format!("{}", sym_count);
                write_response(
                    &mut stream,
                    200,
                    "application/octet-stream",
                    &bytes,
                    &[
                        ("X-Elapsed-Us", hdr.as_str()),
                        ("X-Symbol-Count", sym_hdr.as_str()),
                    ],
                )
            }
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("POST", "/api/histogram") => match api_histogram(&state, &params, &body) {
            Ok((rendered, content_type, elapsed_us)) => {
                let hdr = format!("{}", elapsed_us);
                write_response(
                    &mut stream,
                    200,
                    content_type,
                    rendered.as_bytes(),
                    &[("X-Elapsed-Us", hdr.as_str())],
                )
            }
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("POST", "/api/decode") => match api_decode(&state, &params, &body) {
            Ok((bytes, elapsed_us)) => {
                let hdr = format!("{}", elapsed_us);
                write_response(
                    &mut stream,
                    200,
                    "application/octet-stream",
                    &bytes,
                    &[("X-Elapsed-Us", hdr.as_str())],
                )
            }
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("POST", "/api/analyze") => match api_analyze(&state, &params, &body) {
            Ok(json) => write_response(&mut stream, 200, "application/json", json.as_bytes(), &[]),
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("POST", "/api/sort-check") => match api_sort_check(&state, &params, &body) {
            Ok(json) => write_response(&mut stream, 200, "application/json", json.as_bytes(), &[]),
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("POST", "/api/bench") => match api_bench(&state, &params, &body) {
            Ok(json) => write_response(&mut stream, 200, "application/json", json.as_bytes(), &[]),
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("POST", "/api/generate") => match api_generate(&state, &params, &body) {
            Ok(json) => write_response(&mut stream, 200, "application/json", json.as_bytes(), &[]),
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("GET", p) if p == "/library" || p.starts_with("/library/") => {
            serve_static_dir(&mut stream, p, "/library", "library")
        }
        ("GET" | "HEAD", p) => {
            serve_ui_asset(&mut stream, &mount, p, range_header.as_deref(), is_head)
        }
        _ => write_response(&mut stream, 404, "text/plain", b"Not Found", &[]),
    }
}

fn sanitize_rel_path(raw: &str) -> Option<PathBuf> {
    let clean = raw.split('?').next().unwrap_or(raw).trim_start_matches('/');
    let mut pb = PathBuf::new();
    for comp in clean.split('/') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp == ".." || comp.contains('\\') {
            return None;
        }
        pb.push(comp);
    }
    Some(pb)
}

fn mime_for_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "webmanifest" => "application/manifest+json",
        "wasm" => "application/wasm",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "md" => "text/markdown; charset=utf-8",
        "jsonl" | "ndjson" | "log" | "txt" | "csv" | "tsv" | "sh" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn list_dir_files(dir: &Path) -> Vec<String> {
    let mut files = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            if let Ok(ft) = ent.file_type() {
                if ft.is_file() {
                    if let Some(name) = ent.file_name().to_str() {
                        files.push(name.to_string());
                    }
                }
            }
        }
    }
    files.sort();
    files
}

fn build_legacy_manifest_json(mount: &ServerMount) -> String {
    let mut files = Vec::new();
    if let Some(ref d) = mount.dataset_dir {
        files.extend(list_dir_files(d));
    }
    if let Some(ref sd) = mount.source_dir {
        files.extend(list_dir_files(sd));
    }
    files.sort();
    files.dedup();
    let mut body = String::from("{\"files\":[");
    for (i, f) in files.iter().enumerate() {
        if i > 0 {
            body.push(',');
        }
        body.push('"');
        body.push_str(&escape_json(f));
        body.push('"');
    }
    body.push_str("]}");
    body
}

fn build_dataset_api_json(mount: &ServerMount) -> String {
    let Some(ref ds_dir) = mount.dataset_dir else {
        return String::from("{\"mounted\":false}");
    };
    let manifest_raw = fs::read_to_string(ds_dir.join("manifest.json"))
        .ok()
        .and_then(|s| {
            let trimmed = s.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                Some(trimmed.to_string())
            } else {
                None
            }
        });
    let files = list_dir_files(ds_dir);
    let mut files_json = String::from("[");
    for (i, f) in files.iter().enumerate() {
        if i > 0 {
            files_json.push(',');
        }
        files_json.push('"');
        files_json.push_str(&escape_json(f));
        files_json.push('"');
    }
    files_json.push(']');
    format!(
        "{{\"mounted\":true,\"baseUrl\":\"/dataset\",\"manifest\":{},\"files\":{}}}",
        manifest_raw.as_deref().unwrap_or("null"),
        files_json
    )
}

fn serve_dataset_file(
    stream: &mut TcpStream,
    mount: &ServerMount,
    sub: &str,
    range_header: Option<&str>,
    head_only: bool,
) -> std::io::Result<()> {
    let Some(ref ds_dir) = mount.dataset_dir else {
        return write_response(stream, 404, "text/plain", b"No dataset mounted", &[]);
    };
    let Some(rel) = sanitize_rel_path(sub) else {
        return write_response(stream, 400, "text/plain", b"Bad path", &[]);
    };
    let primary = ds_dir.join(&rel);
    let chosen = if primary.is_file() {
        primary
    } else if let Some(ref sd) = mount.source_dir {
        let alt = sd.join(&rel);
        if alt.is_file() {
            alt
        } else {
            primary
        }
    } else {
        primary
    };
    serve_file_with_range(stream, &chosen, range_header, head_only)
}

fn serve_ui_asset(
    stream: &mut TcpStream,
    mount: &ServerMount,
    req_path: &str,
    range_header: Option<&str>,
    head_only: bool,
) -> std::io::Result<()> {
    // 1. Optional --web-dir development override on disk
    if let Some(ref wd) = mount.web_dir {
        let mapped = match req_path {
            "/" => "index.html",
            "/docs" => "docs.html",
            "/wiki" | "/wiki/" => "wiki/index.html",
            other => other.trim_start_matches('/'),
        };
        if let Some(rel) = sanitize_rel_path(mapped) {
            let candidate = wd.join(&rel);
            if candidate.is_file() {
                return serve_file_with_range(stream, &candidate, range_header, head_only);
            }
        }
    }

    // 2. Embedded Studio UI & docs assets (works from any installed binary)
    if let Some((mime, bytes)) = get_embedded_asset(req_path) {
        return write_response_maybe_head(stream, 200, mime, bytes, &[], head_only);
    }

    // 3. Fallback: if a dataset is mounted, allow direct root-relative lookups (e.g. /manifest.json)
    if let Some(ref ds_dir) = mount.dataset_dir {
        if let Some(rel) = sanitize_rel_path(req_path) {
            if !rel.as_os_str().is_empty() {
                let candidate = ds_dir.join(&rel);
                if candidate.is_file() {
                    return serve_file_with_range(stream, &candidate, range_header, head_only);
                }
            }
        }
    }

    write_response_maybe_head(stream, 404, "text/plain", b"Not Found", &[], head_only)
}

fn serve_file_with_range(
    stream: &mut TcpStream,
    path: &Path,
    range_header: Option<&str>,
    head_only: bool,
) -> std::io::Result<()> {
    let Ok(mut file) = fs::File::open(path) else {
        return write_response_maybe_head(stream, 404, "text/plain", b"Not Found", &[], head_only);
    };
    let Ok(meta) = file.metadata() else {
        return write_response_maybe_head(stream, 404, "text/plain", b"Not Found", &[], head_only);
    };
    if !meta.is_file() {
        return write_response_maybe_head(stream, 404, "text/plain", b"Not Found", &[], head_only);
    }
    let total = meta.len();
    let mime = mime_for_path(path);

    if let Some(hdr) = range_header {
        if let Some(spec) = hdr.strip_prefix("bytes=") {
            if let Some((a, b)) = spec.split_once('-') {
                let start: u64 = a.trim().parse().unwrap_or(0);
                let end: u64 = if b.trim().is_empty() {
                    total.saturating_sub(1)
                } else {
                    b.trim()
                        .parse::<u64>()
                        .unwrap_or(total.saturating_sub(1))
                        .min(total.saturating_sub(1))
                };
                if total == 0 || start >= total || start > end {
                    let cr = format!("bytes */{}", total);
                    return write_response_maybe_head(
                        stream,
                        416,
                        "text/plain",
                        b"Range Not Satisfiable",
                        &[("Content-Range", cr.as_str())],
                        head_only,
                    );
                }
                let len = (end - start + 1) as usize;
                let mut buf = vec![0u8; len];
                if !head_only {
                    file.seek(SeekFrom::Start(start))?;
                    file.read_exact(&mut buf)?;
                }
                let cr = format!("bytes {}-{}/{}", start, end, total);
                let hdr_str = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Type: {}\r\nContent-Length: {}\r\nContent-Range: {}\r\nAccept-Ranges: bytes\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
                    mime, len, cr
                );
                stream.write_all(hdr_str.as_bytes())?;
                if !head_only {
                    stream.write_all(&buf)?;
                }
                return stream.flush();
            }
        }
    }

    let mut buf = Vec::new();
    if !head_only {
        file.read_to_end(&mut buf)?;
    }
    let hdr_str = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        mime, total
    );
    stream.write_all(hdr_str.as_bytes())?;
    if !head_only {
        stream.write_all(&buf)?;
    }
    stream.flush()
}

fn serve_static_dir(
    stream: &mut TcpStream,
    req_path: &str,
    prefix: &str,
    dir: &str,
) -> std::io::Result<()> {
    let rel = req_path
        .strip_prefix(prefix)
        .unwrap_or("")
        .trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };

    // Reject path traversal or hidden cache directories
    if rel.contains("..") || rel.starts_with('.') || rel.split('/').any(|s| s.starts_with('.')) {
        return write_response(stream, 404, "text/plain", b"Not Found", &[]);
    }

    let base = std::path::Path::new(dir);
    let mut full = base.join(rel);
    if full.is_dir() {
        full = full.join("index.html");
    }
    let bytes = match std::fs::read(&full) {
        Ok(b) => b,
        Err(_) => return write_response(stream, 404, "text/plain", b"Not Found", &[]),
    };
    let mime = mime_for_path(&full);
    write_response(stream, 200, mime, &bytes, &[])
}

fn write_response_maybe_head(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
    extra_headers: &[(&str, &str)],
    head_only: bool,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        206 => "Partial Content",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        416 => "Range Not Satisfiable",
        _ => "Error",
    };
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nConnection: close\r\n",
        status,
        reason,
        content_type,
        body.len()
    );
    for &(k, v) in extra_headers {
        let _ = write!(head, "{}: {}\r\n", k, v);
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    if !head_only {
        stream.write_all(body)?;
    }
    stream.flush()
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
    extra_headers: &[(&str, &str)],
) -> std::io::Result<()> {
    write_response_maybe_head(stream, status, content_type, body, extra_headers, false)
}

fn parse_query(q: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        }
    }
    map
}

fn get_handle(params: &BTreeMap<String, String>) -> Result<i32, String> {
    params
        .get("handle")
        .ok_or_else(|| "missing handle parameter".to_string())?
        .parse::<i32>()
        .map_err(|_| "invalid handle".to_string())
}

fn api_train(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<String, String> {
    let order: usize = params
        .get("order")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let max_states: usize = params
        .get("max_states")
        .and_then(|s| s.parse().ok())
        .unwrap_or(256)
        .max(1);
    let bpe_vocab: u32 = params
        .get("bpe_vocab")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512)
        .max(257);
    let word_vocab: u32 = params
        .get("word_vocab")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048)
        .max(1);
    let (alphabet, bpe_opt, words_opt) = match params
        .get("alphabet")
        .map(|s| s.as_str())
        .unwrap_or("bytes")
    {
        "bytes" => (AlphabetKind::Bytes, None, None),
        "utf8" => (AlphabetKind::Utf8, None, None),
        "tokens" | "bpe" => {
            let sample = &body[..body.len().min(65_536)];
            let bpe = ByteBpeTokenizer::train(sample, bpe_vocab);
            (
                AlphabetKind::Tokens {
                    vocab_size: bpe.vocab_size(),
                },
                Some(bpe),
                None,
            )
        }
        "words" => {
            let dict = WordDictionary::train(body, word_vocab, 2);
            (
                AlphabetKind::Words {
                    vocab_size: dict.vocab_size(),
                },
                None,
                Some(dict),
            )
        }
        other => return Err(format!("unsupported alphabet '{}'", other)),
    };
    let strategy = match params
        .get("strategy")
        .map(|s| s.as_str())
        .unwrap_or("huffman")
    {
        "huffman" => CodeStrategy::CanonicalHuffman,
        "fuzzy_huffman" => CodeStrategy::FuzzyHuffman,
        "gilbert_moore" => CodeStrategy::GilbertMoore,
        "garsia_wachs" => CodeStrategy::GarsiaWachs,
        "arithmetic" => CodeStrategy::Arithmetic,
        "range" => CodeStrategy::Range,
        "neural" => CodeStrategy::Neural,
        other => return Err(format!("unsupported strategy '{}'", other)),
    };
    let framing = match params
        .get("framing")
        .map(|s| s.as_str())
        .unwrap_or("eos_delimited")
    {
        "length_declared" => Framing::LengthDeclared,
        "eos_delimited" => Framing::EosDelimited,
        other => return Err(format!("unsupported framing '{}'", other)),
    };

    let codec = if strategy == CodeStrategy::Neural {
        let mut nn_cfg = NeuralConfig::default();
        if let Some(v) = params.get("nn_layers").and_then(|s| s.parse().ok()) {
            nn_cfg.num_layers = v;
        }
        if let Some(v) = params.get("nn_attention").and_then(|s| s.parse().ok()) {
            nn_cfg.attention_layers = v;
        }
        if let Some(v) = params.get("nn_heads").and_then(|s| s.parse().ok()) {
            nn_cfg.num_heads = v;
        }
        if let Some(v) = params.get("nn_context").and_then(|s| s.parse().ok()) {
            nn_cfg.context_len = v;
        }
        if let Some(v) = params.get("nn_embed").and_then(|s| s.parse().ok()) {
            nn_cfg.embed_dim = v;
        }
        if let Some(v) = params.get("nn_hidden").and_then(|s| s.parse().ok()) {
            nn_cfg.hidden_dim = v;
        }
        if let Some(s) = params.get("nn_activation") {
            nn_cfg.activation = NeuralActivation::parse_str(s).map_err(|e| e.to_string())?;
        }
        if let Some(v) = params.get("nn_lr").and_then(|s| s.parse().ok()) {
            nn_cfg.learning_rate = v;
        }
        if let Some(v) = params.get("nn_epochs").and_then(|s| s.parse().ok()) {
            nn_cfg.epochs = v;
        }
        if let Some(v) = params.get("nn_batch").and_then(|s| s.parse().ok()) {
            nn_cfg.batch_size = v;
        }
        if let Some(v) = params.get("nn_weight_decay").and_then(|s| s.parse().ok()) {
            nn_cfg.weight_decay = v;
        }
        if let Some(v) = params.get("nn_seed").and_then(|s| s.parse().ok()) {
            nn_cfg.seed = v;
        }
        if let Some(v) = params.get("cdf_bits").and_then(|s| s.parse().ok()) {
            nn_cfg.cdf_bits = v;
        }
        match alphabet {
            AlphabetKind::Bytes => CompiledCodec::train_neural_bytes(body, nn_cfg, framing)
                .map_err(|e| e.to_string())?,
            AlphabetKind::Utf8 => {
                let s = std::str::from_utf8(body).map_err(|_| "corpus is not valid UTF-8")?;
                CompiledCodec::train_neural_str(s, nn_cfg, framing).map_err(|e| e.to_string())?
            }
            AlphabetKind::Tokens { .. } => {
                let bpe = bpe_opt.as_ref().unwrap();
                let syms = bpe.encode_bytes(body);
                CompiledCodec::train_neural_symbols(alphabet, &syms, nn_cfg, framing)
                    .map_err(|e| e.to_string())?
            }
            AlphabetKind::Words { .. } => {
                let dict = words_opt.unwrap();
                CompiledCodec::train_neural_words(body, dict, nn_cfg, framing)
                    .map_err(|e| e.to_string())?
            }
        }
    } else {
        let mcfg = match alphabet {
            AlphabetKind::Words { vocab_size } => {
                let mut cfg = MarkovConfig::words(vocab_size, order);
                cfg.max_states = if order == 0 { 1 } else { max_states };
                cfg.min_context_count = 2;
                cfg
            }
            _ => MarkovConfig {
                alphabet,
                order,
                max_states,
                min_context_count: 2,
                ..MarkovConfig::default()
            },
        };
        let mut trainer = MarkovTrainer::new(mcfg).map_err(|e| e.to_string())?;
        match alphabet {
            AlphabetKind::Bytes => trainer.feed_bytes(body),
            AlphabetKind::Utf8 => {
                let s = std::str::from_utf8(body).map_err(|_| "corpus is not valid UTF-8")?;
                trainer.feed_str(s);
            }
            AlphabetKind::Tokens { .. } => {
                let bpe = bpe_opt.as_ref().unwrap();
                let syms = bpe.encode_bytes(body);
                trainer.feed_symbols(&syms);
            }
            AlphabetKind::Words { .. } => {
                let dict = words_opt.as_ref().unwrap();
                trainer.feed_words(body, dict);
            }
        }
        let model = trainer.build().map_err(|e| e.to_string())?;
        let fuzzy_seed = params
            .get("fuzzy_seed")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or_else(|| {
                use std::collections::hash_map::RandomState;
                use std::hash::{BuildHasher, Hasher};
                use std::time::{SystemTime, UNIX_EPOCH};
                let mut h = RandomState::new().build_hasher();
                h.write_u64(
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_nanos() as u64)
                        .unwrap_or(0),
                );
                h.finish()
            });
        let lz77 = if params
            .get("lz77")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
        {
            let mut cfg = Lz77Config::default();
            if let Some(v) = params.get("lz77_window").and_then(|s| s.parse().ok()) {
                cfg.window_size = v;
            }
            if let Some(v) = params.get("lz77_min_match").and_then(|s| s.parse().ok()) {
                cfg.min_match = v;
            }
            if let Some(v) = params.get("lz77_max_match").and_then(|s| s.parse().ok()) {
                cfg.max_match = v;
            }
            if let Some(v) = params.get("lz77_max_chain").and_then(|s| s.parse().ok()) {
                cfg.max_chain = v;
            }
            if let Some(v) = params.get("lz77_lazy") {
                cfg.lazy_match = !(v == "0" || v.eq_ignore_ascii_case("false"));
            }
            Some(cfg)
        } else {
            None
        };
        let ccfg = CodecConfig {
            strategy,
            framing,
            fuzzy_seed,
            lz77,
            ..CodecConfig::default()
        };
        if let Some(dict) = words_opt {
            CompiledCodec::compile_words(&model, dict, ccfg).map_err(|e| e.to_string())?
        } else {
            CompiledCodec::compile(&model, ccfg).map_err(|e| e.to_string())?
        }
    };

    let entry = CodecEntry {
        codec,
        bpe: bpe_opt,
    };
    let mut st = state.lock().unwrap();
    let handle = st.next_handle;
    st.next_handle += 1;
    let json = inspect_json(handle, &entry);
    st.codecs.insert(handle, entry);
    Ok(json)
}

fn api_load(state: &Arc<Mutex<ServerState>>, body: &[u8]) -> Result<String, String> {
    let codec = CompiledCodec::from_bytes(body).map_err(|e| e.to_string())?;
    let entry = CodecEntry { codec, bpe: None };
    let mut st = state.lock().unwrap();
    let handle = st.next_handle;
    st.next_handle += 1;
    let json = inspect_json(handle, &entry);
    st.codecs.insert(handle, entry);
    Ok(json)
}

fn api_attach_bpe(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<String, String> {
    let h = get_handle(params)?;
    let text = std::str::from_utf8(body).map_err(|_| "BPE merges file is not valid UTF-8")?;
    let bpe = parse_bpe_merges(text)?;
    let mut st = state.lock().unwrap();
    let entry = st.codecs.get_mut(&h).ok_or("unknown codec handle")?;
    entry.bpe = Some(bpe);
    Ok(inspect_json(h, entry))
}

fn api_save(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
) -> Result<Vec<u8>, String> {
    let h = get_handle(params)?;
    let st = state.lock().unwrap();
    let entry = st.codecs.get(&h).ok_or("unknown codec handle")?;
    Ok(entry.codec.to_bytes())
}

fn api_save_bpe(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
) -> Result<String, String> {
    let h = get_handle(params)?;
    let st = state.lock().unwrap();
    let entry = st.codecs.get(&h).ok_or("unknown codec handle")?;
    let bpe = entry
        .bpe
        .as_ref()
        .ok_or("codec does not have an attached BPE tokenizer")?;
    Ok(format_bpe_merges(bpe))
}

fn api_inspect(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
) -> Result<String, String> {
    let h = get_handle(params)?;
    let st = state.lock().unwrap();
    let entry = st.codecs.get(&h).ok_or("unknown codec handle")?;
    Ok(inspect_json(h, entry))
}

fn api_encode(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<(Vec<u8>, usize, u128), String> {
    let h = get_handle(params)?;
    let use_eos = params.get("eos").map(|s| s == "1").unwrap_or(false);
    let entry = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };
    let codec = &entry.codec;
    let t0 = Instant::now();
    let (encoded, sym_count) = match (codec.alphabet(), use_eos) {
        (AlphabetKind::Bytes, true) => (
            codec.encode_bytes_eos(body).map_err(|e| e.to_string())?,
            body.len(),
        ),
        (AlphabetKind::Bytes, false) => (
            codec.encode_bytes(body).map_err(|e| e.to_string())?,
            body.len(),
        ),
        (AlphabetKind::Utf8, true) => {
            let s = std::str::from_utf8(body).map_err(|_| "input is not valid UTF-8")?;
            (
                codec.encode_str_eos(s).map_err(|e| e.to_string())?,
                s.chars().count(),
            )
        }
        (AlphabetKind::Utf8, false) => {
            let s = std::str::from_utf8(body).map_err(|_| "input is not valid UTF-8")?;
            (
                codec.encode_str(s).map_err(|e| e.to_string())?,
                s.chars().count(),
            )
        }
        (AlphabetKind::Tokens { .. }, eos) => {
            let bpe = entry
                .bpe
                .as_ref()
                .ok_or("BPE codec requires an attached .bpe.txt tokenizer")?;
            let syms = bpe.encode_bytes(body);
            let n = syms.len();
            let enc = if eos {
                codec.encode_symbols_eos(&syms)
            } else {
                codec.encode_symbols(&syms)
            }
            .map_err(|e| e.to_string())?;
            (enc, n)
        }
        (AlphabetKind::Words { .. }, true) => {
            codec.encode_words_eos(body).map_err(|e| e.to_string())?
        }
        (AlphabetKind::Words { .. }, false) => {
            codec.encode_words(body).map_err(|e| e.to_string())?
        }
    };
    Ok((encoded, sym_count, t0.elapsed().as_micros()))
}

fn api_histogram(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<(String, &'static str, u128), String> {
    let h = get_handle(params)?;
    let fmt_str = params.get("format").map(|s| s.as_str()).unwrap_or("json");
    let fmt = HistogramFormat::parse(fmt_str)
        .ok_or_else(|| format!("unsupported histogram format '{}'", fmt_str))?;
    let entry = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };
    let codec = &entry.codec;
    let t0 = Instant::now();
    let hist = match codec.alphabet() {
        AlphabetKind::Bytes => codec.encode_bytes_histogram(body),
        AlphabetKind::Utf8 => {
            let s = std::str::from_utf8(body).map_err(|_| "input is not valid UTF-8")?;
            codec.encode_str_histogram(s)
        }
        AlphabetKind::Tokens { .. } => {
            let bpe = entry
                .bpe
                .as_ref()
                .ok_or("BPE codec requires an attached .bpe.txt tokenizer")?;
            let syms = bpe.encode_bytes(body);
            codec.encode_symbols_histogram(&syms)
        }
        AlphabetKind::Words { .. } => codec.encode_words_histogram(body),
    }
    .map_err(|e| e.to_string())?;
    let rendered = hist.render(fmt);
    Ok((rendered, fmt.content_type(), t0.elapsed().as_micros()))
}

fn api_decode(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<(Vec<u8>, u128), String> {
    let h = get_handle(params)?;
    let use_eos = params.get("eos").map(|s| s == "1").unwrap_or(false);
    let expected_len: usize = params.get("len").and_then(|s| s.parse().ok()).unwrap_or(0);
    let entry = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };
    let codec = &entry.codec;
    let t0 = Instant::now();
    let decoded = match (codec.alphabet(), use_eos) {
        (AlphabetKind::Bytes, true) => codec.decode_bytes_eos(body),
        (AlphabetKind::Bytes, false) => codec.decode_bytes_exact(body, expected_len),
        (AlphabetKind::Utf8, true) => codec.decode_str_eos(body).map(|s| s.into_bytes()),
        (AlphabetKind::Utf8, false) => codec
            .decode_str_exact(body, expected_len)
            .map(|s| s.into_bytes()),
        (AlphabetKind::Tokens { .. }, eos) => {
            let bpe = entry
                .bpe
                .as_ref()
                .ok_or("BPE codec requires an attached .bpe.txt tokenizer")?;
            let syms_res = if eos {
                codec.decode_symbols_eos(body)
            } else {
                codec.decode_symbols_exact(body, expected_len)
            };
            syms_res.and_then(|syms| bpe.decode_bytes(&syms))
        }
        (AlphabetKind::Words { .. }, true) => codec.decode_words_eos(body),
        (AlphabetKind::Words { .. }, false) => codec.decode_words_exact(body, expected_len),
    }
    .map_err(|e| e.to_string())?;
    Ok((decoded, t0.elapsed().as_micros()))
}

fn api_analyze(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<String, String> {
    let h = get_handle(params)?;
    let entry = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };
    let codec = &entry.codec;
    if matches!(codec.alphabet(), AlphabetKind::Words { .. }) {
        let metrics = evaluate_codec_words(codec, body).map_err(|e| e.to_string())?;
        let trace = trace_word_surprisal(codec, body).map_err(|e| e.to_string())?;
        let mut out = String::with_capacity(256 + trace.entries.len().min(2048) * 48);
        let _ = write!(
            out,
            "{{\"symbol_count\":{},\"total_bits\":{},\"bits_per_symbol\":{:.6},\"empirical_h0\":{:.6},\"empirical_h_order\":{:.6},\"redundancy_bits\":{:.6},\"compression_ratio\":{:.6},\"mean_bits\":{:.6},\"max_bits\":{:.3},\"surprisal\":[",
            metrics.symbol_count,
            metrics.total_bits,
            metrics.bits_per_symbol,
            metrics.empirical_h0,
            metrics.empirical_h_order,
            metrics.redundancy_bits,
            metrics.compression_ratio,
            trace.mean_bits,
            trace.max_surprisal_bits
        );
        let is_arith = codec.strategy().is_arithmetic();
        for (i, e) in trace.entries.iter().take(2048).enumerate() {
            if i > 0 {
                out.push(',');
            }
            let lossy = String::from_utf8_lossy(&e.word);
            let sym_id = e.dict_id.unwrap_or(u32::MAX);
            if is_arith {
                let _ = write!(
                    out,
                    "{{\"i\":{},\"s\":{},\"st\":{},\"b\":{:.3},\"t\":\"{}\",\"oov\":{}}}",
                    e.index,
                    sym_id,
                    e.state,
                    e.surprisal_bits,
                    escape_json(&lossy),
                    e.dict_id.is_none()
                );
            } else {
                let _ = write!(
                    out,
                    "{{\"i\":{},\"s\":{},\"st\":{},\"b\":{},\"t\":\"{}\",\"oov\":{}}}",
                    e.index,
                    sym_id,
                    e.state,
                    e.code_bits,
                    escape_json(&lossy),
                    e.dict_id.is_none()
                );
            }
        }
        out.push_str("]}");
        return Ok(out);
    }
    let (metrics, syms) = match codec.alphabet() {
        AlphabetKind::Bytes => {
            let m = evaluate_codec_bytes(codec, body).map_err(|e| e.to_string())?;
            let syms: Vec<u32> = body.iter().map(|&b| b as u32).collect();
            (m, syms)
        }
        AlphabetKind::Utf8 => {
            let s = std::str::from_utf8(body).map_err(|_| "input is not valid UTF-8")?;
            let syms: Vec<u32> = s.chars().map(|c| c as u32).collect();
            let m = evaluate_codec_symbols(codec, &syms, s.len()).map_err(|e| e.to_string())?;
            (m, syms)
        }
        AlphabetKind::Tokens { .. } => {
            let bpe = entry
                .bpe
                .as_ref()
                .ok_or("BPE codec requires an attached .bpe.txt tokenizer")?;
            let syms = bpe.encode_bytes(body);
            let m = evaluate_codec_symbols(codec, &syms, body.len()).map_err(|e| e.to_string())?;
            (m, syms)
        }
        AlphabetKind::Words { .. } => unreachable!(),
    };
    let trace = trace_surprisal(codec, &syms).map_err(|e| e.to_string())?;

    let mut out = String::with_capacity(256 + trace.entries.len().min(2048) * 32);
    let _ = write!(
        out,
        "{{\"symbol_count\":{},\"total_bits\":{},\"bits_per_symbol\":{:.6},\"empirical_h0\":{:.6},\"empirical_h_order\":{:.6},\"redundancy_bits\":{:.6},\"compression_ratio\":{:.6},\"mean_bits\":{:.6},\"max_bits\":{:.3},\"surprisal\":[",
        metrics.symbol_count,
        metrics.total_bits,
        metrics.bits_per_symbol,
        metrics.empirical_h0,
        metrics.empirical_h_order,
        metrics.redundancy_bits,
        metrics.compression_ratio,
        trace.mean_bits,
        trace.max_surprisal_bits
    );
    let is_arith = codec.strategy().is_arithmetic();
    for (i, e) in trace.entries.iter().take(2048).enumerate() {
        if i > 0 {
            out.push(',');
        }
        let tok_field = if let Some(bpe) = &entry.bpe {
            let raw = bpe.decode_bytes(&[e.symbol]).unwrap_or_default();
            let lossy = String::from_utf8_lossy(&raw);
            format!(",\"t\":\"{}\"", escape_json(&lossy))
        } else {
            String::new()
        };
        if is_arith {
            let _ = write!(
                out,
                "{{\"i\":{},\"s\":{},\"st\":{},\"b\":{:.3}{}}}",
                e.index, e.symbol, e.state, e.surprisal_bits, tok_field
            );
        } else {
            let _ = write!(
                out,
                "{{\"i\":{},\"s\":{},\"st\":{},\"b\":{}{}}}",
                e.index, e.symbol, e.state, e.code_bits, tok_field
            );
        }
    }
    out.push_str("]}");
    Ok(out)
}

fn api_sort_check(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<String, String> {
    let h = get_handle(params)?;
    let entry = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };
    let codec = &entry.codec;
    let text = std::str::from_utf8(body).map_err(|_| "keys must be valid UTF-8")?;
    let keys: Vec<&str> = text.lines().collect();
    let use_eos = codec.framing() == Framing::EosDelimited;

    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(keys.len());
    for &k in &keys {
        let enc = match (codec.alphabet(), use_eos) {
            (AlphabetKind::Bytes, true) => codec.encode_bytes_eos(k.as_bytes()),
            (AlphabetKind::Bytes, false) => codec.encode_bytes(k.as_bytes()),
            (AlphabetKind::Utf8, true) => codec.encode_str_eos(k),
            (AlphabetKind::Utf8, false) => codec.encode_str(k),
            (AlphabetKind::Tokens { .. }, eos) => {
                let bpe = entry
                    .bpe
                    .as_ref()
                    .ok_or("BPE codec requires an attached .bpe.txt tokenizer")?;
                let syms = bpe.encode_bytes(k.as_bytes());
                if eos {
                    codec.encode_symbols_eos(&syms)
                } else {
                    codec.encode_symbols(&syms)
                }
            }
            (AlphabetKind::Words { .. }, true) => {
                codec.encode_words_eos(k.as_bytes()).map(|(b, _)| b)
            }
            (AlphabetKind::Words { .. }, false) => codec.encode_words(k.as_bytes()).map(|(b, _)| b),
        }
        .map_err(|e| e.to_string())?;
        encoded.push(enc);
    }

    let mut preserved = true;
    for i in 0..keys.len() {
        for j in (i + 1)..keys.len() {
            if keys[i].cmp(keys[j]) != encoded[i].cmp(&encoded[j]) {
                preserved = false;
                break;
            }
        }
    }

    let mut orig_order: Vec<usize> = (0..keys.len()).collect();
    orig_order.sort_by(|&a, &b| keys[a].cmp(keys[b]));
    let mut orig_rank = vec![0usize; keys.len()];
    for (rank, &idx) in orig_order.iter().enumerate() {
        orig_rank[idx] = rank;
    }

    let mut enc_order: Vec<usize> = (0..keys.len()).collect();
    enc_order.sort_by(|&a, &b| encoded[a].cmp(&encoded[b]));
    let mut enc_rank = vec![0usize; keys.len()];
    for (rank, &idx) in enc_order.iter().enumerate() {
        enc_rank[idx] = rank;
    }

    let mut out = String::with_capacity(256 + keys.len() * 64);
    let _ = write!(
        out,
        "{{\"preserved\":{},\"sort_preserving_strategy\":{},\"eos_framing\":{},\"items\":[",
        preserved,
        codec.is_sort_preserving(),
        use_eos
    );
    for i in 0..keys.len() {
        if i > 0 {
            out.push(',');
        }
        let mut hex = String::with_capacity(encoded[i].len() * 2);
        for &b in &encoded[i] {
            let _ = write!(hex, "{:02x}", b);
        }
        let s64 = entropy_codec::encode_sorted_base64(&encoded[i]);
        let _ = write!(
            out,
            "{{\"key\":\"{}\",\"hex\":\"{}\",\"sorted_base64\":\"{}\",\"bytes\":{},\"orig_rank\":{},\"enc_rank\":{}}}",
            escape_json(keys[i]),
            hex,
            s64,
            encoded[i].len(),
            orig_rank[i],
            enc_rank[i]
        );
    }
    out.push_str("]}");
    Ok(out)
}

fn api_generate(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<String, String> {
    let h = get_handle(params)?;
    let symbols: usize = params
        .get("symbols")
        .and_then(|s| s.parse().ok())
        .unwrap_or(256)
        .clamp(1, 8192);
    let seed: u64 = params
        .get("seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);
    let stop_on_eos = params.get("stop_on_eos").map(|s| s == "1").unwrap_or(false);
    let entry = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };
    let codec = &entry.codec;

    let t0 = Instant::now();
    let gen = if !body.is_empty() {
        codec
            .generate_symbols_from_bytes(body, symbols, stop_on_eos)
            .map_err(|e| e.to_string())?
    } else {
        codec
            .generate_symbols(symbols, seed, stop_on_eos)
            .map_err(|e| e.to_string())?
    };
    let elapsed_us = t0.elapsed().as_micros();

    let out_bytes: Vec<u8> = match codec.alphabet() {
        AlphabetKind::Bytes => gen.symbols.iter().map(|&s| s as u8).collect(),
        AlphabetKind::Utf8 => {
            let mut s = String::with_capacity(gen.symbols.len());
            for &cp in &gen.symbols {
                if let Some(ch) = char::from_u32(cp) {
                    s.push(ch);
                }
            }
            s.into_bytes()
        }
        AlphabetKind::Tokens { .. } => {
            if let Some(bpe) = &entry.bpe {
                bpe.decode_bytes(&gen.symbols).map_err(|e| e.to_string())?
            } else {
                match codec.alphabet() {
                    AlphabetKind::Tokens { vocab_size } if vocab_size <= 256 => {
                        gen.symbols.iter().map(|&s| s as u8).collect()
                    }
                    _ => {
                        return Err(
                            "BPE codec requires an attached .bpe.txt tokenizer for generative text output"
                                .into(),
                        );
                    }
                }
            }
        }
        AlphabetKind::Words { .. } => {
            let dict = codec
                .word_dict()
                .ok_or("words codec missing embedded dictionary")?;
            let mut out = Vec::with_capacity(gen.symbols.len() * 5);
            for &sym in &gen.symbols {
                if let Some(w) = dict.word_bytes(sym) {
                    out.extend_from_slice(w);
                }
            }
            out
        }
    };
    let text = String::from_utf8_lossy(&out_bytes);
    let mut hex_bits = String::with_capacity(gen.random_bytes.len() * 2);
    for &b in &gen.random_bytes {
        let _ = write!(hex_bits, "{:02x}", b);
    }

    Ok(format!(
        "{{\"text\":\"{}\",\"hex_bits\":\"{}\",\"symbols\":{},\"bytes\":{},\"bits_consumed\":{},\"seed\":{},\"hit_eos\":{},\"elapsed_us\":{}}}",
        escape_json(&text),
        hex_bits,
        gen.symbols.len(),
        out_bytes.len(),
        gen.bits_consumed,
        seed,
        gen.hit_eos,
        elapsed_us
    ))
}

fn api_bench(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<String, String> {
    let h = get_handle(params)?;
    let iters: usize = params
        .get("iters")
        .and_then(|s| s.parse().ok())
        .unwrap_or(100)
        .clamp(1, 5000);
    let use_eos = params.get("eos").map(|s| s == "1").unwrap_or(false);
    let entry = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };
    let codec = &entry.codec;

    let (enc_len, enc_sec, dec_sec) = match codec.alphabet() {
        AlphabetKind::Bytes => {
            let mut enc_buf = vec![0u8; body.len() * 3 + 64];
            let mut dec_buf = vec![0u8; body.len()];
            let mut enc_len = 0;

            let t0 = Instant::now();
            for _ in 0..iters {
                enc_len = if use_eos {
                    codec.encode_bytes_into_eos(body, &mut enc_buf)
                } else {
                    codec.encode_bytes_into(body, &mut enc_buf)
                }
                .map_err(|e| e.to_string())?;
            }
            let enc_sec = t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            for _ in 0..iters {
                if use_eos {
                    let _ = codec
                        .decode_bytes_eos(&enc_buf[..enc_len])
                        .map_err(|e| e.to_string())?;
                } else {
                    codec
                        .decode_bytes_into_exact(&enc_buf[..enc_len], &mut dec_buf)
                        .map_err(|e| e.to_string())?;
                }
            }
            let dec_sec = t1.elapsed().as_secs_f64();
            (enc_len, enc_sec, dec_sec)
        }
        AlphabetKind::Utf8 => {
            let text = std::str::from_utf8(body).map_err(|_| "input is not valid UTF-8")?;
            let char_count = text.chars().count();
            let mut enc = Vec::new();
            let t0 = Instant::now();
            for _ in 0..iters {
                enc = if use_eos {
                    codec.encode_str_eos(text)
                } else {
                    codec.encode_str(text)
                }
                .map_err(|e| e.to_string())?;
            }
            let enc_sec = t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            for _ in 0..iters {
                if use_eos {
                    let _ = codec.decode_str_eos(&enc).map_err(|e| e.to_string())?;
                } else {
                    let _ = codec
                        .decode_str_exact(&enc, char_count)
                        .map_err(|e| e.to_string())?;
                }
            }
            let dec_sec = t1.elapsed().as_secs_f64();
            (enc.len(), enc_sec, dec_sec)
        }
        AlphabetKind::Tokens { .. } => {
            let bpe = entry
                .bpe
                .as_ref()
                .ok_or("BPE codec requires an attached .bpe.txt tokenizer")?;
            let syms = bpe.encode_bytes(body);
            let sym_count = syms.len();
            let mut enc = Vec::new();
            let t0 = Instant::now();
            for _ in 0..iters {
                enc = if use_eos {
                    codec.encode_symbols_eos(&syms)
                } else {
                    codec.encode_symbols(&syms)
                }
                .map_err(|e| e.to_string())?;
            }
            let enc_sec = t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            for _ in 0..iters {
                let decoded_syms = if use_eos {
                    codec.decode_symbols_eos(&enc)
                } else {
                    codec.decode_symbols_exact(&enc, sym_count)
                }
                .map_err(|e| e.to_string())?;
                let _ = bpe.decode_bytes(&decoded_syms).map_err(|e| e.to_string())?;
            }
            let dec_sec = t1.elapsed().as_secs_f64();
            (enc.len(), enc_sec, dec_sec)
        }
        AlphabetKind::Words { .. } => {
            let mut enc = Vec::new();
            let mut word_count = 0usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                let (e, n) = if use_eos {
                    codec.encode_words_eos(body)
                } else {
                    codec.encode_words(body)
                }
                .map_err(|e| e.to_string())?;
                enc = e;
                word_count = n;
            }
            let enc_sec = t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            for _ in 0..iters {
                if use_eos {
                    let _ = codec.decode_words_eos(&enc).map_err(|e| e.to_string())?;
                } else {
                    let _ = codec
                        .decode_words_exact(&enc, word_count)
                        .map_err(|e| e.to_string())?;
                }
            }
            let dec_sec = t1.elapsed().as_secs_f64();
            (enc.len(), enc_sec, dec_sec)
        }
    };

    let total_mb = (body.len() * iters) as f64 / (1024.0 * 1024.0);
    let encode_mb_s = if enc_sec > 0.0 {
        total_mb / enc_sec
    } else {
        0.0
    };
    let decode_mb_s = if dec_sec > 0.0 {
        total_mb / dec_sec
    } else {
        0.0
    };
    let ratio = if enc_len > 0 {
        (body.len() as f64) / (enc_len as f64)
    } else {
        1.0
    };

    Ok(format!(
        "{{\"raw_bytes\":{},\"encoded_bytes\":{},\"ratio\":{:.6},\"encode_mb_s\":{:.4},\"decode_mb_s\":{:.4},\"iters\":{}}}",
        body.len(),
        enc_len,
        ratio,
        encode_mb_s,
        decode_mb_s,
        iters
    ))
}

fn inspect_json(handle: i32, entry: &CodecEntry) -> String {
    let codec = &entry.codec;
    let alpha = match codec.alphabet() {
        AlphabetKind::Bytes => "bytes",
        AlphabetKind::Utf8 => "utf8",
        AlphabetKind::Tokens { .. } => "tokens",
        AlphabetKind::Words { .. } => "words",
    };
    let strat = match codec.strategy() {
        CodeStrategy::CanonicalHuffman => "huffman",
        CodeStrategy::FuzzyHuffman => "fuzzy_huffman",
        CodeStrategy::GilbertMoore => "gilbert_moore",
        CodeStrategy::GarsiaWachs => "garsia_wachs",
        CodeStrategy::Arithmetic => "arithmetic",
        CodeStrategy::Range => "range",
        CodeStrategy::Neural => "neural",
    };
    let framing = match codec.framing() {
        Framing::LengthDeclared => "length_declared",
        Framing::EosDelimited => "eos_delimited",
    };
    let bpe_vocab = match (&entry.bpe, codec.alphabet()) {
        (Some(b), _) => b.vocab_size().to_string(),
        (None, AlphabetKind::Tokens { vocab_size }) => vocab_size.to_string(),
        _ => "null".to_string(),
    };
    let word_vocab = match codec.alphabet() {
        AlphabetKind::Words { vocab_size } => vocab_size.to_string(),
        _ => "null".to_string(),
    };
    let neural_json = if let Some(nn) = codec.neural_model() {
        let c = nn.config();
        format!(
            "{{\"num_layers\":{},\"attention_layers\":{},\"num_heads\":{},\"context_len\":{},\"embed_dim\":{},\"hidden_dim\":{},\"activation\":\"{}\",\"learning_rate\":{},\"epochs\":{},\"batch_size\":{},\"weight_decay\":{},\"seed\":{},\"param_count\":{},\"final_train_loss\":{:.4}}}",
            c.num_layers,
            c.attention_layers,
            c.num_heads,
            c.context_len,
            c.embed_dim,
            c.hidden_dim,
            c.activation.as_str(),
            c.learning_rate,
            c.epochs,
            c.batch_size,
            c.weight_decay,
            c.seed,
            nn.param_count(),
            nn.final_train_loss_bits()
        )
    } else {
        "null".to_string()
    };
    let lz77_json = if let Some(lz) = codec.lz77() {
        format!(
            "{{\"window_size\":{},\"min_match\":{},\"max_match\":{},\"max_chain\":{},\"lazy_match\":{}}}",
            lz.window_size, lz.min_match, lz.max_match, lz.max_chain, lz.lazy_match
        )
    } else {
        "null".to_string()
    };
    format!(
        "{{\"handle\":{},\"alphabet\":\"{}\",\"order\":{},\"strategy\":\"{}\",\"sort_preserving\":{},\"framing\":\"{}\",\"num_states\":{},\"max_code_len\":{},\"memory_bytes\":{},\"serialized_bytes\":{},\"bpe_vocab\":{},\"word_vocab\":{},\"has_bpe\":{},\"neural\":{},\"lz77\":{}}}",
        handle,
        alpha,
        codec.order(),
        strat,
        codec.is_sort_preserving(),
        framing,
        codec.num_states(),
        codec.max_code_len(),
        codec.memory_footprint_bytes(),
        codec.to_bytes().len(),
        bpe_vocab,
        word_vocab,
        entry.bpe.is_some(),
        neural_json,
        lz77_json
    )
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}
