use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use entropy_codec::{
    evaluate_codec_bytes, evaluate_codec_symbols, trace_surprisal, AlphabetKind, CodeStrategy,
    CodecConfig, CompiledCodec, Framing, HistogramFormat, MarkovConfig, MarkovTrainer,
};

const INDEX_HTML: &str = include_str!("../../../web/index.html");
const STYLES_CSS: &str = include_str!("../../../web/styles.css");
const APP_JS: &str = include_str!("../../../web/app.js");
const BACKEND_JS: &str = include_str!("../../../web/backend.js");
const WASM_BRIDGE_JS: &str = include_str!("../../../web/wasm-bridge.js");

struct ServerState {
    next_handle: i32,
    codecs: BTreeMap<i32, CompiledCodec>,
    preloaded_handle: Option<i32>,
}

pub fn run_ui_server(
    host: &str,
    port: u16,
    preload_codec: Option<&str>,
) -> Result<(), String> {
    let mut initial = ServerState {
        next_handle: 1,
        codecs: BTreeMap::new(),
        preloaded_handle: None,
    };

    if let Some(path) = preload_codec {
        let raw = fs::read(path).map_err(|e| format!("failed to read '{}': {}", path, e))?;
        let codec = CompiledCodec::from_bytes(&raw).map_err(|e| e.to_string())?;
        let h = initial.next_handle;
        initial.next_handle += 1;
        initial.codecs.insert(h, codec);
        initial.preloaded_handle = Some(h);
        eprintln!("Preloaded codec '{}' as handle #{}", path, h);
    }

    let addr = format!("{}:{}", host, port);
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("failed to bind {}: {}", addr, e))?;
    let state = Arc::new(Mutex::new(initial));

    eprintln!("ecdc native UI server listening at http://{}", addr);
    eprintln!("Press Ctrl+C to stop.");

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        let st = Arc::clone(&state);
        thread::spawn(move || {
            let _ = handle_connection(stream, st);
        });
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, state: Arc<Mutex<ServerState>>) -> std::io::Result<()> {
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
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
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

    match (method, path) {
        ("GET", "/" | "/index.html") => {
            write_response(&mut stream, 200, "text/html; charset=utf-8", INDEX_HTML.as_bytes(), &[])
        }
        ("GET", "/styles.css") => {
            write_response(&mut stream, 200, "text/css; charset=utf-8", STYLES_CSS.as_bytes(), &[])
        }
        ("GET", "/app.js") => {
            write_response(&mut stream, 200, "application/javascript; charset=utf-8", APP_JS.as_bytes(), &[])
        }
        ("GET", "/backend.js") => {
            write_response(&mut stream, 200, "application/javascript; charset=utf-8", BACKEND_JS.as_bytes(), &[])
        }
        ("GET", "/wasm-bridge.js") => {
            write_response(&mut stream, 200, "application/javascript; charset=utf-8", WASM_BRIDGE_JS.as_bytes(), &[])
        }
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
                "{{\"mode\":\"native\",\"version\":\"0.1.0\",\"threads\":true,\"preloaded_codec\":{}}}",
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
        ("GET", "/api/save") => match api_save(&state, &params) {
            Ok(bytes) => write_response(
                &mut stream,
                200,
                "application/octet-stream",
                &bytes,
                &[],
            ),
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("GET", "/api/inspect") => match api_inspect(&state, &params) {
            Ok(json) => write_response(&mut stream, 200, "application/json", json.as_bytes(), &[]),
            Err(e) => write_response(&mut stream, 400, "text/plain", e.as_bytes(), &[]),
        },
        ("POST", "/api/encode") => match api_encode(&state, &params, &body) {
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
        _ => write_response(&mut stream, 404, "text/plain", b"Not Found", &[]),
    }
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
    extra_headers: &[(&str, &str)],
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        _ => "Error",
    };
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n",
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
    stream.write_all(body)?;
    stream.flush()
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
    let alphabet = match params.get("alphabet").map(|s| s.as_str()).unwrap_or("bytes") {
        "bytes" => AlphabetKind::Bytes,
        "utf8" => AlphabetKind::Utf8,
        other => return Err(format!("unsupported alphabet '{}'", other)),
    };
    let strategy = match params
        .get("strategy")
        .map(|s| s.as_str())
        .unwrap_or("huffman")
    {
        "huffman" => CodeStrategy::CanonicalHuffman,
        "gilbert_moore" => CodeStrategy::GilbertMoore,
        "garsia_wachs" => CodeStrategy::GarsiaWachs,
        "arithmetic" => CodeStrategy::Arithmetic,
        "range" => CodeStrategy::Range,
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

    let mcfg = MarkovConfig {
        alphabet,
        order,
        max_states,
        min_context_count: 2,
        ..MarkovConfig::default()
    };
    let mut trainer = MarkovTrainer::new(mcfg).map_err(|e| e.to_string())?;
    match alphabet {
        AlphabetKind::Bytes => trainer.feed_bytes(body),
        AlphabetKind::Utf8 => {
            let s = std::str::from_utf8(body).map_err(|_| "corpus is not valid UTF-8")?;
            trainer.feed_str(s);
        }
        AlphabetKind::Tokens { .. } => unreachable!(),
    }
    let model = trainer.build().map_err(|e| e.to_string())?;
    let codec = CompiledCodec::compile(
        &model,
        CodecConfig {
            strategy,
            framing,
            ..CodecConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;

    let mut st = state.lock().unwrap();
    let handle = st.next_handle;
    st.next_handle += 1;
    let json = inspect_json(handle, &codec);
    st.codecs.insert(handle, codec);
    Ok(json)
}

fn api_load(state: &Arc<Mutex<ServerState>>, body: &[u8]) -> Result<String, String> {
    let codec = CompiledCodec::from_bytes(body).map_err(|e| e.to_string())?;
    let mut st = state.lock().unwrap();
    let handle = st.next_handle;
    st.next_handle += 1;
    let json = inspect_json(handle, &codec);
    st.codecs.insert(handle, codec);
    Ok(json)
}

fn api_save(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
) -> Result<Vec<u8>, String> {
    let h = get_handle(params)?;
    let st = state.lock().unwrap();
    let codec = st.codecs.get(&h).ok_or("unknown codec handle")?;
    Ok(codec.to_bytes())
}

fn api_inspect(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
) -> Result<String, String> {
    let h = get_handle(params)?;
    let st = state.lock().unwrap();
    let codec = st.codecs.get(&h).ok_or("unknown codec handle")?;
    Ok(inspect_json(h, codec))
}

fn api_encode(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<(Vec<u8>, u128), String> {
    let h = get_handle(params)?;
    let use_eos = params.get("eos").map(|s| s == "1").unwrap_or(false);
    let codec = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };
    let t0 = Instant::now();
    let encoded = match (codec.alphabet(), use_eos) {
        (AlphabetKind::Bytes, true) => codec.encode_bytes_eos(body),
        (AlphabetKind::Bytes, false) => codec.encode_bytes(body),
        (AlphabetKind::Utf8, true) => {
            let s = std::str::from_utf8(body).map_err(|_| "input is not valid UTF-8")?;
            codec.encode_str_eos(s)
        }
        (AlphabetKind::Utf8, false) => {
            let s = std::str::from_utf8(body).map_err(|_| "input is not valid UTF-8")?;
            codec.encode_str(s)
        }
        (AlphabetKind::Tokens { .. }, _) => return Err("unsupported alphabet".into()),
    }
    .map_err(|e| e.to_string())?;
    Ok((encoded, t0.elapsed().as_micros()))
}

fn api_histogram(
    state: &Arc<Mutex<ServerState>>,
    params: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<(String, &'static str, u128), String> {
    let h = get_handle(params)?;
    let fmt_str = params
        .get("format")
        .map(|s| s.as_str())
        .unwrap_or("json");
    let fmt = HistogramFormat::parse(fmt_str)
        .ok_or_else(|| format!("unsupported histogram format '{}'", fmt_str))?;
    let codec = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };
    let t0 = Instant::now();
    let hist = match codec.alphabet() {
        AlphabetKind::Bytes => codec.encode_bytes_histogram(body),
        AlphabetKind::Utf8 => {
            let s = std::str::from_utf8(body).map_err(|_| "input is not valid UTF-8")?;
            codec.encode_str_histogram(s)
        }
        AlphabetKind::Tokens { .. } => return Err("unsupported alphabet".into()),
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
    let codec = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };
    let t0 = Instant::now();
    let decoded = match (codec.alphabet(), use_eos) {
        (AlphabetKind::Bytes, true) => codec.decode_bytes_eos(body),
        (AlphabetKind::Bytes, false) => codec.decode_bytes_exact(body, expected_len),
        (AlphabetKind::Utf8, true) => codec.decode_str_eos(body).map(|s| s.into_bytes()),
        (AlphabetKind::Utf8, false) => codec
            .decode_str_exact(body, expected_len)
            .map(|s| s.into_bytes()),
        (AlphabetKind::Tokens { .. }, _) => return Err("unsupported alphabet".into()),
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
    let codec = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };
    let (metrics, syms) = match codec.alphabet() {
        AlphabetKind::Bytes => {
            let m = evaluate_codec_bytes(&codec, body).map_err(|e| e.to_string())?;
            let syms: Vec<u32> = body.iter().map(|&b| b as u32).collect();
            (m, syms)
        }
        AlphabetKind::Utf8 => {
            let s = std::str::from_utf8(body).map_err(|_| "input is not valid UTF-8")?;
            let syms: Vec<u32> = s.chars().map(|c| c as u32).collect();
            let m = evaluate_codec_symbols(&codec, &syms, s.len()).map_err(|e| e.to_string())?;
            (m, syms)
        }
        AlphabetKind::Tokens { .. } => return Err("unsupported alphabet".into()),
    };
    let trace = trace_surprisal(&codec, &syms).map_err(|e| e.to_string())?;

    let mut out = String::with_capacity(256 + trace.entries.len().min(2048) * 24);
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
        if is_arith {
            let _ = write!(
                out,
                "{{\"i\":{},\"s\":{},\"st\":{},\"b\":{:.3}}}",
                e.index, e.symbol, e.state, e.surprisal_bits
            );
        } else {
            let _ = write!(
                out,
                "{{\"i\":{},\"s\":{},\"st\":{},\"b\":{}}}",
                e.index, e.symbol, e.state, e.code_bits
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
    let codec = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };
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
            (AlphabetKind::Tokens { .. }, _) => return Err("unsupported alphabet".into()),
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
        codec.strategy().is_sort_preserving(),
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
        let _ = write!(
            out,
            "{{\"key\":\"{}\",\"hex\":\"{}\",\"bytes\":{},\"orig_rank\":{},\"enc_rank\":{}}}",
            escape_json(keys[i]),
            hex,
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
    let codec = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };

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
        AlphabetKind::Tokens { vocab_size } if vocab_size <= 256 => {
            gen.symbols.iter().map(|&s| s as u8).collect()
        }
        AlphabetKind::Tokens { .. } => {
            return Err("generative text output in UI supports bytes, ASCII, and UTF-8 codecs".into());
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
    let codec = {
        let st = state.lock().unwrap();
        st.codecs.get(&h).ok_or("unknown codec handle")?.clone()
    };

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
                    let _ = codec.decode_bytes_eos(&enc_buf[..enc_len]).map_err(|e| e.to_string())?;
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
                    let _ = codec.decode_str_exact(&enc, char_count).map_err(|e| e.to_string())?;
                }
            }
            let dec_sec = t1.elapsed().as_secs_f64();
            (enc.len(), enc_sec, dec_sec)
        }
        AlphabetKind::Tokens { .. } => return Err("unsupported alphabet".into()),
    };

    let total_mb = (body.len() * iters) as f64 / (1024.0 * 1024.0);
    let encode_mb_s = if enc_sec > 0.0 { total_mb / enc_sec } else { 0.0 };
    let decode_mb_s = if dec_sec > 0.0 { total_mb / dec_sec } else { 0.0 };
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

fn inspect_json(handle: i32, codec: &CompiledCodec) -> String {
    let alpha = match codec.alphabet() {
        AlphabetKind::Bytes => "bytes",
        AlphabetKind::Utf8 => "utf8",
        AlphabetKind::Tokens { .. } => "tokens",
    };
    let strat = match codec.strategy() {
        CodeStrategy::CanonicalHuffman => "huffman",
        CodeStrategy::GilbertMoore => "gilbert_moore",
        CodeStrategy::GarsiaWachs => "garsia_wachs",
        CodeStrategy::Arithmetic => "arithmetic",
        CodeStrategy::Range => "range",
    };
    let framing = match codec.framing() {
        Framing::LengthDeclared => "length_declared",
        Framing::EosDelimited => "eos_delimited",
    };
    format!(
        "{{\"handle\":{},\"alphabet\":\"{}\",\"order\":{},\"strategy\":\"{}\",\"sort_preserving\":{},\"framing\":\"{}\",\"num_states\":{},\"max_code_len\":{},\"memory_bytes\":{},\"serialized_bytes\":{}}}",
        handle,
        alpha,
        codec.order(),
        strat,
        codec.strategy().is_sort_preserving(),
        framing,
        codec.num_states(),
        codec.max_code_len(),
        codec.memory_footprint_bytes(),
        codec.to_bytes().len()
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
