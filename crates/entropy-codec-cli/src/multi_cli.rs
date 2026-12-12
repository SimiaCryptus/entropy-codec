use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use entropy_codec::{
    decode_varint, group_compatible_codecs, parse_archive_header, train_successor_codecs_bytes,
    AlphabetKind, CodeStrategy, CodecConfig, CompiledCodec, CostTable, EmMode, EmTrainConfig,
    Framing, InterleaveContextPolicy, InterleavedCodec, InterleavedOptimizer, Lz77Config,
    MarkovConfig, OptimizedScheme, OptimizerConfig, OutputFormat, PcaConfig, PcaPreprocess,
    SymbolDbFormat, ECAR_HEADER_PREFIX_LEN, ECAR_MAGIC,
};

use crate::{
    build_sfx_shebang, load_codec_file, mark_executable, parse_context_policy, parse_output_format,
    quote_shebang_arg, read_input_with_mode, resolve_abs_path, write_output, InputExecMode,
};

/// Computes a deterministic 128-bit content digest (forward + reverse FNV-1a + length)
/// for content-addressed sidecar `.ecic` deduplication with zero external dependencies.
pub fn content_hash_hex(bytes: &[u8]) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4 ^ (bytes.len() as u64);
    for &b in bytes.iter().rev() {
        h2 ^= b as u64;
        h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{:016x}{:016x}", h1, h2)
}

/// Writes `ic.to_bytes()` to a content-addressed sidecar `.ecic` file inside `sidecar_dir`,
/// deduplicating against any existing byte-identical sidecar bundle.
pub fn write_dedup_sidecar_ecic(
    ic: &InterleavedCodec,
    sidecar_dir: &Path,
) -> Result<(PathBuf, bool), String> {
    fs::create_dir_all(sidecar_dir).map_err(|e| {
        format!(
            "failed to create sidecar directory '{}': {}",
            sidecar_dir.display(),
            e
        )
    })?;
    let bytes = ic.to_bytes();
    let base_hash = content_hash_hex(&bytes);
    let mut suffix = 0usize;
    loop {
        let filename = if suffix == 0 {
            format!("ecic-{}.ecic", base_hash)
        } else {
            format!("ecic-{}-{}.ecic", base_hash, suffix)
        };
        let path = sidecar_dir.join(filename);
        if path.exists() {
            let existing = fs::read(&path).map_err(|e| {
                format!(
                    "failed to read existing sidecar '{}': {}",
                    path.display(),
                    e
                )
            })?;
            if existing == bytes {
                // Exact deduplication hit!
                return Ok((path, true));
            }
            suffix += 1;
            continue;
        }
        fs::write(&path, &bytes)
            .map_err(|e| format!("failed to write sidecar '{}': {}", path.display(), e))?;
        return Ok((path, false));
    }
}

/// Builds a `#!` self-extracting shebang line targeting `ecdc interleave-decode`.
pub fn build_interleave_sfx_shebang(
    interpreter_override: Option<&str>,
    use_env: bool,
    bundle_path: &str,
    output_format: OutputFormat,
    length_opt: Option<usize>,
) -> String {
    let interp = if let Some(custom) = interpreter_override {
        custom.to_string()
    } else if use_env {
        "/usr/bin/env -S ecdc".to_string()
    } else {
        let exe = std::env::current_exe()
            .ok()
            .and_then(|p| fs::canonicalize(&p).ok().or(Some(p)))
            .and_then(|p| p.into_os_string().into_string().ok());
        match exe {
            Some(path) if !path.chars().any(|c| c.is_ascii_whitespace()) => path,
            _ => "/usr/bin/env -S ecdc".to_string(),
        }
    };

    let abs_bundle = resolve_abs_path(bundle_path);
    let mut header = format!(
        "#!{} interleave-decode --skip-shebang --codec {}",
        interp,
        quote_shebang_arg(&abs_bundle)
    );
    if output_format != OutputFormat::Binary {
        header.push_str(&format!(" --format {}", output_format.as_str()));
    }
    if let Some(len) = length_opt {
        header.push_str(&format!(" --length {}", len));
    }
    header.push('\n');
    header
}

/// Recursively collects `.ecdc` files from `dir` in deterministic sorted order.
pub fn discover_ecdc_files(dir: &Path) -> Result<Vec<String>, String> {
    let mut found = Vec::new();
    collect_ecdc_recursive(dir, &mut found)?;
    found.sort();
    Ok(found)
}

fn collect_ecdc_recursive(dir: &Path, out: &mut Vec<String>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read codec directory '{}': {}", dir.display(), e))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error: {}", e))?;
        let path = entry.path();
        if path.is_dir() {
            collect_ecdc_recursive(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("ecdc") {
            if let Some(s) = path.to_str() {
                out.push(s.to_string());
            }
        }
    }
    Ok(())
}

fn load_candidate_bank(
    codec_dir: Option<&str>,
    codec_paths: &[String],
) -> Result<(Vec<String>, Vec<CompiledCodec>), String> {
    let mut paths: Vec<String> = Vec::new();
    if let Some(dir) = codec_dir {
        paths.extend(discover_ecdc_files(Path::new(dir))?);
    }
    for p in codec_paths {
        if !paths.contains(p) {
            paths.push(p.clone());
        }
    }
    if paths.is_empty() {
        return Err("no candidate .ecdc codecs found (provide --codec-dir or --codecs)".into());
    }
    let mut loaded_paths = Vec::with_capacity(paths.len());
    let mut codecs = Vec::with_capacity(paths.len());
    for p in paths {
        if let Ok(c) = load_codec_file(&p) {
            loaded_paths.push(p);
            codecs.push(c);
        }
    }
    if codecs.is_empty() {
        return Err("failed to load any valid .ecdc codecs from candidate pool".into());
    }
    Ok((loaded_paths, codecs))
}

fn parse_pca_preprocess(s: &str) -> Result<PcaPreprocess, String> {
    match s {
        "row" | "row-centered" => Ok(PcaPreprocess::RowCentered),
        "excess" | "excess-over-oracle" | "regret" => Ok(PcaPreprocess::ExcessOverOracle),
        "col" | "column" | "column-centered" => Ok(PcaPreprocess::ColumnCentered),
        _ => Err(format!(
            "invalid --pca-preprocess '{}' (expected row-centered, excess-over-oracle, or column-centered)",
            s
        )),
    }
}

fn parse_db_format(s: &str) -> Result<SymbolDbFormat, String> {
    match s {
        "ecdb" | "bin" | "binary" => Ok(SymbolDbFormat::BinaryEcdb),
        "csv" => Ok(SymbolDbFormat::Csv),
        "jsonl" | "ndjson" => Ok(SymbolDbFormat::Jsonl),
        _ => Err(format!(
            "invalid --db-format '{}' (expected ecdb, csv, or jsonl)",
            s
        )),
    }
}

fn parse_strategy(s: &str) -> Result<CodeStrategy, String> {
    match s {
        "huffman" | "huff" => Ok(CodeStrategy::CanonicalHuffman),
        "range" => Ok(CodeStrategy::Range),
        "arith" | "arithmetic" => Ok(CodeStrategy::Arithmetic),
        "gw" | "garsia-wachs" => Ok(CodeStrategy::GarsiaWachs),
        "gm" | "gilbert-moore" => Ok(CodeStrategy::GilbertMoore),
        _ => Err(format!("invalid --strategy '{}'", s)),
    }
}

/// Multi-codec auto-selection for single-file `ecdc encode` and `ecdc sfx`.
pub fn cmd_auto_encode(args: &[String], default_sfx: bool) -> Result<(), String> {
    let mut codec_dir: Option<String> = None;
    let mut codec_paths: Vec<String> = Vec::new();
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut sidecar_dir: Option<String> = None;
    let mut output_format = OutputFormat::Binary;
    let mut self_extract = default_sfx;
    let mut interpreter: Option<String> = None;
    let mut use_env = false;
    let mut exec_mode = InputExecMode::AutoSfx;
    let mut max_k: usize = 4;
    let mut context_policy = InterleaveContextPolicy::Lockstep;
    let mut use_lz77 = false;
    let mut evaluate_mixture = false;
    let mut export_stats: Option<String> = None;
    let mut export_pca: Option<String> = None;
    let mut export_pca_scores = false;
    let mut pca_preprocess = PcaPreprocess::RowCentered;
    let mut pca_window: usize = 1;
    let mut export_db: Option<String> = None;
    let mut db_format = SymbolDbFormat::BinaryEcdb;
    let mut db_window: usize = 1;
    let mut db_all_codecs = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec-dir" => {
                i += 1;
                codec_dir = Some(args.get(i).ok_or("missing value for --codec-dir")?.clone());
            }
            "--codecs" => {
                i += 1;
                let list = args.get(i).ok_or("missing value for --codecs")?;
                for part in list.split(',') {
                    let t = part.trim();
                    if !t.is_empty() {
                        codec_paths.push(t.to_string());
                    }
                }
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing -o output path")?.clone());
            }
            "--sidecar-dir" => {
                i += 1;
                sidecar_dir = Some(
                    args.get(i)
                        .ok_or("missing value for --sidecar-dir")?
                        .clone(),
                );
            }
            "-f" | "--format" => {
                i += 1;
                output_format = parse_output_format(args.get(i).ok_or("missing --format")?)?;
            }
            "--sfx" | "--self-extract" => self_extract = true,
            "--interpreter" => {
                i += 1;
                interpreter = Some(
                    args.get(i)
                        .ok_or("missing value for --interpreter")?
                        .clone(),
                );
                self_extract = true;
            }
            "--env" => {
                use_env = true;
                self_extract = true;
            }
            "--max-k" => {
                i += 1;
                max_k = args
                    .get(i)
                    .ok_or("missing value for --max-k")?
                    .parse()
                    .map_err(|_| "invalid --max-k")?;
            }
            "--context" => {
                i += 1;
                context_policy =
                    parse_context_policy(args.get(i).ok_or("missing value for --context")?)?;
            }
            "--lz77" => use_lz77 = true,
            "--eval-mixture" => evaluate_mixture = true,
            "--export-stats" => {
                i += 1;
                export_stats = Some(
                    args.get(i)
                        .ok_or("missing value for --export-stats")?
                        .clone(),
                );
            }
            "--export-pca" => {
                i += 1;
                export_pca = Some(args.get(i).ok_or("missing value for --export-pca")?.clone());
            }
            "--export-pca-scores" => export_pca_scores = true,
            "--pca-preprocess" => {
                i += 1;
                pca_preprocess =
                    parse_pca_preprocess(args.get(i).ok_or("missing value for --pca-preprocess")?)?;
            }
            "--pca-window" => {
                i += 1;
                pca_window = args
                    .get(i)
                    .ok_or("missing value for --pca-window")?
                    .parse()
                    .map_err(|_| "invalid --pca-window")?;
            }
            "--export-db" => {
                i += 1;
                export_db = Some(args.get(i).ok_or("missing value for --export-db")?.clone());
            }
            "--db-format" => {
                i += 1;
                db_format = parse_db_format(args.get(i).ok_or("missing value for --db-format")?)?;
            }
            "--db-window" => {
                i += 1;
                db_window = args
                    .get(i)
                    .ok_or("missing value for --db-window")?
                    .parse()
                    .map_err(|_| "invalid --db-window")?;
            }
            "--all-codecs" => db_all_codecs = true,
            "-x" | "--exec" | "--exec-inputs" => exec_mode = InputExecMode::ExecAll,
            "--raw" | "--no-exec" => exec_mode = InputExecMode::Raw,
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            p => input_path = Some(p.to_string()),
        }
        i += 1;
    }

    let (all_paths, all_codecs) = load_candidate_bank(codec_dir.as_deref(), &codec_paths)?;
    let input = read_input_with_mode(input_path.as_deref(), exec_mode)?;

    // Filter to Bytes codecs (compatible for arbitrary single-file binary/text input)
    let groups = group_compatible_codecs(&all_codecs);
    let byte_group = groups
        .into_iter()
        .find(|(a, _)| *a == AlphabetKind::Bytes)
        .ok_or("no AlphabetKind::Bytes codecs found in candidate pool")?;
    let group_indices = byte_group.1;
    let group_codecs: Vec<CompiledCodec> = group_indices
        .iter()
        .map(|&idx| all_codecs[idx].clone())
        .collect();
    let group_paths: Vec<String> = group_indices
        .iter()
        .map(|&idx| all_paths[idx].clone())
        .collect();

    // Charge approximate extra shebang length difference (interleave-decode vs decode) in SFX mode
    let sfx_meta_overhead_bits = if self_extract { 16.0 * 8.0 } else { 0.0 };

    let opt_cfg = OptimizerConfig {
        max_k,
        framing: Framing::EosDelimited,
        context_policy,
        lz77: if use_lz77 {
            Some(Lz77Config::default())
        } else {
            None
        },
        multi_codec_meta_overhead_bits: sfx_meta_overhead_bits,
        pca_config: PcaConfig {
            preprocess: pca_preprocess,
            window_size: pca_window.max(1),
            max_components: 8,
            compute_scores: export_pca_scores,
        },
        evaluate_mixture,
        ..OptimizerConfig::default()
    };

    let res = InterleavedOptimizer::optimize_bytes(&group_codecs, &input, &opt_cfg)
        .map_err(|e| e.to_string())?;

    // Optional exports (summary JSONs & opt-in per-symbol DB)
    if let Some(ref p) = export_stats {
        fs::write(p, res.stats.to_json(Some(&group_paths)))
            .map_err(|e| format!("failed to write stats '{}': {}", p, e))?;
    }
    if let Some(ref p) = export_pca {
        fs::write(p, res.pca.to_json(Some(&group_paths)))
            .map_err(|e| format!("failed to write PCA '{}': {}", p, e))?;
    }
    if let Some(ref p) = export_db {
        let table = CostTable::from_bytes(&group_codecs, &input).map_err(|e| e.to_string())?;
        let sel_cols: Option<Vec<usize>> = if db_all_codecs {
            None
        } else {
            match &res.scheme {
                OptimizedScheme::Single { codec_index, .. } => Some(vec![*codec_index]),
                OptimizedScheme::Interleaved { codec_indices, .. } => Some(codec_indices.clone()),
            }
        };
        let global_segs = res.trace.as_ref().map(|tr| {
            let map_indices = match &res.scheme {
                OptimizedScheme::Interleaved { codec_indices, .. } => codec_indices.as_slice(),
                _ => &[],
            };
            tr.segments
                .iter()
                .map(|s| entropy_codec::InterleavedSegment {
                    codec_index: map_indices
                        .get(s.codec_index)
                        .copied()
                        .unwrap_or(s.codec_index),
                    symbol_start: s.symbol_start,
                    symbol_len: s.symbol_len,
                    payload_bits: s.payload_bits,
                    overhead_bits: s.overhead_bits,
                })
                .collect::<Vec<_>>()
        });
        match db_format {
            SymbolDbFormat::BinaryEcdb => {
                let bytes =
                    table.export_symbol_db_ecdb(sel_cols.as_deref(), global_segs.as_deref());
                fs::write(p, bytes).map_err(|e| format!("failed to write .ecdb '{}': {}", p, e))?;
            }
            SymbolDbFormat::Csv => {
                let txt = table.export_symbol_db_csv(
                    sel_cols.as_deref(),
                    global_segs.as_deref(),
                    db_window,
                );
                fs::write(p, txt).map_err(|e| format!("failed to write CSV '{}': {}", p, e))?;
            }
            SymbolDbFormat::Jsonl => {
                let txt = table.export_symbol_db_jsonl(
                    sel_cols.as_deref(),
                    global_segs.as_deref(),
                    db_window,
                );
                fs::write(p, txt).map_err(|e| format!("failed to write JSONL '{}': {}", p, e))?;
            }
        }
    }

    // Emit encoded output or auto-addressed SFX (with deduplicated sidecar .ecic if K >= 2)
    match &res.scheme {
        OptimizedScheme::Single { codec_index, codec } => {
            let encoded = codec.encode_bytes_eos(&input).map_err(|e| e.to_string())?;
            let formatted = output_format.encode(&encoded);
            eprintln!(
                "[auto-select] winner=single ({}) | {} B -> {} B ({:.2}x) | PCA eff_dim95={}",
                group_paths[*codec_index],
                input.len(),
                encoded.len(),
                if encoded.is_empty() {
                    0.0
                } else {
                    input.len() as f64 / encoded.len() as f64
                },
                res.pca.effective_dimensions(0.95),
            );
            if self_extract {
                let header = build_sfx_shebang(
                    interpreter.as_deref(),
                    use_env,
                    &group_paths[*codec_index],
                    None,
                    output_format,
                    None,
                );
                let mut out = Vec::with_capacity(header.len() + formatted.len());
                out.extend_from_slice(header.as_bytes());
                out.extend_from_slice(&formatted);
                write_output(output_path.as_deref(), &out)?;
                if let Some(p) = output_path.as_deref() {
                    mark_executable(p)?;
                }
            } else {
                write_output(output_path.as_deref(), &formatted)?;
            }
        }
        OptimizedScheme::Interleaved {
            codec_indices,
            codec,
        } => {
            let encoded = codec.encode_bytes_eos(&input).map_err(|e| e.to_string())?;
            let formatted = output_format.encode(&encoded);
            let target_sidecar_dir: PathBuf = if let Some(ref d) = sidecar_dir {
                PathBuf::from(d)
            } else if let Some(ref out_p) = output_path {
                Path::new(out_p)
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf()
            } else {
                PathBuf::from(".")
            };
            let (sidecar_path, dedup_hit) = write_dedup_sidecar_ecic(codec, &target_sidecar_dir)?;
            let chosen_labels: Vec<&str> = codec_indices
                .iter()
                .map(|&idx| group_paths[idx].as_str())
                .collect();
            eprintln!(
                "[auto-select] winner=interleaved(K={}, golomb_k={}, lz77={}) [{}] | {} B -> {} B (saved {} B vs best single) | sidecar={} ({}) | PCA eff_dim95={}",
                codec_indices.len(),
                codec.config().length_golomb_k,
                codec.config().lz77.is_some(),
                chosen_labels.join(", "),
                input.len(),
                encoded.len(),
                res.net_savings_bytes,
                sidecar_path.display(),
                if dedup_hit { "reused/dedup" } else { "created" },
                res.pca.effective_dimensions(0.95),
            );
            if self_extract {
                let header = build_interleave_sfx_shebang(
                    interpreter.as_deref(),
                    use_env,
                    &sidecar_path.to_string_lossy(),
                    output_format,
                    None,
                );
                let mut out = Vec::with_capacity(header.len() + formatted.len());
                out.extend_from_slice(header.as_bytes());
                out.extend_from_slice(&formatted);
                write_output(output_path.as_deref(), &out)?;
                if let Some(p) = output_path.as_deref() {
                    mark_executable(p)?;
                }
            } else {
                write_output(output_path.as_deref(), &formatted)?;
            }
        }
    }

    Ok(())
}

/// `ecdc bank-analyze`: evaluates a codec bank against an input file (or directly against
/// an `.ecar` archive, automatically loading its embedded `codecs/` and sampling `.sfx` entries),
/// printing compact per-codec statistics + PCA summary by default, with opt-in full DB / JSON exports.
pub fn cmd_bank_analyze(args: &[String]) -> Result<(), String> {
    let mut codec_dir: Option<String> = None;
    let mut codec_paths: Vec<String> = Vec::new();
    let mut input_path: Option<String> = None;
    let mut pca_preprocess = PcaPreprocess::RowCentered;
    let mut pca_window: usize = 1;
    let mut sample_bytes: usize = 256 * 1024;
    let mut json_out = false;
    let mut export_stats: Option<String> = None;
    let mut export_pca: Option<String> = None;
    let mut export_pca_scores = false;
    let mut export_db: Option<String> = None;
    let mut db_format = SymbolDbFormat::BinaryEcdb;
    let mut db_window: usize = 1;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec-dir" => {
                i += 1;
                codec_dir = Some(args.get(i).ok_or("missing value for --codec-dir")?.clone());
            }
            "--codecs" => {
                i += 1;
                let list = args.get(i).ok_or("missing value for --codecs")?;
                for part in list.split(',') {
                    let t = part.trim();
                    if !t.is_empty() {
                        codec_paths.push(t.to_string());
                    }
                }
            }
            "--pca-preprocess" => {
                i += 1;
                pca_preprocess =
                    parse_pca_preprocess(args.get(i).ok_or("missing value for --pca-preprocess")?)?;
            }
            "--pca-window" => {
                i += 1;
                pca_window = args
                    .get(i)
                    .ok_or("missing value for --pca-window")?
                    .parse()
                    .map_err(|_| "invalid --pca-window")?;
            }
            "--sample-bytes" => {
                i += 1;
                sample_bytes = args
                    .get(i)
                    .ok_or("missing value for --sample-bytes")?
                    .parse()
                    .map_err(|_| "invalid --sample-bytes")?;
            }
            "--json" => json_out = true,
            "--export-stats" => {
                i += 1;
                export_stats = Some(
                    args.get(i)
                        .ok_or("missing value for --export-stats")?
                        .clone(),
                );
            }
            "--export-pca" => {
                i += 1;
                export_pca = Some(args.get(i).ok_or("missing value for --export-pca")?.clone());
            }
            "--export-pca-scores" => export_pca_scores = true,
            "--export-db" => {
                i += 1;
                export_db = Some(args.get(i).ok_or("missing value for --export-db")?.clone());
            }
            "--db-format" => {
                i += 1;
                db_format = parse_db_format(args.get(i).ok_or("missing value for --db-format")?)?;
            }
            "--db-window" => {
                i += 1;
                db_window = args
                    .get(i)
                    .ok_or("missing value for --db-window")?
                    .parse()
                    .map_err(|_| "invalid --db-window")?;
            }
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            p => input_path = Some(p.to_string()),
        }
        i += 1;
    }

    let is_ecar_input = input_path
        .as_deref()
        .map(|p| is_ecar_file(Path::new(p)))
        .unwrap_or(false);

    let (all_paths, all_codecs, input) = if is_ecar_input {
        let ecar_p = input_path.as_deref().unwrap();
        let (ecar_paths, ecar_codecs, sampled_plain) =
            sample_ecar_for_bank_analysis(Path::new(ecar_p), sample_bytes)?;
        if codec_dir.is_some() || !codec_paths.is_empty() {
            let (cp, cc) = load_candidate_bank(codec_dir.as_deref(), &codec_paths)?;
            (cp, cc, sampled_plain)
        } else {
            (ecar_paths, ecar_codecs, sampled_plain)
        }
    } else {
        let (all_paths, all_codecs) = load_candidate_bank(codec_dir.as_deref(), &codec_paths)?;
        let input = read_input_with_mode(input_path.as_deref(), InputExecMode::AutoSfx)?;
        (all_paths, all_codecs, input)
    };

    let groups = group_compatible_codecs(&all_codecs);
    let byte_group = groups
        .into_iter()
        .find(|(a, _)| *a == AlphabetKind::Bytes)
        .ok_or("no AlphabetKind::Bytes codecs found in candidate pool")?;
    let group_codecs: Vec<CompiledCodec> = byte_group
        .1
        .iter()
        .map(|&idx| all_codecs[idx].clone())
        .collect();
    let group_paths: Vec<String> = byte_group
        .1
        .iter()
        .map(|&idx| all_paths[idx].clone())
        .collect();

    let table = CostTable::from_bytes(&group_codecs, &input).map_err(|e| e.to_string())?;
    let stats = table.compute_stats(None);
    let pca = table.run_pca(&PcaConfig {
        preprocess: pca_preprocess,
        window_size: pca_window.max(1),
        max_components: 8,
        compute_scores: export_pca_scores,
    });

    if let Some(ref p) = export_stats {
        fs::write(p, stats.to_json(Some(&group_paths)))
            .map_err(|e| format!("failed to write stats '{}': {}", p, e))?;
    }
    if let Some(ref p) = export_pca {
        fs::write(p, pca.to_json(Some(&group_paths)))
            .map_err(|e| format!("failed to write PCA '{}': {}", p, e))?;
    }
    if let Some(ref p) = export_db {
        match db_format {
            SymbolDbFormat::BinaryEcdb => {
                let bytes = table.export_symbol_db_ecdb(None, None);
                fs::write(p, bytes).map_err(|e| format!("failed to write .ecdb '{}': {}", p, e))?;
            }
            SymbolDbFormat::Csv => {
                let txt = table.export_symbol_db_csv(None, None, db_window);
                fs::write(p, txt).map_err(|e| format!("failed to write CSV '{}': {}", p, e))?;
            }
            SymbolDbFormat::Jsonl => {
                let txt = table.export_symbol_db_jsonl(None, None, db_window);
                fs::write(p, txt).map_err(|e| format!("failed to write JSONL '{}': {}", p, e))?;
            }
        }
    }

    if json_out {
        println!(
            "{{\n  \"stats\": {},\n  \"pca\": {}\n}}",
            stats.to_json(Some(&group_paths)).trim(),
            pca.to_json(Some(&group_paths)).trim()
        );
    } else {
        println!(
            "Bank Analysis Summary ({} codecs, {} bytes, oracle={:.1} bits / {:.3} bpb)",
            group_codecs.len(),
            input.len(),
            stats.oracle_total_bits,
            if input.is_empty() {
                0.0
            } else {
                stats.oracle_total_bits / input.len() as f64
            }
        );
        let mut ranked = stats.codecs.clone();
        ranked.sort_by(|a, b| a.total_bits.total_cmp(&b.total_bits));
        println!(
            "{:<5} {:<40} {:>10} {:>7} {:>8} {:>10}",
            "Idx", "Codec", "Bits", "BPB", "Win%", "UniqueBits"
        );
        for c in ranked.iter().take(20) {
            let label = &group_paths[c.codec_index];
            let short = if label.len() > 40 {
                &label[label.len() - 40..]
            } else {
                label.as_str()
            };
            println!(
                "{:<5} {:<40} {:>10.1} {:>7.3} {:>7.1}% {:>10.1}",
                c.codec_index,
                short,
                c.total_bits,
                c.bits_per_byte,
                c.oracle_share * 100.0,
                c.unique_win_bits,
            );
        }
        println!(
            "\nPCA ({}, window={}, eff_dim_95={}):",
            pca.preprocess.as_str(),
            pca.window_size,
            pca.effective_dimensions(0.95)
        );
        for (i, (&ev, &cum)) in pca
            .explained_variance_ratio
            .iter()
            .zip(pca.cumulative_variance.iter())
            .take(6)
            .enumerate()
        {
            println!(
                "  PC{}: {:>6.2}% (cumulative {:>6.2}%)",
                i + 1,
                ev * 100.0,
                cum * 100.0
            );
        }
    }
    Ok(())
}

/// `ecdc interleave-train`: Phase 5 symbol-level masked EM successor codec training.
pub fn cmd_interleave_train(args: &[String]) -> Result<(), String> {
    let mut codec_paths: Vec<String> = Vec::new();
    let mut train_paths: Vec<String> = Vec::new();
    let mut val_paths: Vec<String> = Vec::new();
    let mut output_bundle: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut mode = EmMode::Hard;
    let mut max_iterations: usize = 8;
    let mut order: usize = 2;
    let mut max_states: usize = 512;
    let mut strategy = CodeStrategy::Range;
    let mut context_policy = InterleaveContextPolicy::Lockstep;
    let mut use_lz77 = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codecs" => {
                i += 1;
                let list = args.get(i).ok_or("missing value for --codecs")?;
                for part in list.split(',') {
                    let t = part.trim();
                    if !t.is_empty() {
                        codec_paths.push(t.to_string());
                    }
                }
            }
            "--train" => {
                i += 1;
                train_paths.push(args.get(i).ok_or("missing value for --train")?.clone());
            }
            "--val" => {
                i += 1;
                val_paths.push(args.get(i).ok_or("missing value for --val")?.clone());
            }
            "-o" | "--output" => {
                i += 1;
                output_bundle = Some(args.get(i).ok_or("missing value for -o")?.clone());
            }
            "--out-dir" => {
                i += 1;
                out_dir = Some(args.get(i).ok_or("missing value for --out-dir")?.clone());
            }
            "--mode" => {
                i += 1;
                mode = match args.get(i).ok_or("missing value for --mode")?.as_str() {
                    "hard" => EmMode::Hard,
                    "soft" => EmMode::Soft {
                        temperature: entropy_codec::DEFAULT_TEMPERATURE,
                        decay: entropy_codec::DEFAULT_DECAY,
                    },
                    other => {
                        return Err(format!(
                            "invalid --mode '{}' (expected hard or soft)",
                            other
                        ))
                    }
                };
            }
            "--iters" => {
                i += 1;
                max_iterations = args
                    .get(i)
                    .ok_or("missing value for --iters")?
                    .parse()
                    .map_err(|_| "invalid --iters")?;
            }
            "--order" => {
                i += 1;
                order = args
                    .get(i)
                    .ok_or("missing value for --order")?
                    .parse()
                    .map_err(|_| "invalid --order")?;
            }
            "--max-states" => {
                i += 1;
                max_states = args
                    .get(i)
                    .ok_or("missing value for --max-states")?
                    .parse()
                    .map_err(|_| "invalid --max-states")?;
            }
            "--strategy" => {
                i += 1;
                strategy = parse_strategy(args.get(i).ok_or("missing value for --strategy")?)?;
            }
            "--context" => {
                i += 1;
                context_policy =
                    parse_context_policy(args.get(i).ok_or("missing value for --context")?)?;
            }
            "--lz77" => use_lz77 = true,
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            p => train_paths.push(p.to_string()),
        }
        i += 1;
    }

    if codec_paths.len() < 2 {
        return Err("interleave-train requires --codecs <a.ecdc,b.ecdc,...> (at least 2)".into());
    }
    if train_paths.is_empty() {
        return Err("interleave-train requires at least one --train <file>".into());
    }

    let mut seeds = Vec::with_capacity(codec_paths.len());
    for p in &codec_paths {
        seeds.push(load_codec_file(p)?);
    }

    let mut train_bufs = Vec::with_capacity(train_paths.len());
    for p in &train_paths {
        train_bufs.push(fs::read(p).map_err(|e| format!("failed to read '{}': {}", p, e))?);
    }
    let mut val_bufs = Vec::with_capacity(val_paths.len());
    for p in &val_paths {
        val_bufs.push(fs::read(p).map_err(|e| format!("failed to read '{}': {}", p, e))?);
    }

    let train_slices: Vec<&[u8]> = train_bufs.iter().map(|b| b.as_slice()).collect();
    let val_slices: Vec<&[u8]> = val_bufs.iter().map(|b| b.as_slice()).collect();

    let mut mk_cfg = MarkovConfig::bytes(order);
    mk_cfg.max_states = max_states;
    let codec_cfg = CodecConfig::huffman()
        .with_strategy(strategy)
        .with_framing(Framing::EosDelimited);

    let cfg = EmTrainConfig {
        mode,
        max_iterations,
        context_policy,
        framing: Framing::EosDelimited,
        lz77: if use_lz77 {
            Some(Lz77Config::default())
        } else {
            None
        },
        markov_config: mk_cfg,
        codec_config: codec_cfg,
        ..EmTrainConfig::default()
    };

    let res = train_successor_codecs_bytes(&seeds, &train_slices, &val_slices, &cfg)
        .map_err(|e| e.to_string())?;

    eprintln!(
        "[interleave-train] mode={:?} | initial_val={} B -> best_val={} B (saved {} B) across {} iters",
        mode,
        res.initial_val_bytes,
        res.best_val_bytes,
        res.initial_val_bytes as isize - res.best_val_bytes as isize,
        res.history.len()
    );
    for h in &res.history {
        eprintln!(
            "  iter {}: K={} train={} B val={} B switches={} counts={:?}",
            h.iteration,
            h.num_codecs,
            h.train_bytes,
            h.val_bytes,
            h.switches,
            h.codec_symbol_counts
        );
    }

    if let Some(ref dir) = out_dir {
        fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create out-dir '{}': {}", dir, e))?;
        for (idx, c) in res.codecs.iter().enumerate() {
            let path = Path::new(dir).join(format!("successor-{}.ecdc", idx));
            fs::write(&path, c.to_bytes())
                .map_err(|e| format!("failed to write '{}': {}", path.display(), e))?;
        }
    }
    if let Some(ref out_p) = output_bundle {
        if let Some(ref ic) = res.interleaved {
            fs::write(out_p, ic.to_bytes())
                .map_err(|e| format!("failed to write '{}': {}", out_p, e))?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Direct `.ecar` Archive Sampling for `ecdc bank-analyze <archive.ecar>`
// ---------------------------------------------------------------------------

fn is_ecar_file(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && magic == ECAR_MAGIC
}

fn read_ecar_varint<R: Read>(r: &mut R) -> Result<Option<u64>, String> {
    let mut buf = [0u8; 10];
    let mut len = 0usize;
    loop {
        let mut b = [0u8; 1];
        match r.read(&mut b) {
            Ok(0) => {
                if len == 0 {
                    return Ok(None);
                }
                return Err("unexpected EOF while reading ECAR varint".into());
            }
            Ok(_) => {
                if len >= 10 {
                    return Err("ECAR varint overflow".into());
                }
                buf[len] = b[0];
                len += 1;
                if (b[0] & 0x80) == 0 {
                    let (val, _) = decode_varint(&buf[..len]).map_err(|e| e.to_string())?;
                    return Ok(Some(val));
                }
            }
            Err(e) => return Err(format!("I/O error reading ECAR varint: {e}")),
        }
    }
}

fn parse_ecar_alias_wrapper(raw: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(raw).ok()?;
    if !text.starts_with("#!/bin/sh") {
        return None;
    }
    for tok in text.split_whitespace() {
        let clean = tok.trim_matches('"').trim_matches('\'');
        if clean.ends_with(".ecdc") || clean.ends_with(".ecic") {
            let fname = clean.rsplit('/').next()?;
            return fname
                .strip_suffix(".ecdc")
                .or_else(|| fname.strip_suffix(".ecic"))
                .map(|s| s.to_string());
        }
    }
    None
}

fn parse_ecar_sfx_codec<'a>(
    raw: &'a [u8],
    alias_to_codec: &BTreeMap<String, String>,
) -> Option<(String, &'a [u8])> {
    if raw.len() < 3 || raw[0] != b'#' || raw[1] != b'!' {
        return None;
    }
    let nl = raw.iter().take(4096).position(|&b| b == b'\n')?;
    let line = std::str::from_utf8(&raw[2..nl])
        .ok()?
        .trim_end_matches('\r')
        .trim();
    let payload = &raw[nl + 1..];
    if !line.contains(' ') {
        let alias = line.rsplit('/').next()?;
        return alias_to_codec.get(alias).map(|cid| (cid.clone(), payload));
    }
    let tokens: Vec<&str> = line.split_whitespace().collect();
    for (idx, &tok) in tokens.iter().enumerate() {
        if (tok == "--codec" || tok == "-c") && idx + 1 < tokens.len() {
            let p = tokens[idx + 1].trim_matches('"').trim_matches('\'');
            let fname = p.rsplit('/').next()?;
            let cid = fname
                .strip_suffix(".ecdc")
                .or_else(|| fname.strip_suffix(".ecic"))?;
            return Some((cid.to_string(), payload));
        }
    }
    None
}

fn sample_ecar_for_bank_analysis(
    ecar_path: &Path,
    sample_bytes: usize,
) -> Result<(Vec<String>, Vec<CompiledCodec>, Vec<u8>), String> {
    let mut f = File::open(ecar_path)
        .map_err(|e| format!("failed to open '{}': {}", ecar_path.display(), e))?;
    let mut prefix = [0u8; ECAR_HEADER_PREFIX_LEN];
    f.read_exact(&mut prefix)
        .map_err(|e| format!("failed to read ECAR header: {e}"))?;
    let name_codec_len = u32::from_le_bytes([prefix[6], prefix[7], prefix[8], prefix[9]]) as usize;
    let mut hdr_buf = vec![0u8; ECAR_HEADER_PREFIX_LEN + name_codec_len];
    hdr_buf[..ECAR_HEADER_PREFIX_LEN].copy_from_slice(&prefix);
    f.read_exact(&mut hdr_buf[ECAR_HEADER_PREFIX_LEN..])
        .map_err(|e| format!("failed to read ECAR name codec: {e}"))?;
    let (hdr, _) = parse_archive_header(&hdr_buf).map_err(|e| e.to_string())?;

    let mut reader = BufReader::with_capacity(128 * 1024, f);
    let mut single_codecs: BTreeMap<String, CompiledCodec> = BTreeMap::new();
    let mut interleaved_codecs: BTreeMap<String, InterleavedCodec> = BTreeMap::new();
    let mut alias_to_codec: BTreeMap<String, String> = BTreeMap::new();
    let mut sampled_plain: Vec<u8> = Vec::with_capacity(sample_bytes.min(1024 * 1024));
    let mut sampled_articles: usize = 0;

    loop {
        let mut flag_b = [0u8; 1];
        match reader.read(&mut flag_b) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => return Err(format!("I/O error reading ECAR record: {e}")),
        }
        let enc_name_len =
            read_ecar_varint(&mut reader)?.ok_or("unexpected EOF reading enc_name_len")? as usize;
        let mut enc_name = vec![0u8; enc_name_len];
        reader
            .read_exact(&mut enc_name)
            .map_err(|e| format!("failed to read enc_name: {e}"))?;
        let name_bytes = hdr
            .name_codec
            .decode_bytes_eos(&enc_name)
            .map_err(|e| format!("failed to decode filename: {e}"))?;
        let name =
            String::from_utf8(name_bytes).map_err(|_| "archive filename is not valid UTF-8")?;

        let data_len =
            read_ecar_varint(&mut reader)?.ok_or("unexpected EOF reading data_len")? as usize;

        if let Some(rest) = name.strip_prefix("codecs/") {
            let mut raw = vec![0u8; data_len];
            reader
                .read_exact(&mut raw)
                .map_err(|e| format!("failed to read codec '{}': {e}", name))?;
            if let Some(cid) = rest.strip_suffix(".ecdc") {
                if let Ok(c) = CompiledCodec::from_bytes(&raw) {
                    single_codecs.insert(cid.to_string(), c);
                }
            } else if let Some(cid) = rest.strip_suffix(".ecic") {
                if let Ok(ic) = InterleavedCodec::from_bytes(&raw) {
                    interleaved_codecs.insert(cid.to_string(), ic);
                }
            }
        } else if !name.contains('/') && data_len <= 512 && name.chars().all(|c| c.is_ascii_digit())
        {
            let mut raw = vec![0u8; data_len];
            reader
                .read_exact(&mut raw)
                .map_err(|e| format!("failed to read alias '{}': {e}", name))?;
            if let Some(cid) = parse_ecar_alias_wrapper(&raw) {
                alias_to_codec.insert(name, cid);
            }
        } else if name.ends_with(".sfx") && sampled_plain.len() < sample_bytes {
            let mut raw = vec![0u8; data_len];
            reader
                .read_exact(&mut raw)
                .map_err(|e| format!("failed to read sfx '{}': {e}", name))?;
            if let Some((cid, payload)) = parse_ecar_sfx_codec(&raw, &alias_to_codec) {
                let decoded = if let Some(c) = single_codecs.get(&cid) {
                    c.decode_bytes_eos(payload).ok()
                } else if let Some(ic) = interleaved_codecs.get(&cid) {
                    ic.decode_bytes_eos(payload).ok()
                } else {
                    None
                };
                if let Some(plain) = decoded {
                    let take = (sample_bytes - sampled_plain.len()).min(plain.len());
                    sampled_plain.extend_from_slice(&plain[..take]);
                    sampled_articles += 1;
                }
            }
            if sampled_plain.len() >= sample_bytes && !single_codecs.is_empty() {
                break;
            }
        } else {
            reader
                .seek(SeekFrom::Current(data_len as i64))
                .map_err(|e| format!("failed to seek past '{}': {e}", name))?;
        }
    }

    if single_codecs.is_empty() {
        return Err(format!(
            "no embedded codecs/*.ecdc found in '{}'",
            ecar_path.display()
        ));
    }
    if sampled_plain.is_empty() {
        return Err(format!(
            "no decodable .sfx entries found in '{}'",
            ecar_path.display()
        ));
    }

    eprintln!(
        "[ecar bank-analyze] loaded {} codecs from {}, sampled {} .sfx entries ({} bytes)",
        single_codecs.len(),
        ecar_path.display(),
        sampled_articles,
        sampled_plain.len()
    );
    let paths: Vec<String> = single_codecs.keys().cloned().collect();
    let codecs: Vec<CompiledCodec> = single_codecs.into_values().collect();
    Ok((paths, codecs, sampled_plain))
}
