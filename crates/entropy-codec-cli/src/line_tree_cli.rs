//! CLI commands and HTTP Range-capable viewer server for `ecdc line-tree`.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use entropy_codec::line_tree::{
    build_line_tree_interruptible, build_multi_index_file, fingerprint_file, load_index_file,
    serialize_tree_json, write_bpb_embeddings_streaming, DigitNormalizedLineSource,
    EmRefinementMode, EmbeddingFormat, EmbeddingMatrix, ExpansionOrder, FileLineSource,
    IndexedFileReader, LineTreeConfig, LineTreeMap, MultiFileIndexedReader, MultiFileLineSource,
    SeedStrategy, SourceFileEntry, SplitCriterion, WordExtractor, INLINE_ASSIGNMENT_LIMIT,
};
use entropy_codec::{CompiledCodec, SmoothingStrategy};

#[cfg(unix)]
mod sig {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;

    static STOP: AtomicBool = AtomicBool::new(false);
    static COUNT: AtomicUsize = AtomicUsize::new(0);

    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
        fn _exit(status: i32) -> !;
        fn write(fd: i32, buf: *const u8, count: usize) -> isize;
    }

    extern "C" fn handle_signal(_sig: i32) {
        let prev = COUNT.fetch_add(1, Ordering::SeqCst);
        if prev == 0 {
            STOP.store(true, Ordering::SeqCst);
            let msg = b"\n[line-tree] Interrupt received: finishing current node and saving partial tree... (Ctrl+C again to force quit)\n";
            unsafe {
                let _ = write(2, msg.as_ptr(), msg.len());
            }
        } else {
            unsafe { _exit(130) };
        }
    }

    pub fn install() {
        STOP.store(false, Ordering::SeqCst);
        COUNT.store(0, Ordering::SeqCst);
        unsafe {
            signal(SIGINT, handle_signal);
            signal(SIGTERM, handle_signal);
        }
    }

    pub fn is_interrupted() -> bool {
        STOP.load(Ordering::SeqCst)
    }
}

#[cfg(not(unix))]
mod sig {
    pub fn install() {}
    pub fn is_interrupted() -> bool {
        false
    }
}

pub fn cmd_line_tree(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        usage();
        return Ok(());
    }
    match args[0].as_str() {
        "index" => cmd_index(&args[1..]),
        "build" => cmd_build(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "extract" => cmd_extract(&args[1..]),
        "export" => cmd_export(&args[1..]),
        "slice" => cmd_slice(&args[1..]),
        "embed" => cmd_embed(&args[1..]),
        "probe" => cmd_probe(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        other => Err(format!(
            "unknown `line-tree` subcommand '{}'. Run `ecdc line-tree --help`.",
            other
        )),
    }
}

fn usage() {
    eprintln!(
        "\
ecdc line-tree — Recursive entropy-codec clustering for JSONL & line-oriented data

USAGE:
  ecdc line-tree index <input|dir>... [-o <out.ltidx>] [--ext <ext>] [--u32-offsets]
  ecdc line-tree build <input|dir>... [OPTIONS]
  ecdc line-tree inspect <tree.ltree.json> [--depth <D>]
  ecdc line-tree extract <input|dir>... --index <in.ltidx> --tree <tree.ltree.json> [--map <in.ltmap>] [--ext <ext>] --node <id> [-o <out>]
  ecdc line-tree export <input|dir>... --index <in.ltidx> --tree <tree.ltree.json> [--map <in.ltmap>] [--ext <ext>] -o <export_dir> [--name <title>] [--description <text>] [--leaf-ext <jsonl|txt>] [--max-leaf-lines <N>] [--embeddings <file.ltemb>...] [--models-dir <dir>] [--copy-ui]
  ecdc line-tree slice --tree <tree.ltree.json> --models-dir <dir> --out-dir <collections_dir>
  ecdc line-tree embed <input|dir>... --index <in.ltidx> (--codec-dir <dir> | --tree <tree.ltree.json> --models-dir <dir>) -o <out.ltemb|.npy|.csv> [--ext <ext>] [--normalize-digits] [--embed-max-line-bytes <B>] [--threads <T>]
  ecdc line-tree probe --tree <tree.ltree.json> [--map <in.ltmap>] --embeddings <basis.ltemb> [--preprocess row-centered|zscore|raw] [--folds <K>] [--max-samples <N>] [-v]
  ecdc line-tree serve --dir <dataset_dir> [--source-dir <raw_data_dir>] [--host 127.0.0.1] [--port 7879]

BUILD OPTIONS:
  --ext <ext>                     When an input is a directory, include only *.<ext> files (e.g. jsonl)
  --index <path>                  Path to .ltidx index (auto-built if missing)
  -o, --out <path>                Output .ltree.json path (default: <input>.ltree.json)
  --map-out <path>                Output .ltmap path (default: <out_stem>.ltmap when N > 250k or flag given)
  --inline-assignments            Force inline leaf_order inside .ltree.json
  --models-dir <dir>              Save all compiled per-node .ecdc codecs into <dir>
  --collections-dir <dir>         Symlink basis collections (leaves/, above-leaf-N/, depth-N/, frontier-depth-N/) from --models-dir into <dir>
  --leaf-models-dir <dir>         Save only leaf .ecdc codecs + leaf_codecs.json manifest into <dir>
  --embeddings-out <path>         Compute N x L per-line x per-leaf-codec bpb matrix (.ltemb, .npy, or .csv)
  --embeddings-format <fmt>       Override embedding format: ltemb | npy | csv (default: auto by extension)
  --embed-max-line-bytes <B>      Max bytes per line when scoring embeddings (default: 4096; 0 = uncapped)
  --branching <K>                 Seed/child branching factor (default: 2)
  --seed-strategy <mode>          exemplar-outlier | words (default: exemplar-outlier)
  --seed-tail-fraction <F>        Exemplar/outlier tail fraction by total bytes (default: 0.10 = 10% lowest vs 10% highest bpb data)
  --extractor <spec>              ascii-word | unicode-word | jsonl | delim:<chars> | shingle:<n>
  --sig-bits <64|128|256>         Binary signature width (default: 64)
  --seed-sample-size <N>          Max randomly sampled lines for seed clustering (default: 512)
  --seed-max-line-bytes <B>       Max bytes per line during seed clustering (default: 1024)
  --em-sample-size <N>            Max randomly sampled lines for EM refinement (default: 4096)
  --order <k>                     PPM Markov order (default: 3)
  --max-states <S>                Max Markov states per codec (default: 1024)
  --smoothing <mode>              witten-bell | escape-backoff | laplace (default: witten-bell)
  --em-mode <hard|soft>           EM refinement mode (default: hard)
  --temperature <T>               Soft EM temperature (default: 1.0)
  --em-iters <N>                  Max EM iterations per node (default: 8)
  --em-retries <N>                Over-cluster (K=3..5, random pair) retries on EM collapse (default: 3)
  --no-prior                      Disable -log2(pi_k) cluster prior in E-step
  --criterion <mode>              mdl | data-bits | heldout (default: mdl)
  --model-weight <W>              MDL dictionary-size weight (default: 1.0)
  --min-gain-bits <B>             Min bit gain to accept split
  --min-rel-gain <R>              Min relative bit gain (default: 0.02 for mdl, 0.05 for data-bits)
  --min-bpb-gain <G>              Min bits-per-byte gain (data-bits/heldout)
  --val-fraction <F>              Validation fraction for heldout criterion (default: 0.15)
  --expansion <mode>              bfs | best-first | dfs (default: bfs)
  --max-depth <D>                 Max tree depth (default: 8; 16 when --target-nodes is set)
  --max-leaves <L>                Max leaf count (default: 256)
  --target-nodes <M>              Target total node count (best-first positive-gain splitting up to M nodes)
  --min-leaf-records <M>          Min records per leaf (default: 64)
  --min-leaf-bytes <B>            Min raw bytes per leaf (default: 8192)
  --min-parent-bpb <G>            Stop splitting nodes below this bpb (default: 0.25)
  --min-child-fraction <F>        Min child fraction of parent records (default: 0.01)
  --min-jsd-bpb <G>               Min symmetric cross-entropy separation in bpb (default: 0.05)
  --max-line-bytes <B>            Cap line bytes during training/extraction (default: 65536)
  --max-train-bytes <B>           Max bytes fed to MarkovTrainer per codec (default: 2097152 = 2 MiB)
  --normalize-digits              Fold ASCII digits ('0'-'9' -> '0') during clustering/training/embedding (raw lines untouched)
  --merge-threshold <bpb>         Bottom-up leaf consolidation threshold in symmetric cross-entropy bpb (default: 0 = off)
  --threads <T>                   Worker threads (default: available CPU parallelism)
  --seed <U64>                    Deterministic PRNG seed (default: 42)
  -v, --verbose                   Print per-node split diagnostics to stderr"
    );
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("missing value for {}", flag))
}

fn parse_extractor(spec: &str) -> Result<WordExtractor, String> {
    if spec == "ascii-word" {
        Ok(WordExtractor::ascii_default())
    } else if spec == "unicode-word" {
        Ok(WordExtractor::UnicodeWord {
            lowercase: false,
            min_len: 2,
            max_len: 64,
            drop_numeric: true,
        })
    } else if spec == "jsonl" {
        Ok(WordExtractor::jsonl_default())
    } else if let Some(chars) = spec.strip_prefix("delim:") {
        Ok(WordExtractor::Delimiter {
            delims: chars.as_bytes().to_vec(),
            max_len: 128,
        })
    } else if let Some(n_str) = spec.strip_prefix("shingle:") {
        let n: usize = n_str
            .parse()
            .map_err(|_| format!("invalid shingle size '{}'", n_str))?;
        Ok(WordExtractor::shingles(n))
    } else {
        Err(format!("unknown extractor '{}'", spec))
    }
}

fn is_generated_artifact(name: &str) -> bool {
    name.starts_with('.')
        || name.ends_with(".ltidx")
        || name.ends_with(".ltmap")
        || name.ends_with(".ltree.json")
        || name.ends_with(".ecdc")
}

/// Resolves one or more file/directory inputs into a sorted list of regular source files.
fn resolve_input_files(inputs: &[String], ext_filter: Option<&str>) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    let ext_clean = ext_filter.map(|e| e.trim_start_matches('.').to_ascii_lowercase());
    for raw in inputs {
        let p = PathBuf::from(raw);
        let meta = fs::metadata(&p)
            .map_err(|e| format!("failed to access input '{}': {}", raw, e))?;
        if meta.is_dir() {
            let mut dir_files = Vec::new();
            let rd = fs::read_dir(&p)
                .map_err(|e| format!("failed to read directory '{}': {}", raw, e))?;
            for ent in rd {
                let ent = ent.map_err(|e| format!("dir read error in '{}': {}", raw, e))?;
                let ft = ent.file_type().map_err(|e| e.to_string())?;
                if !ft.is_file() {
                    continue;
                }
                let name = ent.file_name().to_string_lossy().into_owned();
                if is_generated_artifact(&name) {
                    continue;
                }
                if let Some(ref ext) = ext_clean {
                    let fext = ent
                        .path()
                        .extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.to_ascii_lowercase())
                        .unwrap_or_default();
                    if fext != *ext {
                        continue;
                    }
                }
                dir_files.push(ent.path());
            }
            dir_files.sort();
            out.extend(dir_files);
        } else if meta.is_file() {
            out.push(p);
        }
    }
    if out.is_empty() {
        return Err("no matching input files found".to_string());
    }
    Ok(out)
}

fn default_stem_for_inputs(inputs: &[String]) -> String {
    let first = inputs[0].trim_end_matches('/');
    if inputs.len() == 1 {
        first.to_string()
    } else {
        Path::new(first)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.join("dataset").to_string_lossy().into_owned())
            .unwrap_or_else(|| String::from("dataset"))
    }
}

fn build_entries_for_existing_index(
    files: &[PathBuf],
    index: &entropy_codec::line_tree::LineIndex,
) -> Result<Vec<SourceFileEntry>, String> {
    let mut entries = Vec::with_capacity(files.len());
    let mut base_offset = 0u64;
    let mut line_cursor = 0usize;
    let total_lines = index.line_count();

    for path in files {
        let (size, fp) = fingerprint_file(path)
            .map_err(|e| format!("failed to fingerprint '{}': {}", path.display(), e))?;
        let line_start = line_cursor as u64;
        let end_offset = base_offset + size;
        while line_cursor < total_lines && index.offsets[line_cursor] < end_offset {
            line_cursor += 1;
        }
        let fname = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string_lossy().into_owned());
        entries.push(SourceFileEntry {
            filename: fname,
            file_size: size,
            offset_start: base_offset,
            line_start,
            line_count: (line_cursor as u64) - line_start,
            fingerprint: fp,
        });
        base_offset = end_offset;
    }
    Ok(entries)
}

fn cmd_index(args: &[String]) -> Result<(), String> {
    let mut inputs: Vec<String> = Vec::new();
    let mut out_path: Option<String> = None;
    let mut ext_filter: Option<String> = None;
    let mut u32_offsets = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => out_path = Some(next_arg(args, &mut i, "-o")?.to_string()),
            "--ext" => ext_filter = Some(next_arg(args, &mut i, "--ext")?.to_string()),
            "--u32-offsets" => u32_offsets = true,
            a if !a.starts_with('-') => inputs.push(a.to_string()),
            other => return Err(format!("unknown option '{}' for line-tree index", other)),
        }
        i += 1;
    }

    if inputs.is_empty() {
        return Err("missing <input|dir> argument(s)".to_string());
    }
    let files = resolve_input_files(&inputs, ext_filter.as_deref())?;
    let out = out_path.unwrap_or_else(|| format!("{}.ltidx", default_stem_for_inputs(&inputs)));

    let t0 = Instant::now();
    let (header, entries) =
        build_multi_index_file(&files, Path::new(&out), b'\n', u32_offsets)
            .map_err(|e| format!("failed to build index '{}': {}", out, e))?;
    let dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "Indexed {} lines across {} file(s) ({} bytes, fp={:016x}, stride={}B) -> {} in {:.2}s",
        header.line_count,
        entries.len(),
        header.source_file_size,
        header.source_fingerprint,
        header.offset_stride(),
        out,
        dt
    );
    Ok(())
}

fn cmd_build(args: &[String]) -> Result<(), String> {
    let mut inputs: Vec<String> = Vec::new();
    let mut ext_filter: Option<String> = None;
    let mut index_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut map_out: Option<String> = None;
    let mut force_inline = false;
    let mut models_dir: Option<PathBuf> = None;
    let mut collections_dir: Option<PathBuf> = None;
    let mut leaf_models_dir: Option<PathBuf> = None;
    let mut embeddings_out: Option<String> = None;
    let mut embeddings_fmt: Option<EmbeddingFormat> = None;
    let mut embed_max_line_bytes: usize = 4096;

    let mut cfg = LineTreeConfig::default();
    cfg.threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let mut crit_kind = String::from("mdl");
    let mut explicit_criterion = false;
    let mut explicit_max_depth = false;
    let mut explicit_min_jsd = false;
    let mut target_nodes: Option<usize> = None;
    let mut model_weight = 1.0f64;
    let mut min_gain_bits: Option<f64> = None;
    let mut min_rel_gain: Option<f64> = None;
    let mut min_bpb_gain: Option<f64> = None;
    let mut val_fraction = 0.15f64;
    let mut em_mode_str = String::from("hard");
    let mut temperature = 1.0f64;
    let mut seed_strategy_str = String::from("exemplar-outlier");
    let mut seed_tail_fraction = 0.10f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => ext_filter = Some(next_arg(args, &mut i, "--ext")?.to_string()),
            "--index" => index_path = Some(next_arg(args, &mut i, "--index")?.to_string()),
            "-o" | "--out" => out_path = Some(next_arg(args, &mut i, "-o")?.to_string()),
            "--map-out" => map_out = Some(next_arg(args, &mut i, "--map-out")?.to_string()),
            "--inline-assignments" => force_inline = true,
            "--models-dir" => {
                models_dir = Some(PathBuf::from(next_arg(args, &mut i, "--models-dir")?))
            }
            "--collections-dir" => {
                collections_dir = Some(PathBuf::from(next_arg(args, &mut i, "--collections-dir")?))
            }
            "--leaf-models-dir" => {
                leaf_models_dir = Some(PathBuf::from(next_arg(args, &mut i, "--leaf-models-dir")?))
            }
            "--embeddings-out" => {
                embeddings_out = Some(next_arg(args, &mut i, "--embeddings-out")?.to_string())
            }
            "--embeddings-format" => {
                embeddings_fmt = Some(match next_arg(args, &mut i, "--embeddings-format")? {
                    "ltemb" => EmbeddingFormat::Ltemb,
                    "npy" => EmbeddingFormat::Npy,
                    "csv" => EmbeddingFormat::Csv,
                    other => return Err(format!("unknown --embeddings-format '{}'", other)),
                });
            }
            "--embed-max-line-bytes" => {
                embed_max_line_bytes = next_arg(args, &mut i, "--embed-max-line-bytes")?
                    .parse()
                    .map_err(|_| "invalid --embed-max-line-bytes")?;
            }
            "--branching" => {
                cfg.branching_factor = next_arg(args, &mut i, "--branching")?
                    .parse()
                    .map_err(|_| "invalid --branching")?;
            }
            "--seed-strategy" => {
                seed_strategy_str = next_arg(args, &mut i, "--seed-strategy")?.to_string();
            }
            "--seed-tail-fraction" => {
                seed_tail_fraction = next_arg(args, &mut i, "--seed-tail-fraction")?
                    .parse()
                    .map_err(|_| "invalid --seed-tail-fraction")?;
            }
            "--extractor" => {
                cfg.extractor = parse_extractor(next_arg(args, &mut i, "--extractor")?)?;
            }
            "--sig-bits" => {
                cfg.signature_bits = next_arg(args, &mut i, "--sig-bits")?
                    .parse()
                    .map_err(|_| "invalid --sig-bits")?;
            }
            "--seed-sample-size" => {
                cfg.seed_sample_size = next_arg(args, &mut i, "--seed-sample-size")?
                    .parse()
                    .map_err(|_| "invalid --seed-sample-size")?;
            }
            "--seed-max-line-bytes" => {
                cfg.seed_max_line_bytes = next_arg(args, &mut i, "--seed-max-line-bytes")?
                    .parse()
                    .map_err(|_| "invalid --seed-max-line-bytes")?;
            }
            "--em-sample-size" => {
                cfg.em_sample_size = next_arg(args, &mut i, "--em-sample-size")?
                    .parse()
                    .map_err(|_| "invalid --em-sample-size")?;
            }
            "--order" => {
                cfg.ppm_order = next_arg(args, &mut i, "--order")?
                    .parse()
                    .map_err(|_| "invalid --order")?;
            }
            "--max-states" => {
                cfg.ppm_max_states = next_arg(args, &mut i, "--max-states")?
                    .parse()
                    .map_err(|_| "invalid --max-states")?;
            }
            "--smoothing" => {
                cfg.smoothing = match next_arg(args, &mut i, "--smoothing")? {
                    "witten-bell" => SmoothingStrategy::WittenBell,
                    "escape-backoff" => SmoothingStrategy::EscapeBackoff,
                    "laplace" => SmoothingStrategy::Laplace { alpha: 1 },
                    other => return Err(format!("unknown --smoothing '{}'", other)),
                };
            }
            "--em-mode" => em_mode_str = next_arg(args, &mut i, "--em-mode")?.to_string(),
            "--temperature" => {
                temperature = next_arg(args, &mut i, "--temperature")?
                    .parse()
                    .map_err(|_| "invalid --temperature")?;
            }
            "--em-iters" => {
                cfg.max_em_iters = next_arg(args, &mut i, "--em-iters")?
                    .parse()
                    .map_err(|_| "invalid --em-iters")?;
            }
            "--em-retries" => {
                cfg.em_retry_attempts = next_arg(args, &mut i, "--em-retries")?
                    .parse()
                    .map_err(|_| "invalid --em-retries")?;
            }
            "--no-prior" => cfg.use_cluster_prior = false,
            "--criterion" => {
                crit_kind = next_arg(args, &mut i, "--criterion")?.to_string();
                explicit_criterion = true;
            }
            "--model-weight" => {
                model_weight = next_arg(args, &mut i, "--model-weight")?
                    .parse()
                    .map_err(|_| "invalid --model-weight")?;
            }
            "--min-gain-bits" => {
                min_gain_bits = Some(
                    next_arg(args, &mut i, "--min-gain-bits")?
                        .parse()
                        .map_err(|_| "invalid --min-gain-bits")?,
                );
            }
            "--min-rel-gain" => {
                min_rel_gain = Some(
                    next_arg(args, &mut i, "--min-rel-gain")?
                        .parse()
                        .map_err(|_| "invalid --min-rel-gain")?,
                );
            }
            "--min-bpb-gain" => {
                min_bpb_gain = Some(
                    next_arg(args, &mut i, "--min-bpb-gain")?
                        .parse()
                        .map_err(|_| "invalid --min-bpb-gain")?,
                );
            }
            "--val-fraction" => {
                val_fraction = next_arg(args, &mut i, "--val-fraction")?
                    .parse()
                    .map_err(|_| "invalid --val-fraction")?;
            }
            "--expansion" => {
                cfg.expansion = match next_arg(args, &mut i, "--expansion")? {
                    "best-first" => ExpansionOrder::BestFirst,
                    "dfs" => ExpansionOrder::DepthFirst,
                    "bfs" => ExpansionOrder::BreadthFirst,
                    other => return Err(format!("unknown --expansion '{}'", other)),
                };
            }
            "--max-depth" => {
                cfg.max_depth = next_arg(args, &mut i, "--max-depth")?
                    .parse()
                    .map_err(|_| "invalid --max-depth")?;
                explicit_max_depth = true;
            }
            "--max-leaves" => {
                cfg.max_leaves = next_arg(args, &mut i, "--max-leaves")?
                    .parse()
                    .map_err(|_| "invalid --max-leaves")?;
            }
            "--target-nodes" => {
                target_nodes = Some(
                    next_arg(args, &mut i, "--target-nodes")?
                        .parse()
                        .map_err(|_| "invalid --target-nodes")?,
                );
            }
            "--min-leaf-records" => {
                cfg.min_leaf_records = next_arg(args, &mut i, "--min-leaf-records")?
                    .parse()
                    .map_err(|_| "invalid --min-leaf-records")?;
            }
            "--min-leaf-bytes" => {
                cfg.min_leaf_bytes = next_arg(args, &mut i, "--min-leaf-bytes")?
                    .parse()
                    .map_err(|_| "invalid --min-leaf-bytes")?;
            }
            "--min-parent-bpb" => {
                cfg.min_parent_bpb = next_arg(args, &mut i, "--min-parent-bpb")?
                    .parse()
                    .map_err(|_| "invalid --min-parent-bpb")?;
            }
            "--min-child-fraction" => {
                cfg.min_child_fraction = next_arg(args, &mut i, "--min-child-fraction")?
                    .parse()
                    .map_err(|_| "invalid --min-child-fraction")?;
            }
            "--min-jsd-bpb" => {
                cfg.min_jsd_bpb = next_arg(args, &mut i, "--min-jsd-bpb")?
                    .parse()
                    .map_err(|_| "invalid --min-jsd-bpb")?;
                explicit_min_jsd = true;
            }
            "--max-line-bytes" => {
                cfg.max_line_bytes = next_arg(args, &mut i, "--max-line-bytes")?
                    .parse()
                    .map_err(|_| "invalid --max-line-bytes")?;
            }
            "--max-train-bytes" => {
                cfg.max_train_bytes = next_arg(args, &mut i, "--max-train-bytes")?
                    .parse()
                    .map_err(|_| "invalid --max-train-bytes")?;
            }
            "--normalize-digits" => cfg.normalize_digits = true,
            "--merge-threshold" => {
                cfg.merge_threshold_bpb = next_arg(args, &mut i, "--merge-threshold")?
                    .parse()
                    .map_err(|_| "invalid --merge-threshold")?;
            }
            "-v" | "--verbose" => cfg.verbose = true,
            "--threads" => {
                cfg.threads = next_arg(args, &mut i, "--threads")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
            }
            "--seed" => {
                cfg.seed = next_arg(args, &mut i, "--seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            a if !a.starts_with('-') => inputs.push(a.to_string()),
            other => return Err(format!("unknown option '{}' for line-tree build", other)),
        }
        i += 1;
    }

    cfg.seed_strategy = match seed_strategy_str.as_str() {
        "exemplar-outlier" | "exemplars" | "tails" => SeedStrategy::ExemplarOutlier {
            tail_fraction: seed_tail_fraction,
        },
        "words" | "kmodes" => SeedStrategy::WordKModes,
        other => return Err(format!("unknown --seed-strategy '{}'", other)),
    };

    cfg.em_mode = match em_mode_str.as_str() {
        "hard" => EmRefinementMode::Hard,
        "soft" => EmRefinementMode::Soft { temperature },
        other => return Err(format!("unknown --em-mode '{}'", other)),
    };

    if let Some(m) = target_nodes {
        cfg.max_nodes = Some(m.max(1));
        cfg.max_leaves = cfg.max_leaves.max(m);
        if !explicit_max_depth {
            cfg.max_depth = cfg.max_depth.max(32);
        }
        if !explicit_min_jsd {
            cfg.min_jsd_bpb = 0.01;
        }
        if !explicit_criterion {
            crit_kind = String::from("target");
        }
    }

    cfg.criterion = match crit_kind.as_str() {
        "target" => SplitCriterion::DataBitsOnly {
            include_routing: true,
            min_gain_bits: min_gain_bits.unwrap_or(0.0),
            min_rel_gain: min_rel_gain.unwrap_or(0.0),
            min_bpb_gain: min_bpb_gain.unwrap_or(0.0),
        },
        "mdl" => SplitCriterion::MdlTwoPart {
            model_weight,
            min_gain_bits: min_gain_bits.unwrap_or(0.0),
            min_rel_gain: min_rel_gain.unwrap_or(0.02),
        },
        "data-bits" => SplitCriterion::DataBitsOnly {
            include_routing: true,
            min_gain_bits: min_gain_bits.unwrap_or(4096.0),
            min_rel_gain: min_rel_gain.unwrap_or(0.05),
            min_bpb_gain: min_bpb_gain.unwrap_or(0.10),
        },
        "heldout" => SplitCriterion::HeldOut {
            val_fraction,
            min_val_bpb_gain: min_bpb_gain.unwrap_or(0.05),
        },
        other => return Err(format!("unknown --criterion '{}'", other)),
    };

    if inputs.is_empty() {
        return Err("missing <input|dir> argument(s)".to_string());
    }
    let files = resolve_input_files(&inputs, ext_filter.as_deref())?;
    let default_stem = default_stem_for_inputs(&inputs);
    let idx_path = index_path.unwrap_or_else(|| format!("{}.ltidx", default_stem));
    let tree_out = out_path.unwrap_or_else(|| format!("{}.ltree.json", default_stem));

    let built_entries: Option<Vec<SourceFileEntry>> = if !Path::new(&idx_path).exists() {
        eprintln!(
            "Index '{}' not found; indexing {} file(s)...",
            idx_path,
            files.len()
        );
        let (_hdr, entries) = build_multi_index_file(&files, Path::new(&idx_path), b'\n', false)
            .map_err(|e| format!("failed to build index '{}': {}", idx_path, e))?;
        Some(entries)
    } else {
        None
    };

    let index = load_index_file(Path::new(&idx_path))
        .map_err(|e| format!("failed to load index '{}': {}", idx_path, e))?;

    let src_name = if files.len() == 1 {
        files[0]
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| inputs[0].clone())
    } else {
        Path::new(inputs[0].trim_end_matches('/'))
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| String::from("dataset"))
    };
    let idx_name = Path::new(&idx_path)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| idx_path.clone());

    sig::install();
    let t0 = Instant::now();
    enum ActiveSource {
        Single(FileLineSource),
        Multi(MultiFileLineSource),
    }
    let active_source = if files.len() == 1 {
        let source = FileLineSource::new(files[0].clone(), index)
            .map_err(|e| format!("failed to open '{}': {}", files[0].display(), e))?;
        ActiveSource::Single(source)
    } else {
        let entries = match built_entries {
            Some(e) => e,
            None => build_entries_for_existing_index(&files, &index)?,
        };
        let source = MultiFileLineSource::new(files.clone(), entries, index)
            .map_err(|e| format!("failed to open multi-file source: {}", e))?;
        ActiveSource::Multi(source)
    };

    let mut tree = match &active_source {
        ActiveSource::Single(s) => {
            build_line_tree_interruptible(s, &src_name, Some(idx_name), &cfg, sig::is_interrupted)
                .map_err(|e| format!("line-tree build failed: {}", e))?
        }
        ActiveSource::Multi(s) => {
            build_line_tree_interruptible(s, &src_name, Some(idx_name), &cfg, sig::is_interrupted)
                .map_err(|e| format!("line-tree build failed: {}", e))?
        }
    };
    if tree.interrupted {
        eprintln!(
            "[line-tree] Gracefully stopped early with {} nodes ({} leaves); writing outputs...",
            tree.nodes.len(),
            tree.leaf_count()
        );
    }

    // If --collections-dir is requested without --models-dir, default models_dir alongside it.
    if collections_dir.is_some() && models_dir.is_none() {
        let base = collections_dir
            .as_ref()
            .unwrap()
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        models_dir = Some(base.join("models"));
    }

    // Optionally save all per-node .ecdc codecs.
    if let Some(ref mdir) = models_dir {
        fs::create_dir_all(mdir)
            .map_err(|e| format!("failed to create models dir '{}': {}", mdir.display(), e))?;
        let dir_label = mdir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| String::from("models"));
        for (nid, codec) in tree.node_codecs.iter().enumerate() {
            let fname = format!("node-{}.ecdc", nid);
            let full = mdir.join(&fname);
            fs::write(&full, codec.to_bytes())
                .map_err(|e| format!("failed to write '{}': {}", full.display(), e))?;
            tree.nodes[nid].model_file = Some(format!("{}/{}", dir_label, fname));
        }
    }

    // Optionally build symlinked basis collections (leaves/, above-leaf-N/, depth-N/, frontier-depth-N/).
    if let (Some(ref cdir), Some(ref mdir)) = (&collections_dir, &models_dir) {
        let meta_nodes: Vec<ParsedNodeMeta> = tree
            .nodes
            .iter()
            .map(|n| ParsedNodeMeta {
                id: n.id,
                depth: n.depth,
                is_leaf: n.is_leaf,
                children: n.children.clone(),
                member_start: n.member_start,
                record_count: n.record_count,
                raw_bytes: n.raw_bytes,
                bpb: n.bpb,
                model_bytes: n.model_bytes,
                top_words: n.top_words.iter().map(|w| w.word.clone()).collect(),
            })
            .collect();
        let count = write_symlink_collections(&meta_nodes, mdir, cdir)?;
        eprintln!(
            "Created {} symlinked basis collection(s) -> {}",
            count,
            cdir.display()
        );
    }

    // Collect ordered leaf node IDs & codecs.
    let leaf_nodes: Vec<usize> = tree
        .nodes
        .iter()
        .filter(|n| n.is_leaf)
        .map(|n| n.id)
        .collect();

    // Optionally save all leaf .ecdc codecs + leaf_codecs.json manifest.
    if let Some(ref ldir) = leaf_models_dir {
        fs::create_dir_all(ldir)
            .map_err(|e| format!("failed to create leaf models dir '{}': {}", ldir.display(), e))?;
        let dir_label = ldir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| String::from("leaf-models"));
        let mut manifest = String::from("[\n");
        for (col, &nid) in leaf_nodes.iter().enumerate() {
            let fname = format!("node-{}.ecdc", nid);
            let full = ldir.join(&fname);
            fs::write(&full, tree.node_codecs[nid].to_bytes())
                .map_err(|e| format!("failed to write '{}': {}", full.display(), e))?;
            if tree.nodes[nid].model_file.is_none() {
                tree.nodes[nid].model_file = Some(format!("{}/{}", dir_label, fname));
            }
            let n = &tree.nodes[nid];
            let words_json: Vec<String> = n
                .top_words
                .iter()
                .take(6)
                .map(|w| format!("\"{}\"", w.word.replace('\\', "\\\\").replace('"', "\\\"")))
                .collect();
            manifest.push_str(&format!(
                "  {{\"col\": {}, \"node_id\": {}, \"model_file\": \"{}\", \"record_count\": {}, \"raw_bytes\": {}, \"bpb\": {:.6}, \"top_words\": [{}]}}",
                col,
                nid,
                fname,
                n.record_count,
                n.raw_bytes,
                n.bpb,
                words_json.join(", ")
            ));
            if col + 1 < leaf_nodes.len() {
                manifest.push(',');
            }
            manifest.push('\n');
        }
        manifest.push_str("]\n");
        fs::write(ldir.join("leaf_codecs.json"), manifest.as_bytes())
            .map_err(|e| format!("failed to write leaf_codecs.json: {}", e))?;
        eprintln!(
            "Saved {} leaf codecs + leaf_codecs.json -> {}",
            leaf_nodes.len(),
            ldir.display()
        );
    }

    // Optionally compute N x L per-line x per-leaf-codec BPB embedding matrix.
    if let Some(ref emb_path) = embeddings_out {
        let fmt = embeddings_fmt.unwrap_or_else(|| EmbeddingFormat::from_extension(emb_path));
        let leaf_ids_u32: Vec<u32> = leaf_nodes.iter().map(|&id| id as u32).collect();
        let leaf_codecs: Vec<CompiledCodec> = leaf_nodes
            .iter()
            .map(|&id| tree.node_codecs[id].clone())
            .collect();
        let te = Instant::now();
        let out_file = File::create(emb_path)
            .map_err(|e| format!("failed to create '{}': {}", emb_path, e))?;
        let mut writer = BufWriter::with_capacity(1024 * 1024, out_file);
        match &active_source {
            ActiveSource::Single(s) => {
                if cfg.normalize_digits {
                    let norm = DigitNormalizedLineSource(s);
                    write_bpb_embeddings_streaming(
                        &norm,
                        &leaf_ids_u32,
                        &leaf_codecs,
                        embed_max_line_bytes,
                        cfg.threads,
                        fmt,
                        &mut writer,
                    )
                } else {
                    write_bpb_embeddings_streaming(
                        s,
                        &leaf_ids_u32,
                        &leaf_codecs,
                        embed_max_line_bytes,
                        cfg.threads,
                        fmt,
                        &mut writer,
                    )
                }
            }
            ActiveSource::Multi(s) => {
                if cfg.normalize_digits {
                    let norm = DigitNormalizedLineSource(s);
                    write_bpb_embeddings_streaming(
                        &norm,
                        &leaf_ids_u32,
                        &leaf_codecs,
                        embed_max_line_bytes,
                        cfg.threads,
                        fmt,
                        &mut writer,
                    )
                } else {
                    write_bpb_embeddings_streaming(
                        s,
                        &leaf_ids_u32,
                        &leaf_codecs,
                        embed_max_line_bytes,
                        cfg.threads,
                        fmt,
                        &mut writer,
                    )
                }
            }
        }
        .map_err(|e| format!("failed to write embeddings '{}': {}", emb_path, e))?;
        eprintln!(
            "Computed {} x {} BPB embedding matrix ({}) in {:.2}s -> {}",
            tree.line_count,
            leaf_ids_u32.len(),
            fmt.label(),
            te.elapsed().as_secs_f64(),
            emb_path
        );
    }

    // Decide inline vs external .ltmap.
    let use_external_map =
        !force_inline && (map_out.is_some() || tree.line_count > INLINE_ASSIGNMENT_LIMIT);
    let external_map_ref: Option<String> = if use_external_map {
        let mpath = map_out.unwrap_or_else(|| {
            if let Some(stem) = tree_out.strip_suffix(".ltree.json") {
                format!("{}.ltmap", stem)
            } else {
                format!("{}.ltmap", tree_out)
            }
        });
        let map_bytes = LineTreeMap::encode(
            tree.source_fingerprint,
            &tree.leaf_order,
            Some(&tree.leaf_bpb),
        );
        fs::write(&mpath, &map_bytes)
            .map_err(|e| format!("failed to write '{}': {}", mpath, e))?;
        Some(
            Path::new(&mpath)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or(mpath),
        )
    } else {
        None
    };

    let json = serialize_tree_json(&tree, external_map_ref.as_deref());
    fs::write(&tree_out, json.as_bytes())
        .map_err(|e| format!("failed to write '{}': {}", tree_out, e))?;

    let dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "Built line-tree in {:.2}s: {} nodes ({} leaves, max depth {}), bpb {:.3} -> {:.3} ({:.2}x), model {} B -> {}",
        dt,
        tree.nodes.len(),
        tree.leaf_count(),
        tree.max_depth_reached(),
        tree.root_bpb(),
        tree.tree_leaf_bpb(),
        if tree.tree_leaf_bpb() > 0.0 {
            tree.root_bpb() / tree.tree_leaf_bpb()
        } else {
            1.0
        },
        tree.total_leaf_model_bytes(),
        tree_out
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency .ltree.json reader for `inspect` and `extract`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ParsedNodeMeta {
    id: usize,
    depth: usize,
    is_leaf: bool,
    children: Vec<usize>,
    member_start: usize,
    record_count: usize,
    raw_bytes: u64,
    bpb: f64,
    model_bytes: usize,
    top_words: Vec<String>,
}

#[derive(Debug)]
struct ParsedTreeMeta {
    line_count: usize,
    map_file: Option<String>,
    inline_leaf_order: Option<Vec<u32>>,
    nodes: Vec<ParsedNodeMeta>,
}

fn find_json_field<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{}\":", key);
    let pos = s.find(&needle)?;
    Some(s[pos + needle.len()..].trim_start())
}

fn parse_u64_prefix(s: &str) -> Option<u64> {
    let end = s
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(s.len());
    s[..end].parse().ok()
}

fn parse_f64_prefix(s: &str) -> Option<f64> {
    let end = s
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(s.len());
    s[..end].parse().ok()
}

fn parse_string_prefix(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'"') {
        return None;
    }
    let mut out = String::new();
    let mut i = 1;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            return Some(out);
        }
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                other => out.push(other as char),
            }
        } else {
            out.push(bytes[i] as char);
        }
        i += 1;
    }
    None
}

fn parse_u32_array_prefix(s: &str) -> Option<Vec<u32>> {
    if !s.starts_with('[') {
        return None;
    }
    let end = s.find(']')?;
    let inner = s[1..end].trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            out.push(t.parse().ok()?);
        }
    }
    Some(out)
}

fn parse_tree_meta(json: &str) -> Result<ParsedTreeMeta, String> {
    let line_count = find_json_field(json, "line_count")
        .and_then(parse_u64_prefix)
        .ok_or_else(|| "missing line_count in .ltree.json".to_string())?
        as usize;

    let assign_sec = find_json_field(json, "assignments").unwrap_or("");
    let map_file = find_json_field(assign_sec, "file").and_then(|v| {
        if v.starts_with("null") {
            None
        } else {
            parse_string_prefix(v)
        }
    });
    let inline_leaf_order = find_json_field(assign_sec, "inline_leaf_order").and_then(|v| {
        if v.starts_with("null") {
            None
        } else {
            parse_u32_array_prefix(v)
        }
    });

    let nodes_sec = find_json_field(json, "nodes")
        .ok_or_else(|| "missing nodes array in .ltree.json".to_string())?;
    let mut nodes = Vec::new();

    // Split on top-level node objects (`    {\n      "id":`).
    let mut cursor = nodes_sec;
    while let Some(pos) = cursor.find("\"id\":") {
        let rest = &cursor[pos..];
        let next_pos = rest[5..].find("\"id\":").map(|p| p + 5);
        let chunk = match next_pos {
            Some(np) => &rest[..np],
            None => rest,
        };

        let id = find_json_field(chunk, "id")
            .and_then(parse_u64_prefix)
            .unwrap_or(0) as usize;
        let depth = find_json_field(chunk, "depth")
            .and_then(parse_u64_prefix)
            .unwrap_or(0) as usize;
        let is_leaf = find_json_field(chunk, "is_leaf")
            .map(|v| v.starts_with("true"))
            .unwrap_or(true);
        let children = find_json_field(chunk, "children")
            .and_then(parse_u32_array_prefix)
            .unwrap_or_default()
            .into_iter()
            .map(|c| c as usize)
            .collect();
        let member_start = find_json_field(chunk, "member_start")
            .and_then(parse_u64_prefix)
            .unwrap_or(0) as usize;
        let record_count = find_json_field(chunk, "record_count")
            .and_then(parse_u64_prefix)
            .unwrap_or(0) as usize;
        let raw_bytes = find_json_field(chunk, "raw_bytes")
            .and_then(parse_u64_prefix)
            .unwrap_or(0);
        let bpb = find_json_field(chunk, "bpb")
            .and_then(parse_f64_prefix)
            .unwrap_or(0.0);
        let model_bytes = find_json_field(chunk, "model_bytes")
            .and_then(parse_u64_prefix)
            .unwrap_or(0) as usize;

        let mut top_words = Vec::new();
        if let Some(tw) = find_json_field(chunk, "top_words") {
            if let Some(end_bracket) = tw.find(']') {
                let mut wcur = &tw[..end_bracket];
                while let Some(wp) = wcur.find("\"word\":") {
                    let after = wcur[wp + 7..].trim_start();
                    if let Some(word) = parse_string_prefix(after) {
                        top_words.push(word);
                    }
                    wcur = &wcur[wp + 7..];
                }
            }
        }

        nodes.push(ParsedNodeMeta {
            id,
            depth,
            is_leaf,
            children,
            member_start,
            record_count,
            raw_bytes,
            bpb,
            model_bytes,
            top_words,
        });

        match next_pos {
            Some(np) => cursor = &rest[np..],
            None => break,
        }
    }

    Ok(ParsedTreeMeta {
        line_count,
        map_file,
        inline_leaf_order,
        nodes,
    })
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let mut tree_path: Option<String> = None;
    let mut max_depth: usize = usize::MAX;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--depth" => {
                max_depth = next_arg(args, &mut i, "--depth")?
                    .parse()
                    .map_err(|_| "invalid --depth")?;
            }
            a if !a.starts_with('-') && tree_path.is_none() => tree_path = Some(a.to_string()),
            other => return Err(format!("unknown option '{}' for line-tree inspect", other)),
        }
        i += 1;
    }

    let path = tree_path.ok_or_else(|| "missing <tree.ltree.json>".to_string())?;
    let json = fs::read_to_string(&path).map_err(|e| format!("failed to read '{}': {}", path, e))?;
    let meta = parse_tree_meta(&json)?;

    println!(
        "Line-Tree: {} ({} lines, {} nodes, {} leaves)",
        path,
        meta.line_count,
        meta.nodes.len(),
        meta.nodes.iter().filter(|n| n.is_leaf).count()
    );
    if !meta.nodes.is_empty() {
        print_node_tree(&meta, 0, "", true, max_depth);
    }
    Ok(())
}

fn print_node_tree(
    meta: &ParsedTreeMeta,
    node_id: usize,
    prefix: &str,
    is_last: bool,
    max_depth: usize,
) {
    let Some(node) = meta.nodes.iter().find(|n| n.id == node_id) else {
        return;
    };
    if node.depth > max_depth {
        return;
    }
    let branch = if node.depth == 0 {
        ""
    } else if is_last {
        "└── "
    } else {
        "├── "
    };
    let share = if meta.line_count > 0 {
        100.0 * (node.record_count as f64) / (meta.line_count as f64)
    } else {
        0.0
    };
    let kind = if node.is_leaf { "leaf" } else { "node" };
    let words: Vec<&str> = node.top_words.iter().take(4).map(|s| s.as_str()).collect();
    println!(
        "{}{}{}[{}] {} lines ({:.1}%) | {} B | {:.2} bpb | mdl {} B | words: [{}]",
        prefix,
        branch,
        kind,
        node.id,
        node.record_count,
        share,
        node.raw_bytes,
        node.bpb,
        node.model_bytes,
        words.join(", ")
    );
    let child_prefix = if node.depth == 0 {
        String::new()
    } else if is_last {
        format!("{}    ", prefix)
    } else {
        format!("{}│   ", prefix)
    };
    for (idx, &cid) in node.children.iter().enumerate() {
        let last = idx + 1 == node.children.len();
        print_node_tree(meta, cid, &child_prefix, last, max_depth);
    }
}

fn cmd_extract(args: &[String]) -> Result<(), String> {
    let mut inputs: Vec<String> = Vec::new();
    let mut ext_filter: Option<String> = None;
    let mut idx_path: Option<String> = None;
    let mut tree_path: Option<String> = None;
    let mut map_path: Option<String> = None;
    let mut node_id: Option<usize> = None;
    let mut out_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => ext_filter = Some(next_arg(args, &mut i, "--ext")?.to_string()),
            "--index" => idx_path = Some(next_arg(args, &mut i, "--index")?.to_string()),
            "--tree" => tree_path = Some(next_arg(args, &mut i, "--tree")?.to_string()),
            "--map" => map_path = Some(next_arg(args, &mut i, "--map")?.to_string()),
            "--node" => {
                node_id = Some(
                    next_arg(args, &mut i, "--node")?
                        .parse()
                        .map_err(|_| "invalid --node")?,
                );
            }
            "-o" | "--out" => out_path = Some(next_arg(args, &mut i, "-o")?.to_string()),
            a if !a.starts_with('-') => inputs.push(a.to_string()),
            other => return Err(format!("unknown option '{}' for line-tree extract", other)),
        }
        i += 1;
    }

    if inputs.is_empty() {
        return Err("missing <input|dir> argument(s)".to_string());
    }
    let files = resolve_input_files(&inputs, ext_filter.as_deref())?;
    let idx_file = idx_path.ok_or_else(|| "missing --index <in.ltidx>".to_string())?;
    let tree_file = tree_path.ok_or_else(|| "missing --tree <tree.ltree.json>".to_string())?;
    let target_id = node_id.ok_or_else(|| "missing --node <id>".to_string())?;

    let index = load_index_file(Path::new(&idx_file))
        .map_err(|e| format!("failed to load index '{}': {}", idx_file, e))?;
    let json = fs::read_to_string(&tree_file)
        .map_err(|e| format!("failed to read tree '{}': {}", tree_file, e))?;
    let meta = parse_tree_meta(&json)?;

    let node = meta
        .nodes
        .iter()
        .find(|n| n.id == target_id)
        .ok_or_else(|| format!("node {} not found in tree", target_id))?;

    let leaf_order: Vec<u32> = if let Some(inline) = meta.inline_leaf_order {
        inline
    } else {
        let resolved_map = if let Some(mp) = map_path {
            PathBuf::from(mp)
        } else if let Some(ref mf) = meta.map_file {
            Path::new(&tree_file)
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(mf)
        } else {
            return Err("tree has external assignments; pass --map <file.ltmap>".into());
        };
        let bytes = fs::read(&resolved_map)
            .map_err(|e| format!("failed to read map '{}': {}", resolved_map.display(), e))?;
        LineTreeMap::decode(&bytes)
            .map_err(|e| format!("invalid .ltmap: {}", e))?
            .leaf_order
    };

    let slice = leaf_order
        .get(node.member_start..node.member_start + node.record_count)
        .ok_or_else(|| "node member range out of bounds".to_string())?;

    let mut out_writer: Box<dyn Write> = match out_path {
        Some(ref p) => Box::new(BufWriter::new(
            File::create(p).map_err(|e| format!("failed to create '{}': {}", p, e))?,
        )),
        None => Box::new(BufWriter::new(io::stdout())),
    };

    let mut line_buf = Vec::new();
    if files.len() == 1 {
        let mut reader = IndexedFileReader::open(&files[0], index.header.delimiter, usize::MAX)
            .map_err(|e| format!("failed to open '{}': {}", files[0].display(), e))?;
        for &line_id in slice {
            reader
                .read_raw_line_into(&index, line_id as usize, &mut line_buf)
                .map_err(|e| format!("failed reading line {}: {}", line_id, e))?;
            out_writer
                .write_all(&line_buf)
                .map_err(|e| format!("write error: {}", e))?;
            if !line_buf.ends_with(&[index.header.delimiter]) {
                out_writer
                    .write_all(&[index.header.delimiter])
                    .map_err(|e| format!("write error: {}", e))?;
            }
        }
    } else {
        let entries = build_entries_for_existing_index(&files, &index)?;
        let mut reader =
            MultiFileIndexedReader::open(&files, &entries, index.header.delimiter, usize::MAX)
                .map_err(|e| format!("failed to open multi-file reader: {}", e))?;
        for &line_id in slice {
            reader
                .read_raw_line_into(&index, line_id as usize, &mut line_buf)
                .map_err(|e| format!("failed reading line {}: {}", line_id, e))?;
            out_writer
                .write_all(&line_buf)
                .map_err(|e| format!("write error: {}", e))?;
            if !line_buf.ends_with(&[index.header.delimiter]) {
                out_writer
                    .write_all(&[index.header.delimiter])
                    .map_err(|e| format!("write error: {}", e))?;
            }
        }
    }
    out_writer
        .flush()
        .map_err(|e| format!("flush error: {}", e))?;
    eprintln!(
        "Extracted {} lines for node {} (depth {}, {})",
        slice.len(),
        node.id,
        node.depth,
        if node.is_leaf { "leaf" } else { "subtree" }
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Static-site bundle export (`ecdc line-tree export`)
// ---------------------------------------------------------------------------

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn read_ltemb_num_codecs(path: &Path) -> Option<u32> {
    let mut f = File::open(path).ok()?;
    let mut hdr = [0u8; 32];
    f.read_exact(&mut hdr).ok()?;
    if &hdr[0..4] != b"LTEM" {
        return None;
    }
    Some(u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]))
}

fn cmd_export(args: &[String]) -> Result<(), String> {
    let mut inputs: Vec<String> = Vec::new();
    let mut ext_filter: Option<String> = None;
    let mut idx_path: Option<String> = None;
    let mut tree_path: Option<String> = None;
    let mut map_path: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut name: Option<String> = None;
    let mut description = String::new();
    let mut leaf_ext = String::from("jsonl");
    let mut max_leaf_lines: Option<usize> = None;
    let mut models_dir: Option<PathBuf> = None;
    let mut include_models = false;
    let mut embedding_paths: Vec<PathBuf> = Vec::new();
    let mut no_embeddings = false;
    let mut copy_ui = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => ext_filter = Some(next_arg(args, &mut i, "--ext")?.to_string()),
            "--index" => idx_path = Some(next_arg(args, &mut i, "--index")?.to_string()),
            "--tree" => tree_path = Some(next_arg(args, &mut i, "--tree")?.to_string()),
            "--map" => map_path = Some(next_arg(args, &mut i, "--map")?.to_string()),
            "-o" | "--out" | "--out-dir" => {
                out_dir = Some(PathBuf::from(next_arg(args, &mut i, "-o")?))
            }
            "--name" => name = Some(next_arg(args, &mut i, "--name")?.to_string()),
            "--description" => {
                description = next_arg(args, &mut i, "--description")?.to_string()
            }
            "--leaf-ext" => {
                leaf_ext = next_arg(args, &mut i, "--leaf-ext")?
                    .trim_start_matches('.')
                    .to_string()
            }
            "--max-leaf-lines" => {
                let v: usize = next_arg(args, &mut i, "--max-leaf-lines")?
                    .parse()
                    .map_err(|_| "invalid --max-leaf-lines")?;
                max_leaf_lines = if v > 0 { Some(v) } else { None };
            }
            "--models-dir" => {
                models_dir = Some(PathBuf::from(next_arg(args, &mut i, "--models-dir")?));
                include_models = true;
            }
            "--include-models" => include_models = true,
            "--embeddings" => {
                embedding_paths.push(PathBuf::from(next_arg(args, &mut i, "--embeddings")?))
            }
            "--no-embeddings" => no_embeddings = true,
            "--copy-ui" => copy_ui = true,
            a if !a.starts_with('-') => inputs.push(a.to_string()),
            other => return Err(format!("unknown option '{}' for line-tree export", other)),
        }
        i += 1;
    }

    if inputs.is_empty() {
        return Err("missing <input|dir> argument(s)".to_string());
    }
    let files = resolve_input_files(&inputs, ext_filter.as_deref())?;
    let idx_file = idx_path.ok_or_else(|| "missing --index <in.ltidx>".to_string())?;
    let tree_file = tree_path.ok_or_else(|| "missing --tree <tree.ltree.json>".to_string())?;
    let export_dir = out_dir.ok_or_else(|| "missing -o / --out-dir <export_dir>".to_string())?;

    let t0 = Instant::now();
    let index = load_index_file(Path::new(&idx_file))
        .map_err(|e| format!("failed to load index '{}': {}", idx_file, e))?;
    let json = fs::read_to_string(&tree_file)
        .map_err(|e| format!("failed to read tree '{}': {}", tree_file, e))?;
    let meta = parse_tree_meta(&json)?;

    let tree_parent = Path::new(&tree_file)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    // Resolve leaf_order and optional external .ltmap path.
    let (leaf_order, resolved_map_path): (Vec<u32>, Option<PathBuf>) =
        if let Some(inline) = meta.inline_leaf_order.clone() {
            (inline, None)
        } else {
            let mp = if let Some(mp) = map_path {
                PathBuf::from(mp)
            } else if let Some(ref mf) = meta.map_file {
                tree_parent.join(mf)
            } else {
                return Err("tree has external assignments; pass --map <file.ltmap>".into());
            };
            let bytes = fs::read(&mp)
                .map_err(|e| format!("failed to read map '{}': {}", mp.display(), e))?;
            let order = LineTreeMap::decode(&bytes)
                .map_err(|e| format!("invalid .ltmap: {}", e))?
                .leaf_order;
            (order, Some(mp))
        };

    // Create export directory structure.
    let leaves_dir = export_dir.join("leaves");
    fs::create_dir_all(&leaves_dir)
        .map_err(|e| format!("failed to create '{}': {}", leaves_dir.display(), e))?;

    // Copy tree.ltree.json (and tree.ltmap if external).
    fs::write(export_dir.join("tree.ltree.json"), json.as_bytes())
        .map_err(|e| format!("failed to write tree.ltree.json: {}", e))?;

    let manifest_map: Option<String> = if let Some(ref mp) = resolved_map_path {
        let dest = export_dir.join("tree.ltmap");
        fs::copy(mp, &dest)
            .map_err(|e| format!("failed to copy '{}' -> '{}': {}", mp.display(), dest.display(), e))?;
        Some(String::from("tree.ltmap"))
    } else {
        None
    };

    // Export one file per leaf: leaves/node-<id>.<leaf_ext>
    struct ExportedLeaf {
        id: usize,
        file: String,
        record_count: usize,
        exported_count: usize,
        bytes: u64,
    }

    enum ExportReader {
        Single(IndexedFileReader),
        Multi(MultiFileIndexedReader),
    }

    let mut reader = if files.len() == 1 {
        ExportReader::Single(
            IndexedFileReader::open(&files[0], index.header.delimiter, usize::MAX)
                .map_err(|e| format!("failed to open '{}': {}", files[0].display(), e))?,
        )
    } else {
        let entries = build_entries_for_existing_index(&files, &index)?;
        ExportReader::Multi(
            MultiFileIndexedReader::open(&files, &entries, index.header.delimiter, usize::MAX)
                .map_err(|e| format!("failed to open multi-file reader: {}", e))?,
        )
    };

    let leaf_nodes: Vec<&ParsedNodeMeta> = meta.nodes.iter().filter(|n| n.is_leaf).collect();
    let mut exported_leaves: Vec<ExportedLeaf> = Vec::with_capacity(leaf_nodes.len());
    let mut line_buf: Vec<u8> = Vec::with_capacity(4096);
    let mut total_exported_lines = 0usize;
    let mut total_exported_bytes = 0u64;

    for leaf in &leaf_nodes {
        let start = leaf.member_start;
        let end = (start + leaf.record_count).min(leaf_order.len());
        let slice = &leaf_order[start..end];
        let rel_file = format!("leaves/node-{}.{}", leaf.id, leaf_ext);
        let full_path = export_dir.join(&rel_file);
        let out_f = File::create(&full_path)
            .map_err(|e| format!("failed to create '{}': {}", full_path.display(), e))?;
        let mut w = BufWriter::with_capacity(256 * 1024, out_f);

        let cap = max_leaf_lines.unwrap_or(slice.len()).min(slice.len());
        let mut bytes_written = 0u64;

        // If capped, sample uniformly across the leaf; otherwise write every line in order.
        let step = if cap > 0 && cap < slice.len() {
            (slice.len() as f64) / (cap as f64)
        } else {
            1.0
        };
        for k in 0..cap {
            let idx_in_slice = if cap < slice.len() {
                ((k as f64) * step) as usize
            } else {
                k
            };
            let line_id = slice[idx_in_slice.min(slice.len() - 1)] as usize;
            match &mut reader {
                ExportReader::Single(r) => r.read_raw_line_into(&index, line_id, &mut line_buf),
                ExportReader::Multi(r) => r.read_raw_line_into(&index, line_id, &mut line_buf),
            }
            .map_err(|e| format!("failed reading line {}: {}", line_id, e))?;

            w.write_all(&line_buf)
                .map_err(|e| format!("write error: {}", e))?;
            bytes_written += line_buf.len() as u64;
            if !line_buf.ends_with(&[index.header.delimiter]) {
                w.write_all(&[index.header.delimiter])
                    .map_err(|e| format!("write error: {}", e))?;
                bytes_written += 1;
            }
        }
        w.flush().map_err(|e| format!("flush error: {}", e))?;

        total_exported_lines += cap;
        total_exported_bytes += bytes_written;
        exported_leaves.push(ExportedLeaf {
            id: leaf.id,
            file: rel_file,
            record_count: leaf.record_count,
            exported_count: cap,
            bytes: bytes_written,
        });
    }

    // Optional embeddings (.ltemb)
    if !no_embeddings && embedding_paths.is_empty() {
        if let Ok(rd) = fs::read_dir(tree_parent) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.eq_ignore_ascii_case("ltemb"))
                        .unwrap_or(false)
                {
                    embedding_paths.push(p);
                }
            }
        }
        embedding_paths.sort();
    }

    struct ExportedEmb {
        name: String,
        file: String,
        num_codecs: u32,
    }
    let mut exported_embs: Vec<ExportedEmb> = Vec::new();
    if !no_embeddings && !embedding_paths.is_empty() {
        let emb_dir = export_dir.join("embeddings");
        fs::create_dir_all(&emb_dir)
            .map_err(|e| format!("failed to create '{}': {}", emb_dir.display(), e))?;
        for ep in &embedding_paths {
            let Some(fname) = ep.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let dest = emb_dir.join(fname);
            fs::copy(ep, &dest)
                .map_err(|e| format!("failed to copy '{}' -> '{}': {}", ep.display(), dest.display(), e))?;
            let stem = ep
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(fname)
                .to_string();
            let num_codecs = read_ltemb_num_codecs(&dest).unwrap_or(0);
            exported_embs.push(ExportedEmb {
                name: stem,
                file: format!("embeddings/{}", fname),
                num_codecs,
            });
        }
    }

    // Optional .ecdc models (for WASM surprisal heatmap)
    let mut manifest_models_dir: Option<String> = None;
    if include_models {
        let src_mdir = models_dir.unwrap_or_else(|| tree_parent.join("models"));
        if src_mdir.is_dir() {
            let dst_mdir = export_dir.join("models");
            fs::create_dir_all(&dst_mdir)
                .map_err(|e| format!("failed to create '{}': {}", dst_mdir.display(), e))?;
            let mut copied = 0usize;
            if let Ok(rd) = fs::read_dir(&src_mdir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.is_file()
                        && p.extension()
                            .and_then(|s| s.to_str())
                            .map(|s| s.eq_ignore_ascii_case("ecdc"))
                            .unwrap_or(false)
                    {
                        if let Some(fname) = p.file_name() {
                            fs::copy(&p, dst_mdir.join(fname)).map_err(|e| {
                                format!("failed to copy model '{}': {}", p.display(), e)
                            })?;
                            copied += 1;
                        }
                    }
                }
            }
            if copied > 0 {
                manifest_models_dir = Some(String::from("models"));
            }
        }
    }

    // Dataset display name
    let dataset_name = name.unwrap_or_else(|| {
        Path::new(&tree_file)
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.trim_end_matches(".ltree.json").to_string())
            .unwrap_or_else(|| String::from("Line-Tree Dataset"))
    });

    // Write manifest.json
    let mut mf = String::with_capacity(4096);
    mf.push_str("{\n");
    mf.push_str("  \"format\": \"ecdc-line-tree-export\",\n");
    mf.push_str("  \"version\": 1,\n");
    mf.push_str(&format!("  \"name\": {},\n", json_escape_str(&dataset_name)));
    mf.push_str(&format!(
        "  \"description\": {},\n",
        json_escape_str(&description)
    ));
    mf.push_str("  \"tree\": \"tree.ltree.json\",\n");
    match manifest_map {
        Some(ref m) => mf.push_str(&format!("  \"map\": {},\n", json_escape_str(m))),
        None => mf.push_str("  \"map\": null,\n"),
    }
    mf.push_str("  \"leaves_dir\": \"leaves\",\n");
    mf.push_str(&format!("  \"leaf_ext\": {},\n", json_escape_str(&leaf_ext)));
    mf.push_str(&format!("  \"total_records\": {},\n", meta.line_count));
    mf.push_str(&format!("  \"leaf_count\": {},\n", exported_leaves.len()));
    match max_leaf_lines {
        Some(m) => mf.push_str(&format!("  \"max_leaf_lines\": {},\n", m)),
        None => mf.push_str("  \"max_leaf_lines\": null,\n"),
    }
    match manifest_models_dir {
        Some(ref d) => mf.push_str(&format!("  \"models_dir\": {},\n", json_escape_str(d))),
        None => mf.push_str("  \"models_dir\": null,\n"),
    }
    mf.push_str("  \"embeddings\": [\n");
    for (idx, emb) in exported_embs.iter().enumerate() {
        mf.push_str(&format!(
            "    {{\"name\": {}, \"file\": {}, \"num_codecs\": {}}}",
            json_escape_str(&emb.name),
            json_escape_str(&emb.file),
            emb.num_codecs
        ));
        if idx + 1 < exported_embs.len() {
            mf.push(',');
        }
        mf.push('\n');
    }
    mf.push_str("  ],\n");
    mf.push_str("  \"leaves\": {\n");
    for (idx, lf) in exported_leaves.iter().enumerate() {
        mf.push_str(&format!(
            "    \"{}\": {{\"file\": {}, \"record_count\": {}, \"exported_count\": {}, \"bytes\": {}}}",
            lf.id,
            json_escape_str(&lf.file),
            lf.record_count,
            lf.exported_count,
            lf.bytes
        ));
        if idx + 1 < exported_leaves.len() {
            mf.push(',');
        }
        mf.push('\n');
    }
    mf.push_str("  }\n");
    mf.push_str("}\n");

    fs::write(export_dir.join("manifest.json"), mf.as_bytes())
        .map_err(|e| format!("failed to write manifest.json: {}", e))?;

    // Optional --copy-ui: bundle static viewer HTML/CSS/JS directly into export_dir
    if copy_ui {
        let Some(web_root) = locate_web_dir() else {
            return Err("could not locate web/line-tree/ directory for --copy-ui".to_string());
        };
        let ui_src = web_root.join("line-tree");
        let ui_files = [
            "index.html",
            "styles.css",
            "viewer.js",
            "static-reader.js",
            "tree-viz.js",
            "jsonl-profiler.js",
            "embeddings-view.js",
        ];
        for fname in ui_files {
            let src = ui_src.join(fname);
            if src.exists() {
                fs::copy(&src, export_dir.join(fname))
                    .map_err(|e| format!("failed to copy UI file '{}': {}", fname, e))?;
            }
        }
    }

    eprintln!(
        "Exported static bundle in {:.2}s: {} leaves ({} lines, {} B), {} embedding(s){} -> {}",
        t0.elapsed().as_secs_f64(),
        exported_leaves.len(),
        total_exported_lines,
        total_exported_bytes,
        exported_embs.len(),
        if copy_ui { " + UI" } else { "" },
        export_dir.display()
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Symlinked basis collections (`ecdc line-tree slice`)
// ---------------------------------------------------------------------------

fn compute_node_heights(nodes: &[ParsedNodeMeta]) -> std::collections::BTreeMap<usize, usize> {
    let by_id: std::collections::BTreeMap<usize, &ParsedNodeMeta> =
        nodes.iter().map(|n| (n.id, n)).collect();
    let mut memo: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();

    fn dfs(
        id: usize,
        by_id: &std::collections::BTreeMap<usize, &ParsedNodeMeta>,
        memo: &mut std::collections::BTreeMap<usize, usize>,
    ) -> usize {
        if let Some(&h) = memo.get(&id) {
            return h;
        }
        let Some(n) = by_id.get(&id) else {
            return 0;
        };
        let h = if n.is_leaf || n.children.is_empty() {
            0
        } else {
            1 + n
                .children
                .iter()
                .map(|&cid| dfs(cid, by_id, memo))
                .max()
                .unwrap_or(0)
        };
        memo.insert(id, h);
        h
    }

    for n in nodes {
        dfs(n.id, &by_id, &mut memo);
    }
    memo
}

fn create_codec_link(target: &Path, link_path: &Path) -> io::Result<()> {
    if link_path.exists() || link_path.symlink_metadata().is_ok() {
        let _ = fs::remove_file(link_path);
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link_path)
    }
    #[cfg(not(unix))]
    {
        fs::copy(target, link_path).map(|_| ())
    }
}

fn write_one_collection(
    col_dir: &Path,
    models_dir_abs: &Path,
    selected: &[&ParsedNodeMeta],
    heights: &std::collections::BTreeMap<usize, usize>,
) -> Result<(), String> {
    if col_dir.exists() {
        let _ = fs::remove_dir_all(col_dir);
    }
    fs::create_dir_all(col_dir)
        .map_err(|e| format!("failed to create '{}': {}", col_dir.display(), e))?;

    let mut manifest = String::from("[\n");
    for (col, node) in selected.iter().enumerate() {
        let fname = format!("node-{}.ecdc", node.id);
        let target = models_dir_abs.join(&fname);
        let link = col_dir.join(&fname);
        create_codec_link(&target, &link)
            .map_err(|e| format!("failed to link '{}' -> '{}': {}", link.display(), target.display(), e))?;

        let h = *heights.get(&node.id).unwrap_or(&0);
        let words_json: Vec<String> = node
            .top_words
            .iter()
            .take(6)
            .map(|w| format!("\"{}\"", w.replace('\\', "\\\\").replace('"', "\\\"")))
            .collect();
        manifest.push_str(&format!(
            "  {{\"col\": {}, \"node_id\": {}, \"depth\": {}, \"height\": {}, \"is_leaf\": {}, \"model_file\": \"{}\", \"record_count\": {}, \"raw_bytes\": {}, \"bpb\": {:.6}, \"top_words\": [{}]}}",
            col,
            node.id,
            node.depth,
            h,
            node.is_leaf,
            fname,
            node.record_count,
            node.raw_bytes,
            node.bpb,
            words_json.join(", ")
        ));
        if col + 1 < selected.len() {
            manifest.push(',');
        }
        manifest.push('\n');
    }
    manifest.push_str("]\n");
    fs::write(col_dir.join("codecs.json"), manifest.as_bytes())
        .map_err(|e| format!("failed to write codecs.json in '{}': {}", col_dir.display(), e))?;
    Ok(())
}

/// Builds symlinked basis collections under `out_dir`:
/// - `leaves/`: all leaf nodes (`height == 0`)
/// - `above-leaf-<h>/`: all nodes exactly `h` levels above their deepest descendant leaf (`height == h`, for `h >= 1`)
/// - `depth-<d>/`: all nodes at exact depth `d` (`d >= 1`)
/// - `frontier-depth-<d>/`: complete partition cut at depth `<= d` (depth `d` nodes + shallower leaves)
fn write_symlink_collections(
    nodes: &[ParsedNodeMeta],
    models_dir: &Path,
    out_dir: &Path,
) -> Result<usize, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create '{}': {}", out_dir.display(), e))?;
    let models_abs = fs::canonicalize(models_dir).unwrap_or_else(|_| models_dir.to_path_buf());
    let heights = compute_node_heights(nodes);

    let max_depth = nodes.iter().map(|n| n.depth).max().unwrap_or(0);
    let max_height = heights.values().copied().max().unwrap_or(0);
    let mut created = 0usize;

    // 1. leaves/
    let leaves: Vec<&ParsedNodeMeta> = nodes.iter().filter(|n| n.is_leaf).collect();
    if !leaves.is_empty() {
        write_one_collection(&out_dir.join("leaves"), &models_abs, &leaves, &heights)?;
        created += 1;
    }

    // 2. above-leaf-<h>/ (exact height == h)
    for h in 1..=max_height {
        let group: Vec<&ParsedNodeMeta> = nodes
            .iter()
            .filter(|n| *heights.get(&n.id).unwrap_or(&0) == h)
            .collect();
        if !group.is_empty() {
            write_one_collection(
                &out_dir.join(format!("above-leaf-{}", h)),
                &models_abs,
                &group,
                &heights,
            )?;
            created += 1;
        }
    }

    // 3. depth-<d>/ (exact depth == d) and frontier-depth-<d>/ (complete partition at depth <= d)
    for d in 1..=max_depth {
        let exact: Vec<&ParsedNodeMeta> = nodes.iter().filter(|n| n.depth == d).collect();
        if !exact.is_empty() {
            write_one_collection(
                &out_dir.join(format!("depth-{}", d)),
                &models_abs,
                &exact,
                &heights,
            )?;
            created += 1;
        }
        let frontier: Vec<&ParsedNodeMeta> = nodes
            .iter()
            .filter(|n| n.depth == d || (n.depth < d && n.is_leaf))
            .collect();
        if !frontier.is_empty() && frontier.len() != exact.len() {
            write_one_collection(
                &out_dir.join(format!("frontier-depth-{}", d)),
                &models_abs,
                &frontier,
                &heights,
            )?;
            created += 1;
        }
    }

    Ok(created)
}

fn cmd_slice(args: &[String]) -> Result<(), String> {
    let mut tree_path: Option<String> = None;
    let mut models_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tree" => tree_path = Some(next_arg(args, &mut i, "--tree")?.to_string()),
            "--models-dir" => {
                models_dir = Some(PathBuf::from(next_arg(args, &mut i, "--models-dir")?))
            }
            "-o" | "--out-dir" | "--collections-dir" => {
                out_dir = Some(PathBuf::from(next_arg(args, &mut i, "--out-dir")?))
            }
            a if !a.starts_with('-') && tree_path.is_none() => tree_path = Some(a.to_string()),
            other => return Err(format!("unknown option '{}' for line-tree slice", other)),
        }
        i += 1;
    }

    let tf = tree_path.ok_or_else(|| "missing --tree <tree.ltree.json>".to_string())?;
    let mdir = models_dir.ok_or_else(|| "missing --models-dir <dir>".to_string())?;
    let odir = out_dir.unwrap_or_else(|| {
        Path::new(&tf)
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("collections")
    });

    let json = fs::read_to_string(&tf).map_err(|e| format!("failed to read '{}': {}", tf, e))?;
    let meta = parse_tree_meta(&json)?;
    let count = write_symlink_collections(&meta.nodes, &mdir, &odir)?;
    eprintln!(
        "Created {} symlinked basis collection(s) from {} nodes -> {}",
        count,
        meta.nodes.len(),
        odir.display()
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Standalone BPB embedding matrix computation (`ecdc line-tree embed`)
// ---------------------------------------------------------------------------

fn load_codecs_from_collection_dir(dir: &Path) -> Result<(Vec<u32>, Vec<CompiledCodec>), String> {
    let mut entries: Vec<(u32, PathBuf)> = Vec::new();
    let rd = fs::read_dir(dir)
        .map_err(|e| format!("failed to read codec dir '{}': {}", dir.display(), e))?;
    for ent in rd {
        let ent = ent.map_err(|e| e.to_string())?;
        let path = ent.path();
        // Follow symlinks via fs::metadata
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let name = ent.file_name().to_string_lossy().into_owned();
        if !name.ends_with(".ecdc") {
            continue;
        }
        let parsed_id = name
            .strip_prefix("node-")
            .and_then(|s| s.strip_suffix(".ecdc"))
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(u32::MAX);
        entries.push((parsed_id, path));
    }
    if entries.is_empty() {
        return Err(format!("no .ecdc codecs found in '{}'", dir.display()));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut ids = Vec::with_capacity(entries.len());
    let mut codecs = Vec::with_capacity(entries.len());
    for (idx, (parsed_id, path)) in entries.into_iter().enumerate() {
        let raw = fs::read(&path)
            .map_err(|e| format!("failed to read codec '{}': {}", path.display(), e))?;
        let codec = CompiledCodec::from_bytes(&raw)
            .map_err(|e| format!("invalid codec '{}': {}", path.display(), e))?;
        ids.push(if parsed_id == u32::MAX {
            idx as u32
        } else {
            parsed_id
        });
        codecs.push(codec);
    }
    Ok((ids, codecs))
}

fn cmd_embed(args: &[String]) -> Result<(), String> {
    let mut inputs: Vec<String> = Vec::new();
    let mut ext_filter: Option<String> = None;
    let mut idx_path: Option<String> = None;
    let mut tree_path: Option<String> = None;
    let mut models_dir: Option<PathBuf> = None;
    let mut codec_dir: Option<PathBuf> = None;
    let mut out_path: Option<String> = None;
    let mut fmt_override: Option<EmbeddingFormat> = None;
    let mut max_line_bytes: usize = 4096;
    let mut normalize_digits = false;
    let mut threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => ext_filter = Some(next_arg(args, &mut i, "--ext")?.to_string()),
            "--index" => idx_path = Some(next_arg(args, &mut i, "--index")?.to_string()),
            "--tree" => tree_path = Some(next_arg(args, &mut i, "--tree")?.to_string()),
            "--codec-dir" => {
                codec_dir = Some(PathBuf::from(next_arg(args, &mut i, "--codec-dir")?))
            }
            "--models-dir" | "--leaf-models-dir" => {
                models_dir = Some(PathBuf::from(next_arg(args, &mut i, "--models-dir")?))
            }
            "-o" | "--out" => out_path = Some(next_arg(args, &mut i, "-o")?.to_string()),
            "--format" | "--embeddings-format" => {
                fmt_override = Some(match next_arg(args, &mut i, "--format")? {
                    "ltemb" => EmbeddingFormat::Ltemb,
                    "npy" => EmbeddingFormat::Npy,
                    "csv" => EmbeddingFormat::Csv,
                    other => return Err(format!("unknown format '{}'", other)),
                });
            }
            "--embed-max-line-bytes" | "--max-line-bytes" => {
                max_line_bytes = next_arg(args, &mut i, "--embed-max-line-bytes")?
                    .parse()
                    .map_err(|_| "invalid --embed-max-line-bytes")?;
            }
            "--normalize-digits" => normalize_digits = true,
            "--threads" => {
                threads = next_arg(args, &mut i, "--threads")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
            }
            a if !a.starts_with('-') => inputs.push(a.to_string()),
            other => return Err(format!("unknown option '{}' for line-tree embed", other)),
        }
        i += 1;
    }

    if inputs.is_empty() {
        return Err("missing <input|dir> argument(s)".to_string());
    }
    let files = resolve_input_files(&inputs, ext_filter.as_deref())?;
    let idx_file = idx_path.ok_or_else(|| "missing --index <in.ltidx>".to_string())?;
    let out = out_path.ok_or_else(|| "missing -o <out.ltemb|.npy|.csv>".to_string())?;
    let fmt = fmt_override.unwrap_or_else(|| EmbeddingFormat::from_extension(&out));

    let index = load_index_file(Path::new(&idx_file))
        .map_err(|e| format!("failed to load index '{}': {}", idx_file, e))?;
    let total_lines = index.line_count();

    let (codec_ids, codecs) = if let Some(ref cdir) = codec_dir {
        load_codecs_from_collection_dir(cdir)?
    } else {
        let tree_file = tree_path.ok_or_else(|| {
            "pass either --codec-dir <collection_dir> or --tree <tree.ltree.json> --models-dir <dir>"
                .to_string()
        })?;
        let mdir = models_dir.ok_or_else(|| "missing --models-dir <dir>".to_string())?;
        let json = fs::read_to_string(&tree_file)
            .map_err(|e| format!("failed to read tree '{}': {}", tree_file, e))?;
        let meta = parse_tree_meta(&json)?;
        let leaf_ids: Vec<u32> = meta
            .nodes
            .iter()
            .filter(|n| n.is_leaf)
            .map(|n| n.id as u32)
            .collect();
        if leaf_ids.is_empty() {
            return Err("no leaf nodes found in tree".to_string());
        }
        let mut leaf_codecs = Vec::with_capacity(leaf_ids.len());
        for &nid in &leaf_ids {
            let cpath = mdir.join(format!("node-{}.ecdc", nid));
            let raw = fs::read(&cpath)
                .map_err(|e| format!("failed to read leaf codec '{}': {}", cpath.display(), e))?;
            let codec = CompiledCodec::from_bytes(&raw)
                .map_err(|e| format!("invalid codec '{}': {}", cpath.display(), e))?;
            leaf_codecs.push(codec);
        }
        (leaf_ids, leaf_codecs)
    };

    let t0 = Instant::now();
    let out_file = File::create(&out).map_err(|e| format!("failed to create '{}': {}", out, e))?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, out_file);

    if files.len() == 1 {
        let source = FileLineSource::new(files[0].clone(), index)
            .map_err(|e| format!("failed to open '{}': {}", files[0].display(), e))?;
        if normalize_digits {
            let norm = DigitNormalizedLineSource(&source);
            write_bpb_embeddings_streaming(
                &norm,
                &codec_ids,
                &codecs,
                max_line_bytes,
                threads,
                fmt,
                &mut writer,
            )
        } else {
            write_bpb_embeddings_streaming(
                &source,
                &codec_ids,
                &codecs,
                max_line_bytes,
                threads,
                fmt,
                &mut writer,
            )
        }
        .map_err(|e| format!("embedding write failed: {}", e))?;
    } else {
        let entries = build_entries_for_existing_index(&files, &index)?;
        let source = MultiFileLineSource::new(files.clone(), entries, index)
            .map_err(|e| format!("failed to open multi-file source: {}", e))?;
        if normalize_digits {
            let norm = DigitNormalizedLineSource(&source);
            write_bpb_embeddings_streaming(
                &norm,
                &codec_ids,
                &codecs,
                max_line_bytes,
                threads,
                fmt,
                &mut writer,
            )
        } else {
            write_bpb_embeddings_streaming(
                &source,
                &codec_ids,
                &codecs,
                max_line_bytes,
                threads,
                fmt,
                &mut writer,
            )
        }
        .map_err(|e| format!("embedding write failed: {}", e))?;
    }

    eprintln!(
        "Computed {} x {} BPB embedding matrix ({}) in {:.2}s -> {}",
        total_lines,
        codec_ids.len(),
        fmt.label(),
        t0.elapsed().as_secs_f64(),
        out
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Next-Level Split Predictability Probe (`ecdc line-tree probe`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum ProbePreprocess {
    RowCentered,
    ZScore,
    Raw,
}

struct NodeProbeResult {
    node_id: usize,
    depth: usize,
    record_count: usize,
    sampled: usize,
    majority_acc: f64,
    centroid_acc: f64,
    linear_acc: f64,
    linear_macro_f1: f64,
}

fn preprocess_probe_matrix(
    raw: &[f32],
    n: usize,
    d: usize,
    mode: ProbePreprocess,
) -> Vec<f64> {
    let mut x = vec![0.0f64; n * d];
    for i in 0..n * d {
        x[i] = raw[i] as f64;
    }
    match mode {
        ProbePreprocess::Raw => {}
        ProbePreprocess::RowCentered => {
            for r in 0..n {
                let row = &mut x[r * d..(r + 1) * d];
                let mean: f64 = row.iter().sum::<f64>() / (d.max(1) as f64);
                for v in row.iter_mut() {
                    *v -= mean;
                }
            }
        }
        ProbePreprocess::ZScore => {
            for c in 0..d {
                let mut sum = 0.0f64;
                for r in 0..n {
                    sum += x[r * d + c];
                }
                let mean = sum / (n.max(1) as f64);
                let mut var = 0.0f64;
                for r in 0..n {
                    let diff = x[r * d + c] - mean;
                    var += diff * diff;
                }
                let inv_std = 1.0 / ((var / (n.max(1) as f64)).sqrt().max(1e-8));
                for r in 0..n {
                    x[r * d + c] = (x[r * d + c] - mean) * inv_std;
                }
            }
        }
    }
    x
}

/// Solves symmetric positive-definite linear system `A x = b` via Cholesky decomposition `L L^T = A`.
fn cholesky_solve(a: &[f64], b: &[f64], dim: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; dim * dim];
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = a[i * dim + j];
            for k in 0..j {
                sum -= l[i * dim + k] * l[j * dim + k];
            }
            if i == j {
                if sum <= 1e-12 {
                    return None;
                }
                l[i * dim + j] = sum.sqrt();
            } else {
                l[i * dim + j] = sum / l[j * dim + j];
            }
        }
    }
    // Forward substitution: L y = b
    let mut y = vec![0.0f64; dim];
    for i in 0..dim {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * dim + k] * y[k];
        }
        y[i] = sum / l[i * dim + i];
    }
    // Back substitution: L^T x = y
    let mut x = vec![0.0f64; dim];
    for i in (0..dim).rev() {
        let mut sum = y[i];
        for k in (i + 1)..dim {
            sum -= l[k * dim + i] * x[k];
        }
        x[i] = sum / l[i * dim + i];
    }
    Some(x)
}

fn evaluate_split_probe(
    x: &[f64],
    n: usize,
    d: usize,
    labels: &[usize],
    num_classes: usize,
    k_folds: usize,
) -> (f64, f64, f64, f64) {
    let mut class_counts = vec![0usize; num_classes];
    for &y in labels {
        class_counts[y] += 1;
    }
    let maj = (*class_counts.iter().max().unwrap_or(&0) as f64) / (n.max(1) as f64);

    // Deterministic stratified-like fold assignment via splitmix64 permutation.
    let mut perm: Vec<usize> = (0..n).collect();
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (n as u64);
    for i in (1..n).rev() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let j = (z as usize) % (i + 1);
        perm.swap(i, j);
    }
    let folds = k_folds.clamp(2, n.max(2));
    let mut fold_of = vec![0usize; n];
    for (pos, &idx) in perm.iter().enumerate() {
        fold_of[idx] = pos % folds;
    }

    let mut cent_correct = 0usize;
    let mut lin_correct = 0usize;
    let mut tp = vec![0usize; num_classes];
    let mut fp = vec![0usize; num_classes];
    let mut fn_c = vec![0usize; num_classes];

    // Augmented dimension `d + 1` for intercept term in Ridge linear probe.
    let dim = d + 1;
    let lambda = 1.0f64;

    for f in 0..folds {
        // 1. Nearest-Centroid on training folds
        let mut centroids = vec![0.0f64; num_classes * d];
        let mut counts = vec![0usize; num_classes];
        for i in 0..n {
            if fold_of[i] == f {
                continue;
            }
            let c = labels[i];
            counts[c] += 1;
            let row = &x[i * d..(i + 1) * d];
            let cent = &mut centroids[c * d..(c + 1) * d];
            for j in 0..d {
                cent[j] += row[j];
            }
        }
        for c in 0..num_classes {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f64);
                for j in 0..d {
                    centroids[c * d + j] *= inv;
                }
            }
        }

        // 2. Ridge One-vs-Rest Linear Probe: (X^T X + lambda I) w_c = X^T y_c
        let mut gram = vec![0.0f64; dim * dim];
        let mut xty = vec![0.0f64; num_classes * dim];
        for i in 0..n {
            if fold_of[i] == f {
                continue;
            }
            let row = &x[i * d..(i + 1) * d];
            let c = labels[i];
            for a in 0..d {
                let va = row[a];
                for b in a..d {
                    gram[a * dim + b] += va * row[b];
                }
                gram[a * dim + d] += va;
                xty[c * dim + a] += va;
            }
            gram[d * dim + d] += 1.0;
            xty[c * dim + d] += 1.0;
        }
        for a in 0..dim {
            for b in (a + 1)..dim {
                gram[b * dim + a] = gram[a * dim + b];
            }
            if a < d {
                gram[a * dim + a] += lambda;
            } else {
                gram[a * dim + a] += 1e-6;
            }
        }
        let mut weights: Vec<Vec<f64>> = Vec::with_capacity(num_classes);
        let mut ridge_ok = true;
        for c in 0..num_classes {
            if let Some(w) = cholesky_solve(&gram, &xty[c * dim..(c + 1) * dim], dim) {
                weights.push(w);
            } else {
                ridge_ok = false;
                break;
            }
        }

        // Evaluate validation fold
        for i in 0..n {
            if fold_of[i] != f {
                continue;
            }
            let row = &x[i * d..(i + 1) * d];
            let truth = labels[i];

            // Nearest-Centroid prediction
            let mut best_c = 0usize;
            let mut best_dist = f64::INFINITY;
            for c in 0..num_classes {
                if counts[c] == 0 {
                    continue;
                }
                let cent = &centroids[c * d..(c + 1) * d];
                let mut dist = 0.0f64;
                for j in 0..d {
                    let diff = row[j] - cent[j];
                    dist += diff * diff;
                }
                if dist < best_dist {
                    best_dist = dist;
                    best_c = c;
                }
            }
            if best_c == truth {
                cent_correct += 1;
            }

            // Linear probe prediction
            let pred_lin = if ridge_ok {
                let mut best_lc = 0usize;
                let mut best_score = f64::NEG_INFINITY;
                for c in 0..num_classes {
                    let w = &weights[c];
                    let mut s = w[d];
                    for j in 0..d {
                        s += w[j] * row[j];
                    }
                    if s > best_score {
                        best_score = s;
                        best_lc = c;
                    }
                }
                best_lc
            } else {
                best_c
            };
            if pred_lin == truth {
                lin_correct += 1;
                tp[truth] += 1;
            } else {
                fp[pred_lin] += 1;
                fn_c[truth] += 1;
            }
        }
    }

    let cent_acc = (cent_correct as f64) / (n.max(1) as f64);
    let lin_acc = (lin_correct as f64) / (n.max(1) as f64);
    let mut f1_sum = 0.0f64;
    let mut active_cls = 0usize;
    for c in 0..num_classes {
        if class_counts[c] == 0 {
            continue;
        }
        active_cls += 1;
        let denom = 2 * tp[c] + fp[c] + fn_c[c];
        if denom > 0 {
            f1_sum += (2.0 * tp[c] as f64) / (denom as f64);
        }
    }
    let macro_f1 = if active_cls > 0 {
        f1_sum / (active_cls as f64)
    } else {
        0.0
    };
    (maj, cent_acc, lin_acc, macro_f1)
}

fn cmd_probe(args: &[String]) -> Result<(), String> {
    let mut tree_path: Option<String> = None;
    let mut map_path: Option<String> = None;
    let mut emb_path: Option<String> = None;
    let mut preprocess = ProbePreprocess::RowCentered;
    let mut k_folds: usize = 5;
    let mut max_samples: usize = 2048;
    let mut max_depth: usize = usize::MAX;
    let mut verbose = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tree" => tree_path = Some(next_arg(args, &mut i, "--tree")?.to_string()),
            "--map" => map_path = Some(next_arg(args, &mut i, "--map")?.to_string()),
            "--embeddings" | "--ltemb" => {
                emb_path = Some(next_arg(args, &mut i, "--embeddings")?.to_string())
            }
            "--preprocess" => {
                preprocess = match next_arg(args, &mut i, "--preprocess")? {
                    "row-centered" => ProbePreprocess::RowCentered,
                    "zscore" => ProbePreprocess::ZScore,
                    "raw" => ProbePreprocess::Raw,
                    other => return Err(format!("unknown --preprocess '{}'", other)),
                };
            }
            "--folds" => {
                k_folds = next_arg(args, &mut i, "--folds")?
                    .parse()
                    .map_err(|_| "invalid --folds")?;
            }
            "--max-samples" => {
                max_samples = next_arg(args, &mut i, "--max-samples")?
                    .parse()
                    .map_err(|_| "invalid --max-samples")?;
            }
            "--depth" => {
                max_depth = next_arg(args, &mut i, "--depth")?
                    .parse()
                    .map_err(|_| "invalid --depth")?;
            }
            "-v" | "--verbose" => verbose = true,
            other => return Err(format!("unknown option '{}' for line-tree probe", other)),
        }
        i += 1;
    }

    let tf = tree_path.ok_or_else(|| "missing --tree <tree.ltree.json>".to_string())?;
    let ef = emb_path.ok_or_else(|| "missing --embeddings <basis.ltemb>".to_string())?;

    let json = fs::read_to_string(&tf).map_err(|e| format!("failed to read '{}': {}", tf, e))?;
    let meta = parse_tree_meta(&json)?;

    let leaf_order: Vec<u32> = if let Some(ref mp) = map_path {
        let bytes = fs::read(mp).map_err(|e| format!("failed to read '{}': {}", mp, e))?;
        LineTreeMap::decode(&bytes)
            .map_err(|e| format!("invalid ltmap '{}': {}", mp, e))?
            .leaf_order
    } else if let Some(inline) = meta.inline_leaf_order.clone() {
        inline
    } else if let Some(ref mf) = meta.map_file {
        let mp = Path::new(&tf)
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(mf);
        let bytes =
            fs::read(&mp).map_err(|e| format!("failed to read '{}': {}", mp.display(), e))?;
        LineTreeMap::decode(&bytes)
            .map_err(|e| format!("invalid ltmap '{}': {}", mp.display(), e))?
            .leaf_order
    } else {
        return Err("no leaf_order in .ltree.json and no .ltmap found".to_string());
    };

    let emb_bytes = fs::read(&ef).map_err(|e| format!("failed to read '{}': {}", ef, e))?;
    let emb = EmbeddingMatrix::decode_ltemb(&emb_bytes)
        .map_err(|e| format!("invalid .ltemb '{}': {}", ef, e))?;
    let d = emb.num_codecs();
    if d == 0 {
        return Err("embedding matrix has 0 columns".to_string());
    }

    // Build fast id -> node lookup.
    let max_id = meta.nodes.iter().map(|n| n.id).max().unwrap_or(0);
    let mut node_by_id: Vec<Option<&ParsedNodeMeta>> = vec![None; max_id + 1];
    for n in &meta.nodes {
        node_by_id[n.id] = Some(n);
    }

    let mut results: Vec<NodeProbeResult> = Vec::new();
    for node in &meta.nodes {
        if node.is_leaf || node.children.len() < 2 || node.depth > max_depth {
            continue;
        }
        // Gather (line_id, child_class_idx) across children, striding uniformly if > max_samples.
        let total = node.record_count;
        if total < k_folds * 2 {
            continue;
        }
        let step = if total > max_samples && max_samples > 0 {
            (total as f64) / (max_samples as f64)
        } else {
            1.0
        };

        let mut sampled_raw: Vec<f32> = Vec::new();
        let mut labels: Vec<usize> = Vec::new();
        let mut active_classes = 0usize;
        for (ci, &cid) in node.children.iter().enumerate() {
            let Some(child) = node_by_id.get(cid).and_then(|o| *o) else {
                continue;
            };
            if child.record_count == 0 {
                continue;
            }
            let c_start = child.member_start;
            let c_end = (child.member_start + child.record_count).min(leaf_order.len());
            if c_start >= c_end {
                continue;
            }
            let mut picked_this = 0usize;
            let mut pos = 0.0f64;
            while (pos as usize) < (c_end - c_start) {
                let lid = leaf_order[c_start + (pos as usize)] as usize;
                if lid < emb.num_lines {
                    sampled_raw.extend_from_slice(emb.row(lid));
                    labels.push(ci);
                    picked_this += 1;
                }
                pos += step;
            }
            if picked_this >= 2 {
                active_classes += 1;
            }
        }
        let n_samp = labels.len();
        if active_classes < 2 || n_samp < k_folds * 2 {
            continue;
        }

        let x = preprocess_probe_matrix(&sampled_raw, n_samp, d, preprocess);
        let (maj, cent_acc, lin_acc, lin_f1) =
            evaluate_split_probe(&x, n_samp, d, &labels, node.children.len(), k_folds);
        results.push(NodeProbeResult {
            node_id: node.id,
            depth: node.depth,
            record_count: node.record_count,
            sampled: n_samp,
            majority_acc: maj,
            centroid_acc: cent_acc,
            linear_acc: lin_acc,
            linear_macro_f1: lin_f1,
        });
    }

    if results.is_empty() {
        println!("No internal nodes with >= 2 children found to probe.");
        return Ok(());
    }

    println!(
        "Split Predictability Probe ({}-fold CV, basis: {} dims, {} internal nodes)",
        k_folds,
        d,
        results.len()
    );
    println!(
        "  Tree:       {}\n  Embeddings: {}\n",
        tf, ef
    );

    if verbose {
        println!(
            "{:<8} {:<6} {:<8} {:<8} {:<9} {:<9} {:<9} {:<9} {:<8}",
            "Node", "Depth", "Lines", "Sampled", "Baseline", "Centroid", "Linear", "Macro-F1", "Lift"
        );
        for r in &results {
            println!(
                "node[{:<2}] {:<6} {:<8} {:<8} {:>7.2}% {:>7.2}% {:>7.2}% {:>7.2}% {:>+6.2}%",
                r.node_id,
                r.depth,
                r.record_count,
                r.sampled,
                r.majority_acc * 100.0,
                r.centroid_acc * 100.0,
                r.linear_acc * 100.0,
                r.linear_macro_f1 * 100.0,
                (r.linear_acc - r.majority_acc) * 100.0
            );
        }
        println!();
    }

    // Aggregate per depth.
    let max_d = results.iter().map(|r| r.depth).max().unwrap_or(0);
    println!(
        "{:<6} {:<6} {:<10} {:<10} {:<10} {:<10} {:<10} {:<9}",
        "Depth", "Nodes", "Lines", "Baseline", "Centroid", "Linear", "Macro-F1", "Lin-Lift"
    );
    let mut tot_lines = 0.0f64;
    let mut tot_maj = 0.0f64;
    let mut tot_cent = 0.0f64;
    let mut tot_lin = 0.0f64;
    let mut tot_f1 = 0.0f64;

    for depth in 0..=max_d {
        let mut cnt = 0usize;
        let mut w_sum = 0.0f64;
        let mut w_maj = 0.0f64;
        let mut w_cent = 0.0f64;
        let mut w_lin = 0.0f64;
        let mut w_f1 = 0.0f64;
        for r in results.iter().filter(|r| r.depth == depth) {
            cnt += 1;
            let w = r.record_count as f64;
            w_sum += w;
            w_maj += w * r.majority_acc;
            w_cent += w * r.centroid_acc;
            w_lin += w * r.linear_acc;
            w_f1 += w * r.linear_macro_f1;
        }
        if cnt == 0 {
            continue;
        }
        tot_lines += w_sum;
        tot_maj += w_maj;
        tot_cent += w_cent;
        tot_lin += w_lin;
        tot_f1 += w_f1;
        println!(
            "{:<6} {:<6} {:<10} {:>8.2}% {:>8.2}% {:>8.2}% {:>8.2}% {:>+7.2}%",
            depth,
            cnt,
            w_sum as u64,
            (w_maj / w_sum) * 100.0,
            (w_cent / w_sum) * 100.0,
            (w_lin / w_sum) * 100.0,
            (w_f1 / w_sum) * 100.0,
            ((w_lin - w_maj) / w_sum) * 100.0
        );
    }

    let unweighted_lin =
        results.iter().map(|r| r.linear_acc).sum::<f64>() / (results.len() as f64);
    let unweighted_cent =
        results.iter().map(|r| r.centroid_acc).sum::<f64>() / (results.len() as f64);
    let unweighted_maj =
        results.iter().map(|r| r.majority_acc).sum::<f64>() / (results.len() as f64);

    println!(
        "\nOverall (record-weighted): linear {:.2}% · centroid {:.2}% · macro-F1 {:.2}% vs {:.2}% baseline ({:+.2}% lift)",
        (tot_lin / tot_lines) * 100.0,
        (tot_cent / tot_lines) * 100.0,
        (tot_f1 / tot_lines) * 100.0,
        (tot_maj / tot_lines) * 100.0,
        ((tot_lin - tot_maj) / tot_lines) * 100.0
    );
    println!(
        "Overall (node-averaged):   linear {:.2}% · centroid {:.2}% vs {:.2}% baseline ({:+.2}% lift)",
        unweighted_lin * 100.0,
        unweighted_cent * 100.0,
        unweighted_maj * 100.0,
        (unweighted_lin - unweighted_maj) * 100.0
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// HTTP Range-capable static + dataset server (`ecdc line-tree serve`)
// ---------------------------------------------------------------------------

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut dir: Option<PathBuf> = None;
    let mut source_dir: Option<PathBuf> = None;
    let mut host = String::from("127.0.0.1");
    let mut port: u16 = 7879;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" => dir = Some(PathBuf::from(next_arg(args, &mut i, "--dir")?)),
            "--source-dir" => {
                source_dir = Some(PathBuf::from(next_arg(args, &mut i, "--source-dir")?))
            }
            "--host" => host = next_arg(args, &mut i, "--host")?.to_string(),
            "--port" => {
                port = next_arg(args, &mut i, "--port")?
                    .parse()
                    .map_err(|_| "invalid --port")?;
            }
            a if !a.starts_with('-') && dir.is_none() => dir = Some(PathBuf::from(a)),
            other => return Err(format!("unknown option '{}' for line-tree serve", other)),
        }
        i += 1;
    }

    let data_dir = dir.unwrap_or_else(|| PathBuf::from("."));
    let web_dir = locate_web_dir();
    let addr = format!("{}:{}", host, port);
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("failed to bind {}: {}", addr, e))?;

    if let Some(ref sd) = source_dir {
        eprintln!(
            "ecdc line-tree viewer listening at http://{} (artifacts: {}, source: {})",
            addr,
            data_dir.display(),
            sd.display()
        );
    } else {
        eprintln!(
            "ecdc line-tree viewer listening at http://{} (data dir: {})",
            addr,
            data_dir.display()
        );
    }
    eprintln!("Press Ctrl+C to stop.");

    let data_dir = Arc::new(data_dir);
    let source_dir = Arc::new(source_dir);
    let web_dir = Arc::new(web_dir);

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else { continue };
        let dd = Arc::clone(&data_dir);
        let sd = Arc::clone(&source_dir);
        let wd = Arc::clone(&web_dir);
        thread::spawn(move || {
            let _ = handle_http(stream, &dd, sd.as_deref(), wd.as_deref());
        });
    }
    Ok(())
}

fn locate_web_dir() -> Option<PathBuf> {
    let mut candidates = vec![
        PathBuf::from("web"),
        PathBuf::from("Tools/tools/entropy-codec/web"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        // target/release/ecdc -> ../../web
        if let Some(repo_root) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            candidates.push(repo_root.join("web"));
        }
    }
    for c in candidates {
        if c.join("line-tree").join("index.html").exists() {
            return Some(c);
        }
    }
    None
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

fn content_type_for(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" => "application/javascript; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "wasm" => "application/wasm",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jsonl" | "log" | "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn handle_http(
    mut stream: TcpStream,
    data_dir: &Path,
    source_dir: Option<&Path>,
    web_dir: Option<&Path>,
) -> io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let target = parts.next().unwrap_or("/");

    let mut range_header: Option<String> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("Range") {
                range_header = Some(v.trim().to_string());
            }
        }
    }

    if target == "/api/manifest" {
        let mut files = Vec::new();
        for dir_opt in [Some(data_dir), source_dir] {
            if let Some(d) = dir_opt {
                if let Ok(rd) = fs::read_dir(d) {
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
            }
        }
        files.sort();
        files.dedup();
        let mut body = String::from("{\"files\":[");
        for (i, f) in files.iter().enumerate() {
            if i > 0 {
                body.push(',');
            }
            body.push('"');
            body.push_str(&f.replace('\\', "\\\\").replace('"', "\\\""));
            body.push('"');
        }
        body.push_str("]}");
        return send_bytes(
            &mut stream,
            "200 OK",
            "application/json; charset=utf-8",
            body.as_bytes(),
            method == "HEAD",
        );
    }

    if let Some(sub) = target
        .strip_prefix("/dataset/")
        .or_else(|| target.strip_prefix("/data/"))
    {
        let Some(rel) = sanitize_rel_path(sub) else {
            return send_bytes(&mut stream, "400 Bad Request", "text/plain", b"Bad path", false);
        };
        let primary = data_dir.join(&rel);
        let chosen = if primary.is_file() {
            primary
        } else if let Some(sd) = source_dir {
            let alt = sd.join(&rel);
            if alt.is_file() {
                alt
            } else {
                primary
            }
        } else {
            primary
        };
        return serve_file_with_range(
            &mut stream,
            &chosen,
            range_header.as_deref(),
            method == "HEAD",
        );
    }

    // Check data_dir directly for static-site files (e.g. manifest.json, datasets.json, datasets/*, leaves/*).
    let path_only = target.split('?').next().unwrap_or("/");
    if path_only != "/" && path_only != "/index.html" {
        if let Some(rel) = sanitize_rel_path(path_only) {
            let candidate = data_dir.join(&rel);
            if candidate.is_file() {
                return serve_file_with_range(
                    &mut stream,
                    &candidate,
                    range_header.as_deref(),
                    method == "HEAD",
                );
            }
        }
    }

    // Serve viewer assets from web_dir.
    if let Some(wd) = web_dir {
        let rel_str = match target.split('?').next().unwrap_or("/") {
            "/" | "/index.html" => "line-tree/index.html",
            "/ecdc.wasm" => "ecdc.wasm",
            "/wasm-bridge.js" => "wasm-bridge.js",
            other => other.trim_start_matches('/'),
        };
        if let Some(rel) = sanitize_rel_path(rel_str) {
            // Check `web/line-tree/<rel>` FIRST so `styles.css` resolves to `web/line-tree/styles.css`
            // rather than the parent Studio `web/styles.css`.
            let nested = wd.join("line-tree").join(&rel);
            let direct = wd.join(&rel);
            let chosen = if nested.is_file() {
                Some(nested)
            } else if direct.is_file() {
                Some(direct)
            } else {
                None
            };
            if let Some(path) = chosen {
                return serve_file_with_range(
                    &mut stream,
                    &path,
                    range_header.as_deref(),
                    method == "HEAD",
                );
            }
        }
    }

    send_bytes(&mut stream, "404 Not Found", "text/plain", b"Not Found", false)
}

fn send_bytes(
    stream: &mut TcpStream,
    status: &str,
    ctype: &str,
    body: &[u8],
    head_only: bool,
) -> io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status,
        ctype,
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    if !head_only {
        stream.write_all(body)?;
    }
    stream.flush()
}

fn serve_file_with_range(
    stream: &mut TcpStream,
    path: &Path,
    range_hdr: Option<&str>,
    head_only: bool,
) -> io::Result<()> {
    let Ok(mut f) = File::open(path) else {
        return send_bytes(stream, "404 Not Found", "text/plain", b"Not Found", head_only);
    };
    let total = f.metadata()?.len();
    let ctype = content_type_for(path);

    if let Some(r) = range_hdr.and_then(|h| h.strip_prefix("bytes=")) {
        if let Some((s_str, e_str)) = r.split_once('-') {
            let start: u64 = s_str.trim().parse().unwrap_or(0);
            let end: u64 = if e_str.trim().is_empty() {
                total.saturating_sub(1)
            } else {
                e_str
                    .trim()
                    .parse::<u64>()
                    .unwrap_or(total.saturating_sub(1))
                    .min(total.saturating_sub(1))
            };
            if start < total && start <= end {
                let len = (end - start + 1) as usize;
                let mut buf = vec![0u8; len];
                if !head_only {
                    f.seek(SeekFrom::Start(start))?;
                    f.read_exact(&mut buf)?;
                }
                let hdr = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Type: {}\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nAccept-Ranges: bytes\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
                    ctype, len, start, end, total
                );
                stream.write_all(hdr.as_bytes())?;
                if !head_only {
                    stream.write_all(&buf)?;
                }
                return stream.flush();
            }
        }
    }

    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        ctype, total
    );
    stream.write_all(hdr.as_bytes())?;
    if !head_only {
        io::copy(&mut f, stream)?;
    }
    stream.flush()
}
