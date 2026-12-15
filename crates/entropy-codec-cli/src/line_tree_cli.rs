//! CLI commands and HTTP Range-capable viewer server for `ecdc line-tree`.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use entropy_codec::line_tree::{
    build_line_tree, build_multi_index_file, fingerprint_file, load_index_file,
    serialize_tree_json, EmRefinementMode, ExpansionOrder, FileLineSource, IndexedFileReader,
    LineTreeConfig, LineTreeMap, MultiFileIndexedReader, MultiFileLineSource, SourceFileEntry,
    SplitCriterion, WordExtractor, INLINE_ASSIGNMENT_LIMIT,
};
use entropy_codec::SmoothingStrategy;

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
  ecdc line-tree serve --dir <dataset_dir> [--source-dir <raw_data_dir>] [--host 127.0.0.1] [--port 7879]

BUILD OPTIONS:
  --ext <ext>                     When an input is a directory, include only *.<ext> files (e.g. jsonl)
  --index <path>                  Path to .ltidx index (auto-built if missing)
  -o, --out <path>                Output .ltree.json path (default: <input>.ltree.json)
  --map-out <path>                Output .ltmap path (default: <out_stem>.ltmap when N > 250k or flag given)
  --inline-assignments            Force inline leaf_order inside .ltree.json
  --models-dir <dir>              Save compiled per-node .ecdc codecs into <dir>
  --branching <K>                 Seed/child branching factor (default: 2)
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
  --no-prior                      Disable -log2(pi_k) cluster prior in E-step
  --criterion <mode>              mdl | data-bits | heldout (default: mdl)
  --model-weight <W>              MDL dictionary-size weight (default: 1.0)
  --min-gain-bits <B>             Min bit gain to accept split
  --min-rel-gain <R>              Min relative bit gain (default: 0.02 for mdl, 0.05 for data-bits)
  --min-bpb-gain <G>              Min bits-per-byte gain (data-bits/heldout)
  --val-fraction <F>              Validation fraction for heldout criterion (default: 0.15)
  --expansion <mode>              best-first | dfs | bfs (default: best-first)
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
            "--branching" => {
                cfg.branching_factor = next_arg(args, &mut i, "--branching")?
                    .parse()
                    .map_err(|_| "invalid --branching")?;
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

    cfg.em_mode = match em_mode_str.as_str() {
        "hard" => EmRefinementMode::Hard,
        "soft" => EmRefinementMode::Soft { temperature },
        other => return Err(format!("unknown --em-mode '{}'", other)),
    };

    if let Some(m) = target_nodes {
        cfg.max_nodes = Some(m.max(1));
        cfg.max_leaves = cfg.max_leaves.max(m);
        if !explicit_max_depth {
            cfg.max_depth = cfg.max_depth.max(16);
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

    let t0 = Instant::now();
    let mut tree = if files.len() == 1 {
        let source = FileLineSource::new(files[0].clone(), index)
            .map_err(|e| format!("failed to open '{}': {}", files[0].display(), e))?;
        build_line_tree(&source, &src_name, Some(idx_name), &cfg)
            .map_err(|e| format!("line-tree build failed: {}", e))?
    } else {
        let entries = match built_entries {
            Some(e) => e,
            None => build_entries_for_existing_index(&files, &index)?,
        };
        let source = MultiFileLineSource::new(files.clone(), entries, index)
            .map_err(|e| format!("failed to open multi-file source: {}", e))?;
        build_line_tree(&source, &src_name, Some(idx_name), &cfg)
            .map_err(|e| format!("line-tree build failed: {}", e))?
    };

    // Optionally save per-node .ecdc codecs.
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
    let candidates = [
        PathBuf::from("web"),
        PathBuf::from("Tools/tools/entropy-codec/web"),
    ];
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

    if let Some(sub) = target.strip_prefix("/data/") {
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

    // Serve viewer assets from web_dir.
    if let Some(wd) = web_dir {
        let rel_str = match target.split('?').next().unwrap_or("/") {
            "/" | "/index.html" => "line-tree/index.html",
            "/ecdc.wasm" => "ecdc.wasm",
            "/wasm-bridge.js" => "wasm-bridge.js",
            other => other.trim_start_matches('/'),
        };
        if let Some(rel) = sanitize_rel_path(rel_str) {
            let direct = wd.join(&rel);
            let nested = wd.join("line-tree").join(&rel);
            let chosen = if direct.is_file() {
                Some(direct)
            } else if nested.is_file() {
                Some(nested)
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
