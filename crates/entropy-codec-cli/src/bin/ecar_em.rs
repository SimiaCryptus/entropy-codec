//! In-place monotonic-shrink `.ecar` EM-training optimization + Global MDL pruning (`ecar optimize`).
//!
//! Pipeline:
//! 1. **Copy once & fast seek-scan:** Copy `<input.ecar>` to a single working scratch file
//!    `<output>.em-work` and index every `.sfx` entry's `(data_offset, current_len, allocated_capacity)`
//!    probing only the first 256 bytes of each `.sfx` header, then print the Initial Codec Bank Table.
//! 2. **Worst-Compressed Outlier Seeding (`--num-seeds`, default 10):**
//!    - Decode a random pool (`--seed-pool`, default 2000) and train a fast order-6 base model.
//!    - Iteratively pick the **largest, least-compressed** outlier (`score = enc * (enc / raw)`),
//!      train a lightweight non-LZ77 order-6 seed model on it, and re-score the pool via fast
//!      `Lockstep` `symbol_surprisal` so every seed targets a distinct regime.
//! 3. **Fast Surprisal-Clustered Expanding-Sample EM (`--generations`, default 8, `2k -> 50k`):**
//!    - Geometrically expand the random sample each generation.
//!    - **E-step (parallel fast surprisal):** Assign every sampled article to its lowest-surprisal
//!      cluster codec among the EM bank (so immature seeds actually grow into large, homogeneous
//!      domain clusters instead of starving against a 4096-state existing codec!).
//!    - **Cross-codec PCA:** Log `eff_dim_95` and merge/prune near-duplicate clusters (`cos > 0.97`).
//!    - **M-step (parallel):** Retrain each cluster at `--order 6` on its attributed articles.
//! 4. **Mature Compilation + PCA-Guided Interleaved Discovery:**
//!    - Compile every surviving EM cluster as a full `--order 6`, `--max-states` (default 4096)
//!      codec with 64 KiB / 512-match LZ77 (matching/beating existing archive codecs).
//!    - Also run `InterleavedOptimizer` over the non-LZ77 continuous cluster models to build a
//!      PCA-discovered multi-way `.ecic` (with 64 KiB orthogonal LZ77) for mixed-regime articles.
//! 5. **Fast Pre-Screened Full-Archive In-Place Overwrite (`[apply]`):**
//!    - Pre-screen all candidates per article via fast `symbol_surprisal` (top-2 candidates) and
//!      run full encoding only on the top-2, overwriting in-place whenever `new_sfx < current_len`.
//! 6. **Global MDL Backward-Elimination Pruning & Compaction:**
//!    - Prune ANY codec (new or existing) whose `model_bytes > migration_payload_delta`, print
//!      the Final Codec Bank Table, and stream-compact into `<output.ecar>`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

use entropy_codec::{
    decode_varint, encode_archive_header, encode_archive_record_header, mine_preset_dictionary,
    parse_archive_header, train_filename_codec, CodeStrategy, CodecConfig, CompiledCodec,
    CostTable, Framing, InterleaveContextPolicy, InterleavedCodec, InterleavedOptimizer,
    Lz77Config, MarkovConfig, MarkovTrainer, OptimizedScheme, OptimizerConfig, PcaConfig,
    PcaPreprocess, ECAR_FLAG_EXECUTABLE, ECAR_HEADER_PREFIX_LEN,
};

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Deterministic zero-dependency xorshift64* PRNG.
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn sample_indices_sorted(&mut self, n: usize, k: usize) -> Vec<usize> {
        if k >= n {
            return (0..n).collect();
        }
        let mut chosen = BTreeSet::new();
        for j in (n - k)..n {
            let t = (self.next_u64() as usize) % (j + 1);
            if !chosen.insert(t) {
                chosen.insert(j);
            }
        }
        chosen.into_iter().collect()
    }
}

enum CodecSlot {
    Single(CompiledCodec),
    Interleaved(InterleavedCodec),
}

impl CodecSlot {
    fn is_interleaved(&self) -> bool {
        matches!(self, CodecSlot::Interleaved(_))
    }

    fn ext(&self) -> &'static str {
        if self.is_interleaved() {
            ".ecic"
        } else {
            ".ecdc"
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        match self {
            CodecSlot::Single(c) => c.to_bytes(),
            CodecSlot::Interleaved(ic) => ic.to_bytes(),
        }
    }

    fn encode_eos(&self, plaintext: &[u8]) -> Result<Vec<u8>, String> {
        match self {
            CodecSlot::Single(c) => {
                if matches!(c.alphabet(), entropy_codec::AlphabetKind::Words { .. }) {
                    c.encode_words_eos(plaintext)
                        .map(|(b, _)| b)
                        .map_err(|e| e.to_string())
                } else {
                    c.encode_bytes_eos(plaintext).map_err(|e| e.to_string())
                }
            }
            CodecSlot::Interleaved(ic) => ic.encode_bytes_eos(plaintext).map_err(|e| e.to_string()),
        }
    }

    fn decode_eos(&self, encoded: &[u8]) -> Result<Vec<u8>, String> {
        match self {
            CodecSlot::Single(c) => {
                if matches!(c.alphabet(), entropy_codec::AlphabetKind::Words { .. }) {
                    c.decode_words_eos(encoded).map_err(|e| e.to_string())
                } else {
                    c.decode_bytes_eos(encoded).map_err(|e| e.to_string())
                }
            }
            CodecSlot::Interleaved(ic) => ic.decode_bytes_eos(encoded).map_err(|e| e.to_string()),
        }
    }
}

struct RawRecord {
    name: String,
    executable: bool,
    data_offset: u64,
    data_len: u64,
}

struct SfxSlot {
    name: String,
    executable: bool,
    data_offset: u64,
    current_len: usize,
    allocated_capacity: usize,
    orig_codec_id: String,
    codec_id: String,
    compact_shebang: bool,
    interpreter: String,
    migrated_bytes: Option<Vec<u8>>,
}

/// High-compression LZ77 config (192 KiB window = 128 KiB preset dict + 64 KiB local window,
/// still using 5 distance bucket bits, with 512 max match).
fn high_ratio_lz77() -> Lz77Config {
    Lz77Config::default()
        .with_window_size(196_608)
        .with_max_match(512)
}

fn read_varint_from_reader<R: Read>(r: &mut R) -> Result<Option<u64>, String> {
    let mut buf = [0u8; 10];
    let mut len = 0usize;
    loop {
        let mut b = [0u8; 1];
        match r.read(&mut b) {
            Ok(0) => {
                if len == 0 {
                    return Ok(None);
                }
                return Err("Unexpected EOF while reading ECAR varint".into());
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
            Err(e) => return Err(format!("I/O error reading varint: {e}")),
        }
    }
}

fn scan_ecar_records(path: &Path, quiet: bool) -> Result<(CompiledCodec, Vec<RawRecord>), String> {
    let mut f = File::open(path).map_err(|e| format!("Failed to open {:?}: {e}", path))?;
    let mut prefix = [0u8; ECAR_HEADER_PREFIX_LEN];
    f.read_exact(&mut prefix)
        .map_err(|e| format!("Failed to read ECAR header: {e}"))?;
    let name_codec_len = u32::from_le_bytes([prefix[6], prefix[7], prefix[8], prefix[9]]) as usize;
    let mut hdr_buf = vec![0u8; ECAR_HEADER_PREFIX_LEN + name_codec_len];
    hdr_buf[..ECAR_HEADER_PREFIX_LEN].copy_from_slice(&prefix);
    f.read_exact(&mut hdr_buf[ECAR_HEADER_PREFIX_LEN..])
        .map_err(|e| format!("Failed to read ECAR name codec: {e}"))?;
    let (hdr, _) = parse_archive_header(&hdr_buf).map_err(|e| e.to_string())?;

    let mut records = Vec::new();
    let mut reader = BufReader::with_capacity(128 * 1024, f);
    let t0 = Instant::now();
    loop {
        let mut flag_b = [0u8; 1];
        match reader.read(&mut flag_b) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => return Err(format!("I/O error reading record flags: {e}")),
        }
        let executable = (flag_b[0] & ECAR_FLAG_EXECUTABLE) != 0;
        let enc_name_len = read_varint_from_reader(&mut reader)?
            .ok_or("Unexpected EOF reading enc_name_len")? as usize;
        let mut enc_name = vec![0u8; enc_name_len];
        reader
            .read_exact(&mut enc_name)
            .map_err(|e| format!("Failed to read enc_name: {e}"))?;
        let name_bytes = hdr
            .name_codec
            .decode_bytes_eos(&enc_name)
            .map_err(|e| format!("Failed to decode archive filename: {e}"))?;
        let name = String::from_utf8(name_bytes)
            .map_err(|_| "Archive entry filename is not valid UTF-8")?;

        let data_len = read_varint_from_reader(&mut reader)?
            .ok_or("Unexpected EOF reading data_len")?;
        let data_offset = reader
            .stream_position()
            .map_err(|e| format!("Failed to get stream position: {e}"))?;
        reader
            .seek(SeekFrom::Current(data_len as i64))
            .map_err(|e| format!("Failed to seek past payload for '{}': {e}", name))?;

        records.push(RawRecord {
            name,
            executable,
            data_offset,
            data_len,
        });
        if !quiet && records.len() % 50_000 == 0 {
            eprintln!(
                "  [scan] indexed {} records ({:.1}s)...",
                records.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    Ok((hdr.name_codec, records))
}

fn read_slice_at(f: &mut File, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; len];
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Seek error at {offset}: {e}"))?;
    f.read_exact(&mut buf)
        .map_err(|e| format!("Read error ({len} B at {offset}): {e}"))?;
    Ok(buf)
}

fn parse_sfx_header<'a>(
    raw: &'a [u8],
    alias_to_codec: &BTreeMap<String, String>,
) -> Option<(String, bool, String, &'a [u8])> {
    if raw.len() < 3 || raw[0] != b'#' || raw[1] != b'!' {
        return None;
    }
    let nl = raw.iter().take(4096).position(|&b| b == b'\n')?;
    let line = std::str::from_utf8(&raw[2..nl]).ok()?.trim_end_matches('\r').trim();
    let payload = &raw[nl + 1..];

    if !line.contains(' ') {
        let alias = line.rsplit('/').next()?;
        if let Some(cid) = alias_to_codec.get(alias) {
            return Some((cid.clone(), true, "/usr/bin/env -S ecdc".to_string(), payload));
        }
        return None;
    }

    let tokens: Vec<&str> = line.split_whitespace().collect();
    for (idx, &tok) in tokens.iter().enumerate() {
        if (tok == "--codec" || tok == "-c") && idx + 1 < tokens.len() {
            let p = tokens[idx + 1].trim_matches('"').trim_matches('\'');
            let fname = p.rsplit('/').next()?;
            let cid = fname
                .strip_suffix(".ecdc")
                .or_else(|| fname.strip_suffix(".ecic"))?;
            let interp = if line.starts_with("/usr/bin/env -S ecdc") {
                "/usr/bin/env -S ecdc".to_string()
            } else {
                tokens[0].to_string()
            };
            return Some((cid.to_string(), false, interp, payload));
        }
    }
    None
}

fn parse_alias_wrapper(raw: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(raw).ok()?;
    if !text.starts_with("#!/bin/sh") {
        return None;
    }
    for tok in text.split_whitespace() {
        let clean = tok.trim_matches('"').trim_matches('\'');
        if clean.ends_with(".ecdc") || clean.ends_with(".ecic") {
            let fname = clean.rsplit('/').next()?;
            let cid = fname
                .strip_suffix(".ecdc")
                .or_else(|| fname.strip_suffix(".ecic"))?;
            return Some(cid.to_string());
        }
    }
    None
}

fn make_compact_shebang(entry_name: &str, alias_id: &str) -> Vec<u8> {
    let clean = entry_name.trim_start_matches("./");
    let depth = clean.chars().filter(|&c| c == '/').count();
    let rel = if depth == 0 {
        format!("./{alias_id}")
    } else {
        format!("{}{}", "../".repeat(depth), alias_id)
    };
    format!("#!{rel}\n").into_bytes()
}

fn make_full_shebang(interp: &str, codec_id: &str, is_interleaved: bool) -> Vec<u8> {
    let subcmd = if is_interleaved {
        "interleave-decode"
    } else {
        "decode"
    };
    let ext = if is_interleaved { ".ecic" } else { ".ecdc" };
    format!("#!{interp} {subcmd} --skip-shebang --codec codecs/{codec_id}{ext}\n").into_bytes()
}

fn make_alias_wrapper(codec_id: &str, is_interleaved: bool) -> Vec<u8> {
    let subcmd = if is_interleaved {
        "interleave-decode"
    } else {
        "decode"
    };
    let ext = if is_interleaved { ".ecic" } else { ".ecdc" };
    format!(
        "#!/bin/sh\nexec ecdc {subcmd} --skip-shebang --codec \"$(dirname \"$0\")/codecs/{codec_id}{ext}\" \"$@\"\n"
    )
    .into_bytes()
}

fn parse_strategy(s: &str) -> Result<CodeStrategy, String> {
    match s.to_ascii_lowercase().as_str() {
        "huffman" | "canonical" => Ok(CodeStrategy::CanonicalHuffman),
        "range" => Ok(CodeStrategy::Range),
        "arith" | "arithmetic" => Ok(CodeStrategy::Arithmetic),
        other => Err(format!("Unknown strategy '{other}' (expected range, huffman, arith)")),
    }
}

/// Fast total surprisal in bits for a byte slice under a compiled codec (no LZ77 or range coding).
#[inline]
fn fast_surprisal_bits(codec: &CompiledCodec, plain: &[u8]) -> f64 {
    let mut state = 0u32;
    let mut total = 0.0f64;
    for &b in plain {
        if let Ok((bits, next_s)) = codec.symbol_surprisal(state, b as u32) {
            total += bits;
            state = next_s;
        } else {
            total += 8.0;
        }
    }
    total
}

fn train_model_and_compile(
    docs: &[&[u8]],
    order: usize,
    max_states: usize,
    strategy: CodeStrategy,
    lz77: Option<Lz77Config>,
    min_context_count: u64,
) -> Result<CompiledCodec, String> {
    let mut mk_cfg = MarkovConfig::bytes(order);
    mk_cfg.max_states = max_states;
    mk_cfg.min_context_count = min_context_count;
    let mut trainer = MarkovTrainer::new(mk_cfg).map_err(|e| e.to_string())?;
    for d in docs {
        trainer.feed_bytes(d);
    }
    let model = trainer.build().map_err(|e| e.to_string())?;
    let mut ccfg = CodecConfig::huffman()
        .with_strategy(strategy)
        .with_framing(Framing::EosDelimited);
    if let Some(lz) = lz77 {
        ccfg = ccfg.with_lz77(lz);
    }
    CompiledCodec::compile(&model, ccfg).map_err(|e| e.to_string())
}

fn expanding_sample_size(
    g: usize,
    total_gens: usize,
    start_n: usize,
    end_n: usize,
    max_avail: usize,
) -> usize {
    let s0 = start_n.min(max_avail).max(1);
    let s1 = end_n.min(max_avail).max(s0);
    if total_gens <= 1 || s0 == s1 {
        return s1;
    }
    let frac = (g - 1) as f64 / (total_gens - 1) as f64;
    let ratio = (s1 as f64) / (s0 as f64);
    let val = (s0 as f64) * ratio.powf(frac);
    (val.round() as usize).clamp(s0, s1)
}

pub fn cmd_em_refine(args: &[String]) -> Result<(), String> {
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut generations: usize = 8;
    let mut num_seeds: usize = 10;
    let mut seed_pool_size: usize = 2000;
    let mut sample_start: usize = 2000;
    let mut sample_end: usize = 50_000;
    let mut order: usize = 6;
    let mut max_states: usize = 4096;
    let mut max_k: usize = 4;
    let mut strategy = CodeStrategy::Range;
    let mut use_lz77 = true;
    let mut enable_interleave = true;
    let mut max_train_bytes: usize = 8 * 1024 * 1024;
    let mut min_cluster_files: usize = 25;
    let mut prng_seed: u64 = 42;
    let mut workers: usize = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    let mut verify = false;
    let mut mdl_gate = true;
    let mut prune_only = false;
    let mut quiet = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output_path = Some(PathBuf::from(args.get(i).ok_or("Missing value for -o")?));
            }
            "--generations" | "--iters" => {
                i += 1;
                generations = args
                    .get(i)
                    .ok_or("Missing value for --generations/--iters")?
                    .parse()
                    .map_err(|_| "Invalid --generations/--iters")?;
            }
            "--num-seeds" | "--seeds" => {
                i += 1;
                num_seeds = args
                    .get(i)
                    .ok_or("Missing value for --num-seeds")?
                    .parse()
                    .map_err(|_| "Invalid --num-seeds")?;
            }
            "--seed-pool" => {
                i += 1;
                seed_pool_size = args
                    .get(i)
                    .ok_or("Missing value for --seed-pool")?
                    .parse()
                    .map_err(|_| "Invalid --seed-pool")?;
            }
            "--sample-start" => {
                i += 1;
                sample_start = args
                    .get(i)
                    .ok_or("Missing value for --sample-start")?
                    .parse()
                    .map_err(|_| "Invalid --sample-start")?;
            }
            "--sample-end" => {
                i += 1;
                sample_end = args
                    .get(i)
                    .ok_or("Missing value for --sample-end")?
                    .parse()
                    .map_err(|_| "Invalid --sample-end")?;
            }
            "--order" => {
                i += 1;
                order = args
                    .get(i)
                    .ok_or("Missing value for --order")?
                    .parse()
                    .map_err(|_| "Invalid --order")?;
            }
            "--max-states" => {
                i += 1;
                max_states = args
                    .get(i)
                    .ok_or("Missing value for --max-states")?
                    .parse()
                    .map_err(|_| "Invalid --max-states")?;
            }
            "--max-k" => {
                i += 1;
                max_k = args
                    .get(i)
                    .ok_or("Missing value for --max-k")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --max-k")?
                    .clamp(2, 8);
            }
            "--strategy" => {
                i += 1;
                strategy = parse_strategy(args.get(i).ok_or("Missing value for --strategy")?)?;
            }
            "--lz77" => use_lz77 = true,
            "--no-lz77" => use_lz77 = false,
            "--interleave" => enable_interleave = true,
            "--no-interleave" => enable_interleave = false,
            "--sample-bytes" | "--max-train-bytes" => {
                i += 1;
                max_train_bytes = args
                    .get(i)
                    .ok_or("Missing value for --max-train-bytes")?
                    .parse()
                    .map_err(|_| "Invalid --max-train-bytes")?;
            }
            "--min-cluster-files" => {
                i += 1;
                min_cluster_files = args
                    .get(i)
                    .ok_or("Missing value for --min-cluster-files")?
                    .parse()
                    .map_err(|_| "Invalid --min-cluster-files")?;
            }
            "--seed" => {
                i += 1;
                prng_seed = args
                    .get(i)
                    .ok_or("Missing value for --seed")?
                    .parse()
                    .map_err(|_| "Invalid --seed")?;
            }
            "--workers" | "-j" => {
                i += 1;
                workers = args
                    .get(i)
                    .ok_or("Missing value for --workers")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --workers")?
                    .max(1);
            }
            "--min-gain-bytes" => {
                i += 1;
                let _: usize = args
                    .get(i)
                    .ok_or("Missing value for --min-gain-bytes")?
                    .parse()
                    .map_err(|_| "Invalid --min-gain-bytes")?;
            }
            "--verify" => verify = true,
            "--no-mdl-gate" => mdl_gate = false,
            "--mdl-gate" => mdl_gate = true,
            "--prune-only" => {
                prune_only = true;
                num_seeds = 0;
                generations = 0;
            }
            "-q" | "--quiet" => quiet = true,
            other if other.starts_with('-') => return Err(format!("Unknown flag: {other}")),
            p => input_path = Some(PathBuf::from(p)),
        }
        i += 1;
    }

    let input_path = input_path.ok_or("Missing <input.ecar>")?;
    let in_place_replace = output_path.is_none();
    let final_output_path = output_path.unwrap_or_else(|| input_path.clone());
    let write_target_path = if in_place_replace {
        PathBuf::from(format!("{}.opt-tmp", final_output_path.display()))
    } else {
        final_output_path.clone()
    };
    let t0 = Instant::now();
    let mut rng = Rng64::new(prng_seed);

    let input_size = fs::metadata(&input_path)
        .map_err(|e| format!("Failed to stat {:?}: {e}", input_path))?
        .len();

    // 1. Copy the .ecar file ONCE to a working scratch file
    let work_path = PathBuf::from(format!("{}.em-work", final_output_path.display()));
    if let Some(parent) = work_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {:?}: {e}", parent))?;
        }
    }
    if !quiet {
        eprintln!(
            "[init] copying {} ({:.2} MB) to working scratch file...",
            input_path.display(),
            input_size as f64 / 1e6
        );
    }
    fs::copy(&input_path, &work_path)
        .map_err(|e| format!("Failed to copy {:?} -> {:?}: {e}", input_path, work_path))?;
    let _work_guard = TempFileGuard(work_path.clone());

    // 2. Fast seek-scan index of the working file
    let (_orig_name_codec, records) = scan_ecar_records(&work_path, quiet)?;
    let mut work_file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&work_path)
        .map_err(|e| format!("Failed to open working file {:?}: {e}", work_path))?;

    let mut codecs: BTreeMap<String, CodecSlot> = BTreeMap::new();
    let mut alias_to_codec: BTreeMap<String, String> = BTreeMap::new();
    let mut codec_to_alias: BTreeMap<String, String> = BTreeMap::new();
    let mut next_alias_num: usize = 0;

    for rec in &records {
        if let Some(rest) = rec.name.strip_prefix("codecs/") {
            if let Some(cid) = rest.strip_suffix(".ecdc") {
                let raw = read_slice_at(&mut work_file, rec.data_offset, rec.data_len as usize)?;
                let c = CompiledCodec::from_bytes(&raw).map_err(|e| e.to_string())?;
                codecs.insert(cid.to_string(), CodecSlot::Single(c));
            } else if let Some(cid) = rest.strip_suffix(".ecic") {
                let raw = read_slice_at(&mut work_file, rec.data_offset, rec.data_len as usize)?;
                let ic = InterleavedCodec::from_bytes(&raw).map_err(|e| e.to_string())?;
                codecs.insert(cid.to_string(), CodecSlot::Interleaved(ic));
            }
        } else if !rec.name.contains('/') && rec.executable && rec.data_len <= 512 {
            let raw = read_slice_at(&mut work_file, rec.data_offset, rec.data_len as usize)?;
            if let Some(cid) = parse_alias_wrapper(&raw) {
                if let Ok(n) = rec.name.parse::<usize>() {
                    next_alias_num = next_alias_num.max(n + 1);
                }
                alias_to_codec.insert(rec.name.clone(), cid.clone());
                codec_to_alias.insert(cid, rec.name.clone());
            }
        }
    }

    if codecs.is_empty() {
        return Err("No codecs/*.ecdc or codecs/*.ecic found inside archive".into());
    }

    let original_codec_ids: BTreeSet<String> = codecs.keys().cloned().collect();
    let mut run_num: usize = 1;
    while original_codec_ids
        .iter()
        .any(|k| k.starts_with(&format!("opt-r{run_num}-")))
    {
        run_num += 1;
    }
    let run_prefix = format!("opt-r{run_num}");

    let mut sfx_slots: Vec<SfxSlot> = Vec::new();
    let mut passthrough: Vec<RawRecord> = Vec::new();
    let mut uses_compact_aliases = !alias_to_codec.is_empty();

    for rec in records {
        if rec.name.starts_with("codecs/") || alias_to_codec.contains_key(&rec.name) {
            continue;
        }
        if rec.name.ends_with(".sfx") && rec.data_len > 0 {
            let hdr_probe_len = (rec.data_len as usize).min(256);
            let probe = read_slice_at(&mut work_file, rec.data_offset, hdr_probe_len)?;
            if let Some((cid, is_compact, interp, _)) = parse_sfx_header(&probe, &alias_to_codec) {
                if codecs.contains_key(&cid) {
                    if is_compact {
                        uses_compact_aliases = true;
                    }
                    sfx_slots.push(SfxSlot {
                        name: rec.name,
                        executable: rec.executable,
                        data_offset: rec.data_offset,
                        current_len: rec.data_len as usize,
                        allocated_capacity: rec.data_len as usize,
                        orig_codec_id: cid.clone(),
                        codec_id: cid,
                        compact_shebang: is_compact,
                        interpreter: interp,
                        migrated_bytes: None,
                    });
                    continue;
                }
            }
        }
        passthrough.push(rec);
    }

    if sfx_slots.is_empty() {
        return Err("No decodable .sfx entries found in archive".into());
    }

    let initial_sfx_bytes: usize = sfx_slots.iter().map(|s| s.current_len).sum();
    if !quiet {
        eprintln!(
            "ecar optimize: {} ({} .sfx entries, {} initial codecs, {:.2} MB sfx payload) | order={}, states={}, seeds={}, gens={}, sample={}->{}, workers={} ({:.1}s init)",
            input_path.display(),
            sfx_slots.len(),
            codecs.len(),
            initial_sfx_bytes as f64 / 1e6,
            order,
            max_states,
            num_seeds,
            generations,
            sample_start.min(sfx_slots.len()),
            sample_end.min(sfx_slots.len()),
            workers,
            t0.elapsed().as_secs_f64()
        );
        print_codec_bank_table("Initial Codec Bank Analysis", &sfx_slots, &codecs);
    }

    let decode_slots = |work_file: &mut File,
                        indices: &[usize],
                        sfx_slots: &[SfxSlot],
                        codecs: &BTreeMap<String, CodecSlot>,
                        alias_to_codec: &BTreeMap<String, String>|
     -> Result<Vec<(usize, Vec<u8>, usize)>, String> {
        let mut out = Vec::with_capacity(indices.len());
        for &idx in indices {
            let slot = &sfx_slots[idx];
            let raw = read_slice_at(work_file, slot.data_offset, slot.current_len)?;
            let Some((cid, _, _, payload)) = parse_sfx_header(&raw, alias_to_codec) else {
                continue;
            };
            let Some(cslot) = codecs.get(&cid) else {
                continue;
            };
            if let Ok(plain) = cslot.decode_eos(payload) {
                if !plain.is_empty() {
                    out.push((idx, plain, slot.current_len));
                }
            }
        }
        Ok(out)
    };

    // 3. Stage A: Fast Outlier Seeding (continuous order-6 models, fast surprisal re-scoring!)
    let mut cluster_models: Vec<(String, CompiledCodec)> = Vec::new();
    let mut pool_docs: Vec<(usize, Vec<u8>, usize)> = Vec::new();
    let effective_seeds = if prune_only || num_seeds == 0 {
        0
    } else {
        num_seeds.min(sfx_slots.len())
    };

    if effective_seeds > 0 {
        let t_seed = Instant::now();
        let pool_n = seed_pool_size
            .min(sfx_slots.len())
            .max(effective_seeds * 4)
            .min(sfx_slots.len());
        let pool_indices = rng.sample_indices_sorted(sfx_slots.len(), pool_n);
        if !quiet {
            eprintln!(
                "[seed] decoding random pool of {} articles to seed general + {} outlier cluster codecs (order={})...",
                pool_indices.len(),
                effective_seeds,
                order
            );
        }
        pool_docs = decode_slots(
            &mut work_file,
            &pool_indices,
            &sfx_slots,
            &codecs,
            &alias_to_codec,
        )?;

        // Lightweight baseline model (order<=4, 512 states, 1 MB cap) ONLY for ranking
        // outlier seeds — NOT entered into Gen 1 competition so 1-article seeds aren't starved!
        let mut base_slices: Vec<&[u8]> = Vec::new();
        let mut acc = 0usize;
        let base_cap = max_train_bytes.min(1_048_576);
        for (_, plain, _) in &pool_docs {
            if acc + plain.len() > base_cap && acc > 0 {
                break;
            }
            base_slices.push(plain.as_slice());
            acc += plain.len();
        }
        let baseline_scorer = train_model_and_compile(
            &base_slices,
            order.min(4),
            512,
            strategy,
            None,
            4,
        )?;

        // Track best per-article surprisal across baseline + picked outlier seeds (fast, no LZ77!)
        let mut best_bits: Vec<f64> = {
            let n_docs = pool_docs.len();
            let chunk_sz = (n_docs + workers - 1) / workers;
            thread::scope(|s| {
                let mut hs = Vec::new();
                for chunk in pool_docs.chunks(chunk_sz.max(1)) {
                    let g_ref = &baseline_scorer;
                    hs.push(s.spawn(move || {
                        chunk
                            .iter()
                            .map(|(_, plain, _)| fast_surprisal_bits(g_ref, plain))
                            .collect::<Vec<f64>>()
                    }));
                }
                let mut merged = Vec::with_capacity(n_docs);
                for h in hs {
                    merged.extend(h.join().unwrap_or_default());
                }
                merged
            })
        };

        // Seed 0 (`general`): pick a balanced ~64 KB sample of typical well-compressed articles
        // so `general` starts at the EXACT same data scale as each outlier seed in Gen 1!
        let mut typical_order: Vec<(usize, f64)> = pool_docs
            .iter()
            .enumerate()
            .filter(|(_, (_, plain, _))| plain.len() >= 1024)
            .map(|(p, (_, plain, _))| (p, best_bits[p] / (plain.len() as f64)))
            .collect();
        typical_order.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mid_start = typical_order.len() / 3;
        let mut general_seed_slices: Vec<&[u8]> = Vec::new();
        let mut gen_seed_bytes = 0usize;
        for &(p, _) in typical_order.iter().skip(mid_start) {
            let plain = pool_docs[p].1.as_slice();
            if gen_seed_bytes + plain.len() > 65_536 && gen_seed_bytes > 0 {
                break;
            }
            general_seed_slices.push(plain);
            gen_seed_bytes += plain.len();
        }
        if general_seed_slices.is_empty() && !pool_docs.is_empty() {
            general_seed_slices.push(pool_docs[0].1.as_slice());
        }
        let general_em = train_model_and_compile(
            &general_seed_slices,
            order,
            max_states.min(512),
            strategy,
            None,
            2,
        )?;
        cluster_models.push(("general".to_string(), general_em));

        let mut picked: BTreeSet<usize> = BTreeSet::new();
        for s_idx in 0..effective_seeds {
            // Pick largest, highest-surprisal (least compressed) outlier remaining in pool
            let mut best_pos: Option<usize> = None;
            let mut best_score = -1.0f64;
            for (p, (_, plain, _)) in pool_docs.iter().enumerate() {
                if picked.contains(&p) || plain.len() < 128 {
                    continue;
                }
                let b = best_bits[p];
                let raw = plain.len() as f64;
                let score = b * (b / (raw * 8.0));
                if score > best_score {
                    best_score = score;
                    best_pos = Some(p);
                }
            }
            let Some(pos) = best_pos else {
                break;
            };
            picked.insert(pos);
            let (slot_idx, ref seed_plain, _) = pool_docs[pos];
            let old_bpb = best_bits[pos] / (seed_plain.len() as f64);
            let seed_m = train_model_and_compile(
                &[seed_plain.as_slice()],
                order,
                max_states.min(512),
                strategy,
                None,
                2,
            )?;
            let new_bpb = fast_surprisal_bits(&seed_m, seed_plain) / (seed_plain.len() as f64);
            if !quiet {
                eprintln!(
                    "  [seed {}/{}] '{}' (raw={} B, surprisal {:.2} -> {:.2} bpb)",
                    s_idx + 1,
                    effective_seeds,
                    sfx_slots[slot_idx].name,
                    seed_plain.len(),
                    old_bpb,
                    new_bpb
                );
            }

            // Fast parallel surprisal re-scoring so next seed targets a different regime!
            let n_docs = pool_docs.len();
            let chunk_sz = (n_docs + workers - 1) / workers;
            let new_bits: Vec<f64> = thread::scope(|s| {
                let mut hs = Vec::new();
                for chunk in pool_docs.chunks(chunk_sz.max(1)) {
                    let m_ref = &seed_m;
                    hs.push(s.spawn(move || {
                        chunk
                            .iter()
                            .map(|(_, plain, _)| fast_surprisal_bits(m_ref, plain))
                            .collect::<Vec<f64>>()
                    }));
                }
                let mut merged = Vec::with_capacity(n_docs);
                for h in hs {
                    merged.extend(h.join().unwrap_or_default());
                }
                merged
            });
            for (p, &nb) in new_bits.iter().enumerate() {
                if nb < best_bits[p] {
                    best_bits[p] = nb;
                }
            }

            cluster_models.push((format!("s{s_idx}"), seed_m));
        }

        if !quiet {
            eprintln!(
                "[seed] initialized {} equal-scale EM cluster seeds (1 general + {} outliers) in {:.1}s",
                cluster_models.len(),
                cluster_models.len().saturating_sub(1),
                t_seed.elapsed().as_secs_f64()
            );
        }
    }

    // 4. Stage B: Fast Surprisal-Clustered Expanding-Sample EM (`2k -> 50k`, 8 generations)
    //    Gen 1 uses mean-centered surprisal across equal-scale seeds so every outlier seed
    //    captures its natural domain neighborhood; Gen 2..G use exact raw surprisal!
    let mut final_cluster_docs: Vec<(String, usize, Vec<Vec<u8>>)> = Vec::new();
    let mut final_corpus_docs: Vec<Vec<u8>> = Vec::new();
    let mut final_sample_total = 0usize;
    let em_train_cap = max_train_bytes.min(1_572_864); // 1.5 MB per cluster during fast EM
    let em_states = max_states.min(1024);

    for gen in 1..=generations {
        if cluster_models.is_empty() {
            break;
        }
        let t_gen = Instant::now();
        let samp_n = expanding_sample_size(
            gen,
            generations,
            sample_start,
            sample_end,
            sfx_slots.len(),
        );
        let samp_indices = rng.sample_indices_sorted(sfx_slots.len(), samp_n);
        if !quiet {
            eprintln!(
                "[gen {}/{}] decoding {} sampled articles ({} EM clusters)...",
                gen,
                generations,
                samp_indices.len(),
                cluster_models.len()
            );
        }
        let samp_docs = decode_slots(
            &mut work_file,
            &samp_indices,
            &sfx_slots,
            &codecs,
            &alias_to_codec,
        )?;
        if samp_docs.is_empty() {
            break;
        }

        // Parallel fast surprisal E-step across all EM cluster models (~10x faster than LZ77!)
        let n_docs = samp_docs.len();
        let k_cur = cluster_models.len();
        let chunk_sz = (n_docs + workers - 1) / workers;
        let assign: Vec<(usize, f64, f64)> = if gen == 1 && k_cur >= 2 {
            // Gen 1 warm-start: compute full bpb matrix & assign by mean-centered surprisal
            // so every equal-scale seed captures its genuine nearest-neighbor domain cluster!
            let bpb_rows: Vec<Vec<f64>> = thread::scope(|s| {
                let mut hs = Vec::new();
                for chunk in samp_docs.chunks(chunk_sz.max(1)) {
                    let cm_ref = &cluster_models;
                    hs.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for (_, plain, _) in chunk {
                            let inv = 1.0 / (plain.len().max(1) as f64);
                            let mut row = Vec::with_capacity(cm_ref.len());
                            for (_, m) in cm_ref {
                                row.push(fast_surprisal_bits(m, plain) * inv);
                            }
                            local.push(row);
                        }
                        local
                    }));
                }
                let mut merged = Vec::with_capacity(n_docs);
                for h in hs {
                    merged.extend(h.join().unwrap_or_default());
                }
                merged
            });
            let mut means = vec![0.0f64; k_cur];
            for row in &bpb_rows {
                for (k, &v) in row.iter().enumerate() {
                    means[k] += v;
                }
            }
            for m in &mut means {
                *m /= n_docs.max(1) as f64;
            }
            bpb_rows
                .iter()
                .enumerate()
                .map(|(dp, row)| {
                    let raw_len = samp_docs[dp].1.len() as f64;
                    let base_b = row[0] * raw_len;
                    let mut best_k = 0usize;
                    let mut best_centered = f64::INFINITY;
                    for (k, &v) in row.iter().enumerate() {
                        let centered = v - means[k];
                        if centered < best_centered {
                            best_centered = centered;
                            best_k = k;
                        }
                    }
                    (best_k, row[best_k] * raw_len, base_b)
                })
                .collect()
        } else {
            thread::scope(|s| {
                let mut hs = Vec::new();
                for chunk in samp_docs.chunks(chunk_sz.max(1)) {
                    let cm_ref = &cluster_models;
                    hs.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for (_, plain, _) in chunk {
                            let base_b = fast_surprisal_bits(&cm_ref[0].1, plain);
                            let mut best_k = 0usize;
                            let mut best_b = base_b;
                            for (k, (_, m)) in cm_ref.iter().enumerate().skip(1) {
                                let b = fast_surprisal_bits(m, plain);
                                if b < best_b {
                                    best_b = b;
                                    best_k = k;
                                }
                            }
                            local.push((best_k, best_b, base_b));
                        }
                        local
                    }));
                }
                let mut merged = Vec::with_capacity(n_docs);
                for h in hs {
                    merged.extend(h.join().unwrap_or_default());
                }
                merged
            })
        };

        let mut cluster_pos: Vec<Vec<usize>> = vec![Vec::new(); k_cur];
        let mut total_raw = 0usize;
        let mut total_base_bits = 0.0f64;
        let mut total_best_bits = 0.0f64;
        for (dp, &(wk, bb, base_b)) in assign.iter().enumerate() {
            total_raw += samp_docs[dp].1.len();
            total_base_bits += base_b;
            total_best_bits += bb;
            cluster_pos[wk].push(dp);
        }

        // Dynamic pruning threshold scaled to sample size
        let dyn_min = min_cluster_files.min((n_docs / 100).max(5));
        let mut train_jobs: Vec<(String, Vec<usize>)> = Vec::new();
        let mut pruned = 0usize;
        for (k, pos_list) in cluster_pos.into_iter().enumerate() {
            if k > 0 && pos_list.len() < dyn_min {
                pruned += 1;
                continue;
            }
            if !pos_list.is_empty() {
                train_jobs.push((cluster_models[k].0.clone(), pos_list));
            }
        }

        // Parallel M-step: retrain each surviving cluster at full `order` with fast EM budget
        let retrained: Vec<(String, Result<CompiledCodec, String>)> = thread::scope(|s| {
            let mut hs = Vec::new();
            for (tag, pos_list) in &train_jobs {
                let samp_ref = &samp_docs;
                hs.push(s.spawn(move || {
                    let mut slices: Vec<&[u8]> = Vec::new();
                    let mut acc = 0usize;
                    for &dp in pos_list {
                        let b = samp_ref[dp].1.as_slice();
                        if acc + b.len() > em_train_cap && acc > 0 {
                            break;
                        }
                        slices.push(b);
                        acc += b.len();
                    }
                    let res = train_model_and_compile(&slices, order, em_states, strategy, None, 3);
                    (tag.clone(), res)
                }));
            }
            hs.into_iter()
                .map(|h| h.join().expect("EM M-step worker panicked"))
                .collect()
        });

        let mut next_models: Vec<(String, CompiledCodec)> = Vec::new();
        let mut next_job_positions: Vec<Vec<usize>> = Vec::new();
        for ((tag, res), (_, pos_list)) in retrained.into_iter().zip(train_jobs.into_iter()) {
            if let Ok(m) = res {
                next_models.push((tag, m));
                next_job_positions.push(pos_list);
            }
        }

        // Cross-codec PCA redundancy check & deduplication (cos > 0.985 in PC loading space)
        let mut pca_deduped = 0usize;
        let mut pca_dim95 = 0usize;
        let mut pc1_pct = 0.0f64;
        let mut pc2_pct = 0.0f64;
        if next_models.len() >= 2 {
            let mut pca_sample = Vec::new();
            for (_, plain, _) in samp_docs.iter().take(64) {
                if pca_sample.len() + plain.len() > 64 * 1024 && !pca_sample.is_empty() {
                    break;
                }
                pca_sample.extend_from_slice(plain);
            }
            if pca_sample.len() >= 256 {
                let bank_vec: Vec<CompiledCodec> =
                    next_models.iter().map(|(_, m)| m.clone()).collect();
                if let Ok(table) = CostTable::from_bytes(&bank_vec, &pca_sample) {
                    let pca = table.run_pca(&PcaConfig {
                        preprocess: PcaPreprocess::RowCentered,
                        window_size: 16,
                        max_components: 6,
                        compute_scores: false,
                    });
                    pca_dim95 = pca.effective_dimensions(0.95);
                    pc1_pct = pca.explained_variance_ratio.first().copied().unwrap_or(0.0) * 100.0;
                    pc2_pct = pca.explained_variance_ratio.get(1).copied().unwrap_or(0.0) * 100.0;
                    let rank = pca.rank();
                    if rank >= 1 && gen >= 2 {
                        let mut keep = vec![true; next_models.len()];
                        for a in 0..next_models.len() {
                            if !keep[a] {
                                continue;
                            }
                            let la = &pca.codec_loadings[a];
                            let na: f64 = la.iter().map(|&v| v * v).sum::<f64>().sqrt();
                            if na < 1e-9 {
                                continue;
                            }
                            for b in (a + 1)..next_models.len() {
                                if !keep[b] {
                                    continue;
                                }
                                let lb = &pca.codec_loadings[b];
                                let nb: f64 = lb.iter().map(|&v| v * v).sum::<f64>().sqrt();
                                if nb < 1e-9 {
                                    continue;
                                }
                                let dot: f64 = la.iter().zip(lb.iter()).map(|(&x, &y)| x * y).sum();
                                if dot / (na * nb) > 0.985 {
                                    keep[b] = false;
                                    pca_deduped += 1;
                                }
                            }
                        }
                        if pca_deduped > 0 {
                            let mut fm = Vec::new();
                            let mut fp = Vec::new();
                            for ((m, p), k_flag) in next_models
                                .into_iter()
                                .zip(next_job_positions.into_iter())
                                .zip(keep.into_iter())
                            {
                                if k_flag {
                                    fm.push(m);
                                    fp.push(p);
                                }
                            }
                            next_models = fm;
                            next_job_positions = fp;
                        }
                    }
                }
            }
        }

        let base_bpb = total_base_bits / total_raw.max(1) as f64;
        let best_bpb = total_best_bits / total_raw.max(1) as f64;
        let gain_pct = 100.0 * (base_bpb - best_bpb) / base_bpb.max(1e-9);
        if !quiet {
            eprintln!(
                "  [gen {}/{}] sample={} | surprisal {:.3} -> {:.3} bpb ({:+.2}% gain) | clusters={} (pruned {}, pca_dedup {}) | PCA dim95={} (PC1={:.1}% PC2={:.1}%) | {:.1}s",
                gen,
                generations,
                n_docs,
                base_bpb,
                best_bpb,
                gain_pct,
                next_models.len(),
                pruned,
                pca_deduped,
                pca_dim95,
                pc1_pct,
                pc2_pct,
                t_gen.elapsed().as_secs_f64()
            );
            let mut parts = Vec::new();
            for ((tag, _), pos_list) in next_models.iter().zip(next_job_positions.iter()) {
                parts.push(format!("{tag}:{}", pos_list.len()));
            }
            eprintln!("    clusters: {}", parts.join(" | "));
        }

        if gen == generations {
            // Save final cluster training docs (capped at max_train_bytes per cluster)
            // plus a full-corpus sample for the order-N replacement codec.
            final_cluster_docs.clear();
            final_sample_total = n_docs;
            for ((tag, _), pos_list) in next_models.iter().zip(next_job_positions.iter()) {
                let mut docs_vec = Vec::new();
                let mut acc = 0usize;
                for &dp in pos_list {
                    let d = &samp_docs[dp].1;
                    if acc + d.len() > max_train_bytes && acc > 0 {
                        break;
                    }
                    docs_vec.push(d.clone());
                    acc += d.len();
                }
                final_cluster_docs.push((tag.clone(), pos_list.len(), docs_vec));
            }
            final_corpus_docs.clear();
            let mut c_acc = 0usize;
            for (_, plain, _) in &samp_docs {
                if c_acc + plain.len() > max_train_bytes && c_acc > 0 {
                    break;
                }
                final_corpus_docs.push(plain.clone());
                c_acc += plain.len();
            }
        }

        cluster_models = next_models;
    }

    // 4b. Compile mature order-6 cluster codecs with MDL-adaptive state budgets + 64K LZ77
    //     + a full-corpus order-6 general replacement codec
    //     + PCA-guided multi-way InterleavedCodec (.ecic) with 64K orthogonal LZ77!
    let mut new_apply_candidates: Vec<(String, Option<CompiledCodec>)> = Vec::new();
    let lz_cfg_opt = if use_lz77 { Some(high_ratio_lz77()) } else { None };

    if !final_cluster_docs.is_empty() {
        let t_comp = Instant::now();
        if !quiet {
            eprintln!(
                "[compile] compiling {} mature order-{} cluster codecs + 1 full-corpus codec (max_states={}, lz77={}) in parallel...",
                final_cluster_docs.len(),
                order,
                max_states,
                use_lz77
            );
        }
        // Build compilation jobs: (tag, target_states, docs_ref, surprisal_model_opt)
        let mut comp_jobs: Vec<(String, usize, &[Vec<u8>], Option<CompiledCodec>)> = Vec::new();
        for ((tag, count, docs_vec), (_, surp_m)) in
            final_cluster_docs.iter().zip(cluster_models.iter())
        {
            let share = (*count as f64) / (final_sample_total.max(1) as f64);
            let target_states = if share >= 0.25 {
                max_states
            } else if share >= 0.10 {
                (max_states / 2).max(512)
            } else {
                (max_states / 4).max(512)
            };
            comp_jobs.push((tag.clone(), target_states, docs_vec.as_slice(), Some(surp_m.clone())));
        }
        if !final_corpus_docs.is_empty() && final_cluster_docs.len() >= 2 {
            comp_jobs.push((
                "corpus".to_string(),
                max_states,
                final_corpus_docs.as_slice(),
                None,
            ));
        }

        let compiled_clusters: Vec<(String, usize, Option<CompiledCodec>, Result<CompiledCodec, String>)> =
            thread::scope(|s| {
                let mut hs = Vec::new();
                for (tag, target_states, docs_slice, surp_opt) in comp_jobs {
                    hs.push(s.spawn(move || {
                        let slices: Vec<&[u8]> = docs_slice.iter().map(|v| v.as_slice()).collect();
                        let res = train_model_and_compile(
                            &slices,
                            order,
                            target_states,
                            strategy,
                            lz_cfg_opt,
                            3,
                        )
                        .and_then(|c| {
                            if lz_cfg_opt.is_some() {
                                let dict_cap = if target_states >= max_states {
                                    131_072
                                } else {
                                    65_536
                                };
                                let dict = mine_preset_dictionary(&slices, dict_cap);
                                if !dict.is_empty() {
                                    return c.with_lz77_preset_dict(dict).map_err(|e| e.to_string());
                                }
                            }
                            Ok(c)
                        });
                        (tag, target_states, surp_opt, res)
                    }));
                }
                hs.into_iter()
                    .map(|h| h.join().expect("compile worker panicked"))
                    .collect()
            });

        for (tag, target_states, surp_opt, res) in compiled_clusters {
            if let Ok(c) = res {
                let cid = format!("{run_prefix}-o{order}-{tag}");
                if uses_compact_aliases && !codec_to_alias.contains_key(&cid) {
                    let alias = next_alias_num.to_string();
                    next_alias_num += 1;
                    alias_to_codec.insert(alias.clone(), cid.clone());
                    codec_to_alias.insert(cid.clone(), alias);
                }
                let model_kb = c.to_bytes().len() as f64 / 1024.0;
                let dict_kb = c.lz77_preset_dict().len() as f64 / 1024.0;
                if !quiet {
                    eprintln!(
                        "  [compile] {} ({} states, dict={:.1} KB, total={:.1} KB)",
                        cid, target_states, dict_kb, model_kb
                    );
                }
                // If no EM surprisal model was paired (e.g., full-corpus), use `c` itself for scoring
                let surp_for_apply = surp_opt.or_else(|| Some(c.clone()));
                codecs.insert(cid.clone(), CodecSlot::Single(c));
                new_apply_candidates.push((cid, surp_for_apply));
            }
        }
        if !quiet {
            eprintln!(
                "  [compile] ready {} codecs in {:.1}s",
                new_apply_candidates.len(),
                t_comp.elapsed().as_secs_f64()
            );
        }
    }

    // PCA-guided multi-way InterleavedOptimizer discovery over continuous cluster models
    let mut pca_multiway_ids: Vec<String> = Vec::new();
    if enable_interleave && cluster_models.len() >= 2 && !pool_docs.is_empty() {
        let t_pca = Instant::now();
        let opt_bank: Vec<CompiledCodec> = cluster_models.iter().map(|(_, m)| m.clone()).collect();
        let mut disc_sample = Vec::new();
        for (_, plain, _) in pool_docs.iter().take(64) {
            if disc_sample.len() + plain.len() > 128 * 1024 && !disc_sample.is_empty() {
                break;
            }
            disc_sample.extend_from_slice(plain);
        }
        if disc_sample.len() >= 256 {
            let opt_cfg = OptimizerConfig {
                max_k: max_k.min(opt_bank.len()),
                framing: Framing::EosDelimited,
                context_policy: InterleaveContextPolicy::Lockstep,
                lz77: lz_cfg_opt,
                pca_config: PcaConfig {
                    preprocess: PcaPreprocess::RowCentered,
                    window_size: 16,
                    max_components: 8,
                    compute_scores: false,
                },
                ..OptimizerConfig::default()
            };
            if let Ok(opt_res) =
                InterleavedOptimizer::optimize_bytes(&opt_bank, &disc_sample, &opt_cfg)
            {
                if let OptimizedScheme::Interleaved {
                    codec_indices,
                    codec,
                } = opt_res.scheme
                {
                    let cid = format!("{run_prefix}-pca-k{}", codec_indices.len());
                    if uses_compact_aliases && !codec_to_alias.contains_key(&cid) {
                        let alias = next_alias_num.to_string();
                        let _ = next_alias_num;
                        alias_to_codec.insert(alias.clone(), cid.clone());
                        codec_to_alias.insert(cid.clone(), alias);
                    }
                    if !quiet {
                        eprintln!(
                            "[pca-discover] built {} (K={}, golomb_k={}, lz77={}, eff_dim_95={}) | sample {} B -> {} B (saved {} B vs best single, {:.1}s)",
                            cid,
                            codec_indices.len(),
                            codec.config().length_golomb_k,
                            codec.config().lz77.is_some(),
                            opt_res.pca.effective_dimensions(0.95),
                            opt_res.best_single_bytes,
                            opt_res.encoded_bytes,
                            opt_res.net_savings_bytes,
                            t_pca.elapsed().as_secs_f64()
                        );
                    }
                    codecs.insert(cid.clone(), CodecSlot::Interleaved(codec));
                    pca_multiway_ids.push(cid);
                }
            }
        }
    }

    // 5. Stage C: Fast Surprisal-Pre-Screened Full-Archive In-Place Overwrite Pass
    let mut total_saved_bytes: usize = 0;
    let mut total_overwrites: usize = 0;
    let total_slots = sfx_slots.len();
    let t_apply = Instant::now();

    if !new_apply_candidates.is_empty() || !pca_multiway_ids.is_empty() {
        if !quiet {
            eprintln!(
                "[apply] evaluating {} cluster + {} PCA interleaved codecs across all {} entries (top-2 pre-screen, {} workers)...",
                new_apply_candidates.len(),
                pca_multiway_ids.len(),
                total_slots,
                workers
            );
        }

        let batch_size = 1024usize;
        let mut last_log = Instant::now();

        for batch_start in (0..total_slots).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(total_slots);
            let mut batch_raws: Vec<(usize, Vec<u8>)> = Vec::with_capacity(batch_end - batch_start);
            for idx in batch_start..batch_end {
                let slot = &sfx_slots[idx];
                let raw = read_slice_at(&mut work_file, slot.data_offset, slot.current_len)?;
                batch_raws.push((idx, raw));
            }

            let b_len = batch_raws.len();
            let chunk_sz = (b_len + workers - 1) / workers;
            let winners: Vec<Result<Option<(usize, String, Vec<u8>)>, String>> = thread::scope(|s| {
                let mut handles = Vec::new();
                for chunk in batch_raws.chunks(chunk_sz.max(1)) {
                    let slots_ref = &sfx_slots;
                    let codecs_ref = &codecs;
                    let cands_ref = &new_apply_candidates;
                    let multi_ref = &pca_multiway_ids;
                    let a2c_ref = &alias_to_codec;
                    let c2a_ref = &codec_to_alias;
                    handles.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for (idx, raw) in chunk {
                            let slot = &slots_ref[*idx];
                            let Some((cur_cid, _, _, cur_payload)) =
                                parse_sfx_header(raw, a2c_ref)
                            else {
                                local.push(Ok(None));
                                continue;
                            };
                            let Some(cur_codec) = codecs_ref.get(&cur_cid) else {
                                local.push(Ok(None));
                                continue;
                            };
                            let plain = match cur_codec.decode_eos(cur_payload) {
                                Ok(p) => p,
                                Err(e) => {
                                    local.push(Err(format!(
                                        "decode failed for '{}' (codec='{}', sfx_len={}, payload_len={}): {}",
                                        slot.name, cur_cid, raw.len(), cur_payload.len(), e
                                    )));
                                    continue;
                                }
                            };

                            // Fast surprisal pre-screen to pick top-2 cluster codecs
                            let mut scored: Vec<(usize, f64)> = Vec::with_capacity(cands_ref.len());
                            for (ci, (_, surp_opt)) in cands_ref.iter().enumerate() {
                                let b = if let Some(sm) = surp_opt {
                                    fast_surprisal_bits(sm, &plain)
                                } else {
                                    0.0
                                };
                                scored.push((ci, b));
                            }
                            scored.sort_by(|a, b| a.1.total_cmp(&b.1));
                            scored.truncate(2);

                            let mut best_cid: Option<String> = None;
                            let mut best_sfx: Option<Vec<u8>> = None;
                            let mut best_payload: Option<Vec<u8>> = None;

                            // Test top-2 cluster codecs + any PCA multi-way .ecic (only on >= 2 KB files
                            // where interleaved regime-switching overhead can pay off)
                            let try_ids = scored
                                .into_iter()
                                .map(|(ci, _)| cands_ref[ci].0.as_str())
                                .chain(
                                    multi_ref
                                        .iter()
                                        .filter(|_| plain.len() >= 2048)
                                        .map(|s| s.as_str()),
                                );

                            for cid in try_ids {
                                let cand_codec = &codecs_ref[cid];
                                let Ok(enc) = cand_codec.encode_eos(&plain) else {
                                    continue;
                                };
                                let hdr = if slot.compact_shebang {
                                    make_compact_shebang(&slot.name, &c2a_ref[cid])
                                } else {
                                    make_full_shebang(
                                        &slot.interpreter,
                                        cid,
                                        cand_codec.is_interleaved(),
                                    )
                                };
                                let tot = hdr.len() + enc.len();
                                let cur_best =
                                    best_sfx.as_ref().map(|v| v.len()).unwrap_or(slot.current_len);
                                if tot < cur_best {
                                    let mut buf = Vec::with_capacity(tot);
                                    buf.extend_from_slice(&hdr);
                                    buf.extend_from_slice(&enc);
                                    best_cid = Some(cid.to_string());
                                    best_sfx = Some(buf);
                                    best_payload = Some(enc);
                                }
                            }

                            if let (Some(ncid), Some(nsfx), Some(npay)) =
                                (best_cid, best_sfx, best_payload)
                            {
                                if verify {
                                    match codecs_ref[&ncid].decode_eos(&npay) {
                                        Ok(dec) if dec == plain => {}
                                        Ok(_) => {
                                            local.push(Err(format!(
                                                "Lossless verification failed for '{}' under '{}'",
                                                slot.name, ncid
                                            )));
                                            continue;
                                        }
                                        Err(e) => {
                                            local.push(Err(e));
                                            continue;
                                        }
                                    }
                                }
                                local.push(Ok(Some((*idx, ncid, nsfx))));
                            } else {
                                local.push(Ok(None));
                            }
                        }
                        local
                    }));
                }
                let mut merged = Vec::with_capacity(b_len);
                for h in handles {
                    merged.extend(h.join().expect("apply worker panicked"));
                }
                merged
            });

            for res in winners {
                if let Some((idx, new_cid, new_sfx)) = res? {
                    let slot = &mut sfx_slots[idx];
                    debug_assert!(new_sfx.len() < slot.current_len);
                    debug_assert!(new_sfx.len() <= slot.allocated_capacity);
                    work_file
                        .seek(SeekFrom::Start(slot.data_offset))
                        .map_err(|e| format!("In-place seek error: {e}"))?;
                    work_file
                        .write_all(&new_sfx)
                        .map_err(|e| format!("In-place overwrite error: {e}"))?;
                    total_saved_bytes += slot.current_len - new_sfx.len();
                    slot.current_len = new_sfx.len();
                    slot.codec_id = new_cid;
                    total_overwrites += 1;
                }
            }

            let processed = batch_end;
            if !quiet && (last_log.elapsed().as_secs_f64() >= 2.0 || processed == total_slots) {
                let dt = t_apply.elapsed().as_secs_f64().max(1e-6);
                let rate = processed as f64 / dt;
                let eta = (total_slots - processed) as f64 / rate.max(1e-6);
                eprintln!(
                    "  [apply] {}/{} ({:.1}%) | {} improved | saved {:.2} MB | {:.0} entries/s | ETA {:.0}s",
                    processed,
                    total_slots,
                    100.0 * processed as f64 / total_slots as f64,
                    total_overwrites,
                    total_saved_bytes as f64 / 1e6,
                    rate,
                    eta
                );
                last_log = Instant::now();
            }
        }
        work_file.flush().map_err(|e| format!("Flush error: {e}"))?;
    }

    // 6. Stage D: Global MDL Backward-Elimination Pruning across ALL codecs (new + existing)
    let mut rejected_new_cids: BTreeSet<String> = BTreeSet::new();
    if mdl_gate {
        if !quiet && total_overwrites > 0 {
            print_codec_bank_table("Pre-Pruning Codec Bank Analysis", &sfx_slots, &codecs);
        }
        prune_codecs_global_mdl(
            &mut sfx_slots,
            &codecs,
            &alias_to_codec,
            &codec_to_alias,
            &mut work_file,
            &input_path,
            &rejected_new_cids,
            workers,
            verify,
            quiet,
        )?;
        let _ = &mut rejected_new_cids;
    }

    let mut surviving_cids: BTreeSet<String> = BTreeSet::new();
    for slot in &sfx_slots {
        surviving_cids.insert(slot.codec_id.clone());
    }

    if !quiet {
        print_codec_bank_table("Final Codec Bank Analysis (Post-Pruning)", &sfx_slots, &codecs);
        eprintln!(
            "[compact] pruning to {} surviving codecs and compacting -> {}...",
            surviving_cids.len(),
            final_output_path.display()
        );
    }

    // Phase 2C (Tier A): Physically co-locate .sfx entries by (winning EM cluster, title path)
    // for improved OS page-cache locality and topic-clustered sequential scans (100% O(1) intact).
    sfx_slots.sort_by(|a, b| a.codec_id.cmp(&b.codec_id).then_with(|| a.name.cmp(&b.name)));

    let mut final_names: Vec<String> = Vec::new();
    for cid in &surviving_cids {
        let ext = codecs[cid].ext();
        final_names.push(format!("codecs/{cid}{ext}"));
        if uses_compact_aliases {
            if let Some(alias) = codec_to_alias.get(cid) {
                final_names.push(alias.clone());
            }
        }
    }
    for slot in &sfx_slots {
        final_names.push(slot.name.clone());
    }
    for pt in &passthrough {
        if pt.name == "manifest.json" || pt.name == "index.json" {
            continue;
        }
        if pt.name == "redirects.json" && !surviving_cids.is_empty() {
            final_names.push("redirects.json.sfx".to_string());
        } else {
            final_names.push(pt.name.clone());
        }
    }

    let final_name_codec = train_filename_codec(&final_names, 2, 256, CodeStrategy::Range)
        .map_err(|e| e.to_string())?;
    let header_bytes = encode_archive_header(&final_name_codec);

    let out_file = File::create(&write_target_path)
        .map_err(|e| format!("Failed to create output {:?}: {e}", write_target_path))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
    writer
        .write_all(&header_bytes)
        .map_err(|e| format!("Write error: {e}"))?;

    for cid in &surviving_cids {
        let cslot = &codecs[cid];
        let cbytes = cslot.to_bytes();
        let cname = format!("codecs/{cid}{}", cslot.ext());
        let rec_hdr =
            encode_archive_record_header(&final_name_codec, &cname, cbytes.len() as u64, false)
                .map_err(|e| e.to_string())?;
        writer.write_all(&rec_hdr).map_err(|e| e.to_string())?;
        writer.write_all(&cbytes).map_err(|e| e.to_string())?;
    }

    if uses_compact_aliases {
        for cid in &surviving_cids {
            if let Some(alias) = codec_to_alias.get(cid) {
                let wrapper = make_alias_wrapper(cid, codecs[cid].is_interleaved());
                let rec_hdr = encode_archive_record_header(
                    &final_name_codec,
                    alias,
                    wrapper.len() as u64,
                    true,
                )
                .map_err(|e| e.to_string())?;
                writer.write_all(&rec_hdr).map_err(|e| e.to_string())?;
                writer.write_all(&wrapper).map_err(|e| e.to_string())?;
            }
        }
    }

    for slot in &sfx_slots {
        let data = if let Some(ref mb) = slot.migrated_bytes {
            mb.clone()
        } else {
            read_slice_at(&mut work_file, slot.data_offset, slot.current_len)?
        };
        let rec_hdr = encode_archive_record_header(
            &final_name_codec,
            &slot.name,
            data.len() as u64,
            slot.executable,
        )
        .map_err(|e| e.to_string())?;
        writer.write_all(&rec_hdr).map_err(|e| e.to_string())?;
        writer.write_all(&data).map_err(|e| e.to_string())?;
    }

    let mut copy_buf = vec![0u8; 256 * 1024];
    let mut stripped_json_bytes: u64 = 0;
    let mut stripped_json_names: Vec<&str> = Vec::new();
    for pt in &passthrough {
        // Strip legacy UI-only JSON manifests/indexes; .ecar readers page through the archive
        // directly and build an in-memory file index from the entropy-coded record headers.
        if pt.name == "manifest.json" || pt.name == "index.json" {
            stripped_json_bytes += pt.data_len;
            stripped_json_names.push(pt.name.as_str());
            continue;
        }
        if pt.name == "redirects.json" && !surviving_cids.is_empty() {
            let raw_redir = read_slice_at(&mut work_file, pt.data_offset, pt.data_len as usize)?;
            let mut best_sfx: Option<Vec<u8>> = None;
            let mut best_cid: Option<&str> = None;
            for cid in &surviving_cids {
                let codec = &codecs[cid];
                let Ok(enc) = codec.encode_eos(&raw_redir) else {
                    continue;
                };
                // Always verify lossless round-trip for metadata compression
                match codec.decode_eos(&enc) {
                    Ok(dec) if dec == raw_redir => {}
                    _ => continue,
                }
                let hdr = if uses_compact_aliases {
                    if let Some(alias) = codec_to_alias.get(cid) {
                        make_compact_shebang("redirects.json.sfx", alias)
                    } else {
                        make_full_shebang("/usr/bin/env", cid, codec.is_interleaved())
                    }
                } else {
                    make_full_shebang("/usr/bin/env", cid, codec.is_interleaved())
                };
                let tot = hdr.len() + enc.len();
                if tot < raw_redir.len()
                    && best_sfx.as_ref().map(|v| tot < v.len()).unwrap_or(true)
                {
                    let mut buf = Vec::with_capacity(tot);
                    buf.extend_from_slice(&hdr);
                    buf.extend_from_slice(&enc);
                    best_sfx = Some(buf);
                    best_cid = Some(cid.as_str());
                }
            }
            if let Some(sfx_data) = best_sfx {
                let rec_hdr = encode_archive_record_header(
                    &final_name_codec,
                    "redirects.json.sfx",
                    sfx_data.len() as u64,
                    true,
                )
                .map_err(|e| e.to_string())?;
                writer.write_all(&rec_hdr).map_err(|e| e.to_string())?;
                writer.write_all(&sfx_data).map_err(|e| e.to_string())?;
                if !quiet {
                    eprintln!(
                        "  [compact] compressed redirects.json -> redirects.json.sfx ({:.2} MB -> {:.2} MB, {:.2}x via {})",
                        raw_redir.len() as f64 / 1e6,
                        sfx_data.len() as f64 / 1e6,
                        raw_redir.len() as f64 / sfx_data.len().max(1) as f64,
                        best_cid.unwrap_or("?")
                    );
                }
                continue;
            }
        }
        let rec_hdr = encode_archive_record_header(
            &final_name_codec,
            &pt.name,
            pt.data_len,
            pt.executable,
        )
        .map_err(|e| e.to_string())?;
        writer.write_all(&rec_hdr).map_err(|e| e.to_string())?;
        work_file
            .seek(SeekFrom::Start(pt.data_offset))
            .map_err(|e| format!("Seek error: {e}"))?;
        let mut rem = pt.data_len;
        while rem > 0 {
            let n = (rem as usize).min(copy_buf.len());
            work_file
                .read_exact(&mut copy_buf[..n])
                .map_err(|e| format!("Read error: {e}"))?;
            writer.write_all(&copy_buf[..n]).map_err(|e| e.to_string())?;
            rem -= n as u64;
        }
    }

    if !quiet && !stripped_json_names.is_empty() {
        eprintln!(
            "  [compact] stripped legacy JSON ({}) -> saved {:.2} MB",
            stripped_json_names.join(", "),
            stripped_json_bytes as f64 / 1e6
        );
    }

    writer.flush().map_err(|e| format!("Flush error: {e}"))?;
    drop(writer);
    drop(work_file);

    if in_place_replace {
        fs::rename(&write_target_path, &final_output_path).map_err(|e| {
            let _ = fs::remove_file(&write_target_path);
            format!(
                "Failed to atomically replace {:?}: {e}",
                final_output_path
            )
        })?;
    }

    let output_size = fs::metadata(&final_output_path)
        .map_err(|e| format!("Failed to stat output: {e}"))?
        .len();
    let final_sfx_bytes: usize = sfx_slots.iter().map(|s| s.current_len).sum();

    if !quiet {
        eprintln!(
            "Compacted -> {} ({:.2} MB -> {:.2} MB) | sfx payload: {:.2} MB -> {:.2} MB (saved {:.2} MB across {} overwrites, {} surviving codecs, {:.1}s total)",
            final_output_path.display(),
            input_size as f64 / 1e6,
            output_size as f64 / 1e6,
            initial_sfx_bytes as f64 / 1e6,
            final_sfx_bytes as f64 / 1e6,
            (initial_sfx_bytes as isize - final_sfx_bytes as isize) as f64 / 1e6,
            total_overwrites,
            surviving_cids.len(),
            t0.elapsed().as_secs_f64()
        );
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Codec Bank Utilization Analysis & Global MDL Backward-Elimination Pruning
// ---------------------------------------------------------------------------

fn print_codec_bank_table(
    title: &str,
    sfx_slots: &[SfxSlot],
    codecs: &BTreeMap<String, CodecSlot>,
) {
    let total_files = sfx_slots.len();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut payloads: BTreeMap<&str, usize> = BTreeMap::new();
    for s in sfx_slots {
        *counts.entry(s.codec_id.as_str()).or_insert(0) += 1;
        *payloads.entry(s.codec_id.as_str()).or_insert(0) += s.current_len;
    }

    let mut rows: Vec<(&str, usize, usize, usize, &'static str)> = Vec::new();
    let mut total_model_bytes = 0usize;
    let mut total_payload_bytes = 0usize;
    for (cid, cslot) in codecs {
        let cnt = counts.get(cid.as_str()).copied().unwrap_or(0);
        if cnt == 0 {
            continue;
        }
        let pay = payloads.get(cid.as_str()).copied().unwrap_or(0);
        let mbytes = cslot.to_bytes().len();
        total_model_bytes += mbytes;
        total_payload_bytes += pay;
        rows.push((cid.as_str(), mbytes, cnt, pay, cslot.ext()));
    }
    rows.sort_by(|a, b| b.3.cmp(&a.3).then_with(|| b.2.cmp(&a.2)));

    eprintln!(
        "\n=== {} ({} active codecs | models={:.2} MB + payload={:.2} MB = {:.2} MB) ===",
        title,
        rows.len(),
        total_model_bytes as f64 / 1e6,
        total_payload_bytes as f64 / 1e6,
        (total_model_bytes + total_payload_bytes) as f64 / 1e6
    );
    eprintln!(
        "  {:<42} {:>8} {:>8} {:>7} {:>10} {:>8}  {}",
        "Codec", "ModelMB", "Files", "Share%", "PayloadMB", "AvgB", "Note"
    );
    for (cid, mbytes, cnt, pay, ext) in &rows {
        let share = if total_files > 0 {
            100.0 * (*cnt as f64) / (total_files as f64)
        } else {
            0.0
        };
        let avg = if *cnt > 0 { *pay / *cnt } else { 0 };
        let note = if *mbytes > *pay {
            "[MODEL > PAYLOAD]"
        } else if *mbytes * 4 > *pay {
            "[LOW UTIL]"
        } else {
            ""
        };
        let label = format!("{cid}{ext}");
        let short = if label.len() > 42 {
            &label[label.len() - 42..]
        } else {
            label.as_str()
        };
        eprintln!(
            "  {:<42} {:>8.2} {:>8} {:>6.2}% {:>10.2} {:>8}  {}",
            short,
            *mbytes as f64 / 1e6,
            cnt,
            share,
            *pay as f64 / 1e6,
            avg,
            note
        );
    }
    eprintln!();
}

fn prune_codecs_global_mdl(
    sfx_slots: &mut [SfxSlot],
    codecs: &BTreeMap<String, CodecSlot>,
    alias_to_codec: &BTreeMap<String, String>,
    codec_to_alias: &BTreeMap<String, String>,
    work_file: &mut File,
    input_path: &Path,
    rejected_new_cids: &BTreeSet<String>,
    workers: usize,
    verify: bool,
    quiet: bool,
) -> Result<(), String> {
    let mut active_cids: BTreeSet<String> = sfx_slots.iter().map(|s| s.codec_id.clone()).collect();
    if active_cids.len() <= 1 {
        return Ok(());
    }

    let mut model_sizes: BTreeMap<String, usize> = BTreeMap::new();
    for cid in &active_cids {
        model_sizes.insert(cid.clone(), codecs[cid].to_bytes().len());
    }

    let mut orig_file = if !rejected_new_cids.is_empty() {
        Some(
            File::open(input_path)
                .map_err(|e| format!("Failed to open {:?} for MDL prune: {e}", input_path))?,
        )
    } else {
        None
    };

    let mut tested_and_kept: BTreeSet<String> = BTreeSet::new();
    let mut total_pruned = 0usize;
    let mut total_net_saved: isize = 0;

    if !quiet {
        eprintln!(
            "[mdl-prune] evaluating {} active codecs for Global MDL backward-elimination...",
            active_cids.len()
        );
    }

    loop {
        if active_cids.len() <= 1 {
            break;
        }
        let mut owned_map: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut payload_map: BTreeMap<String, usize> = BTreeMap::new();
        for (idx, s) in sfx_slots.iter().enumerate() {
            owned_map.entry(s.codec_id.clone()).or_default().push(idx);
            *payload_map.entry(s.codec_id.clone()).or_insert(0) += s.current_len;
        }

        let mut candidates: Vec<(String, f64, usize, usize)> = Vec::new();
        for cid in &active_cids {
            if tested_and_kept.contains(cid) {
                continue;
            }
            let mbytes = model_sizes[cid];
            let pbytes = payload_map.get(cid).copied().unwrap_or(0);
            let nfiles = owned_map.get(cid).map(|v| v.len()).unwrap_or(0);
            if nfiles == 0 {
                continue;
            }
            if mbytes * 33 >= pbytes || nfiles <= 5000 {
                let ratio = (mbytes as f64) / (pbytes.max(1) as f64);
                candidates.push((cid.clone(), ratio, mbytes, nfiles));
            }
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

        let Some((cand_cid, _, model_bytes, nfiles)) = candidates.into_iter().next() else {
            break;
        };

        let owned_indices = owned_map.remove(&cand_cid).unwrap_or_default();
        let mut rem_ranked: Vec<String> = active_cids
            .iter()
            .filter(|&c| c != &cand_cid)
            .cloned()
            .collect();
        rem_ranked.sort_by(|a, b| {
            let pa = payload_map.get(a).copied().unwrap_or(0);
            let pb = payload_map.get(b).copied().unwrap_or(0);
            pb.cmp(&pa)
        });
        rem_ranked.truncate(6);

        let mut owned_raws: Vec<(usize, Vec<u8>)> = Vec::with_capacity(owned_indices.len());
        for &idx in &owned_indices {
            let s = &sfx_slots[idx];
            let raw = if let Some(ref mb) = s.migrated_bytes {
                mb.clone()
            } else {
                let reverted = s.codec_id == s.orig_codec_id
                    && s.current_len == s.allocated_capacity
                    && orig_file.is_some();
                if reverted {
                    read_slice_at(orig_file.as_mut().unwrap(), s.data_offset, s.current_len)?
                } else {
                    read_slice_at(work_file, s.data_offset, s.current_len)?
                }
            };
            owned_raws.push((idx, raw));
        }

        let n_own = owned_raws.len();
        let chunk_sz = (n_own + workers - 1) / workers;
        let migrated: Vec<Result<(usize, String, Vec<u8>, isize), String>> = thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk in owned_raws.chunks(chunk_sz.max(1)) {
                let slots_ref = &*sfx_slots;
                let codecs_ref = codecs;
                let a2c_ref = alias_to_codec;
                let c2a_ref = codec_to_alias;
                let rem_ref = &rem_ranked;
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for (idx, raw) in chunk {
                        let slot = &slots_ref[*idx];
                        let Some((cur_cid, _, _, cur_payload)) = parse_sfx_header(raw, a2c_ref)
                        else {
                            local.push(Err(format!(
                                "failed to parse sfx header for '{}' during MDL prune",
                                slot.name
                            )));
                            continue;
                        };
                        let plain = match codecs_ref[&cur_cid].decode_eos(cur_payload) {
                            Ok(p) => p,
                            Err(e) => {
                                local.push(Err(format!(
                                    "decode failed for '{}' ({cur_cid}) during MDL prune: {e}",
                                    slot.name
                                )));
                                continue;
                            }
                        };

                        let mut best_cid: Option<String> = None;
                        let mut best_sfx: Option<Vec<u8>> = None;
                        let mut best_pay: Option<Vec<u8>> = None;
                        for alt_cid in rem_ref {
                            let alt_codec = &codecs_ref[alt_cid];
                            let Ok(enc) = alt_codec.encode_eos(&plain) else {
                                continue;
                            };
                            let hdr = if slot.compact_shebang {
                                make_compact_shebang(&slot.name, &c2a_ref[alt_cid])
                            } else {
                                make_full_shebang(
                                    &slot.interpreter,
                                    alt_cid,
                                    alt_codec.is_interleaved(),
                                )
                            };
                            let tot = hdr.len() + enc.len();
                            if best_sfx.as_ref().map(|v| tot < v.len()).unwrap_or(true) {
                                let mut buf = Vec::with_capacity(tot);
                                buf.extend_from_slice(&hdr);
                                buf.extend_from_slice(&enc);
                                best_cid = Some(alt_cid.clone());
                                best_sfx = Some(buf);
                                best_pay = Some(enc);
                            }
                        }

                        let (Some(ncid), Some(nsfx), Some(npay)) = (best_cid, best_sfx, best_pay)
                        else {
                            local.push(Err(format!(
                                "no remaining codec could encode '{}' during MDL prune",
                                slot.name
                            )));
                            continue;
                        };
                        if verify {
                            match codecs_ref[&ncid].decode_eos(&npay) {
                                Ok(dec) if dec == plain => {}
                                _ => {
                                    local.push(Err(format!(
                                        "lossless verify failed for '{}' under '{ncid}' during MDL prune",
                                        slot.name
                                    )));
                                    continue;
                                }
                            }
                        }
                        let delta = nsfx.len() as isize - slot.current_len as isize;
                        local.push(Ok((*idx, ncid, nsfx, delta)));
                    }
                    local
                }));
            }
            let mut merged = Vec::with_capacity(n_own);
            for h in handles {
                merged.extend(h.join().expect("MDL prune worker panicked"));
            }
            merged
        });

        let mut mig_ok = Vec::with_capacity(n_own);
        let mut payload_delta: isize = 0;
        for r in migrated {
            let item = r?;
            payload_delta += item.3;
            mig_ok.push(item);
        }

        let net_savings = (model_bytes as isize) - payload_delta;
        if net_savings > 0 {
            for (idx, new_cid, new_sfx, _) in mig_ok {
                let slot = &mut sfx_slots[idx];
                let new_len = new_sfx.len();
                if new_len <= slot.allocated_capacity {
                    work_file
                        .seek(SeekFrom::Start(slot.data_offset))
                        .map_err(|e| format!("Seek error during MDL migration: {e}"))?;
                    work_file
                        .write_all(&new_sfx)
                        .map_err(|e| format!("Write error during MDL migration: {e}"))?;
                    slot.migrated_bytes = None;
                } else {
                    slot.migrated_bytes = Some(new_sfx);
                }
                slot.current_len = new_len;
                slot.codec_id = new_cid;
            }
            active_cids.remove(&cand_cid);
            total_pruned += 1;
            total_net_saved += net_savings;
            if !quiet {
                eprintln!(
                    "  [mdl-prune] PRUNED '{}' ({} files) | model={:.2} MB, payload_delta={:+.2} MB -> net saved {:.2} MB",
                    cand_cid,
                    nfiles,
                    model_bytes as f64 / 1e6,
                    payload_delta as f64 / 1e6,
                    net_savings as f64 / 1e6
                );
            }
        } else {
            tested_and_kept.insert(cand_cid.clone());
            if !quiet {
                eprintln!(
                    "  [mdl-prune] KEPT   '{}' ({} files) | model={:.2} MB, payload_delta={:+.2} MB (worth {:.2} MB net)",
                    cand_cid,
                    nfiles,
                    model_bytes as f64 / 1e6,
                    payload_delta as f64 / 1e6,
                    (-net_savings) as f64 / 1e6
                );
            }
        }
    }

    if total_pruned > 0 {
        work_file.flush().map_err(|e| format!("Flush error: {e}"))?;
        if !quiet {
            eprintln!(
                "[mdl-prune] pruned {} underutilized codecs, net archive reduction: {:.2} MB",
                total_pruned,
                total_net_saved as f64 / 1e6
            );
        }
    }

    Ok(())
}
