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
    decode_index_block, decode_varint, default_filename_lz77, mine_preset_dictionary,
    parse_archive_header, train_filename_codec_with_lz77, train_multiscale_codecs_bytes,
    AlphabetKind, BoundaryFidelity, ByteBpeTokenizer, CodeStrategy, CodecConfig, CodecFamily,
    CodecRestrictions, CompiledCodec, CostTable, EcarV2StreamWriter, Framing, InputCoder,
    InterleaveContextPolicy, InterleaveRoutingMode, InterleavedCodec, InterleavedOptimizer,
    LanguagePhaseConfig, Lz77Config, Lz77Policy, MarkovConfig, MarkovTrainer, MultiscaleEmConfig,
    MuxPhaseConfig, MuxSelectorCoding, NeuralConfig, NeuralPhaseConfig, OptimizedScheme,
    OptimizerConfig, PcaConfig, PcaPreprocess, SpeedProfile, Tokenizer, TopicAttributionMode,
    TopicalPhaseConfig, WordDictionary, WordSlices, ECAR_FLAG_EXECUTABLE, ECAR_HEADER_PREFIX_LEN,
    ECAR_INDEX_BLOCK_SIZE, ECAR_VERSION_V1,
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
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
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
    Single(CompiledCodec, Option<ByteBpeTokenizer>),
    Interleaved(InterleavedCodec, Option<ByteBpeTokenizer>),
}

impl CodecSlot {
    fn is_interleaved(&self) -> bool {
        matches!(self, CodecSlot::Interleaved(_, _))
    }

    fn ext(&self) -> &'static str {
        if self.is_interleaved() {
            ".ecic"
        } else {
            ".ecdc"
        }
    }

    fn bpe(&self) -> Option<&ByteBpeTokenizer> {
        match self {
            CodecSlot::Single(_, b) | CodecSlot::Interleaved(_, b) => b.as_ref(),
        }
    }

    fn has_bpe(&self) -> bool {
        self.bpe().is_some()
    }

    fn to_bytes(&self) -> Vec<u8> {
        match self {
            CodecSlot::Single(c, _) => c.to_bytes(),
            CodecSlot::Interleaved(ic, _) => ic.to_bytes(),
        }
    }

    fn bpe_bytes(&self) -> Option<Vec<u8>> {
        self.bpe().map(serialize_bpe)
    }

    fn total_model_bytes(&self) -> usize {
        self.to_bytes().len() + self.bpe_bytes().map(|b| b.len()).unwrap_or(0)
    }

    fn check_restrictions(&self, r: &CodecRestrictions) -> Result<(), Vec<String>> {
        match self {
            CodecSlot::Single(c, _) => r.check_compiled_codec(c),
            CodecSlot::Interleaved(ic, _) => r.check_interleaved_codec(ic),
        }
    }

    fn primary_strategy(&self) -> CodeStrategy {
        match self {
            CodecSlot::Single(c, _) => c.strategy(),
            CodecSlot::Interleaved(ic, _) => ic
                .codecs()
                .first()
                .map(|c| c.strategy())
                .unwrap_or(CodeStrategy::Range),
        }
    }

    fn primary_alphabet(&self) -> AlphabetKind {
        match self {
            CodecSlot::Single(c, _) => c.alphabet(),
            CodecSlot::Interleaved(ic, _) => ic.alphabet(),
        }
    }

    fn primary_order(&self) -> usize {
        match self {
            CodecSlot::Single(c, _) => c.order(),
            CodecSlot::Interleaved(ic, _) => {
                ic.codecs().iter().map(|c| c.order()).max().unwrap_or(6)
            }
        }
    }

    fn primary_states(&self) -> usize {
        match self {
            CodecSlot::Single(c, _) => c.num_states(),
            CodecSlot::Interleaved(ic, _) => ic
                .codecs()
                .iter()
                .map(|c| c.num_states())
                .max()
                .unwrap_or(1024),
        }
    }

    fn has_lz77(&self) -> bool {
        match self {
            CodecSlot::Single(c, _) => c.lz77().is_some(),
            CodecSlot::Interleaved(ic, _) => ic.config().lz77.is_some(),
        }
    }

    fn encode_eos(&self, plaintext: &[u8]) -> Result<Vec<u8>, String> {
        match self {
            CodecSlot::Single(c, bpe) => match c.alphabet() {
                AlphabetKind::Bytes => c.encode_bytes_eos(plaintext).map_err(|e| e.to_string()),
                AlphabetKind::Utf8 => {
                    let s = std::str::from_utf8(plaintext)
                        .map_err(|_| "input is not valid UTF-8 for Utf8 codec".to_string())?;
                    c.encode_str_eos(s).map_err(|e| e.to_string())
                }
                AlphabetKind::Tokens { .. } => {
                    let tok = bpe.as_ref().ok_or_else(|| {
                        "Tokens codec is missing its .bpe.txt tokenizer".to_string()
                    })?;
                    let syms = tok.encode_bytes(plaintext);
                    c.encode_symbols_eos(&syms).map_err(|e| e.to_string())
                }
                AlphabetKind::Words { .. } => c
                    .encode_words_eos(plaintext)
                    .map(|(b, _)| b)
                    .map_err(|e| e.to_string()),
            },
            CodecSlot::Interleaved(ic, bpe) => match ic.alphabet() {
                AlphabetKind::Bytes => ic.encode_bytes_eos(plaintext).map_err(|e| e.to_string()),
                AlphabetKind::Utf8 => {
                    let s = std::str::from_utf8(plaintext).map_err(|_| {
                        "input is not valid UTF-8 for Utf8 interleaved codec".to_string()
                    })?;
                    ic.encode_str_eos(s).map_err(|e| e.to_string())
                }
                AlphabetKind::Tokens { .. } => {
                    let tok = bpe.as_ref().ok_or_else(|| {
                        "Tokens interleaved codec is missing its .bpe.txt tokenizer".to_string()
                    })?;
                    let syms = tok.encode_bytes(plaintext);
                    ic.encode_symbols_eos(&syms).map_err(|e| e.to_string())
                }
                AlphabetKind::Words { .. } => ic
                    .encode_words_eos(plaintext)
                    .map(|(b, _)| b)
                    .map_err(|e| e.to_string()),
            },
        }
    }

    fn decode_eos(&self, encoded: &[u8]) -> Result<Vec<u8>, String> {
        match self {
            CodecSlot::Single(c, bpe) => match c.alphabet() {
                AlphabetKind::Bytes => c.decode_bytes_eos(encoded).map_err(|e| e.to_string()),
                AlphabetKind::Utf8 => c
                    .decode_str_eos(encoded)
                    .map(|s| s.into_bytes())
                    .map_err(|e| e.to_string()),
                AlphabetKind::Tokens { .. } => {
                    let tok = bpe.as_ref().ok_or_else(|| {
                        "Tokens codec is missing its .bpe.txt tokenizer".to_string()
                    })?;
                    let syms = c.decode_symbols_eos(encoded).map_err(|e| e.to_string())?;
                    tok.decode_bytes(&syms).map_err(|e| e.to_string())
                }
                AlphabetKind::Words { .. } => {
                    c.decode_words_eos(encoded).map_err(|e| e.to_string())
                }
            },
            CodecSlot::Interleaved(ic, bpe) => match ic.alphabet() {
                AlphabetKind::Bytes => ic.decode_bytes_eos(encoded).map_err(|e| e.to_string()),
                AlphabetKind::Utf8 => ic
                    .decode_str_eos(encoded)
                    .map(|s| s.into_bytes())
                    .map_err(|e| e.to_string()),
                AlphabetKind::Tokens { .. } => {
                    let tok = bpe.as_ref().ok_or_else(|| {
                        "Tokens interleaved codec is missing its .bpe.txt tokenizer".to_string()
                    })?;
                    let syms = ic.decode_symbols_eos(encoded).map_err(|e| e.to_string())?;
                    tok.decode_bytes(&syms).map_err(|e| e.to_string())
                }
                AlphabetKind::Words { .. } => {
                    ic.decode_words_eos(encoded).map_err(|e| e.to_string())
                }
            },
        }
    }
}

fn serialize_bpe(bpe: &ByteBpeTokenizer) -> Vec<u8> {
    let mut out = String::new();
    out.push_str("# entropy-codec ByteBpeTokenizer merges (left right -> 256 + line_idx)\n");
    for &(a, b) in bpe.merges() {
        out.push_str(&format!("{a} {b}\n"));
    }
    out.into_bytes()
}

fn parse_bpe_bytes(raw: &[u8]) -> Result<ByteBpeTokenizer, String> {
    let text = std::str::from_utf8(raw).map_err(|_| "BPE merges file is not valid UTF-8")?;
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
            .map_err(|_| format!("invalid BPE token ID on line {}", lineno + 1))?;
        let b: u32 = parts
            .next()
            .ok_or_else(|| format!("invalid BPE merge on line {}", lineno + 1))?
            .parse()
            .map_err(|_| format!("invalid BPE token ID on line {}", lineno + 1))?;
        merges.push((a, b));
    }
    ByteBpeTokenizer::from_merges(&merges).map_err(|e| e.to_string())
}

fn load_bpe_file(path: &Path) -> Result<ByteBpeTokenizer, String> {
    let raw = fs::read(path).map_err(|e| format!("Failed to read BPE file {:?}: {e}", path))?;
    parse_bpe_bytes(&raw)
}

fn train_bpe_from_docs(
    docs: &[&[u8]],
    target_vocab: u32,
    max_sample_bytes: usize,
) -> ByteBpeTokenizer {
    let mut sample = Vec::with_capacity(max_sample_bytes.min(262_144));
    if !docs.is_empty() {
        let total: usize = docs.iter().map(|d| d.len()).sum();
        if total <= max_sample_bytes {
            for d in docs {
                sample.extend_from_slice(d);
            }
        } else {
            // Evenly stride across docs so the learned BPE merges represent the full cluster
            let step = (docs.len() / 64).max(1);
            let per_doc_cap = (max_sample_bytes / 64).max(1024);
            for d in docs.iter().step_by(step) {
                let take = d
                    .len()
                    .min(per_doc_cap)
                    .min(max_sample_bytes - sample.len());
                sample.extend_from_slice(&d[..take]);
                if sample.len() >= max_sample_bytes {
                    break;
                }
            }
            if sample.len() < max_sample_bytes / 2 {
                for d in docs {
                    if sample.len() >= max_sample_bytes {
                        break;
                    }
                    let take = d.len().min(max_sample_bytes - sample.len());
                    sample.extend_from_slice(&d[..take]);
                }
            }
        }
    }
    ByteBpeTokenizer::train(&sample, target_vocab.max(256))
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
    if hdr.version == ECAR_VERSION_V1 {
        loop {
            let mut flag_b = [0u8; 1];
            match reader.read(&mut flag_b) {
                Ok(0) => break,
                Ok(_) => {}
                Err(e) => return Err(format!("I/O error reading record flags: {e}")),
            }
            let executable = (flag_b[0] & ECAR_FLAG_EXECUTABLE) != 0;
            let enc_name_len = read_varint_from_reader(&mut reader)?
                .ok_or("Unexpected EOF reading enc_name_len")?
                as usize;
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

            let data_len =
                read_varint_from_reader(&mut reader)?.ok_or("Unexpected EOF reading data_len")?;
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
    } else {
        // ECAR v2: read 1 KiB index blocks and walk their aligned length-delimited data blocks
        loop {
            let mut block = [0u8; ECAR_INDEX_BLOCK_SIZE];
            let mut filled = 0usize;
            while filled < ECAR_INDEX_BLOCK_SIZE {
                match reader.read(&mut block[filled..]) {
                    Ok(0) => {
                        if filled == 0 {
                            break;
                        }
                        return Err("Truncated ECAR v2 1 KiB index block".into());
                    }
                    Ok(n) => filled += n,
                    Err(e) => return Err(format!("I/O error reading ECAR v2 index block: {e}")),
                }
            }
            if filled == 0 {
                break;
            }
            let parsed = decode_index_block(&hdr.name_codec, &block)
                .map_err(|e| format!("Failed to decode ECAR v2 index block: {e}"))?;
            for entry in parsed.entries {
                let data_len = read_varint_from_reader(&mut reader)?
                    .ok_or("Unexpected EOF reading ECAR v2 data_len")?;
                let data_offset = reader
                    .stream_position()
                    .map_err(|e| format!("Failed to get stream position: {e}"))?;
                reader
                    .seek(SeekFrom::Current(data_len as i64))
                    .map_err(|e| {
                        format!("Failed to seek past payload for '{}': {e}", entry.name)
                    })?;

                let executable = entry.is_executable();
                records.push(RawRecord {
                    name: entry.name,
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
            if parsed.next_block_offset == 0 {
                break;
            }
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
    let line = std::str::from_utf8(&raw[2..nl])
        .ok()?
        .trim_end_matches('\r')
        .trim();
    let payload = &raw[nl + 1..];

    if !line.contains(' ') {
        let alias = line.rsplit('/').next()?;
        if let Some(cid) = alias_to_codec.get(alias) {
            return Some((
                cid.clone(),
                true,
                "/usr/bin/env -S ecdc".to_string(),
                payload,
            ));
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

fn make_full_shebang(interp: &str, codec_id: &str, is_interleaved: bool, has_bpe: bool) -> Vec<u8> {
    let subcmd = if is_interleaved {
        "interleave-decode"
    } else {
        "decode"
    };
    let ext = if is_interleaved { ".ecic" } else { ".ecdc" };
    if has_bpe {
        format!(
            "#!{interp} {subcmd} --skip-shebang --codec codecs/{codec_id}{ext} --bpe codecs/{codec_id}.bpe.txt\n"
        )
        .into_bytes()
    } else {
        format!("#!{interp} {subcmd} --skip-shebang --codec codecs/{codec_id}{ext}\n").into_bytes()
    }
}

fn make_alias_wrapper(codec_id: &str, is_interleaved: bool, has_bpe: bool) -> Vec<u8> {
    let subcmd = if is_interleaved {
        "interleave-decode"
    } else {
        "decode"
    };
    let ext = if is_interleaved { ".ecic" } else { ".ecdc" };
    if has_bpe {
        format!(
            "#!/bin/sh\nexec ecdc {subcmd} --skip-shebang --codec \"$(dirname \"$0\")/codecs/{codec_id}{ext}\" --bpe \"$(dirname \"$0\")/codecs/{codec_id}.bpe.txt\" \"$@\"\n"
        )
        .into_bytes()
    } else {
        format!(
            "#!/bin/sh\nexec ecdc {subcmd} --skip-shebang --codec \"$(dirname \"$0\")/codecs/{codec_id}{ext}\" \"$@\"\n"
        )
        .into_bytes()
    }
}

fn parse_strategy(s: &str) -> Result<CodeStrategy, String> {
    match s.to_ascii_lowercase().as_str() {
        "huffman" | "canonical" | "canonical-huffman" => Ok(CodeStrategy::CanonicalHuffman),
        "fuzzy" | "fuzzy-huffman" => Ok(CodeStrategy::FuzzyHuffman),
        "gilbert-moore" | "gm" => Ok(CodeStrategy::GilbertMoore),
        "garsia-wachs" | "gw" | "sort-preserving" => Ok(CodeStrategy::GarsiaWachs),
        "range" => Ok(CodeStrategy::Range),
        "arith" | "arithmetic" => Ok(CodeStrategy::Arithmetic),
        "neural" | "mlp" => Ok(CodeStrategy::Neural),
        other => Err(format!(
            "Unknown strategy '{other}' (expected range, huffman, fuzzy-huffman, arith, garsia-wachs, gilbert-moore, neural)"
        )),
    }
}

fn parse_boundary(s: &str) -> Result<BoundaryFidelity, String> {
    match s.to_ascii_lowercase().as_str() {
        "any" | "none" | "fractional" => Ok(BoundaryFidelity::Any),
        "bit" | "bit-boundary" | "prefix" | "prefix-free" => Ok(BoundaryFidelity::BitBoundary),
        "byte" | "byte-boundary" | "byte-aligned" => Ok(BoundaryFidelity::ByteBoundary),
        other => Err(format!(
            "Unknown --boundary '{other}' (expected any, bit, byte)"
        )),
    }
}

fn parse_profile(s: &str) -> Result<SpeedProfile, String> {
    match s.to_ascii_lowercase().as_str() {
        "fast" | "speed" => Ok(SpeedProfile::Fast),
        "balanced" | "default" => Ok(SpeedProfile::Balanced),
        "ratio" | "max-ratio" | "best" => Ok(SpeedProfile::Ratio),
        other => Err(format!(
            "Unknown --profile '{other}' (expected fast, balanced, ratio)"
        )),
    }
}

fn parse_family(s: &str) -> Result<CodecFamily, String> {
    match s.to_ascii_lowercase().as_str() {
        "mlp" | "neural" | "nn" | "attention" => Ok(CodecFamily::Neural),
        "arith" | "arithmetic" => Ok(CodecFamily::Arithmetic),
        "range" => Ok(CodecFamily::Range),
        "prefix" | "huffman" | "lut" => Ok(CodecFamily::Prefix),
        "interleave" | "interleaved" | "ecic" => Ok(CodecFamily::Interleaved),
        other => Err(format!(
            "Unknown family '{other}' (expected mlp, neural, arith, range, prefix, interleave)"
        )),
    }
}

fn parse_input_coder(s: &str) -> Result<InputCoder, String> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(InputCoder::Auto),
        "bytes" | "byte" | "raw" => Ok(InputCoder::Bytes),
        "utf8" | "utf-8" => Ok(InputCoder::Utf8),
        "llm-bpe" | "llm-byte-pairs" | "bpe" | "tokens" | "byte-pairs" => Ok(InputCoder::LlmBpe),
        "words" | "word" => Ok(InputCoder::Words),
        other => Err(format!(
            "Unknown --input-coder '{other}' (expected auto, bytes, utf8, llm-bpe, words)"
        )),
    }
}

/// Fast total surprisal in bits for a byte slice under a compiled codec (no LZ77 or range coding).
#[inline]
fn fast_surprisal_bits(codec: &CompiledCodec, bpe: Option<&ByteBpeTokenizer>, plain: &[u8]) -> f64 {
    match codec.alphabet() {
        AlphabetKind::Bytes => {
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
        AlphabetKind::Utf8 => {
            let Ok(text) = std::str::from_utf8(plain) else {
                return plain.len() as f64 * 8.0;
            };
            let mut state = 0u32;
            let mut total = 0.0f64;
            for ch in text.chars() {
                if let Ok((bits, next_s)) = codec.symbol_surprisal(state, ch as u32) {
                    total += bits;
                    state = next_s;
                } else {
                    total += (ch.len_utf8() as f64) * 8.0;
                }
            }
            total
        }
        AlphabetKind::Tokens { .. } => {
            let Some(tok) = bpe else {
                return plain.len() as f64 * 8.0;
            };
            let syms = tok.encode_bytes(plain);
            let mut state = 0u32;
            let mut total = 0.0f64;
            for sym in syms {
                if let Ok((bits, next_s)) = codec.symbol_surprisal(state, sym) {
                    total += bits;
                    state = next_s;
                } else {
                    total += 12.0;
                }
            }
            total
        }
        AlphabetKind::Words { .. } => {
            let mut state = 0u32;
            let mut total = 0.0f64;
            for w in WordSlices::new(plain) {
                if let Ok((bits, next_s, _)) = codec.word_surprisal(state, w) {
                    total += bits;
                    state = next_s;
                } else {
                    total += (w.len() as f64) * 8.0;
                }
            }
            total
        }
    }
}

fn alphabet_to_input_coder(alpha: AlphabetKind) -> InputCoder {
    match alpha {
        AlphabetKind::Bytes => InputCoder::Bytes,
        AlphabetKind::Utf8 => InputCoder::Utf8,
        AlphabetKind::Tokens { .. } => InputCoder::LlmBpe,
        AlphabetKind::Words { .. } => InputCoder::Words,
    }
}

#[allow(clippy::too_many_arguments)]
fn train_codec_for_coder(
    docs: &[&[u8]],
    coder: InputCoder,
    order: usize,
    max_states: usize,
    strategy: CodeStrategy,
    lz77: Option<Lz77Config>,
    min_context_count: u64,
    shared_bpe: Option<&ByteBpeTokenizer>,
    bpe_vocab: u32,
    word_vocab: u32,
    mine_preset_dict: bool,
    dict_cap: usize,
) -> Result<(CompiledCodec, Option<ByteBpeTokenizer>), String> {
    if strategy == CodeStrategy::Neural {
        return Err(
            "Neural/MLP training is not supported inside `ecar optimize`; use `ecdc train --neural` or allow a Markov strategy"
                .to_string(),
        );
    }
    let mut ccfg = CodecConfig::huffman()
        .with_strategy(strategy)
        .with_framing(Framing::EosDelimited);
    if let Some(lz) = lz77 {
        ccfg = ccfg.with_lz77(lz);
    }
    match coder {
        InputCoder::Auto | InputCoder::Bytes => {
            let mut mk_cfg = MarkovConfig::bytes(order);
            mk_cfg.max_states = max_states;
            mk_cfg.min_context_count = min_context_count;
            let mut trainer = MarkovTrainer::new(mk_cfg).map_err(|e| e.to_string())?;
            for d in docs {
                trainer.feed_bytes(d);
            }
            let model = trainer.build().map_err(|e| e.to_string())?;
            let mut codec = CompiledCodec::compile(&model, ccfg).map_err(|e| e.to_string())?;
            if mine_preset_dict && lz77.is_some() && dict_cap > 0 {
                let dict = mine_preset_dictionary(docs, dict_cap);
                if !dict.is_empty() {
                    codec = codec
                        .with_lz77_preset_dict(dict)
                        .map_err(|e| e.to_string())?;
                }
            }
            Ok((codec, None))
        }
        InputCoder::Utf8 => {
            let mut mk_cfg = MarkovConfig::utf8(order);
            mk_cfg.max_states = max_states;
            mk_cfg.min_context_count = min_context_count;
            let mut trainer = MarkovTrainer::new(mk_cfg).map_err(|e| e.to_string())?;
            let mut fed = 0usize;
            for d in docs {
                if let Ok(text) = std::str::from_utf8(d) {
                    trainer.feed_str(text);
                    fed += 1;
                }
            }
            if fed == 0 {
                return Err("No valid UTF-8 documents available to train Utf8 codec".to_string());
            }
            let model = trainer.build().map_err(|e| e.to_string())?;
            let codec = CompiledCodec::compile(&model, ccfg).map_err(|e| e.to_string())?;
            Ok((codec, None))
        }
        InputCoder::LlmBpe => {
            let bpe = if let Some(b) = shared_bpe {
                b.clone()
            } else {
                train_bpe_from_docs(docs, bpe_vocab, 131_072)
            };
            let mut mk_cfg = MarkovConfig::tokens(bpe.vocab_size(), order);
            mk_cfg.max_states = max_states;
            mk_cfg.min_context_count = min_context_count;
            let mut trainer = MarkovTrainer::new(mk_cfg).map_err(|e| e.to_string())?;
            for d in docs {
                let syms = bpe.encode_bytes(d);
                trainer.feed_symbols(&syms);
            }
            let model = trainer.build().map_err(|e| e.to_string())?;
            let codec = CompiledCodec::compile(&model, ccfg).map_err(|e| e.to_string())?;
            Ok((codec, Some(bpe)))
        }
        InputCoder::Words => {
            let dict = WordDictionary::train_chunks(docs, word_vocab, 2);
            let mut mk_cfg = MarkovConfig::words(dict.vocab_size(), order.min(2));
            mk_cfg.max_states = max_states;
            mk_cfg.min_context_count = min_context_count;
            let mut trainer = MarkovTrainer::new(mk_cfg).map_err(|e| e.to_string())?;
            for d in docs {
                trainer.feed_words(d, &dict);
            }
            let model = trainer.build().map_err(|e| e.to_string())?;
            let codec =
                CompiledCodec::compile_words(&model, dict, ccfg).map_err(|e| e.to_string())?;
            Ok((codec, None))
        }
    }
}

fn cost_table_for_coder(
    bank: &[CompiledCodec],
    sample: &[u8],
    bpe: Option<&ByteBpeTokenizer>,
) -> Option<CostTable> {
    let first = bank.first()?;
    match first.alphabet() {
        AlphabetKind::Bytes => CostTable::from_bytes(bank, sample).ok(),
        AlphabetKind::Utf8 => {
            let text = std::str::from_utf8(sample).ok()?;
            let syms: Vec<u32> = text.chars().map(|c| c as u32).collect();
            CostTable::from_symbols(bank, &syms, sample.len()).ok()
        }
        AlphabetKind::Tokens { .. } => {
            let tok = bpe?;
            let syms = tok.encode_bytes(sample);
            CostTable::from_symbols(bank, &syms, sample.len()).ok()
        }
        AlphabetKind::Words { .. } => None,
    }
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
    let mut order_explicit = false;
    let mut max_states: usize = 4096;
    let mut max_states_explicit = false;
    let mut max_k: usize = 4;
    let mut restrictions = CodecRestrictions::new();
    let mut bpe_file_path: Option<PathBuf> = None;
    let mut bpe_vocab: u32 = 512;
    let mut word_vocab: u32 = 2048;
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

    // Multiscale nested EM & non-cyclic multiplexer parameters (separate per phase)
    let mut multiscale = false;
    let mut mux_mode_override: Option<bool> = None; // Some(true)=non-cyclic, Some(false)=cyclic
    let mut mux_selector = MuxSelectorCoding::TransitionCoded;
    let mut lang_order: usize = 3;
    let mut lang_states: usize = 512;
    let mut lang_seeds: usize = 8;
    let mut lang_gens: usize = 4;
    let mut lang_max_active: usize = 2;
    let mut lang_min_cluster: usize = 2;
    let mut topic_order: usize = 6;
    let mut topic_states: usize = 2048;
    let mut topic_seeds: usize = 10;
    let mut topic_gens: usize = 6;
    let mut topic_min_residual_bpb: f64 = 0.0;
    let mut topic_attribution = TopicAttributionMode::Document;
    let mut enable_neural = false;
    let mut neural_hidden: usize = 24;
    let mut neural_context: usize = 4;
    let mut neural_attn_heads: usize = 0;
    let mut neural_epochs: usize = 4;
    let mut neural_speed_weight: f64 = 0.35;
    let mut seed_library: Option<String> = None;
    let mut library_cache: Option<PathBuf> = None;
    let mut max_library_seeds: Option<usize> = None;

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
            "--seed-library" | "--oracle-manifest" => {
                i += 1;
                seed_library = Some(
                    args.get(i)
                        .ok_or("Missing value for --seed-library")?
                        .clone(),
                );
            }
            "--library-cache" => {
                i += 1;
                library_cache = Some(PathBuf::from(
                    args.get(i).ok_or("Missing value for --library-cache")?,
                ));
            }
            "--max-library-seeds" => {
                i += 1;
                max_library_seeds = Some(
                    args.get(i)
                        .ok_or("Missing value for --max-library-seeds")?
                        .parse()
                        .map_err(|_| "Invalid --max-library-seeds")?,
                );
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
                order_explicit = true;
            }
            "--max-states" => {
                i += 1;
                max_states = args
                    .get(i)
                    .ok_or("Missing value for --max-states")?
                    .parse()
                    .map_err(|_| "Invalid --max-states")?;
                max_states_explicit = true;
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
                let s = parse_strategy(args.get(i).ok_or("Missing value for --strategy")?)?;
                restrictions.forced_strategy = Some(s);
            }
            "--lz77" | "--force-lz77" => restrictions.lz77 = Lz77Policy::Force,
            "--no-lz77" => restrictions.lz77 = Lz77Policy::Disable,
            "--interleave" => restrictions.allow_interleave = Some(true),
            "--no-interleave" => restrictions.allow_interleave = Some(false),
            "--sortable" | "--sort-preserving" => restrictions.require_sortable = true,
            "--boundary" => {
                i += 1;
                restrictions.boundary =
                    parse_boundary(args.get(i).ok_or("Missing value for --boundary")?)?;
            }
            "--bit-boundary" | "--prefix-free" => {
                restrictions.boundary = BoundaryFidelity::BitBoundary;
            }
            "--byte-boundary" | "--byte-aligned" => {
                restrictions.boundary = BoundaryFidelity::ByteBoundary;
            }
            "--profile" => {
                i += 1;
                restrictions.profile = Some(parse_profile(
                    args.get(i).ok_or("Missing value for --profile")?,
                )?);
            }
            "--fast" => restrictions.profile = Some(SpeedProfile::Fast),
            "--max-ratio" => restrictions.profile = Some(SpeedProfile::Ratio),
            "--ban" => {
                i += 1;
                let val = args.get(i).ok_or("Missing value for --ban")?;
                for part in val.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        restrictions.banned_families.insert(parse_family(trimmed)?);
                    }
                }
            }
            "--no-mlp" | "--no-neural" => {
                restrictions.banned_families.insert(CodecFamily::Neural);
            }
            "--input-coder" => {
                i += 1;
                restrictions.input_coder =
                    parse_input_coder(args.get(i).ok_or("Missing value for --input-coder")?)?;
            }
            "--bytes" => restrictions.input_coder = InputCoder::Bytes,
            "--utf8" => restrictions.input_coder = InputCoder::Utf8,
            "--llm-bpe" | "--llm-byte-pairs" | "--bpe-tokens" => {
                restrictions.input_coder = InputCoder::LlmBpe;
            }
            "--words" => restrictions.input_coder = InputCoder::Words,
            "--bpe" => {
                i += 1;
                bpe_file_path = Some(PathBuf::from(args.get(i).ok_or("Missing value for --bpe")?));
                if restrictions.input_coder == InputCoder::Auto {
                    restrictions.input_coder = InputCoder::LlmBpe;
                }
            }
            "--bpe-vocab" => {
                i += 1;
                bpe_vocab = args
                    .get(i)
                    .ok_or("Missing value for --bpe-vocab")?
                    .parse::<u32>()
                    .map_err(|_| "Invalid --bpe-vocab")?
                    .max(256);
            }
            "--word-vocab" => {
                i += 1;
                word_vocab = args
                    .get(i)
                    .ok_or("Missing value for --word-vocab")?
                    .parse::<u32>()
                    .map_err(|_| "Invalid --word-vocab")?
                    .max(16);
            }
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
            "--multiscale" => multiscale = true,
            "--mux-mode" => {
                i += 1;
                let v = args.get(i).ok_or("Missing value for --mux-mode")?;
                match v.to_ascii_lowercase().as_str() {
                    "cyclic" => mux_mode_override = Some(false),
                    "non-cyclic" | "noncyclic" | "direct" => mux_mode_override = Some(true),
                    other => {
                        return Err(format!(
                            "Unknown --mux-mode '{other}' (expected cyclic or non-cyclic)"
                        ))
                    }
                }
            }
            "--mux-selector" => {
                i += 1;
                let v = args.get(i).ok_or("Missing value for --mux-selector")?;
                match v.to_ascii_lowercase().as_str() {
                    "uniform" => mux_selector = MuxSelectorCoding::Uniform,
                    "transition" | "transition-coded" => {
                        mux_selector = MuxSelectorCoding::TransitionCoded
                    }
                    other => {
                        return Err(format!(
                            "Unknown --mux-selector '{other}' (expected uniform or transition)"
                        ))
                    }
                }
            }
            "--lang-order" => {
                i += 1;
                lang_order = args
                    .get(i)
                    .ok_or("Missing value for --lang-order")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --lang-order")?
                    .clamp(1, 4);
            }
            "--lang-states" => {
                i += 1;
                lang_states = args
                    .get(i)
                    .ok_or("Missing value for --lang-states")?
                    .parse()
                    .map_err(|_| "Invalid --lang-states")?;
            }
            "--lang-seeds" => {
                i += 1;
                lang_seeds = args
                    .get(i)
                    .ok_or("Missing value for --lang-seeds")?
                    .parse()
                    .map_err(|_| "Invalid --lang-seeds")?;
            }
            "--lang-gens" => {
                i += 1;
                lang_gens = args
                    .get(i)
                    .ok_or("Missing value for --lang-gens")?
                    .parse()
                    .map_err(|_| "Invalid --lang-gens")?;
            }
            "--lang-max-active" => {
                i += 1;
                lang_max_active = args
                    .get(i)
                    .ok_or("Missing value for --lang-max-active")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --lang-max-active")?
                    .clamp(1, 2);
            }
            "--lang-min-cluster" => {
                i += 1;
                lang_min_cluster = args
                    .get(i)
                    .ok_or("Missing value for --lang-min-cluster")?
                    .parse()
                    .map_err(|_| "Invalid --lang-min-cluster")?;
            }
            "--topic-order" => {
                i += 1;
                topic_order = args
                    .get(i)
                    .ok_or("Missing value for --topic-order")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --topic-order")?
                    .clamp(1, 8);
            }
            "--topic-states" => {
                i += 1;
                topic_states = args
                    .get(i)
                    .ok_or("Missing value for --topic-states")?
                    .parse()
                    .map_err(|_| "Invalid --topic-states")?;
            }
            "--topic-seeds" => {
                i += 1;
                topic_seeds = args
                    .get(i)
                    .ok_or("Missing value for --topic-seeds")?
                    .parse()
                    .map_err(|_| "Invalid --topic-seeds")?;
            }
            "--topic-gens" => {
                i += 1;
                topic_gens = args
                    .get(i)
                    .ok_or("Missing value for --topic-gens")?
                    .parse()
                    .map_err(|_| "Invalid --topic-gens")?;
            }
            "--topic-min-residual-bpb" => {
                i += 1;
                topic_min_residual_bpb = args
                    .get(i)
                    .ok_or("Missing value for --topic-min-residual-bpb")?
                    .parse()
                    .map_err(|_| "Invalid --topic-min-residual-bpb")?;
            }
            "--topic-attribution" => {
                i += 1;
                let v = args.get(i).ok_or("Missing value for --topic-attribution")?;
                match v.to_ascii_lowercase().as_str() {
                    "doc" | "document" => topic_attribution = TopicAttributionMode::Document,
                    "sym" | "symbol" => topic_attribution = TopicAttributionMode::Symbol,
                    other => {
                        return Err(format!(
                            "Unknown --topic-attribution '{other}' (expected doc or symbol)"
                        ))
                    }
                }
            }
            "--enable-neural" => enable_neural = true,
            "--neural-hidden" => {
                i += 1;
                neural_hidden = args
                    .get(i)
                    .ok_or("Missing value for --neural-hidden")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --neural-hidden")?
                    .clamp(8, 256);
            }
            "--neural-context" => {
                i += 1;
                neural_context = args
                    .get(i)
                    .ok_or("Missing value for --neural-context")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --neural-context")?
                    .clamp(1, 16);
            }
            "--neural-attn-heads" => {
                i += 1;
                neural_attn_heads = args
                    .get(i)
                    .ok_or("Missing value for --neural-attn-heads")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --neural-attn-heads")?
                    .min(8);
            }
            "--neural-epochs" => {
                i += 1;
                neural_epochs = args
                    .get(i)
                    .ok_or("Missing value for --neural-epochs")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --neural-epochs")?
                    .clamp(1, 100);
            }
            "--neural-speed-weight" => {
                i += 1;
                neural_speed_weight = args
                    .get(i)
                    .ok_or("Missing value for --neural-speed-weight")?
                    .parse()
                    .map_err(|_| "Invalid --neural-speed-weight")?;
            }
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

    restrictions.validate().map_err(|e| e.to_string())?;
    let strategy = restrictions
        .resolve_strategy(Some(CodeStrategy::Range))
        .map_err(|e| e.to_string())?;
    if strategy == CodeStrategy::Neural {
        return Err(
            "Neural/MLP training is not supported inside `ecar optimize`; allow a Markov strategy"
                .to_string(),
        );
    }
    let use_lz77 = restrictions.effective_lz77(true);
    let enable_interleave = restrictions.allows_interleave(true);
    let use_non_cyclic = mux_mode_override.unwrap_or(multiscale);
    let mux_routing_mode = if use_non_cyclic {
        InterleaveRoutingMode::NonCyclic {
            selector: mux_selector,
        }
    } else {
        InterleaveRoutingMode::Cyclic
    };
    let em_input_coder = match restrictions.input_coder {
        InputCoder::Auto => InputCoder::Bytes,
        other => other,
    };
    let user_bpe: Option<ByteBpeTokenizer> = match bpe_file_path {
        Some(ref p) => Some(load_bpe_file(p)?),
        None => None,
    };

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
    let mut bpe_tables: BTreeMap<String, ByteBpeTokenizer> = BTreeMap::new();
    let mut alias_to_codec: BTreeMap<String, String> = BTreeMap::new();
    let mut codec_to_alias: BTreeMap<String, String> = BTreeMap::new();
    let mut next_alias_num: usize = 0;

    // First pass: load any codecs/*.bpe.txt sidecars
    for rec in &records {
        if let Some(rest) = rec.name.strip_prefix("codecs/") {
            if let Some(cid) = rest.strip_suffix(".bpe.txt") {
                let raw = read_slice_at(&mut work_file, rec.data_offset, rec.data_len as usize)?;
                let bpe = parse_bpe_bytes(&raw)?;
                bpe_tables.insert(cid.to_string(), bpe);
            }
        }
    }

    for rec in &records {
        if let Some(rest) = rec.name.strip_prefix("codecs/") {
            if let Some(cid) = rest.strip_suffix(".ecdc") {
                let raw = read_slice_at(&mut work_file, rec.data_offset, rec.data_len as usize)?;
                let c = CompiledCodec::from_bytes(&raw).map_err(|e| e.to_string())?;
                let bpe = bpe_tables.remove(cid);
                codecs.insert(cid.to_string(), CodecSlot::Single(c, bpe));
            } else if let Some(cid) = rest.strip_suffix(".ecic") {
                let raw = read_slice_at(&mut work_file, rec.data_offset, rec.data_len as usize)?;
                let ic = InterleavedCodec::from_bytes(&raw).map_err(|e| e.to_string())?;
                let bpe = bpe_tables.remove(cid);
                codecs.insert(cid.to_string(), CodecSlot::Interleaved(ic, bpe));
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
            "ecar optimize: {} ({} .sfx entries, {} initial codecs, {:.2} MB sfx payload) | strategy={}, input={}, lz77={}, interleave={}, order={}, states={}, seeds={}, gens={}, sample={}->{}, workers={} ({:.1}s init)",
            input_path.display(),
            sfx_slots.len(),
            codecs.len(),
            initial_sfx_bytes as f64 / 1e6,
            strategy.as_str(),
            em_input_coder.as_str(),
            use_lz77,
            enable_interleave,
            order,
            max_states,
            num_seeds,
            generations,
            sample_start.min(sfx_slots.len()),
            sample_end.min(sfx_slots.len()),
            workers,
            t0.elapsed().as_secs_f64()
        );
        if restrictions.is_active() {
            eprintln!(
                "  [restrict] active restrictions: {}",
                restrictions.summary()
            );
        }
        print_codec_bank_table(
            "Initial Codec Bank Analysis",
            &sfx_slots,
            &codecs,
            Some(&restrictions),
        );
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

    // 2b. Stage R: Audit & Retrain non-compliant active codecs on their own owned entries
    //     (instead of throwing them out, preserving their learned domain specialization!)
    let mut non_compliant_cids: BTreeSet<String> = BTreeSet::new();
    let mut retrained_map: BTreeMap<String, String> = BTreeMap::new();
    let mut new_apply_candidates: Vec<(String, Option<(CompiledCodec, Option<ByteBpeTokenizer>)>)> =
        Vec::new();

    if restrictions.is_active() {
        let mut owned_by_codec: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, s) in sfx_slots.iter().enumerate() {
            owned_by_codec
                .entry(s.codec_id.clone())
                .or_default()
                .push(idx);
        }
        for (cid, owned_indices) in &owned_by_codec {
            if let Err(reasons) = codecs[cid].check_restrictions(&restrictions) {
                non_compliant_cids.insert(cid.clone());
                if !quiet {
                    eprintln!(
                        "  [retrain] '{}' ({} files) violates restrictions [{}] -> retraining...",
                        cid,
                        owned_indices.len(),
                        reasons.join("; ")
                    );
                }
            }
        }

        if !non_compliant_cids.is_empty() {
            let t_retrain = Instant::now();
            struct RetrainJob {
                orig_cid: String,
                target_coder: InputCoder,
                target_order: usize,
                target_states: usize,
                target_strategy: CodeStrategy,
                target_lz77: Option<Lz77Config>,
                reuse_bpe: Option<ByteBpeTokenizer>,
                docs: Vec<Vec<u8>>,
            }
            let mut jobs: Vec<RetrainJob> = Vec::new();
            for cid in &non_compliant_cids {
                let owned_indices = owned_by_codec.get(cid).cloned().unwrap_or_default();
                if owned_indices.is_empty() {
                    continue;
                }
                let cslot = &codecs[cid];
                let orig_coder = alphabet_to_input_coder(cslot.primary_alphabet());
                let target_coder = match restrictions.input_coder {
                    InputCoder::Auto => {
                        if restrictions.require_sortable && orig_coder == InputCoder::Words {
                            InputCoder::Bytes
                        } else {
                            orig_coder
                        }
                    }
                    forced => forced,
                };
                let target_strategy = restrictions
                    .downgrade_strategy(cslot.primary_strategy())
                    .map_err(|e| e.to_string())?;
                if target_strategy == CodeStrategy::Neural {
                    return Err(format!(
                        "Cannot retrain '{}' to Neural/MLP inside `ecar optimize`",
                        cid
                    ));
                }
                let target_order = if order_explicit {
                    order
                } else {
                    cslot.primary_order().clamp(1, 6)
                };
                let target_states = if max_states_explicit {
                    max_states
                } else {
                    cslot.primary_states().clamp(256, max_states)
                };
                let target_lz77 = if restrictions.effective_lz77(cslot.has_lz77()) {
                    Some(high_ratio_lz77())
                } else {
                    None
                };
                let reuse_bpe = if target_coder == InputCoder::LlmBpe {
                    user_bpe.clone().or_else(|| cslot.bpe().cloned())
                } else {
                    None
                };

                // Sample up to max_train_bytes from this codec's owned files
                let sample_cap = owned_indices.len().min(sample_end.max(4096));
                let sampled_pos = rng.sample_indices_sorted(owned_indices.len(), sample_cap);
                let mut docs: Vec<Vec<u8>> = Vec::new();
                let mut acc = 0usize;
                for pos in sampled_pos {
                    let slot_idx = owned_indices[pos];
                    let slot = &sfx_slots[slot_idx];
                    let raw = read_slice_at(&mut work_file, slot.data_offset, slot.current_len)?;
                    let Some((_, _, _, payload)) = parse_sfx_header(&raw, &alias_to_codec) else {
                        continue;
                    };
                    if let Ok(plain) = cslot.decode_eos(payload) {
                        if !plain.is_empty() {
                            if acc + plain.len() > max_train_bytes && acc > 0 {
                                break;
                            }
                            acc += plain.len();
                            docs.push(plain);
                        }
                    }
                }
                if !docs.is_empty() {
                    jobs.push(RetrainJob {
                        orig_cid: cid.clone(),
                        target_coder,
                        target_order,
                        target_states,
                        target_strategy,
                        target_lz77,
                        reuse_bpe,
                        docs,
                    });
                }
            }

            let results: Vec<(
                String,
                InputCoder,
                CodeStrategy,
                usize,
                Result<(CompiledCodec, Option<ByteBpeTokenizer>), String>,
            )> = thread::scope(|s| {
                let mut hs = Vec::new();
                for job in jobs {
                    hs.push(s.spawn(move || {
                        let slices: Vec<&[u8]> = job.docs.iter().map(|v| v.as_slice()).collect();
                        let dict_cap = if job.target_states >= max_states {
                            131_072
                        } else {
                            65_536
                        };
                        let res = train_codec_for_coder(
                            &slices,
                            job.target_coder,
                            job.target_order,
                            job.target_states,
                            job.target_strategy,
                            job.target_lz77,
                            3,
                            job.reuse_bpe.as_ref(),
                            bpe_vocab,
                            word_vocab,
                            job.target_lz77.is_some(),
                            dict_cap,
                        );
                        (
                            job.orig_cid,
                            job.target_coder,
                            job.target_strategy,
                            job.target_states,
                            res,
                        )
                    }));
                }
                hs.into_iter()
                    .map(|h| h.join().expect("retrain worker panicked"))
                    .collect()
            });

            for (orig_cid, target_coder, target_strat, target_states, res) in results {
                let (c, bpe_opt) = res?;
                let new_cid = format!("{run_prefix}-retrain-{orig_cid}");
                if uses_compact_aliases && !codec_to_alias.contains_key(&new_cid) {
                    let alias = next_alias_num.to_string();
                    next_alias_num += 1;
                    alias_to_codec.insert(alias.clone(), new_cid.clone());
                    codec_to_alias.insert(new_cid.clone(), alias);
                }
                let slot_obj = CodecSlot::Single(c.clone(), bpe_opt.clone());
                if !quiet {
                    eprintln!(
                        "  [retrain] {} -> {} (strategy={}, input={}, states={}, lz77={}, total={:.1} KB)",
                        orig_cid,
                        new_cid,
                        target_strat.as_str(),
                        target_coder.as_str(),
                        target_states,
                        c.lz77().is_some(),
                        slot_obj.total_model_bytes() as f64 / 1024.0
                    );
                }
                codecs.insert(new_cid.clone(), slot_obj);
                retrained_map.insert(orig_cid, new_cid.clone());
                new_apply_candidates.push((new_cid, Some((c, bpe_opt))));
            }
            if !quiet {
                eprintln!(
                    "[retrain] retrained {} non-compliant codecs in {:.1}s",
                    retrained_map.len(),
                    t_retrain.elapsed().as_secs_f64()
                );
            }
        }
    }

    // 3. Stage A: Nested Multiscale EM (if `--multiscale`) or Flat Outlier Seeding + EM
    let mut cluster_models: Vec<(String, CompiledCodec)> = Vec::new();
    let mut em_bpe: Option<ByteBpeTokenizer> = user_bpe.clone();
    let mut pool_docs: Vec<(usize, Vec<u8>, usize)> = Vec::new();
    let mut pca_multiway_ids: Vec<String> = Vec::new();
    let effective_seeds = if prune_only || num_seeds == 0 || multiscale {
        0
    } else {
        num_seeds.min(sfx_slots.len())
    };

    if multiscale && !prune_only {
        let t_ms = Instant::now();
        let ms_pool_n = seed_pool_size.max(sample_start).min(sfx_slots.len());
        let ms_indices = rng.sample_indices_sorted(sfx_slots.len(), ms_pool_n);
        let ms_docs = decode_slots(
            &mut work_file,
            &ms_indices,
            &sfx_slots,
            &codecs,
            &alias_to_codec,
        )?;
        let doc_slices: Vec<&[u8]> = ms_docs.iter().map(|(_, p, _)| p.as_slice()).collect();

        let base_codec_cfg = CodecConfig {
            strategy,
            framing: Framing::EosDelimited,
            lz77: if use_lz77 {
                Some(high_ratio_lz77())
            } else {
                None
            },
            ..CodecConfig::default()
        };
        let topic_codec_cfg = base_codec_cfg.clone();

        let neural_phase =
            if enable_neural && !restrictions.banned_families.contains(&CodecFamily::Neural) {
                let mut ncfg = NeuralConfig::tiny_mlp();
                ncfg.hidden_dim = neural_hidden;
                ncfg.context_len = neural_context;
                ncfg.epochs = neural_epochs;
                if neural_attn_heads > 0 {
                    ncfg.attention_layers = 1;
                    ncfg.num_heads = neural_attn_heads;
                    if ncfg.embed_dim % neural_attn_heads != 0 {
                        ncfg.embed_dim = neural_attn_heads * 4;
                    }
                }
                Some(NeuralPhaseConfig {
                    neural_config: ncfg,
                    speed_penalty_bits_per_byte: neural_speed_weight,
                    ..NeuralPhaseConfig::default()
                })
            } else {
                None
            };

        let ms_cfg = MultiscaleEmConfig {
            language_phase: LanguagePhaseConfig {
                order: lang_order,
                em_states: lang_states.min(512),
                final_states: lang_states,
                num_seeds: lang_seeds,
                generations: lang_gens,
                min_cluster_docs: lang_min_cluster,
                max_train_bytes: max_train_bytes.min(1_048_576),
                max_active_basis: lang_max_active,
                codec_config: base_codec_cfg,
                ..LanguagePhaseConfig::default()
            },
            topical_phase: TopicalPhaseConfig {
                order: topic_order,
                em_states: topic_states.min(1024),
                final_states: topic_states,
                num_seeds: topic_seeds,
                generations: topic_gens,
                min_cluster_docs: min_cluster_files.min(ms_docs.len().max(1) / 4).max(2),
                max_train_bytes,
                min_residual_bpb: topic_min_residual_bpb,
                attribution: topic_attribution,
                codec_config: topic_codec_cfg,
                ..TopicalPhaseConfig::default()
            },
            neural_phase,
            mux_phase: MuxPhaseConfig {
                enabled: enable_interleave,
                routing_mode: mux_routing_mode,
                context_policy: InterleaveContextPolicy::Lockstep,
                max_k,
                framing: Framing::EosDelimited,
                lz77: if use_lz77 {
                    Some(high_ratio_lz77())
                } else {
                    None
                },
            },
            seed: prng_seed,
        };

        if !quiet {
            eprintln!(
                "[multiscale] running nested EM on {} docs | T1(n={}, states={}, seeds={}, gens={}, max_active={}) -> T2(n={}, states={}, seeds={}, gens={}) -> T3(neural={}) -> MUX({})",
                doc_slices.len(),
                lang_order,
                lang_states,
                lang_seeds,
                lang_gens,
                lang_max_active,
                topic_order,
                topic_states,
                topic_seeds,
                topic_gens,
                ms_cfg.neural_phase.is_some(),
                mux_routing_mode.as_str()
            );
        }

        let ms_res = train_multiscale_codecs_bytes(&doc_slices, &ms_cfg)
            .map_err(|e| format!("Multiscale EM failed: {e}"))?;

        if !quiet {
            eprintln!(
                "  [ms-p1 T1-lang] {} seeds -> {} basis codecs (pca_dim95={}, merged={}, pruned={}) | {:.2} -> {:.2} bpb",
                ms_res.language_report.initial_seeds,
                ms_res.language_report.surviving_codecs,
                ms_res.language_report.pca_eff_dim_95,
                ms_res.language_report.merged_pca_duplicates,
                ms_res.language_report.pruned_starved,
                ms_res.language_report.avg_bpb_before,
                ms_res.language_report.avg_bpb_after,
            );
            eprintln!(
                "  [ms-p2 T2-topic] {} seeds -> {} topical codecs (pca_dim95={}, merged={}, pruned={}) | {:.2} -> {:.2} bpb",
                ms_res.topical_report.initial_seeds,
                ms_res.topical_report.surviving_codecs,
                ms_res.topical_report.pca_eff_dim_95,
                ms_res.topical_report.merged_pca_duplicates,
                ms_res.topical_report.pruned_starved,
                ms_res.topical_report.avg_bpb_before,
                ms_res.topical_report.avg_bpb_after,
            );
            if let Some(ref nr) = ms_res.neural_report {
                eprintln!(
                    "  [ms-p3 T3-neural] {} trained -> {} admitted (pruned={}) | {:.2} -> {:.2} bpb",
                    nr.initial_seeds,
                    nr.surviving_codecs,
                    nr.pruned_starved,
                    nr.avg_bpb_before,
                    nr.avg_bpb_after,
                );
            }
            eprintln!(
                "  [multiscale] derived {} T1 + {} T2 + {} T3 + {} mux codecs in {:.1}s",
                ms_res.language_codecs.len(),
                ms_res.topical_codecs.len(),
                ms_res.neural_codecs.len(),
                usize::from(ms_res.multiplexer.is_some()),
                t_ms.elapsed().as_secs_f64()
            );
        }

        let mut register_single = |cid: String, c: CompiledCodec| {
            if uses_compact_aliases && !codec_to_alias.contains_key(&cid) {
                let alias = next_alias_num.to_string();
                next_alias_num += 1;
                alias_to_codec.insert(alias.clone(), cid.clone());
                codec_to_alias.insert(cid.clone(), alias);
            }
            let prescreen = c.clone();
            codecs.insert(cid.clone(), CodecSlot::Single(c, None));
            new_apply_candidates.push((cid, Some((prescreen, None))));
        };

        for (idx, c) in ms_res.language_codecs.into_iter().enumerate() {
            register_single(format!("{run_prefix}-t1-lang-{idx}"), c);
        }
        for (idx, c) in ms_res.topical_codecs.into_iter().enumerate() {
            register_single(format!("{run_prefix}-t2-topic-{idx}"), c);
        }
        for (idx, c) in ms_res.neural_codecs.into_iter().enumerate() {
            register_single(format!("{run_prefix}-t3-neural-{idx}"), c);
        }
        if let Some(mux) = ms_res.multiplexer {
            let cid = format!("{run_prefix}-mux-v3-k{}", mux.num_codecs());
            if uses_compact_aliases && !codec_to_alias.contains_key(&cid) {
                let alias = next_alias_num.to_string();
                next_alias_num += 1;
                alias_to_codec.insert(alias.clone(), cid.clone());
                codec_to_alias.insert(cid.clone(), alias);
            }
            codecs.insert(cid.clone(), CodecSlot::Interleaved(mux, None));
            pca_multiway_ids.push(cid);
        }
    }

    if effective_seeds > 0 {
        let t_seed = Instant::now();
        let pool_n = seed_pool_size
            .min(sfx_slots.len())
            .max(effective_seeds * 4)
            .min(sfx_slots.len());
        let pool_indices = rng.sample_indices_sorted(sfx_slots.len(), pool_n);
        if !quiet {
            eprintln!(
                "[seed] decoding random pool of {} articles to seed general + {} outlier cluster codecs (order={}, input={})...",
                pool_indices.len(),
                effective_seeds,
                order,
                em_input_coder.as_str()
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
        if em_input_coder == InputCoder::LlmBpe && em_bpe.is_none() {
            em_bpe = Some(train_bpe_from_docs(&base_slices, bpe_vocab, 131_072));
        }
        let (baseline_scorer, _) = train_codec_for_coder(
            &base_slices,
            em_input_coder,
            order.min(4),
            512,
            strategy,
            None,
            4,
            em_bpe.as_ref(),
            bpe_vocab,
            word_vocab,
            false,
            0,
        )?;

        // Track best per-article surprisal across baseline + picked outlier seeds (fast, no LZ77!)
        let mut best_bits: Vec<f64> = {
            let n_docs = pool_docs.len();
            let chunk_sz = n_docs.div_ceil(workers);
            thread::scope(|s| {
                let mut hs = Vec::new();
                for chunk in pool_docs.chunks(chunk_sz.max(1)) {
                    let g_ref = &baseline_scorer;
                    let bpe_ref = em_bpe.as_ref();
                    hs.push(s.spawn(move || {
                        chunk
                            .iter()
                            .map(|(_, plain, _)| fast_surprisal_bits(g_ref, bpe_ref, plain))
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
        let (general_em, _) = train_codec_for_coder(
            &general_seed_slices,
            em_input_coder,
            order,
            max_states.min(512),
            strategy,
            None,
            2,
            em_bpe.as_ref(),
            bpe_vocab,
            word_vocab,
            false,
            0,
        )?;
        cluster_models.push(("general".to_string(), general_em));

        // Optional Stage 1A: Codec-Library Initialization Oracles (read-only; NEVER embedded in .ecar)
        // Each active library oracle partitions `pool_docs` and initializes a fresh, archive-native,
        // restriction-compliant equal-scale (~64 KB) seed trained strictly on the archive's own docs.
        let mut lib_seeds_created = 0usize;
        if let Some(ref lib_src) = seed_library {
            let t_lib = Instant::now();
            let loaded_oracles =
                crate::ecar_library::load_seed_oracles(lib_src, library_cache.as_deref(), quiet)?;
            let n_oracles = loaded_oracles.len();
            let n_docs = pool_docs.len();
            let chunk_sz = n_docs.div_ceil(workers);

            // Score every pool doc against every read-only library oracle in parallel
            let oracle_winners: Vec<(usize, f64)> = thread::scope(|s| {
                let mut hs = Vec::new();
                for chunk in pool_docs.chunks(chunk_sz.max(1)) {
                    let o_ref = &loaded_oracles;
                    hs.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for (_, plain, _) in chunk {
                            let mut best_o = 0usize;
                            let mut best_b = f64::INFINITY;
                            for (oi, oracle) in o_ref.iter().enumerate() {
                                let b =
                                    fast_surprisal_bits(&oracle.codec, oracle.bpe.as_ref(), plain);
                                if b < best_b {
                                    best_b = b;
                                    best_o = oi;
                                }
                            }
                            let bpb = best_b / (plain.len().max(1) as f64);
                            local.push((best_o, bpb));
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

            let mut by_oracle: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_oracles];
            for (p, &(oi, bpb)) in oracle_winners.iter().enumerate() {
                if pool_docs[p].1.len() >= 64 {
                    by_oracle[oi].push((p, bpb));
                }
            }

            let min_oracle_docs = (n_docs / 200).max(2);
            let mut active_oracles: Vec<(usize, usize)> = by_oracle
                .iter()
                .enumerate()
                .filter(|(_, docs)| docs.len() >= min_oracle_docs)
                .map(|(oi, docs)| (oi, docs.len()))
                .collect();
            active_oracles.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let lib_cap = max_library_seeds
                .unwrap_or(effective_seeds)
                .min(effective_seeds);
            active_oracles.truncate(lib_cap);

            let mut used_names: BTreeSet<String> = BTreeSet::new();
            let mut active_summary: Vec<String> = Vec::new();
            for (oi, win_count) in active_oracles {
                let oracle = &loaded_oracles[oi];
                let docs = &mut by_oracle[oi];
                // Pick the purest ~64 KB representatives of this oracle's partition in the archive
                docs.sort_by(|a, b| a.1.total_cmp(&b.1));
                let mut seed_slices: Vec<&[u8]> = Vec::new();
                let mut seed_bytes = 0usize;
                for &(p, _) in docs.iter() {
                    let plain = pool_docs[p].1.as_slice();
                    if seed_bytes + plain.len() > 65_536 && seed_bytes > 0 {
                        break;
                    }
                    seed_slices.push(plain);
                    seed_bytes += plain.len();
                }
                if seed_slices.is_empty() {
                    continue;
                }
                let (seed_m, _) = train_codec_for_coder(
                    &seed_slices,
                    em_input_coder,
                    order,
                    max_states.min(512),
                    strategy,
                    None,
                    2,
                    em_bpe.as_ref(),
                    bpe_vocab,
                    word_vocab,
                    false,
                    0,
                )?;

                // Update residual surprisal floor across pool so remaining outlier seeds
                // target regimes not already covered by library-seeded clusters.
                let new_bits: Vec<f64> = thread::scope(|s| {
                    let mut hs = Vec::new();
                    for chunk in pool_docs.chunks(chunk_sz.max(1)) {
                        let m_ref = &seed_m;
                        let bpe_ref = em_bpe.as_ref();
                        hs.push(s.spawn(move || {
                            chunk
                                .iter()
                                .map(|(_, plain, _)| fast_surprisal_bits(m_ref, bpe_ref, plain))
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

                let mut cname = format!("lib-{}", oracle.domain);
                if used_names.contains(&cname) {
                    cname = format!("lib-{}-{}", oracle.domain, lib_seeds_created);
                }
                used_names.insert(cname.clone());
                active_summary.push(format!("{}:{win_count}", oracle.domain));
                cluster_models.push((cname, seed_m));
                lib_seeds_created += 1;
            }

            if !quiet {
                eprintln!(
                    "  [seed-library] loaded {} oracles from '{}' -> {} archive-native seeds [{}] | {} residual outlier slots ({:.1}s)",
                    n_oracles,
                    lib_src,
                    lib_seeds_created,
                    active_summary.join(", "),
                    effective_seeds.saturating_sub(lib_seeds_created),
                    t_lib.elapsed().as_secs_f64()
                );
            }
            // `loaded_oracles` is dropped here: external library codecs are never embedded.
        }

        let remaining_outliers = effective_seeds.saturating_sub(lib_seeds_created);
        let mut picked: BTreeSet<usize> = BTreeSet::new();
        for s_idx in 0..remaining_outliers {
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
            let (seed_m, _) = train_codec_for_coder(
                &[seed_plain.as_slice()],
                em_input_coder,
                order,
                max_states.min(512),
                strategy,
                None,
                2,
                em_bpe.as_ref(),
                bpe_vocab,
                word_vocab,
                false,
                0,
            )?;
            let new_bpb = fast_surprisal_bits(&seed_m, em_bpe.as_ref(), seed_plain)
                / (seed_plain.len() as f64);
            if !quiet {
                eprintln!(
                    "  [seed {}/{}] '{}' (raw={} B, surprisal {:.2} -> {:.2} bpb)",
                    s_idx + 1,
                    remaining_outliers,
                    sfx_slots[slot_idx].name,
                    seed_plain.len(),
                    old_bpb,
                    new_bpb
                );
            }

            // Fast parallel surprisal re-scoring so next seed targets a different regime!
            let n_docs = pool_docs.len();
            let chunk_sz = n_docs.div_ceil(workers);
            let new_bits: Vec<f64> = thread::scope(|s| {
                let mut hs = Vec::new();
                for chunk in pool_docs.chunks(chunk_sz.max(1)) {
                    let m_ref = &seed_m;
                    let bpe_ref = em_bpe.as_ref();
                    hs.push(s.spawn(move || {
                        chunk
                            .iter()
                            .map(|(_, plain, _)| fast_surprisal_bits(m_ref, bpe_ref, plain))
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
                "[seed] initialized {} equal-scale EM cluster seeds (1 general + {} library-oracle + {} residual outliers) in {:.1}s",
                cluster_models.len(),
                lib_seeds_created,
                cluster_models.len().saturating_sub(1 + lib_seeds_created),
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
        let samp_n =
            expanding_sample_size(gen, generations, sample_start, sample_end, sfx_slots.len());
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
        let chunk_sz = n_docs.div_ceil(workers);
        let assign: Vec<(usize, f64, f64)> = if gen == 1 && k_cur >= 2 {
            // Gen 1 warm-start: compute full bpb matrix & assign by mean-centered surprisal
            // so every equal-scale seed captures its genuine nearest-neighbor domain cluster!
            let bpb_rows: Vec<Vec<f64>> = thread::scope(|s| {
                let mut hs = Vec::new();
                for chunk in samp_docs.chunks(chunk_sz.max(1)) {
                    let cm_ref = &cluster_models;
                    let bpe_ref = em_bpe.as_ref();
                    hs.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for (_, plain, _) in chunk {
                            let inv = 1.0 / (plain.len().max(1) as f64);
                            let mut row = Vec::with_capacity(cm_ref.len());
                            for (_, m) in cm_ref {
                                row.push(fast_surprisal_bits(m, bpe_ref, plain) * inv);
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
                    let bpe_ref = em_bpe.as_ref();
                    hs.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for (_, plain, _) in chunk {
                            let base_b = fast_surprisal_bits(&cm_ref[0].1, bpe_ref, plain);
                            let mut best_k = 0usize;
                            let mut best_b = base_b;
                            for (k, (_, m)) in cm_ref.iter().enumerate().skip(1) {
                                let b = fast_surprisal_bits(m, bpe_ref, plain);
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
                let bpe_ref = em_bpe.as_ref();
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
                    let res = train_codec_for_coder(
                        &slices,
                        em_input_coder,
                        order,
                        em_states,
                        strategy,
                        None,
                        3,
                        bpe_ref,
                        bpe_vocab,
                        word_vocab,
                        false,
                        0,
                    )
                    .map(|(c, _)| c);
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
                if let Some(table) = cost_table_for_coder(&bank_vec, &pca_sample, em_bpe.as_ref()) {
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

    // 4b. Compile mature cluster codecs with MDL-adaptive state budgets
    //     + a full-corpus general replacement codec
    //     + PCA-guided multi-way InterleavedCodec (.ecic) when allowed!
    let lz_cfg_opt = if use_lz77 {
        Some(high_ratio_lz77())
    } else {
        None
    };
    let mut newly_compiled_count = 0usize;

    if !final_cluster_docs.is_empty() {
        let t_comp = Instant::now();
        if !quiet {
            eprintln!(
                "[compile] compiling {} mature order-{} cluster codecs + 1 full-corpus codec (strategy={}, input={}, max_states={}, lz77={}) in parallel...",
                final_cluster_docs.len(),
                order,
                strategy.as_str(),
                em_input_coder.as_str(),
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
            comp_jobs.push((
                tag.clone(),
                target_states,
                docs_vec.as_slice(),
                Some(surp_m.clone()),
            ));
        }
        if !final_corpus_docs.is_empty() && final_cluster_docs.len() >= 2 {
            comp_jobs.push((
                "corpus".to_string(),
                max_states,
                final_corpus_docs.as_slice(),
                None,
            ));
        }

        let compiled_clusters: Vec<(
            String,
            usize,
            Option<CompiledCodec>,
            Result<(CompiledCodec, Option<ByteBpeTokenizer>), String>,
        )> = thread::scope(|s| {
            let mut hs = Vec::new();
            let bpe_ref = em_bpe.as_ref();
            for (tag, target_states, docs_slice, surp_opt) in comp_jobs {
                hs.push(s.spawn(move || {
                    let slices: Vec<&[u8]> = docs_slice.iter().map(|v| v.as_slice()).collect();
                    let dict_cap = if target_states >= max_states {
                        131_072
                    } else {
                        65_536
                    };
                    let res = train_codec_for_coder(
                        &slices,
                        em_input_coder,
                        order,
                        target_states,
                        strategy,
                        lz_cfg_opt,
                        3,
                        bpe_ref,
                        bpe_vocab,
                        word_vocab,
                        lz_cfg_opt.is_some() && em_input_coder == InputCoder::Bytes,
                        dict_cap,
                    );
                    (tag, target_states, surp_opt, res)
                }));
            }
            hs.into_iter()
                .map(|h| h.join().expect("compile worker panicked"))
                .collect()
        });

        for (tag, target_states, surp_opt, res) in compiled_clusters {
            if let Ok((c, bpe_opt)) = res {
                let cid = format!("{run_prefix}-o{order}-{tag}");
                if uses_compact_aliases && !codec_to_alias.contains_key(&cid) {
                    let alias = next_alias_num.to_string();
                    next_alias_num += 1;
                    alias_to_codec.insert(alias.clone(), cid.clone());
                    codec_to_alias.insert(cid.clone(), alias);
                }
                let slot_obj = CodecSlot::Single(c.clone(), bpe_opt.clone());
                let model_kb = slot_obj.total_model_bytes() as f64 / 1024.0;
                let dict_kb = c.lz77_preset_dict().len() as f64 / 1024.0;
                if !quiet {
                    eprintln!(
                        "  [compile] {} ({} states, dict={:.1} KB, total={:.1} KB)",
                        cid, target_states, dict_kb, model_kb
                    );
                }
                // If no EM surprisal model was paired (e.g., full-corpus), use `c` itself for scoring
                let surp_for_apply = surp_opt
                    .map(|sm| (sm, bpe_opt.clone()))
                    .or(Some((c, bpe_opt)));
                codecs.insert(cid.clone(), slot_obj);
                new_apply_candidates.push((cid, surp_for_apply));
                newly_compiled_count += 1;
            }
        }
        if !quiet {
            eprintln!(
                "  [compile] ready {} codecs in {:.1}s",
                newly_compiled_count,
                t_comp.elapsed().as_secs_f64()
            );
        }
    }

    // PCA-guided multi-way InterleavedOptimizer discovery over continuous cluster models
    if enable_interleave
        && em_input_coder != InputCoder::Words
        && cluster_models.len() >= 2
        && !pool_docs.is_empty()
    {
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
                routing_mode: mux_routing_mode,
                pca_config: PcaConfig {
                    preprocess: PcaPreprocess::RowCentered,
                    window_size: 16,
                    max_components: 8,
                    compute_scores: false,
                },
                ..OptimizerConfig::default()
            };
            let opt_res_opt = match em_input_coder {
                InputCoder::Auto | InputCoder::Bytes => {
                    InterleavedOptimizer::optimize_bytes(&opt_bank, &disc_sample, &opt_cfg).ok()
                }
                InputCoder::Utf8 => std::str::from_utf8(&disc_sample).ok().and_then(|s| {
                    let syms: Vec<u32> = s.chars().map(|c| c as u32).collect();
                    InterleavedOptimizer::optimize_symbols(
                        &opt_bank,
                        &syms,
                        disc_sample.len(),
                        &opt_cfg,
                    )
                    .ok()
                }),
                InputCoder::LlmBpe => em_bpe.as_ref().and_then(|tok| {
                    let syms = tok.encode_bytes(&disc_sample);
                    InterleavedOptimizer::optimize_symbols(
                        &opt_bank,
                        &syms,
                        disc_sample.len(),
                        &opt_cfg,
                    )
                    .ok()
                }),
                InputCoder::Words => None,
            };
            if let Some(opt_res) = opt_res_opt {
                if let OptimizedScheme::Interleaved {
                    codec_indices,
                    codec,
                } = opt_res.scheme
                {
                    let cid = format!("{run_prefix}-pca-k{}", codec_indices.len());
                    if uses_compact_aliases && !codec_to_alias.contains_key(&cid) {
                        let alias = next_alias_num.to_string();
                        next_alias_num += 1;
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
                    codecs.insert(cid.clone(), CodecSlot::Interleaved(codec, em_bpe.clone()));
                    pca_multiway_ids.push(cid);
                }
            }
        }
    }
    let _ = next_alias_num;

    // 5. Stage C: Fast Surprisal-Pre-Screened Full-Archive Apply & Non-Compliant Migration Pass
    let mut total_saved_bytes: isize = 0;
    let mut total_overwrites: usize = 0;
    let total_slots = sfx_slots.len();
    let t_apply = Instant::now();

    let fallback_compliant_cids: Vec<String> = codecs
        .keys()
        .filter(|cid| !non_compliant_cids.contains(*cid))
        .cloned()
        .collect();

    if !new_apply_candidates.is_empty()
        || !pca_multiway_ids.is_empty()
        || !non_compliant_cids.is_empty()
    {
        if !quiet {
            eprintln!(
                "[apply] evaluating {} cluster/retrained + {} PCA interleaved codecs across all {} entries ({} non-compliant codecs migrating, top-2 pre-screen, {} workers)...",
                new_apply_candidates.len(),
                pca_multiway_ids.len(),
                total_slots,
                non_compliant_cids.len(),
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
            let chunk_sz = b_len.div_ceil(workers);
            let winners: Vec<Result<Option<(usize, String, Vec<u8>)>, String>> = thread::scope(
                |s| {
                    let mut handles = Vec::new();
                    for chunk in batch_raws.chunks(chunk_sz.max(1)) {
                        let slots_ref = &sfx_slots;
                        let codecs_ref = &codecs;
                        let cands_ref = &new_apply_candidates;
                        let multi_ref = &pca_multiway_ids;
                        let non_comp_ref = &non_compliant_cids;
                        let retrain_ref = &retrained_map;
                        let fallback_ref = &fallback_compliant_cids;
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

                            let must_migrate = non_comp_ref.contains(&cur_cid);

                            // Fast surprisal pre-screen to pick top-2 candidate codecs
                            let mut scored: Vec<(usize, f64)> = Vec::with_capacity(cands_ref.len());
                            for (ci, (_, surp_opt)) in cands_ref.iter().enumerate() {
                                let b = if let Some((sm, bpe_opt)) = surp_opt {
                                    fast_surprisal_bits(sm, bpe_opt.as_ref(), &plain)
                                } else {
                                    0.0
                                };
                                scored.push((ci, b));
                            }
                            scored.sort_by(|a, b| a.1.total_cmp(&b.1));
                            scored.truncate(2);

                            let mut try_ids: Vec<&str> = scored
                                .into_iter()
                                .map(|(ci, _)| cands_ref[ci].0.as_str())
                                .collect();
                            if must_migrate {
                                if let Some(rcid) = retrain_ref.get(&cur_cid) {
                                    if !try_ids.contains(&rcid.as_str()) {
                                        try_ids.push(rcid.as_str());
                                    }
                                }
                                if try_ids.is_empty() {
                                    for fc in fallback_ref {
                                        try_ids.push(fc.as_str());
                                    }
                                }
                            }
                            if plain.len() >= 2048 {
                                for mcid in multi_ref {
                                    if !try_ids.contains(&mcid.as_str()) {
                                        try_ids.push(mcid.as_str());
                                    }
                                }
                            }

                            let mut best_cid: Option<String> = None;
                            let mut best_sfx: Option<Vec<u8>> = None;
                            let mut best_payload: Option<Vec<u8>> = None;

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
                                        cand_codec.has_bpe(),
                                    )
                                };
                                let tot = hdr.len() + enc.len();
                                let cur_best = if must_migrate {
                                    best_sfx.as_ref().map(|v| v.len()).unwrap_or(usize::MAX)
                                } else {
                                    best_sfx.as_ref().map(|v| v.len()).unwrap_or(slot.current_len)
                                };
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
                            } else if must_migrate {
                                local.push(Err(format!(
                                    "No compliant codec could re-encode '{}' (previously '{}'); check --input-coder compatibility",
                                    slot.name, cur_cid
                                )));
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
                },
            );

            for res in winners {
                if let Some((idx, new_cid, new_sfx)) = res? {
                    let slot = &mut sfx_slots[idx];
                    let new_len = new_sfx.len();
                    if new_len <= slot.allocated_capacity {
                        work_file
                            .seek(SeekFrom::Start(slot.data_offset))
                            .map_err(|e| format!("In-place seek error: {e}"))?;
                        work_file
                            .write_all(&new_sfx)
                            .map_err(|e| format!("In-place overwrite error: {e}"))?;
                    } else {
                        // Downgraded payload grew beyond original slot capacity: append to scratch file
                        // so RAM stays O(1) even on multi-GB archives.
                        let new_offset = work_file
                            .seek(SeekFrom::End(0))
                            .map_err(|e| format!("Scratch append seek error: {e}"))?;
                        work_file
                            .write_all(&new_sfx)
                            .map_err(|e| format!("Scratch append write error: {e}"))?;
                        slot.data_offset = new_offset;
                        slot.allocated_capacity = new_len;
                    }
                    total_saved_bytes += (slot.current_len as isize) - (new_len as isize);
                    slot.current_len = new_len;
                    slot.codec_id = new_cid;
                    slot.migrated_bytes = None;
                    total_overwrites += 1;
                }
            }

            let processed = batch_end;
            if !quiet && (last_log.elapsed().as_secs_f64() >= 2.0 || processed == total_slots) {
                let dt = t_apply.elapsed().as_secs_f64().max(1e-6);
                let rate = processed as f64 / dt;
                let eta = (total_slots - processed) as f64 / rate.max(1e-6);
                eprintln!(
                    "  [apply] {}/{} ({:.1}%) | {} updated | delta {:+.2} MB | {:.0} entries/s | ETA {:.0}s",
                    processed,
                    total_slots,
                    100.0 * processed as f64 / total_slots as f64,
                    total_overwrites,
                    -(total_saved_bytes as f64) / 1e6,
                    rate,
                    eta
                );
                last_log = Instant::now();
            }
        }
        work_file.flush().map_err(|e| format!("Flush error: {e}"))?;
    }

    // 6. Stage D: Global MDL Backward-Elimination Pruning across ALL active compliant codecs
    let mut rejected_new_cids: BTreeSet<String> = BTreeSet::new();
    if mdl_gate {
        if !quiet && total_overwrites > 0 {
            print_codec_bank_table(
                "Pre-Pruning Codec Bank Analysis",
                &sfx_slots,
                &codecs,
                Some(&restrictions),
            );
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
        print_codec_bank_table(
            "Final Codec Bank Analysis (Post-Pruning)",
            &sfx_slots,
            &codecs,
            Some(&restrictions),
        );
        eprintln!(
            "[compact] pruning to {} surviving codecs and compacting -> {}...",
            surviving_cids.len(),
            final_output_path.display()
        );
    }

    // Phase 2C (Tier A): Physically co-locate .sfx entries by (winning EM cluster, title path)
    // for improved OS page-cache locality and topic-clustered sequential scans (100% O(1) intact).
    sfx_slots.sort_by(|a, b| {
        a.codec_id
            .cmp(&b.codec_id)
            .then_with(|| a.name.cmp(&b.name))
    });

    let mut final_names: Vec<String> = Vec::new();
    for cid in &surviving_cids {
        let cslot = &codecs[cid];
        final_names.push(format!("codecs/{cid}{}", cslot.ext()));
        if cslot.has_bpe() {
            final_names.push(format!("codecs/{cid}.bpe.txt"));
        }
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

    let name_codec_strategy = restrictions
        .downgrade_strategy(CodeStrategy::Range)
        .unwrap_or(CodeStrategy::Range);
    let name_lz77 = if restrictions.lz77 != Lz77Policy::Disable && !restrictions.require_sortable {
        Some(default_filename_lz77())
    } else {
        None
    };
    let final_name_codec =
        train_filename_codec_with_lz77(&final_names, 2, 256, name_codec_strategy, name_lz77)
            .map_err(|e| e.to_string())?;

    let out_file = File::create(&write_target_path)
        .map_err(|e| format!("Failed to create output {:?}: {e}", write_target_path))?;
    let writer = BufWriter::with_capacity(256 * 1024, out_file);
    let mut ecar_writer = EcarV2StreamWriter::create(writer, &final_name_codec)
        .map_err(|e| format!("Write error: {e}"))?;

    for cid in &surviving_cids {
        let cslot = &codecs[cid];
        let cbytes = cslot.to_bytes();
        let cname = format!("codecs/{cid}{}", cslot.ext());
        ecar_writer
            .write_entry(&cname, &cbytes, false)
            .map_err(|e| e.to_string())?;
        if let Some(bpe_raw) = cslot.bpe_bytes() {
            let bname = format!("codecs/{cid}.bpe.txt");
            ecar_writer
                .write_entry(&bname, &bpe_raw, false)
                .map_err(|e| e.to_string())?;
        }
    }

    if uses_compact_aliases {
        for cid in &surviving_cids {
            if let Some(alias) = codec_to_alias.get(cid) {
                let cslot = &codecs[cid];
                let wrapper = make_alias_wrapper(cid, cslot.is_interleaved(), cslot.has_bpe());
                ecar_writer
                    .write_entry(alias, &wrapper, true)
                    .map_err(|e| e.to_string())?;
            }
        }
    }

    for slot in &sfx_slots {
        let data = if let Some(ref mb) = slot.migrated_bytes {
            mb.clone()
        } else {
            read_slice_at(&mut work_file, slot.data_offset, slot.current_len)?
        };
        ecar_writer
            .write_entry(&slot.name, &data, slot.executable)
            .map_err(|e| e.to_string())?;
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
                        make_full_shebang(
                            "/usr/bin/env",
                            cid,
                            codec.is_interleaved(),
                            codec.has_bpe(),
                        )
                    }
                } else {
                    make_full_shebang("/usr/bin/env", cid, codec.is_interleaved(), codec.has_bpe())
                };
                let tot = hdr.len() + enc.len();
                if tot < raw_redir.len() && best_sfx.as_ref().map(|v| tot < v.len()).unwrap_or(true)
                {
                    let mut buf = Vec::with_capacity(tot);
                    buf.extend_from_slice(&hdr);
                    buf.extend_from_slice(&enc);
                    best_sfx = Some(buf);
                    best_cid = Some(cid.as_str());
                }
            }
            if let Some(sfx_data) = best_sfx {
                ecar_writer
                    .write_entry("redirects.json.sfx", &sfx_data, true)
                    .map_err(|e| e.to_string())?;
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
        work_file
            .seek(SeekFrom::Start(pt.data_offset))
            .map_err(|e| format!("Seek error: {e}"))?;
        ecar_writer
            .write_entry_from_reader(
                &pt.name,
                pt.data_len,
                pt.executable,
                &mut work_file,
                &mut copy_buf,
            )
            .map_err(|e| format!("Compact copy error: {e}"))?;
    }

    if !quiet && !stripped_json_names.is_empty() {
        eprintln!(
            "  [compact] stripped legacy JSON ({}) -> saved {:.2} MB",
            stripped_json_names.join(", "),
            stripped_json_bytes as f64 / 1e6
        );
    }

    ecar_writer
        .finish()
        .map_err(|e| format!("Flush error: {e}"))?;
    drop(work_file);

    if in_place_replace {
        fs::rename(&write_target_path, &final_output_path).map_err(|e| {
            let _ = fs::remove_file(&write_target_path);
            format!("Failed to atomically replace {:?}: {e}", final_output_path)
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
    restrictions: Option<&CodecRestrictions>,
) {
    let total_files = sfx_slots.len();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut payloads: BTreeMap<&str, usize> = BTreeMap::new();
    for s in sfx_slots {
        *counts.entry(s.codec_id.as_str()).or_insert(0) += 1;
        *payloads.entry(s.codec_id.as_str()).or_insert(0) += s.current_len;
    }

    let mut rows: Vec<(&str, usize, usize, usize, &'static str, Option<Vec<String>>)> = Vec::new();
    let mut total_model_bytes = 0usize;
    let mut total_payload_bytes = 0usize;
    for (cid, cslot) in codecs {
        let cnt = counts.get(cid.as_str()).copied().unwrap_or(0);
        if cnt == 0 {
            continue;
        }
        let pay = payloads.get(cid.as_str()).copied().unwrap_or(0);
        let mbytes = cslot.total_model_bytes();
        total_model_bytes += mbytes;
        total_payload_bytes += pay;
        let viol = restrictions.and_then(|r| {
            if r.is_active() {
                cslot.check_restrictions(r).err()
            } else {
                None
            }
        });
        rows.push((cid.as_str(), mbytes, cnt, pay, cslot.ext(), viol));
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
        "  {:<42} {:>8} {:>8} {:>7} {:>10} {:>8}  Note",
        "Codec", "ModelMB", "Files", "Share%", "PayloadMB", "AvgB"
    );
    for (cid, mbytes, cnt, pay, ext, viol) in &rows {
        let share = if total_files > 0 {
            100.0 * (*cnt as f64) / (total_files as f64)
        } else {
            0.0
        };
        let avg = if *cnt > 0 { *pay / *cnt } else { 0 };
        let note = if let Some(reasons) = viol {
            format!("[RETRAIN: {}]", reasons.join(", "))
        } else if *mbytes > *pay {
            "[MODEL > PAYLOAD]".to_string()
        } else if *mbytes * 4 > *pay {
            "[LOW UTIL]".to_string()
        } else {
            String::new()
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
        model_sizes.insert(cid.clone(), codecs[cid].total_model_bytes());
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
        let chunk_sz = n_own.div_ceil(workers);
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
                                    alt_codec.has_bpe(),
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
