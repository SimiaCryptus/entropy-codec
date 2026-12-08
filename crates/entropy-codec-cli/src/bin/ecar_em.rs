//! In-place monotonic-shrink `.ecar` EM-training refinement + final compaction (`ecar em-refine`).
//!
//! Algorithm:
//! 1. **Copy once:** Copy `<input.ecar>` to a single working scratch file `<output>.em-work`.
//! 2. **Seek-scan index:** Record `(data_offset, current_len, allocated_capacity)` for every
//!    `.sfx` entry, load existing `codecs/*.{ecdc,ecic}` and alias wrappers (`0`, `1`, ...).
//! 3. **Iterative EM Refinement:**
//!    - Decode `.sfx` entries from the working file to gather per-codec plaintext clusters.
//!    - Retrain successor `.ecdc` codecs per cluster + optional symbol-level Hard EM
//!      interleaved `.ecic` (with orthogonal LZ77).
//!    - For each `.sfx` entry, test new successor codecs; **whenever `new_sfx.len() < current_len`**
//!      (mathematically guaranteed `<= allocated_capacity`), seek to `data_offset` and
//!      **overwrite the slot in-place** in the working file!
//! 4. **Final Compaction:** Prune unreferenced codecs/aliases and stream-copy only
//!    `[data_offset .. data_offset + current_len]` of each entry into the compacted output `.ecar`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use entropy_codec::{
    decode_varint, encode_archive_header, encode_archive_record_header, parse_archive_header,
    train_filename_codec, train_successor_codecs_bytes, CodeStrategy, CodecConfig, CompiledCodec,
    EmMode, EmTrainConfig, Framing, InterleaveContextPolicy, InterleavedCodec, Lz77Config,
    MarkovConfig, MarkovTrainer, ECAR_FLAG_EXECUTABLE, ECAR_HEADER_PREFIX_LEN,
};

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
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
            CodecSlot::Single(c) => c.encode_bytes_eos(plaintext).map_err(|e| e.to_string()),
            CodecSlot::Interleaved(ic) => ic.encode_bytes_eos(plaintext).map_err(|e| e.to_string()),
        }
    }

    fn decode_eos(&self, encoded: &[u8]) -> Result<Vec<u8>, String> {
        match self {
            CodecSlot::Single(c) => c.decode_bytes_eos(encoded).map_err(|e| e.to_string()),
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
    codec_id: String,
    compact_shebang: bool,
    interpreter: String,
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

fn scan_ecar_records(path: &Path) -> Result<(CompiledCodec, Vec<RawRecord>), String> {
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
    let mut reader = BufReader::with_capacity(64 * 1024, f);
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

    // Check compact alias header like `#!../../0` or `#!./0`
    if !line.contains(' ') {
        let alias = line.rsplit('/').next()?;
        if let Some(cid) = alias_to_codec.get(alias) {
            return Some((cid.clone(), true, "/usr/bin/env -S ecdc".to_string(), payload));
        }
        return None;
    }

    // Full shebang header: `#!<interp> decode|interleave-decode --skip-shebang --codec <path>`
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

pub fn cmd_em_refine(args: &[String]) -> Result<(), String> {
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut max_iters: usize = 3;
    let mut order: usize = 3;
    let mut max_states: usize = 2048;
    let mut strategy = CodeStrategy::Range;
    let mut use_lz77 = true;
    let mut enable_interleave = true;
    let mut sample_bytes_per_cluster: usize = 4 * 1024 * 1024;
    let mut min_gain_bytes: usize = 1;
    let mut verify = false;
    let mut quiet = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output_path = Some(PathBuf::from(args.get(i).ok_or("Missing value for -o")?));
            }
            "--iters" => {
                i += 1;
                max_iters = args
                    .get(i)
                    .ok_or("Missing value for --iters")?
                    .parse()
                    .map_err(|_| "Invalid --iters")?;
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
            "--strategy" => {
                i += 1;
                strategy = parse_strategy(args.get(i).ok_or("Missing value for --strategy")?)?;
            }
            "--lz77" => use_lz77 = true,
            "--no-lz77" => use_lz77 = false,
            "--interleave" => enable_interleave = true,
            "--no-interleave" => enable_interleave = false,
            "--sample-bytes" => {
                i += 1;
                sample_bytes_per_cluster = args
                    .get(i)
                    .ok_or("Missing value for --sample-bytes")?
                    .parse()
                    .map_err(|_| "Invalid --sample-bytes")?;
            }
            "--min-gain-bytes" => {
                i += 1;
                min_gain_bytes = args
                    .get(i)
                    .ok_or("Missing value for --min-gain-bytes")?
                    .parse()
                    .map_err(|_| "Invalid --min-gain-bytes")?;
            }
            "--verify" => verify = true,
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
    fs::copy(&input_path, &work_path)
        .map_err(|e| format!("Failed to copy {:?} -> {:?}: {e}", input_path, work_path))?;
    let _work_guard = TempFileGuard(work_path.clone());

    // 2. Seek-scan index of the working file
    let (_orig_name_codec, records) = scan_ecar_records(&work_path)?;
    let mut work_file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&work_path)
        .map_err(|e| format!("Failed to open working file {:?}: {e}", work_path))?;

    let mut codecs: BTreeMap<String, CodecSlot> = BTreeMap::new();
    let mut alias_to_codec: BTreeMap<String, String> = BTreeMap::new();
    let mut codec_to_alias: BTreeMap<String, String> = BTreeMap::new();
    let mut next_alias_num: usize = 0;

    // First pass over scanned metadata: load embedded codecs and alias wrappers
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

    // Classify .sfx slots vs passthrough records
    let mut sfx_slots: Vec<SfxSlot> = Vec::new();
    let mut passthrough: Vec<RawRecord> = Vec::new();
    let mut uses_compact_aliases = !alias_to_codec.is_empty();

    for rec in records {
        if rec.name.starts_with("codecs/") || alias_to_codec.contains_key(&rec.name) {
            continue;
        }
        if rec.name.ends_with(".sfx") && rec.data_len > 0 {
            let raw = read_slice_at(&mut work_file, rec.data_offset, rec.data_len as usize)?;
            if let Some((cid, is_compact, interp, _payload)) =
                parse_sfx_header(&raw, &alias_to_codec)
            {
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
                        codec_id: cid,
                        compact_shebang: is_compact,
                        interpreter: interp,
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
            "ecar em-refine: {} ({} .sfx entries, {} initial codecs, {:.2} MB sfx payload)",
            input_path.display(),
            sfx_slots.len(),
            codecs.len(),
            initial_sfx_bytes as f64 / 1e6
        );
    }

    // 3. Iterative EM Refinement with in-place monotonic-shrink overwrites
    let mut total_saved_bytes: usize = 0;
    let mut total_overwrites: usize = 0;
    let mut completed_iters: usize = 0;

    for iter in 1..=max_iters {
        completed_iters = iter;
        // E-step: decode current working blobs and gather per-cluster training samples
        let mut cluster_samples: BTreeMap<String, Vec<Vec<u8>>> = BTreeMap::new();
        let mut cluster_bytes: BTreeMap<String, usize> = BTreeMap::new();
        let mut mixed_sample: Vec<u8> = Vec::new();

        for slot in &sfx_slots {
            let raw = read_slice_at(&mut work_file, slot.data_offset, slot.current_len)?;
            let Some((cid, _, _, payload)) = parse_sfx_header(&raw, &alias_to_codec) else {
                continue;
            };
            let Some(cslot) = codecs.get(&cid) else {
                continue;
            };
            let plain = cslot.decode_eos(payload)?;

            let cur_b = cluster_bytes.entry(cid.clone()).or_insert(0);
            if *cur_b < sample_bytes_per_cluster {
                *cur_b += plain.len();
                cluster_samples.entry(cid).or_default().push(plain.clone());
            }
            if mixed_sample.len() < 512 * 1024 {
                mixed_sample.extend_from_slice(&plain);
            }
        }

        // M-step: retrain successor codecs for each populated cluster (+ optional interleaved .ecic)
        let mut new_candidate_ids: Vec<String> = Vec::new();
        let mut non_lz_seeds: Vec<CompiledCodec> = Vec::new();

        let mut mk_cfg = MarkovConfig::bytes(order);
        mk_cfg.max_states = max_states;
        let mut base_codec_cfg = CodecConfig::huffman()
            .with_strategy(strategy)
            .with_framing(Framing::EosDelimited);
        if use_lz77 {
            base_codec_cfg = base_codec_cfg.with_lz77(Lz77Config::default());
        }

        for (cid, docs) in &cluster_samples {
            let total_b: usize = docs.iter().map(|d| d.len()).sum();
            if total_b < 128 {
                continue;
            }
            let mut trainer = MarkovTrainer::new(mk_cfg.clone()).map_err(|e| e.to_string())?;
            for d in docs {
                trainer.feed_bytes(d);
            }
            let model = trainer.build().map_err(|e| e.to_string())?;
            let compiled =
                CompiledCodec::compile(&model, base_codec_cfg.clone()).map_err(|e| e.to_string())?;

            let new_cid = format!("em-r{iter}-{cid}");
            if uses_compact_aliases {
                let alias = next_alias_num.to_string();
                next_alias_num += 1;
                alias_to_codec.insert(alias.clone(), new_cid.clone());
                codec_to_alias.insert(new_cid.clone(), alias);
            }
            codecs.insert(new_cid.clone(), CodecSlot::Single(compiled));
            new_candidate_ids.push(new_cid);

            // Also keep up to 3 non-LZ77 Range seeds for symbol-level interleaved EM
            if enable_interleave && non_lz_seeds.len() < 3 {
                let seed_cfg = CodecConfig::range().with_framing(Framing::EosDelimited);
                if let Ok(sc) = CompiledCodec::compile(&model, seed_cfg) {
                    non_lz_seeds.push(sc);
                }
            }
        }

        // Optional symbol-level Hard EM interleaved + orthogonal LZ77 successor bundle
        if enable_interleave && non_lz_seeds.len() >= 2 && mixed_sample.len() >= 256 {
            let mut il_mk = MarkovConfig::bytes(order.min(3));
            il_mk.max_states = max_states.min(1024);
            let em_cfg = EmTrainConfig {
                mode: EmMode::Hard,
                max_iterations: 2,
                context_policy: InterleaveContextPolicy::Lockstep,
                framing: Framing::EosDelimited,
                lz77: if use_lz77 {
                    Some(Lz77Config::default())
                } else {
                    None
                },
                markov_config: il_mk,
                codec_config: CodecConfig::range().with_framing(Framing::EosDelimited),
                ..EmTrainConfig::default()
            };
            if let Ok(em_res) = train_successor_codecs_bytes(
                &non_lz_seeds,
                &[mixed_sample.as_slice()],
                &[mixed_sample.as_slice()],
                &em_cfg,
            ) {
                if let Some(ic) = em_res.interleaved {
                    let new_cid = format!("em-r{iter}-interleaved");
                    if uses_compact_aliases {
                        let alias = next_alias_num.to_string();
                        next_alias_num += 1;
                        alias_to_codec.insert(alias.clone(), new_cid.clone());
                        codec_to_alias.insert(new_cid.clone(), alias);
                    }
                    codecs.insert(new_cid.clone(), CodecSlot::Interleaved(ic));
                    new_candidate_ids.push(new_cid);
                }
            }
        }

        if new_candidate_ids.is_empty() {
            break;
        }

        // In-place monotonic-shrink overwrite pass over the working file!
        let mut saved_iter: usize = 0;
        let mut overwritten_iter: usize = 0;
        let total_slots = sfx_slots.len();

        for (slot_idx, slot) in sfx_slots.iter_mut().enumerate() {
            let raw = read_slice_at(&mut work_file, slot.data_offset, slot.current_len)?;
            let Some((cur_cid, _, _, cur_payload)) = parse_sfx_header(&raw, &alias_to_codec) else {
                continue;
            };
            let Some(cur_codec) = codecs.get(&cur_cid) else {
                continue;
            };
            let plain = cur_codec.decode_eos(cur_payload)?;

            let mut best_cid: Option<String> = None;
            let mut best_sfx: Option<Vec<u8>> = None;
            let mut best_payload: Option<Vec<u8>> = None;

            for cand_id in &new_candidate_ids {
                let cand_codec = &codecs[cand_id];
                let enc = cand_codec.encode_eos(&plain)?;
                let hdr = if slot.compact_shebang {
                    let alias = &codec_to_alias[cand_id];
                    make_compact_shebang(&slot.name, alias)
                } else {
                    make_full_shebang(&slot.interpreter, cand_id, cand_codec.is_interleaved())
                };
                let total_len = hdr.len() + enc.len();
                let current_best_len = best_sfx.as_ref().map(|v| v.len()).unwrap_or(slot.current_len);
                if total_len < current_best_len {
                    let mut buf = Vec::with_capacity(total_len);
                    buf.extend_from_slice(&hdr);
                    buf.extend_from_slice(&enc);
                    best_cid = Some(cand_id.clone());
                    best_sfx = Some(buf);
                    best_payload = Some(enc);
                }
            }

            // Guaranteed-capacity in-place overwrite!
            if let (Some(new_cid), Some(new_sfx), Some(new_payload)) =
                (best_cid, best_sfx, best_payload)
            {
                debug_assert!(new_sfx.len() < slot.current_len);
                debug_assert!(new_sfx.len() <= slot.allocated_capacity);

                if verify {
                    let dec = codecs[&new_cid].decode_eos(&new_payload)?;
                    if dec != plain {
                        return Err(format!(
                            "Lossless verification failed for '{}' under '{}'",
                            slot.name, new_cid
                        ));
                    }
                }

                work_file
                    .seek(SeekFrom::Start(slot.data_offset))
                    .map_err(|e| format!("In-place seek error: {e}"))?;
                work_file
                    .write_all(&new_sfx)
                    .map_err(|e| format!("In-place overwrite error: {e}"))?;

                saved_iter += slot.current_len - new_sfx.len();
                slot.current_len = new_sfx.len();
                slot.codec_id = new_cid;
                overwritten_iter += 1;
            }

            if !quiet && total_slots >= 5000 && (slot_idx + 1) % 10_000 == 0 {
                eprintln!(
                    "  [iter {iter}] {}/{} entries checked ({overwritten_iter} improved, saved {:.2} MB so far)",
                    slot_idx + 1,
                    total_slots,
                    saved_iter as f64 / 1e6
                );
            }
        }

        work_file.flush().map_err(|e| format!("Flush error: {e}"))?;
        total_saved_bytes += saved_iter;
        total_overwrites += overwritten_iter;

        if !quiet {
            eprintln!(
                "  iter {iter}: overwritten={overwritten_iter}/{} entries | saved {saved_iter} B in-place",
                sfx_slots.len()
            );
        }

        if saved_iter < min_gain_bytes {
            break;
        }
    }

    // 4. Final Compaction / Rewrite Pass (pruning unreferenced codecs & removing slack bytes)
    let mut surviving_cids: BTreeSet<String> = BTreeSet::new();
    for slot in &sfx_slots {
        surviving_cids.insert(slot.codec_id.clone());
    }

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
        final_names.push(pt.name.clone());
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

    // Write surviving codecs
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

    // Write surviving compact alias wrappers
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

    // Stream-copy compacted .sfx slots directly from working file (zero slack, zero re-encoding!)
    for slot in &sfx_slots {
        let data = read_slice_at(&mut work_file, slot.data_offset, slot.current_len)?;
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

    // Stream-copy passthrough entries (updating manifest.json with surviving codecs/aliases if present)
    let mut copy_buf = vec![0u8; 256 * 1024];
    for pt in &passthrough {
        if pt.name == "manifest.json" {
            let mut m_json = String::from("{\n");
            m_json.push_str("  \"em_refined\": true,\n");
            m_json.push_str(&format!("  \"em_iterations\": {completed_iters},\n"));
            m_json.push_str(&format!("  \"em_overwrites\": {total_overwrites},\n"));
            m_json.push_str(&format!("  \"em_bytes_saved\": {total_saved_bytes},\n"));
            m_json.push_str(&format!("  \"files_written\": {},\n", sfx_slots.len()));
            m_json.push_str(&format!(
                "  \"total_sfx_bytes\": {},\n",
                sfx_slots.iter().map(|s| s.current_len).sum::<usize>()
            ));
            m_json.push_str("  \"codecs\": [");
            for (idx, cid) in surviving_cids.iter().enumerate() {
                if idx > 0 {
                    m_json.push_str(", ");
                }
                m_json.push_str(&format!("\"{cid}\""));
            }
            m_json.push_str("],\n  \"codec_files\": {");
            for (idx, cid) in surviving_cids.iter().enumerate() {
                if idx > 0 {
                    m_json.push_str(", ");
                }
                m_json.push_str(&format!("\"{cid}\": \"codecs/{cid}{}\"", codecs[cid].ext()));
            }
            m_json.push_str("},\n  \"codec_aliases\": {");
            let mut first_a = true;
            for cid in &surviving_cids {
                if let Some(alias) = codec_to_alias.get(cid) {
                    if !first_a {
                        m_json.push_str(", ");
                    }
                    first_a = false;
                    m_json.push_str(&format!("\"{alias}\": \"{cid}\""));
                }
            }
            m_json.push_str("}\n}\n");
            let m_bytes = m_json.as_bytes();
            let rec_hdr = encode_archive_record_header(
                &final_name_codec,
                &pt.name,
                m_bytes.len() as u64,
                false,
            )
            .map_err(|e| e.to_string())?;
            writer.write_all(&rec_hdr).map_err(|e| e.to_string())?;
            writer.write_all(m_bytes).map_err(|e| e.to_string())?;
            continue;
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
            "Compacted -> {} ({:.2} MB -> {:.2} MB) | sfx payload: {} B -> {} B (saved {} B across {} overwrites in {} iters, {} surviving codecs, {:.2}s)",
            final_output_path.display(),
            input_size as f64 / 1e6,
            output_size as f64 / 1e6,
            initial_sfx_bytes,
            final_sfx_bytes,
            total_saved_bytes,
            total_overwrites,
            completed_iters,
            surviving_cids.len(),
            t0.elapsed().as_secs_f64()
        );
    }

    Ok(())
}
