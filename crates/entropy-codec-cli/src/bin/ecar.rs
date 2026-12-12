//! `ecar` — Entropy-Coded Archive CLI.
//!
//! Packs and unpacks `.ecar` archives, which train a compact filename codec once,
//! embed it in the archive header, and store each file as a length-delimited record
//! with entropy-coded filenames and zero 512-byte block padding.

mod ecar_em;
mod ecar_library;

use std::env;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::process;
use std::time::Instant;

use entropy_codec::{
    decode_index_block, default_filename_lz77, parse_archive_header,
    train_filename_codec_with_lz77, ArchiveHeader, CodeStrategy, CompiledCodec, EcarV2StreamWriter,
    ECAR_FLAG_EXECUTABLE, ECAR_HEADER_PREFIX_LEN, ECAR_INDEX_BLOCK_SIZE, ECAR_MAGIC,
    ECAR_VERSION_V1, ECAR_VERSION_V2,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    eprintln!(
        "\
ecar {VERSION} — Entropy-Coded Archive tool (zero-padding, entropy-coded filenames)

USAGE:
  ecar pack <inputs...> -o <archive.ecar> [OPTIONS]
  ecar unpack <archive.ecar> [-C <out_dir>]
  ecar list <archive.ecar> [--json] [--stats]
  ecar convert-tar <input.tar> -o <archive.ecar> [OPTIONS]
  ecar optimize <archive.ecar> [-o <output.ecar>] [OPTIONS]

ALIASES:
  pack        c, create
  unpack      x, extract
  list        t, ls
  optimize    opt, em-refine, refine

OPTIONS (pack / convert-tar):
  -o, --output <path>        Output .ecar archive path (required)
  -C, --dir <path>           Base directory (pack: strip prefix / chdir; unpack: extract dir)
  --order <k>                Filename Markov order (default: 2)
  --max-states <n>           Max Markov states for filename codec (default: 256)
  --strategy <name>          Filename codec strategy: huffman (default), range, arith
  --no-lz77                  Disable LZ77 in filename index codec (default: enabled for v2 1 KiB blocks)
  --name-codec <file.ecdc>   Use a pre-trained EOS-delimited .ecdc codec for filenames
  -q, --quiet                Suppress progress summary

OPTIONS (optimize / em-refine):
  -o, --output <path>        Compacted refined .ecar output path (omit to atomically replace input)
  --num-seeds <N>            Additional outlier codecs to seed from largest least-compressed files (default: 10)
  --seed-pool <N>            Random pool size scanned for outlier seeding (default: 2000)
  --seed-library <path|url>  Codec library manifest.json, catalog.json, dir, or URL for initialization oracles
  --library-cache <dir>      Local cache directory when --seed-library is an http(s):// URL
  --max-library-seeds <N>    Max library-oracle-derived seeds (remaining slots use residual outliers)
  --generations, --iters <G> Expanding-sample EM generations (default: 8)
  --sample-start <N>         Initial EM random sample size in generation 1 (default: 2000)
  --sample-end <N>           Final EM random sample size in generation G (default: 50000)
  --order <k>                Markov context length for seed & grown codecs (default: 6)
  --max-states <n>           Max Markov states for grown codecs (default: 4096)
  --max-k <K>                Max cyclic codecs K for PCA-guided multi-way discovery (default: 4)
  --strategy <name>          Force codec strategy: range, huffman, fuzzy-huffman, arith,
                             garsia-wachs (gw), gilbert-moore (gm)
  --lz77 / --force-lz77      Force LZ77 enabled on all codecs (retrains non-LZ77 codecs)
  --no-lz77                  Disable LZ77 on all codecs (retrains LZ77 codecs)
  --interleave / --no-interleave
                             Enable/disable symbol-level Hard EM .ecic bundle (default: enabled)
  --sortable, --sort-preserving
                             Require strict lexicographical sort invariance (disables LZ77/interleave/words)
  --boundary <any|bit|byte>  Restrict boundary fidelity (bit = prefix-free, byte = byte-renormalizing)
  --bit-boundary, --prefix-free
                             Shorthand for --boundary bit (Huffman/Garsia-Wachs/Gilbert-Moore)
  --byte-boundary, --byte-aligned
                             Shorthand for --boundary byte (Range coder)
  --profile <fast|balanced|ratio>
                             Speed vs. compression ratio profile (--fast / --max-ratio shorthands)
  --ban <family[,...]>       Ban strategy families: mlp, neural, arith, range, prefix, interleave
  --no-mlp, --no-neural      Shorthand for --ban neural
  --input-coder <name>       Force input coder: bytes, utf8, llm-bpe (llm-byte-pairs), words
  --bytes / --utf8 / --llm-bpe / --words
                             Shorthand flags to force the input coder
  --bpe <merges.txt>         Pre-trained BPE merge table for --llm-bpe (optional)
  --bpe-vocab <N>            Target BPE vocabulary size when training --llm-bpe (default: 512)
  --word-vocab <N>           Target dictionary size when training --words (default: 2048)
  --max-train-bytes <N>      Max plaintext bytes per cluster per generation (default: 8388608)
  --min-cluster-files <N>    Min winning files to keep a grown codec (default: 25)
  --workers, -j <N>          Parallel worker threads (default: CPU count, max 16)
  --seed <U64>               Deterministic PRNG seed (default: 42)
  --verify                   Verify lossless round-trip on every in-place overwrite
  --multiscale               Enable nested multiscale EM (Tier 1 lang/format -> Tier 2 topical -> Non-Cyclic Mux)
  --mux-mode <M>             Interleaved routing mode: cyclic | non-cyclic (default: non-cyclic with --multiscale)
  --mux-selector <S>         Non-cyclic selector coding: uniform | transition (default: transition)
  --lang-order <N>           Phase 1 language/format Markov order (default: 3)
  --lang-states <N>          Phase 1 language/format state cap (default: 512)
  --lang-seeds <N>           Phase 1 outlier basis seeds (default: 8)
  --lang-gens <N>            Phase 1 EM generations (default: 4)
  --lang-max-active <1|2>    Phase 1 per-doc combinatorial basis cap (default: 2)
  --topic-order <N>          Phase 2 topical vocabulary Markov order (default: 6)
  --topic-states <N>         Phase 2 topical state cap (default: 2048)
  --topic-seeds <N>          Phase 2 residual-driven topical seeds (default: 10)
  --topic-gens <N>           Phase 2 EM generations (default: 6)
  --topic-attribution <A>    Phase 2 attribution granularity: doc | symbol (default: doc)
  --enable-neural            Opt-in Phase 3 neural (MLP/attention) specialist (off by default)
  --neural-hidden <N>        Phase 3 neural hidden width (default: 24)
  --neural-context <N>       Phase 3 neural context window (default: 4)
  --neural-attn-heads <N>    Phase 3 self-attention heads, 0=MLP only (default: 0)
  --neural-speed-weight <F>  Phase 3 speed penalty in bits/byte for MDL gate (default: 0.35)
  --prune-only               Skip seeding/EM and run Global MDL backward-elimination pruning only
  --no-mdl-gate              Keep new codecs even if payload savings <= model byte size
  -q, --quiet                Suppress progress summary

OPTIONS (list):
  --json                     Emit JSON array of entries
  --names-only               Fast index-only listing (reads only 1 KiB index blocks on ECAR v2)
  --stats                    Print archive overhead & filename compression stats"
    );
}

fn parse_strategy(s: &str) -> Result<CodeStrategy, String> {
    match s.to_ascii_lowercase().as_str() {
        "huffman" | "canonical" | "canonical-huffman" => Ok(CodeStrategy::CanonicalHuffman),
        "range" => Ok(CodeStrategy::Range),
        "arith" | "arithmetic" => Ok(CodeStrategy::Arithmetic),
        "gilbert-moore" | "gm" => Ok(CodeStrategy::GilbertMoore),
        "garsia-wachs" | "gw" => Ok(CodeStrategy::GarsiaWachs),
        other => Err(format!(
            "Unknown strategy '{other}' (expected: huffman, range, arith, gilbert-moore, garsia-wachs)"
        )),
    }
}

fn is_executable_meta(meta: &fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        false
    }
}

fn set_executable(path: &Path, executable: bool) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = if executable { 0o755 } else { 0o644 };
        fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
    }
    #[cfg(not(unix))]
    {
        let _ = (path, executable);
    }
    Ok(())
}

fn normalize_archive_name(rel: &Path) -> Result<String, String> {
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(s) => {
                let s = s
                    .to_str()
                    .ok_or_else(|| format!("Non-UTF-8 path component: {:?}", rel))?;
                parts.push(s);
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("Refusing unsafe path component in {:?}", rel));
            }
        }
    }
    if parts.is_empty() {
        return Err(format!("Empty archive path from {:?}", rel));
    }
    Ok(parts.join("/"))
}

fn sanitize_extract_path(out_dir: &Path, name: &str) -> Result<PathBuf, String> {
    let mut dest = out_dir.to_path_buf();
    let p = Path::new(name);
    let mut has_component = false;
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(s) => {
                dest.push(s);
                has_component = true;
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("Refusing unsafe archive entry path: {:?}", name));
            }
        }
    }
    if !has_component {
        return Err(format!("Empty archive entry path: {:?}", name));
    }
    Ok(dest)
}

struct PendingFile {
    fs_path: PathBuf,
    archive_name: String,
    size: u64,
    executable: bool,
}

fn collect_files(base_dir: &Path, input: &Path, out: &mut Vec<PendingFile>) -> Result<(), String> {
    let full = if input.is_absolute() {
        input.to_path_buf()
    } else {
        base_dir.join(input)
    };
    let meta = fs::metadata(&full).map_err(|e| format!("Failed to stat {:?}: {e}", full))?;
    if meta.is_file() {
        let rel = full.strip_prefix(base_dir).unwrap_or(input);
        let archive_name = normalize_archive_name(rel)?;
        out.push(PendingFile {
            fs_path: full,
            archive_name,
            size: meta.len(),
            executable: is_executable_meta(&meta),
        });
    } else if meta.is_dir() {
        let mut entries: Vec<_> = fs::read_dir(&full)
            .map_err(|e| format!("Failed to read dir {:?}: {e}", full))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("Failed to read dir entry in {:?}: {e}", full))?;
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let child = entry.path();
            let rel = child.strip_prefix(base_dir).unwrap_or(&child);
            collect_files(base_dir, rel, out)?;
        }
    }
    Ok(())
}

fn read_varint_reader<R: Read>(r: &mut R) -> io::Result<Option<u64>> {
    let mut val: u64 = 0;
    let mut shift: u32 = 0;
    let mut byte = [0u8; 1];
    for i in 0..10 {
        match r.read(&mut byte)? {
            0 => {
                if i == 0 {
                    return Ok(None);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated ECAR varint",
                ));
            }
            _ => {
                let b = byte[0];
                val |= ((b & 0x7F) as u64) << shift;
                if (b & 0x80) == 0 {
                    return Ok(Some(val));
                }
                shift += 7;
            }
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "ECAR varint overflow",
    ))
}

fn read_ecar_header_stream<R: Read>(r: &mut R) -> Result<(ArchiveHeader, usize), String> {
    let mut prefix = [0u8; ECAR_HEADER_PREFIX_LEN];
    r.read_exact(&mut prefix)
        .map_err(|e| format!("Failed to read ECAR header: {e}"))?;
    if prefix[0..4] != ECAR_MAGIC {
        return Err("Not an ECAR archive (bad magic)".to_string());
    }
    if prefix[4] != ECAR_VERSION_V1 && prefix[4] != ECAR_VERSION_V2 {
        return Err(format!("Unsupported ECAR version {}", prefix[4]));
    }
    let codec_len = u32::from_le_bytes([prefix[6], prefix[7], prefix[8], prefix[9]]) as usize;
    let mut header_buf = Vec::with_capacity(ECAR_HEADER_PREFIX_LEN + codec_len);
    header_buf.extend_from_slice(&prefix);
    header_buf.resize(ECAR_HEADER_PREFIX_LEN + codec_len, 0);
    r.read_exact(&mut header_buf[ECAR_HEADER_PREFIX_LEN..])
        .map_err(|e| format!("Failed to read embedded filename codec: {e}"))?;
    let (hdr, offset) = parse_archive_header(&header_buf).map_err(|e| e.to_string())?;
    Ok((hdr, offset))
}

fn read_index_block_stream<R: Read>(
    r: &mut R,
) -> Result<Option<[u8; ECAR_INDEX_BLOCK_SIZE]>, String> {
    let mut block = [0u8; ECAR_INDEX_BLOCK_SIZE];
    let mut filled = 0usize;
    while filled < ECAR_INDEX_BLOCK_SIZE {
        match r.read(&mut block[filled..]) {
            Ok(0) => {
                if filled == 0 {
                    return Ok(None);
                }
                return Err("Truncated ECAR v2 1 KiB index block".to_string());
            }
            Ok(n) => filled += n,
            Err(e) => return Err(format!("I/O error reading ECAR v2 index block: {e}")),
        }
    }
    Ok(Some(block))
}

struct StreamRecordHeader {
    flags: u8,
    name: String,
    enc_name_len: usize,
    data_len: u64,
    header_bytes: usize,
}

fn read_record_header_stream<R: Read>(
    r: &mut R,
    name_codec: &CompiledCodec,
) -> Result<Option<StreamRecordHeader>, String> {
    let mut flags_buf = [0u8; 1];
    match r.read(&mut flags_buf) {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(e) => return Err(format!("I/O error reading record flags: {e}")),
    }
    let flags = flags_buf[0];

    let enc_name_len = read_varint_reader(r)
        .map_err(|e| format!("Failed to read enc_name_len: {e}"))?
        .ok_or_else(|| "Unexpected EOF reading enc_name_len".to_string())?
        as usize;

    let mut enc_name = vec![0u8; enc_name_len];
    r.read_exact(&mut enc_name)
        .map_err(|e| format!("Failed to read encoded filename ({enc_name_len} B): {e}"))?;

    let raw_name = name_codec
        .decode_bytes_eos(&enc_name)
        .map_err(|e| format!("Failed to decode filename: {e}"))?;
    let name = String::from_utf8(raw_name)
        .map_err(|_| "Decoded ECAR filename is not valid UTF-8".to_string())?;

    let data_len = read_varint_reader(r)
        .map_err(|e| format!("Failed to read data_len: {e}"))?
        .ok_or_else(|| "Unexpected EOF reading data_len".to_string())?;

    let varint_len = |mut v: u64| -> usize {
        let mut n = 1;
        while v >= 0x80 {
            v >>= 7;
            n += 1;
        }
        n
    };
    let header_bytes = 1 + varint_len(enc_name_len as u64) + enc_name_len + varint_len(data_len);

    Ok(Some(StreamRecordHeader {
        flags,
        name,
        enc_name_len,
        data_len,
        header_bytes,
    }))
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    let mut output: Option<PathBuf> = None;
    let mut base_dir: Option<PathBuf> = None;
    let mut order: usize = 2;
    let mut max_states: usize = 256;
    let mut strategy = CodeStrategy::CanonicalHuffman;
    let mut use_lz77 = true;
    let mut name_codec_path: Option<PathBuf> = None;
    let mut quiet = false;
    let mut inputs: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output = Some(PathBuf::from(
                    args.get(i).ok_or("Missing value for -o/--output")?,
                ));
            }
            "-C" | "--dir" => {
                i += 1;
                base_dir = Some(PathBuf::from(
                    args.get(i).ok_or("Missing value for -C/--dir")?,
                ));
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
            "--no-lz77" => use_lz77 = false,
            "--lz77" => use_lz77 = true,
            "--name-codec" => {
                i += 1;
                name_codec_path = Some(PathBuf::from(
                    args.get(i).ok_or("Missing value for --name-codec")?,
                ));
            }
            "-q" | "--quiet" => quiet = true,
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if other.starts_with('-') => return Err(format!("Unknown flag: {other}")),
            path => inputs.push(PathBuf::from(path)),
        }
        i += 1;
    }

    let out_path = output.ok_or("Missing required -o <archive.ecar>")?;
    if inputs.is_empty() {
        return Err("No input files or directories specified".to_string());
    }

    let t0 = Instant::now();
    let cwd = base_dir.unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let mut files = Vec::new();
    for inp in &inputs {
        collect_files(&cwd, inp, &mut files)?;
    }

    let name_codec = if let Some(p) = name_codec_path {
        let bytes = fs::read(&p).map_err(|e| format!("Failed to read codec {:?}: {e}", p))?;
        CompiledCodec::from_bytes(&bytes).map_err(|e| e.to_string())?
    } else {
        let names: Vec<&str> = files.iter().map(|f| f.archive_name.as_str()).collect();
        let lz77 = if use_lz77 {
            Some(default_filename_lz77())
        } else {
            None
        };
        train_filename_codec_with_lz77(&names, order, max_states, strategy, lz77)
            .map_err(|e| e.to_string())?
    };

    let out_file =
        File::create(&out_path).map_err(|e| format!("Failed to create {:?}: {e}", out_path))?;
    let writer = BufWriter::with_capacity(256 * 1024, out_file);
    let mut ecar_writer =
        EcarV2StreamWriter::create(writer, &name_codec).map_err(|e| format!("Write error: {e}"))?;

    let mut copy_buf = vec![0u8; 256 * 1024];

    for f in &files {
        let mut src =
            File::open(&f.fs_path).map_err(|e| format!("Failed to open {:?}: {e}", f.fs_path))?;
        ecar_writer
            .write_entry_from_reader(
                &f.archive_name,
                f.size,
                f.executable,
                &mut src,
                &mut copy_buf,
            )
            .map_err(|e| format!("Failed to pack {:?}: {e}", f.fs_path))?;
    }

    let stats = ecar_writer
        .finish()
        .map_err(|e| format!("Flush error: {e}"))?;
    let total_out = stats.total_bytes;
    let total_index_bytes = stats.index_blocks * ECAR_INDEX_BLOCK_SIZE as u64;
    let total_overhead = stats.header_bytes + total_index_bytes + stats.total_data_varint_bytes;
    let equiv_tar_overhead = files.len() as u64 * 768; // ~512B header + ~256B avg padding

    if !quiet {
        eprintln!(
            "Packed {} files -> {} ({:.2} MB, ECAR v2, {} x 1 KiB index blocks) in {:.2}s",
            files.len(),
            out_path.display(),
            total_out as f64 / 1e6,
            stats.index_blocks,
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "  Payload: {:.2} MB | Name codec: {:.1} KB | Index blocks: {:.2} MB ({:.2} MB compressed / {:.2} MB raw names) | Est. tar overhead saved: ~{:.2} MB",
            stats.total_data_bytes as f64 / 1e6,
            (stats.header_bytes - ECAR_HEADER_PREFIX_LEN as u64) as f64 / 1e3,
            total_index_bytes as f64 / 1e6,
            stats.total_index_payload_bytes as f64 / 1e6,
            stats.total_raw_name_bytes as f64 / 1e6,
            equiv_tar_overhead.saturating_sub(total_overhead) as f64 / 1e6
        );
    }
    Ok(())
}

fn cmd_unpack(args: &[String]) -> Result<(), String> {
    let mut archive_path: Option<PathBuf> = None;
    let mut out_dir = PathBuf::from(".");
    let mut quiet = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-C" | "--dir" => {
                i += 1;
                out_dir = PathBuf::from(args.get(i).ok_or("Missing value for -C/--dir")?);
            }
            "-q" | "--quiet" => quiet = true,
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if other.starts_with('-') => return Err(format!("Unknown flag: {other}")),
            path => {
                if archive_path.is_none() {
                    archive_path = Some(PathBuf::from(path));
                } else {
                    return Err(format!("Unexpected extra argument: {path}"));
                }
            }
        }
        i += 1;
    }

    let archive_path = archive_path.ok_or("Missing <archive.ecar>")?;
    let t0 = Instant::now();
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Failed to create output dir {:?}: {e}", out_dir))?;

    let f =
        File::open(&archive_path).map_err(|e| format!("Failed to open {:?}: {e}", archive_path))?;
    let mut reader = BufReader::with_capacity(256 * 1024, f);
    let (hdr, _) = read_ecar_header_stream(&mut reader)?;

    let mut count: u64 = 0;
    let mut total_bytes: u64 = 0;
    let mut copy_buf = vec![0u8; 256 * 1024];

    let extract_payload = |reader: &mut BufReader<File>,
                           out_dir: &Path,
                           name: &str,
                           flags: u8,
                           data_len: u64,
                           copy_buf: &mut [u8]|
     -> Result<(), String> {
        let dest = sanitize_extract_path(out_dir, name)?;
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir {:?}: {e}", parent))?;
        }
        let mut out_f =
            File::create(&dest).map_err(|e| format!("Failed to create {:?}: {e}", dest))?;
        let mut remaining = data_len;
        while remaining > 0 {
            let to_read = (remaining as usize).min(copy_buf.len());
            reader
                .read_exact(&mut copy_buf[..to_read])
                .map_err(|e| format!("Truncated payload for {:?}: {e}", name))?;
            out_f
                .write_all(&copy_buf[..to_read])
                .map_err(|e| format!("Write error on {:?}: {e}", dest))?;
            remaining -= to_read as u64;
        }
        drop(out_f);
        if (flags & ECAR_FLAG_EXECUTABLE) != 0 {
            set_executable(&dest, true)
                .map_err(|e| format!("Failed to set permissions on {:?}: {e}", dest))?;
        }
        Ok(())
    };

    if hdr.version == ECAR_VERSION_V1 {
        while let Some(rec) = read_record_header_stream(&mut reader, &hdr.name_codec)? {
            extract_payload(
                &mut reader,
                &out_dir,
                &rec.name,
                rec.flags,
                rec.data_len,
                &mut copy_buf,
            )?;
            count += 1;
            total_bytes += rec.data_len;
        }
    } else {
        while let Some(block) = read_index_block_stream(&mut reader)? {
            let parsed = decode_index_block(&hdr.name_codec, &block)
                .map_err(|e| format!("Failed to decode ECAR v2 index block: {e}"))?;
            for entry in parsed.entries {
                let data_len = read_varint_reader(&mut reader)
                    .map_err(|e| format!("Failed to read data_len for {:?}: {e}", entry.name))?
                    .ok_or_else(|| {
                        format!("Unexpected EOF reading data_len for {:?}", entry.name)
                    })?;
                extract_payload(
                    &mut reader,
                    &out_dir,
                    &entry.name,
                    entry.flags,
                    data_len,
                    &mut copy_buf,
                )?;
                count += 1;
                total_bytes += data_len;
            }
            if parsed.next_block_offset == 0 {
                break;
            }
        }
    }

    if !quiet {
        eprintln!(
            "Unpacked {} files ({:.2} MB) into {} in {:.2}s",
            count,
            total_bytes as f64 / 1e6,
            out_dir.display(),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn cmd_list(args: &[String]) -> Result<(), String> {
    let mut archive_path: Option<PathBuf> = None;
    let mut as_json = false;
    let mut stats_only = false;
    let mut names_only = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => as_json = true,
            "--stats" => stats_only = true,
            "--names-only" => names_only = true,
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if other.starts_with('-') => return Err(format!("Unknown flag: {other}")),
            path => archive_path = Some(PathBuf::from(path)),
        }
        i += 1;
    }

    let archive_path = archive_path.ok_or("Missing <archive.ecar>")?;
    let archive_size = fs::metadata(&archive_path)
        .map_err(|e| format!("Failed to stat {:?}: {e}", archive_path))?
        .len();
    let f =
        File::open(&archive_path).map_err(|e| format!("Failed to open {:?}: {e}", archive_path))?;
    let mut reader = BufReader::with_capacity(256 * 1024, f);
    let (hdr, header_len) = read_ecar_header_stream(&mut reader)?;

    let mut count: u64 = 0;
    let mut total_payload: u64 = 0;
    let mut total_raw_names: u64 = 0;
    let mut total_enc_names: u64 = 0;
    let mut total_rec_headers: u64 = 0;
    let mut index_blocks: u64 = 0;

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    if as_json && !stats_only {
        writeln!(out, "[").ok();
    }

    let varint_len = |mut v: u64| -> u64 {
        let mut n = 1u64;
        while v >= 0x80 {
            v >>= 7;
            n += 1;
        }
        n
    };

    if hdr.version == ECAR_VERSION_V1 {
        while let Some(rec) = read_record_header_stream(&mut reader, &hdr.name_codec)? {
            if !stats_only {
                if names_only {
                    writeln!(out, "{}", rec.name).ok();
                } else if as_json {
                    let sep = if count > 0 { "," } else { "" };
                    let escaped = rec.name.replace('\\', "\\\\").replace('"', "\\\"");
                    writeln!(
                        out,
                        "{sep}{{\"name\":\"{escaped}\",\"size\":{},\"exec\":{}}}",
                        rec.data_len,
                        (rec.flags & ECAR_FLAG_EXECUTABLE) != 0
                    )
                    .ok();
                } else {
                    let mode = if (rec.flags & ECAR_FLAG_EXECUTABLE) != 0 {
                        "-rwxr-xr-x"
                    } else {
                        "-rw-r--r--"
                    };
                    writeln!(out, "{mode} {:>10} {}", rec.data_len, rec.name).ok();
                }
            }

            // Seek past payload without reading it
            reader
                .seek(SeekFrom::Current(rec.data_len as i64))
                .map_err(|e| format!("Seek error: {e}"))?;

            count += 1;
            total_payload += rec.data_len;
            total_raw_names += rec.name.len() as u64;
            total_enc_names += rec.enc_name_len as u64;
            total_rec_headers += rec.header_bytes as u64;
        }
    } else if names_only && !stats_only {
        // Fast block-only index jump: reads ONLY 1 KiB index blocks, never touches data blocks!
        while let Some(block) = read_index_block_stream(&mut reader)? {
            let parsed = decode_index_block(&hdr.name_codec, &block)
                .map_err(|e| format!("Failed to decode ECAR v2 index block: {e}"))?;
            index_blocks += 1;
            for entry in parsed.entries {
                if as_json {
                    let sep = if count > 0 { "," } else { "" };
                    let escaped = entry.name.replace('\\', "\\\\").replace('"', "\\\"");
                    writeln!(
                        out,
                        "{sep}{{\"name\":\"{escaped}\",\"exec\":{}}}",
                        entry.is_executable()
                    )
                    .ok();
                } else {
                    writeln!(out, "{}", entry.name).ok();
                }
                count += 1;
            }
            if parsed.next_block_offset == 0 {
                break;
            }
            reader
                .seek(SeekFrom::Start(parsed.next_block_offset))
                .map_err(|e| format!("Seek error to next index block: {e}"))?;
        }
    } else {
        // ECAR v2 full listing / stats: read each 1 KiB index block + walk its aligned data blocks
        while let Some(block) = read_index_block_stream(&mut reader)? {
            let parsed = decode_index_block(&hdr.name_codec, &block)
                .map_err(|e| format!("Failed to decode ECAR v2 index block: {e}"))?;
            index_blocks += 1;
            total_enc_names += parsed.payload_len as u64;
            total_rec_headers += ECAR_INDEX_BLOCK_SIZE as u64;

            for entry in parsed.entries {
                let data_len = read_varint_reader(&mut reader)
                    .map_err(|e| format!("Failed to read data_len for {:?}: {e}", entry.name))?
                    .ok_or_else(|| {
                        format!("Unexpected EOF reading data_len for {:?}", entry.name)
                    })?;
                if !stats_only {
                    if as_json {
                        let sep = if count > 0 { "," } else { "" };
                        let escaped = entry.name.replace('\\', "\\\\").replace('"', "\\\"");
                        writeln!(
                            out,
                            "{sep}{{\"name\":\"{escaped}\",\"size\":{},\"exec\":{}}}",
                            data_len,
                            entry.is_executable()
                        )
                        .ok();
                    } else {
                        let mode = if entry.is_executable() {
                            "-rwxr-xr-x"
                        } else {
                            "-rw-r--r--"
                        };
                        writeln!(out, "{mode} {:>10} {}", data_len, entry.name).ok();
                    }
                }
                reader
                    .seek(SeekFrom::Current(data_len as i64))
                    .map_err(|e| format!("Seek error: {e}"))?;

                count += 1;
                total_payload += data_len;
                total_raw_names += entry.name.len() as u64;
                total_rec_headers += varint_len(data_len);
            }
            if parsed.next_block_offset == 0 {
                break;
            }
        }
    }

    if as_json && !stats_only {
        writeln!(out, "]").ok();
    }
    out.flush().ok();

    if stats_only {
        let overhead = header_len as u64 + total_rec_headers;
        let name_ratio = if total_enc_names > 0 {
            total_raw_names as f64 / total_enc_names as f64
        } else {
            1.0
        };
        println!("Archive:          {}", archive_path.display());
        println!("Format:           ECAR v{}", hdr.version);
        println!(
            "Archive size:     {} bytes ({:.2} MB)",
            archive_size,
            archive_size as f64 / 1e6
        );
        println!("Files:            {}", count);
        if hdr.version == ECAR_VERSION_V2 {
            println!(
                "Index blocks:     {} x {} B ({:.2} MB)",
                index_blocks,
                ECAR_INDEX_BLOCK_SIZE,
                (index_blocks * ECAR_INDEX_BLOCK_SIZE as u64) as f64 / 1e6
            );
        }
        println!(
            "Payload bytes:    {} ({:.2} MB)",
            total_payload,
            total_payload as f64 / 1e6
        );
        println!(
            "Name codec bytes: {} ({:.1} KB)",
            header_len - ECAR_HEADER_PREFIX_LEN,
            (header_len - ECAR_HEADER_PREFIX_LEN) as f64 / 1e3
        );
        println!(
            "Raw name bytes:   {} ({:.2} MB)",
            total_raw_names,
            total_raw_names as f64 / 1e6
        );
        println!(
            "Enc name bytes:   {} ({:.2} MB, {:.2}x)",
            total_enc_names,
            total_enc_names as f64 / 1e6,
            name_ratio
        );
        println!(
            "Total overhead:   {} bytes ({:.2} MB, {:.2} B/file)",
            overhead,
            overhead as f64 / 1e6,
            overhead as f64 / count.max(1) as f64
        );
    }

    Ok(())
}

// --- Minimal POSIX USTAR / PAX / GNU-LongName streaming tar scanner for `convert-tar` ---

fn read_cstr(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn parse_tar_octal(buf: &[u8]) -> u64 {
    if !buf.is_empty() && (buf[0] & 0x80) != 0 {
        let mut val: u64 = 0;
        for &b in &buf[1..] {
            val = (val << 8) | (b as u64);
        }
        return val;
    }
    let s = read_cstr(buf);
    u64::from_str_radix(s.trim(), 8).unwrap_or(0)
}

fn parse_pax_path(pax: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(pax);
    let mut pos = 0;
    while pos < text.len() {
        let sp = text[pos..].find(' ')? + pos;
        let rec_len: usize = text[pos..sp].parse().ok()?;
        if rec_len == 0 || pos + rec_len > text.len() {
            break;
        }
        let rec = &text[sp + 1..pos + rec_len];
        if let Some(rest) = rec.strip_prefix("path=") {
            return Some(rest.trim_end_matches('\n').to_string());
        }
        pos += rec_len;
    }
    None
}

struct TarEntryLoc {
    name: String,
    data_offset: u64,
    size: u64,
    executable: bool,
}

fn scan_tar_entries(path: &Path) -> Result<Vec<TarEntryLoc>, String> {
    let f = File::open(path).map_err(|e| format!("Failed to open {:?}: {e}", path))?;
    let total_size = f
        .metadata()
        .map_err(|e| format!("Failed to stat {:?}: {e}", path))?
        .len();
    let mut r = BufReader::with_capacity(256 * 1024, f);
    let mut hdr = [0u8; 512];
    let mut offset: u64 = 0;
    let mut zero_blocks = 0;
    let mut pending_long_name: Option<String> = None;
    let mut entries = Vec::new();

    while offset + 512 <= total_size {
        r.read_exact(&mut hdr)
            .map_err(|e| format!("Tar read error at {offset}: {e}"))?;
        if hdr.iter().all(|&b| b == 0) {
            zero_blocks += 1;
            offset += 512;
            if zero_blocks >= 2 {
                break;
            }
            continue;
        }
        zero_blocks = 0;

        let raw_name = read_cstr(&hdr[0..100]);
        let mode = parse_tar_octal(&hdr[100..108]);
        let size = parse_tar_octal(&hdr[124..136]);
        let typeflag = hdr[156];
        let prefix = read_cstr(&hdr[345..500]);
        let data_offset = offset + 512;
        let padded = size.div_ceil(512) * 512;
        offset = data_offset + padded;

        if typeflag == b'L' {
            let mut buf = vec![0u8; size as usize];
            r.read_exact(&mut buf).map_err(|e| e.to_string())?;
            let rem = padded - size;
            if rem > 0 {
                r.seek(SeekFrom::Current(rem as i64))
                    .map_err(|e| e.to_string())?;
            }
            pending_long_name = Some(read_cstr(&buf));
            continue;
        }
        if typeflag == b'x' {
            let mut buf = vec![0u8; size as usize];
            r.read_exact(&mut buf).map_err(|e| e.to_string())?;
            let rem = padded - size;
            if rem > 0 {
                r.seek(SeekFrom::Current(rem as i64))
                    .map_err(|e| e.to_string())?;
            }
            if let Some(p) = parse_pax_path(&buf) {
                pending_long_name = Some(p);
            }
            continue;
        }

        let full = pending_long_name.take().unwrap_or_else(|| {
            if prefix.is_empty() {
                raw_name
            } else {
                format!("{prefix}/{raw_name}")
            }
        });
        let clean = full.trim_start_matches("./").to_string();

        if (typeflag == 0 || typeflag == b'0') && !clean.is_empty() {
            entries.push(TarEntryLoc {
                name: clean,
                data_offset,
                size,
                executable: (mode & 0o111) != 0,
            });
        }

        if padded > 0 {
            r.seek(SeekFrom::Current(padded as i64))
                .map_err(|e| format!("Tar seek error: {e}"))?;
        }
    }

    Ok(entries)
}

fn cmd_convert_tar(args: &[String]) -> Result<(), String> {
    let mut tar_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut order: usize = 2;
    let mut max_states: usize = 256;
    let mut strategy = CodeStrategy::CanonicalHuffman;
    let mut use_lz77 = true;
    let mut quiet = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i).ok_or("Missing value for -o/--output")?,
                ));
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
            "--no-lz77" => use_lz77 = false,
            "--lz77" => use_lz77 = true,
            "-q" | "--quiet" => quiet = true,
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if other.starts_with('-') => return Err(format!("Unknown flag: {other}")),
            path => tar_path = Some(PathBuf::from(path)),
        }
        i += 1;
    }

    let tar_path = tar_path.ok_or("Missing <input.tar>")?;
    let out_path = out_path.ok_or("Missing required -o <archive.ecar>")?;
    let t0 = Instant::now();

    let tar_size = fs::metadata(&tar_path)
        .map_err(|e| format!("Failed to stat {:?}: {e}", tar_path))?
        .len();
    let entries = scan_tar_entries(&tar_path)?;
    let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
    let lz77 = if use_lz77 {
        Some(default_filename_lz77())
    } else {
        None
    };
    let name_codec = train_filename_codec_with_lz77(&names, order, max_states, strategy, lz77)
        .map_err(|e| e.to_string())?;

    let mut src = BufReader::with_capacity(
        256 * 1024,
        File::open(&tar_path).map_err(|e| format!("Failed to open {:?}: {e}", tar_path))?,
    );
    let writer = BufWriter::with_capacity(
        256 * 1024,
        File::create(&out_path).map_err(|e| format!("Failed to create {:?}: {e}", out_path))?,
    );
    let mut ecar_writer =
        EcarV2StreamWriter::create(writer, &name_codec).map_err(|e| format!("Write error: {e}"))?;

    let mut copy_buf = vec![0u8; 256 * 1024];

    for e in &entries {
        src.seek(SeekFrom::Start(e.data_offset))
            .map_err(|err| format!("Tar seek error: {err}"))?;
        ecar_writer
            .write_entry_from_reader(&e.name, e.size, e.executable, &mut src, &mut copy_buf)
            .map_err(|err| format!("Convert error on {:?}: {err}", e.name))?;
    }

    let stats = ecar_writer
        .finish()
        .map_err(|e| format!("Flush error: {e}"))?;
    let ecar_size = stats.total_bytes;
    let total_index_bytes = stats.index_blocks * ECAR_INDEX_BLOCK_SIZE as u64;
    let total_rec_headers = total_index_bytes + stats.total_data_varint_bytes;

    if !quiet {
        let saved = tar_size.saturating_sub(ecar_size);
        let pct = if tar_size > 0 {
            100.0 * saved as f64 / tar_size as f64
        } else {
            0.0
        };
        eprintln!(
            "Converted {} ({} files): {:.2} MB (.tar) -> {:.2} MB (.ecar v2, {} x 1 KiB index blocks) | Saved {:.2} MB ({:.1}%) in {:.2}s",
            tar_path.display(),
            entries.len(),
            tar_size as f64 / 1e6,
            ecar_size as f64 / 1e6,
            stats.index_blocks,
            saved as f64 / 1e6,
            pct,
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "  Name codec: {:.1} KB | Index + varints: {:.2} MB ({:.2} B/file)",
            (stats.header_bytes - ECAR_HEADER_PREFIX_LEN as u64) as f64 / 1e3,
            total_rec_headers as f64 / 1e6,
            total_rec_headers as f64 / entries.len().max(1) as f64
        );
    }

    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(1);
    }

    let res = match args[0].as_str() {
        "pack" | "c" | "create" => cmd_pack(&args[1..]),
        "unpack" | "x" | "extract" => cmd_unpack(&args[1..]),
        "list" | "t" | "ls" => cmd_list(&args[1..]),
        "convert-tar" | "from-tar" => cmd_convert_tar(&args[1..]),
        "optimize" | "opt" | "em-refine" | "refine" => ecar_em::cmd_em_refine(&args[1..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("ecar {VERSION}");
            Ok(())
        }
        other => Err(format!("Unknown subcommand: {other} (run `ecar --help`)")),
    };

    if let Err(err) = res {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
