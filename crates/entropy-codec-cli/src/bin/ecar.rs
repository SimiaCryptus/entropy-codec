//! `ecar` — Entropy-Coded Archive CLI.
//!
//! Packs and unpacks `.ecar` archives, which train a compact filename codec once,
//! embed it in the archive header, and store each file as a length-delimited record
//! with entropy-coded filenames and zero 512-byte block padding.

mod ecar_em;

use std::env;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::process;
use std::time::Instant;

use entropy_codec::{
    encode_archive_header, encode_archive_record_header, parse_archive_header,
    train_filename_codec, CodeStrategy, CompiledCodec, ECAR_FLAG_EXECUTABLE,
    ECAR_HEADER_PREFIX_LEN, ECAR_MAGIC, ECAR_VERSION,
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
  --name-codec <file.ecdc>   Use a pre-trained EOS-delimited .ecdc codec for filenames
  -q, --quiet                Suppress progress summary

OPTIONS (optimize / em-refine):
  -o, --output <path>        Compacted refined .ecar output path (omit to atomically replace input)
  --num-seeds <N>            Additional outlier codecs to seed from largest least-compressed files (default: 10)
  --seed-pool <N>            Random pool size scanned for outlier seeding (default: 2000)
  --generations, --iters <G> Expanding-sample EM generations (default: 8)
  --sample-start <N>         Initial EM random sample size in generation 1 (default: 2000)
  --sample-end <N>           Final EM random sample size in generation G (default: 50000)
  --order <k>                Markov context length for seed & grown codecs (default: 6)
  --max-states <n>           Max Markov states for grown codecs (default: 4096)
  --max-k <K>                Max cyclic codecs K for PCA-guided multi-way discovery (default: 4)
  --strategy <name>          Codec strategy: range (default), huffman, arith
  --lz77 / --no-lz77         Enable/disable LZ77 on grown codecs (default: --lz77)
  --interleave / --no-interleave
                             Enable/disable symbol-level Hard EM .ecic bundle (default: enabled)
  --max-train-bytes <N>      Max plaintext bytes per cluster per generation (default: 8388608)
  --min-cluster-files <N>    Min winning files to keep a grown codec (default: 25)
  --workers, -j <N>          Parallel worker threads (default: CPU count, max 16)
  --seed <U64>               Deterministic PRNG seed (default: 42)
  --verify                   Verify lossless round-trip on every in-place overwrite
  --prune-only               Skip seeding/EM and run Global MDL backward-elimination pruning only
  --no-mdl-gate              Keep new codecs even if payload savings <= model byte size
  -q, --quiet                Suppress progress summary

OPTIONS (list):
  --json                     Emit JSON array of entries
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

fn read_ecar_header_stream<R: Read>(r: &mut R) -> Result<(CompiledCodec, usize), String> {
    let mut prefix = [0u8; ECAR_HEADER_PREFIX_LEN];
    r.read_exact(&mut prefix)
        .map_err(|e| format!("Failed to read ECAR header: {e}"))?;
    if prefix[0..4] != ECAR_MAGIC {
        return Err("Not an ECAR archive (bad magic)".to_string());
    }
    if prefix[4] != ECAR_VERSION {
        return Err(format!("Unsupported ECAR version {}", prefix[4]));
    }
    let codec_len = u32::from_le_bytes([prefix[6], prefix[7], prefix[8], prefix[9]]) as usize;
    let mut header_buf = Vec::with_capacity(ECAR_HEADER_PREFIX_LEN + codec_len);
    header_buf.extend_from_slice(&prefix);
    header_buf.resize(ECAR_HEADER_PREFIX_LEN + codec_len, 0);
    r.read_exact(&mut header_buf[ECAR_HEADER_PREFIX_LEN..])
        .map_err(|e| format!("Failed to read embedded filename codec: {e}"))?;
    let (hdr, offset) = parse_archive_header(&header_buf).map_err(|e| e.to_string())?;
    Ok((hdr.name_codec, offset))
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
        .ok_or_else(|| "Unexpected EOF reading enc_name_len".to_string())? as usize;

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
        train_filename_codec(&names, order, max_states, strategy).map_err(|e| e.to_string())?
    };

    let header_bytes = encode_archive_header(&name_codec);
    let out_file =
        File::create(&out_path).map_err(|e| format!("Failed to create {:?}: {e}", out_path))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
    writer
        .write_all(&header_bytes)
        .map_err(|e| format!("Write error: {e}"))?;

    let mut total_payload: u64 = 0;
    let mut total_raw_names: u64 = 0;
    let mut total_rec_headers: u64 = 0;
    let mut copy_buf = vec![0u8; 256 * 1024];

    for f in &files {
        let rec_hdr = encode_archive_record_header(&name_codec, &f.archive_name, f.size, f.executable)
            .map_err(|e| e.to_string())?;
        writer
            .write_all(&rec_hdr)
            .map_err(|e| format!("Write error: {e}"))?;
        total_raw_names += f.archive_name.len() as u64;
        total_rec_headers += rec_hdr.len() as u64;

        let mut src =
            File::open(&f.fs_path).map_err(|e| format!("Failed to open {:?}: {e}", f.fs_path))?;
        let mut remaining = f.size;
        while remaining > 0 {
            let to_read = (remaining as usize).min(copy_buf.len());
            let n = src
                .read(&mut copy_buf[..to_read])
                .map_err(|e| format!("Read error on {:?}: {e}", f.fs_path))?;
            if n == 0 {
                return Err(format!("File {:?} shrank while packing", f.fs_path));
            }
            writer
                .write_all(&copy_buf[..n])
                .map_err(|e| format!("Write error: {e}"))?;
            remaining -= n as u64;
        }
        total_payload += f.size;
    }

    writer.flush().map_err(|e| format!("Flush error: {e}"))?;
    let total_out = header_bytes.len() as u64 + total_rec_headers + total_payload;
    let equiv_tar_overhead = files.len() as u64 * 768; // ~512B header + ~256B avg padding

    if !quiet {
        eprintln!(
            "Packed {} files -> {} ({:.2} MB) in {:.2}s",
            files.len(),
            out_path.display(),
            total_out as f64 / 1e6,
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "  Payload: {:.2} MB | Name codec: {:.1} KB | Record headers: {:.2} MB (raw names: {:.2} MB) | Est. tar overhead saved: ~{:.2} MB",
            total_payload as f64 / 1e6,
            (header_bytes.len() - ECAR_HEADER_PREFIX_LEN) as f64 / 1e3,
            total_rec_headers as f64 / 1e6,
            total_raw_names as f64 / 1e6,
            equiv_tar_overhead.saturating_sub(header_bytes.len() as u64 + total_rec_headers) as f64 / 1e6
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

    let f = File::open(&archive_path)
        .map_err(|e| format!("Failed to open {:?}: {e}", archive_path))?;
    let mut reader = BufReader::with_capacity(256 * 1024, f);
    let (name_codec, _) = read_ecar_header_stream(&mut reader)?;

    let mut count: u64 = 0;
    let mut total_bytes: u64 = 0;
    let mut copy_buf = vec![0u8; 256 * 1024];

    while let Some(rec) = read_record_header_stream(&mut reader, &name_codec)? {
        let dest = sanitize_extract_path(&out_dir, &rec.name)?;
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir {:?}: {e}", parent))?;
        }
        let mut out_f =
            File::create(&dest).map_err(|e| format!("Failed to create {:?}: {e}", dest))?;
        let mut remaining = rec.data_len;
        while remaining > 0 {
            let to_read = (remaining as usize).min(copy_buf.len());
            reader
                .read_exact(&mut copy_buf[..to_read])
                .map_err(|e| format!("Truncated payload for {:?}: {e}", rec.name))?;
            out_f
                .write_all(&copy_buf[..to_read])
                .map_err(|e| format!("Write error on {:?}: {e}", dest))?;
            remaining -= to_read as u64;
        }
        drop(out_f);
        if (rec.flags & ECAR_FLAG_EXECUTABLE) != 0 {
            set_executable(&dest, true)
                .map_err(|e| format!("Failed to set permissions on {:?}: {e}", dest))?;
        }
        count += 1;
        total_bytes += rec.data_len;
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

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => as_json = true,
            "--stats" => stats_only = true,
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
    let f = File::open(&archive_path)
        .map_err(|e| format!("Failed to open {:?}: {e}", archive_path))?;
    let mut reader = BufReader::with_capacity(256 * 1024, f);
    let (name_codec, header_len) = read_ecar_header_stream(&mut reader)?;

    let mut count: u64 = 0;
    let mut total_payload: u64 = 0;
    let mut total_raw_names: u64 = 0;
    let mut total_enc_names: u64 = 0;
    let mut total_rec_headers: u64 = 0;

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    if as_json && !stats_only {
        writeln!(out, "[").ok();
    }

    while let Some(rec) = read_record_header_stream(&mut reader, &name_codec)? {
        if !stats_only {
            if as_json {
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
        println!("Archive size:     {} bytes ({:.2} MB)", archive_size, archive_size as f64 / 1e6);
        println!("Files:            {}", count);
        println!("Payload bytes:    {} ({:.2} MB)", total_payload, total_payload as f64 / 1e6);
        println!("Name codec bytes: {} ({:.1} KB)", header_len - ECAR_HEADER_PREFIX_LEN, (header_len - ECAR_HEADER_PREFIX_LEN) as f64 / 1e3);
        println!("Raw name bytes:   {} ({:.2} MB)", total_raw_names, total_raw_names as f64 / 1e6);
        println!("Enc name bytes:   {} ({:.2} MB, {:.2}x)", total_enc_names, total_enc_names as f64 / 1e6, name_ratio);
        println!("Total overhead:   {} bytes ({:.2} MB, {:.2} B/file)", overhead, overhead as f64 / 1e6, overhead as f64 / count.max(1) as f64);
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
        let padded = ((size + 511) / 512) * 512;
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
    let name_codec =
        train_filename_codec(&names, order, max_states, strategy).map_err(|e| e.to_string())?;

    let header_bytes = encode_archive_header(&name_codec);
    let mut src = BufReader::with_capacity(
        256 * 1024,
        File::open(&tar_path).map_err(|e| format!("Failed to open {:?}: {e}", tar_path))?,
    );
    let mut writer = BufWriter::with_capacity(
        256 * 1024,
        File::create(&out_path).map_err(|e| format!("Failed to create {:?}: {e}", out_path))?,
    );
    writer
        .write_all(&header_bytes)
        .map_err(|e| format!("Write error: {e}"))?;

    let mut copy_buf = vec![0u8; 256 * 1024];
    let mut total_payload: u64 = 0;
    let mut total_rec_headers: u64 = 0;

    for e in &entries {
        let rec_hdr = encode_archive_record_header(&name_codec, &e.name, e.size, e.executable)
            .map_err(|err| err.to_string())?;
        writer
            .write_all(&rec_hdr)
            .map_err(|err| format!("Write error: {err}"))?;
        total_rec_headers += rec_hdr.len() as u64;

        src.seek(SeekFrom::Start(e.data_offset))
            .map_err(|err| format!("Tar seek error: {err}"))?;
        let mut rem = e.size;
        while rem > 0 {
            let n = (rem as usize).min(copy_buf.len());
            src.read_exact(&mut copy_buf[..n])
                .map_err(|err| format!("Tar read error: {err}"))?;
            writer
                .write_all(&copy_buf[..n])
                .map_err(|err| format!("Write error: {err}"))?;
            rem -= n as u64;
        }
        total_payload += e.size;
    }

    writer.flush().map_err(|e| format!("Flush error: {e}"))?;
    let ecar_size = header_bytes.len() as u64 + total_rec_headers + total_payload;

    if !quiet {
        let saved = tar_size.saturating_sub(ecar_size);
        let pct = if tar_size > 0 {
            100.0 * saved as f64 / tar_size as f64
        } else {
            0.0
        };
        eprintln!(
            "Converted {} ({} files): {:.2} MB (.tar) -> {:.2} MB (.ecar) | Saved {:.2} MB ({:.1}%) in {:.2}s",
            tar_path.display(),
            entries.len(),
            tar_size as f64 / 1e6,
            ecar_size as f64 / 1e6,
            saved as f64 / 1e6,
            pct,
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "  Name codec: {:.1} KB | Record headers: {:.2} MB ({:.2} B/file)",
            (header_bytes.len() - ECAR_HEADER_PREFIX_LEN) as f64 / 1e3,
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
