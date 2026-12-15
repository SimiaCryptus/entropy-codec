//! Fixed-stride binary line-position index (`.ltidx`).
//!
//! Layout (all little-endian):
//! - Bytes `0..4`:   magic `b"LTIX"`
//! - Bytes `4..6`:   version `u16` (`1`)
//! - Bytes `6..8`:   flags `u16` (bit 0: `u32` offsets; bit 1: CRLF observed)
//! - Bytes `8..16`:  `line_count: u64`
//! - Bytes `16..24`: `source_file_size: u64`
//! - Bytes `24..32`: `source_fingerprint: u64` (FNV-1a of size + first/last 64 KiB)
//! - Byte  `32`:     `delimiter: u8` (default `0x0A`)
//! - Bytes `33..60`: reserved zeros
//! - Bytes `60..64`: IEEE 802.3 CRC-32 over bytes `0..60`
//! - Bytes `64..`:   `(line_count + 1)` little-endian offsets (`u64` or `u32`)

use crate::error::CodecError;
use crate::format::crc32;
use alloc::string::String;
use alloc::vec::Vec;

/// Metadata for a single source shard in a multi-file line-tree index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFileEntry {
    pub filename: String,
    pub file_size: u64,
    pub offset_start: u64,
    pub line_start: u64,
    pub line_count: u64,
    pub fingerprint: u64,
}

/// Computes a combined 64-bit FNV-1a fingerprint across one or more `(file_size, file_fp)` pairs.
/// For a single file, returns its fingerprint unchanged.
pub fn compute_multi_fingerprint(parts: &[(u64, u64)]) -> u64 {
    if parts.len() == 1 {
        return parts[0].1;
    }
    let mut h: u64 = 0xcbf29ce484222325;
    let prime: u64 = 0x100000001b3;
    for &b in &(parts.len() as u64).to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(prime);
    }
    for &(size, fp) in parts {
        for &b in &size.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(prime);
        }
        for &b in &fp.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(prime);
        }
    }
    h
}

pub const LTIDX_MAGIC: [u8; 4] = *b"LTIX";
pub const LTIDX_VERSION: u16 = 1;
pub const LTIDX_HEADER_LEN: usize = 64;
pub const LTIDX_FLAG_U32_OFFSETS: u16 = 1 << 0;
pub const LTIDX_FLAG_HAS_CRLF: u16 = 1 << 1;

const FINGERPRINT_WINDOW: usize = 65_536;

/// Parsed `.ltidx` file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineIndexHeader {
    pub version: u16,
    pub flags: u16,
    pub line_count: u64,
    pub source_file_size: u64,
    pub source_fingerprint: u64,
    pub delimiter: u8,
}

impl LineIndexHeader {
    #[inline]
    pub fn is_u32_offsets(&self) -> bool {
        (self.flags & LTIDX_FLAG_U32_OFFSETS) != 0
    }

    #[inline]
    pub fn has_crlf(&self) -> bool {
        (self.flags & LTIDX_FLAG_HAS_CRLF) != 0
    }

    #[inline]
    pub fn offset_stride(&self) -> usize {
        if self.is_u32_offsets() {
            4
        } else {
            8
        }
    }

    pub fn encode(&self) -> [u8; LTIDX_HEADER_LEN] {
        let mut buf = [0u8; LTIDX_HEADER_LEN];
        buf[0..4].copy_from_slice(&LTIDX_MAGIC);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.flags.to_le_bytes());
        buf[8..16].copy_from_slice(&self.line_count.to_le_bytes());
        buf[16..24].copy_from_slice(&self.source_file_size.to_le_bytes());
        buf[24..32].copy_from_slice(&self.source_fingerprint.to_le_bytes());
        buf[32] = self.delimiter;
        let crc = crc32(&buf[0..60]);
        buf[60..64].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self, CodecError> {
        if buf.len() < LTIDX_HEADER_LEN {
            return Err(CodecError::InvalidFormat("ltidx header truncated"));
        }
        if buf[0..4] != LTIDX_MAGIC {
            return Err(CodecError::InvalidFormat("invalid ltidx magic"));
        }
        let expected_crc = u32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]);
        let actual_crc = crc32(&buf[0..60]);
        if expected_crc != actual_crc {
            return Err(CodecError::InvalidFormat("ltidx header crc32 mismatch"));
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != LTIDX_VERSION {
            return Err(CodecError::InvalidFormat("unsupported ltidx version"));
        }
        let flags = u16::from_le_bytes([buf[6], buf[7]]);
        let line_count = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let source_file_size = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let source_fingerprint = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let delimiter = buf[32];
        Ok(Self {
            version,
            flags,
            line_count,
            source_file_size,
            source_fingerprint,
            delimiter,
        })
    }
}

/// Computes the 64-bit FNV-1a fingerprint from `file_size`, `head` (up to first 64 KiB),
/// and `tail` (up to last 64 KiB).
pub fn compute_fingerprint_parts(file_size: u64, head: &[u8], tail: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let prime: u64 = 0x100000001b3;
    for &b in &file_size.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(prime);
    }
    for &b in head {
        h ^= b as u64;
        h = h.wrapping_mul(prime);
    }
    for &b in tail {
        h ^= b as u64;
        h = h.wrapping_mul(prime);
    }
    h
}

/// Computes the source fingerprint directly from an in-memory byte slice.
pub fn compute_fingerprint_bytes(data: &[u8]) -> u64 {
    let n = data.len();
    let head = &data[..n.min(FINGERPRINT_WINDOW)];
    let tail_start = n.saturating_sub(FINGERPRINT_WINDOW);
    let tail = &data[tail_start..];
    compute_fingerprint_parts(n as u64, head, tail)
}

/// Strips a single trailing `\n` (and preceding `\r` if present) from a raw line slice.
#[inline]
pub fn strip_line_ending(raw: &[u8], delimiter: u8) -> &[u8] {
    let mut end = raw.len();
    if end > 0 && raw[end - 1] == delimiter {
        end -= 1;
        if delimiter == b'\n' && end > 0 && raw[end - 1] == b'\r' {
            end -= 1;
        }
    }
    &raw[..end]
}

/// In-memory line-position index supporting both `no_std` slice indexing and `std` file I/O.
#[derive(Debug, Clone)]
pub struct LineIndex {
    pub header: LineIndexHeader,
    /// `(line_count + 1)` byte offsets.
    pub offsets: Vec<u64>,
}

impl LineIndex {
    /// Builds a `LineIndex` from an in-memory byte slice.
    pub fn from_bytes(data: &[u8], delimiter: u8, compact_u32: bool) -> Self {
        let mut offsets = Vec::new();
        let mut has_crlf = false;
        let n = data.len();
        if n > 0 {
            offsets.push(0u64);
            let mut prev = 0u8;
            for (i, &b) in data.iter().enumerate() {
                if b == delimiter {
                    if delimiter == b'\n' && prev == b'\r' {
                        has_crlf = true;
                    }
                    if i + 1 < n {
                        offsets.push((i + 1) as u64);
                    }
                }
                prev = b;
            }
        }
        let line_count = offsets.len() as u64;
        offsets.push(n as u64);

        let use_u32 = compact_u32 && (n as u64) <= u32::MAX as u64;
        let mut flags = 0u16;
        if use_u32 {
            flags |= LTIDX_FLAG_U32_OFFSETS;
        }
        if has_crlf {
            flags |= LTIDX_FLAG_HAS_CRLF;
        }
        let header = LineIndexHeader {
            version: LTIDX_VERSION,
            flags,
            line_count,
            source_file_size: n as u64,
            source_fingerprint: compute_fingerprint_bytes(data),
            delimiter,
        };
        Self { header, offsets }
    }

    #[inline]
    pub fn line_count(&self) -> usize {
        self.header.line_count as usize
    }

    /// Returns `(start_offset, raw_byte_len)` for line `idx`.
    #[inline]
    pub fn line_span(&self, idx: usize) -> Option<(u64, u64)> {
        if idx >= self.line_count() {
            return None;
        }
        let start = self.offsets[idx];
        let end = self.offsets[idx + 1];
        Some((start, end.saturating_sub(start)))
    }

    /// Returns the raw byte slice (including trailing delimiter) from an in-memory buffer.
    #[inline]
    pub fn slice_raw<'a>(&self, data: &'a [u8], idx: usize) -> Option<&'a [u8]> {
        let (start, len) = self.line_span(idx)?;
        let s = start as usize;
        let e = s.checked_add(len as usize)?;
        data.get(s..e)
    }

    /// Returns the line slice with trailing `\r?\n` stripped.
    #[inline]
    pub fn slice_trimmed<'a>(&self, data: &'a [u8], idx: usize) -> Option<&'a [u8]> {
        let raw = self.slice_raw(data, idx)?;
        Some(strip_line_ending(raw, self.header.delimiter))
    }

    /// Serializes this index into `.ltidx` binary bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let stride = self.header.offset_stride();
        let mut out = Vec::with_capacity(LTIDX_HEADER_LEN + self.offsets.len() * stride);
        out.extend_from_slice(&self.header.encode());
        if self.header.is_u32_offsets() {
            for &off in &self.offsets {
                out.extend_from_slice(&(off as u32).to_le_bytes());
            }
        } else {
            for &off in &self.offsets {
                out.extend_from_slice(&off.to_le_bytes());
            }
        }
        out
    }

    /// Parses a `.ltidx` binary buffer.
    pub fn parse(data: &[u8]) -> Result<Self, CodecError> {
        let header = LineIndexHeader::decode(data)?;
        let expected_entries = (header.line_count as usize)
            .checked_add(1)
            .ok_or(CodecError::InvalidFormat("ltidx line_count overflow"))?;
        let stride = header.offset_stride();
        let expected_bytes = LTIDX_HEADER_LEN
            .checked_add(
                expected_entries
                    .checked_mul(stride)
                    .ok_or(CodecError::InvalidFormat("ltidx size overflow"))?,
            )
            .ok_or(CodecError::InvalidFormat("ltidx size overflow"))?;
        if data.len() < expected_bytes {
            return Err(CodecError::InvalidFormat("ltidx offset table truncated"));
        }
        let mut offsets = Vec::with_capacity(expected_entries);
        let body = &data[LTIDX_HEADER_LEN..expected_bytes];
        if header.is_u32_offsets() {
            for chunk in body.chunks_exact(4) {
                offsets.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as u64);
            }
        } else {
            for chunk in body.chunks_exact(8) {
                offsets.push(u64::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        Ok(Self { header, offsets })
    }
}

#[cfg(feature = "std")]
pub mod io {
    use super::*;
    use std::fs::File;
    use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
    use std::path::Path;

    /// Computes the source fingerprint of a file on disk using at most two 64 KiB reads.
    pub fn fingerprint_file(path: &Path) -> io::Result<(u64, u64)> {
        let mut f = File::open(path)?;
        let size = f.metadata()?.len();
        let head_len = (size as usize).min(FINGERPRINT_WINDOW);
        let mut head = vec![0u8; head_len];
        if head_len > 0 {
            f.read_exact(&mut head)?;
        }
        let tail_start = size.saturating_sub(FINGERPRINT_WINDOW as u64);
        let tail_len = (size - tail_start) as usize;
        let mut tail = vec![0u8; tail_len];
        if tail_len > 0 {
            f.seek(SeekFrom::Start(tail_start))?;
            f.read_exact(&mut tail)?;
        }
        Ok((size, compute_fingerprint_parts(size, &head, &tail)))
    }

    /// Builds a `.ltidx` file from `source_path` in a single sequential 1 MiB buffered scan.
    pub fn build_index_file(
        source_path: &Path,
        out_path: &Path,
        delimiter: u8,
        compact_u32: bool,
    ) -> io::Result<LineIndexHeader> {
        let (file_size, fingerprint) = fingerprint_file(source_path)?;
        let src = File::open(source_path)?;
        let mut reader = BufReader::with_capacity(1024 * 1024, src);

        let mut offsets: Vec<u64> = Vec::new();
        let mut has_crlf = false;
        let mut pos: u64 = 0;
        let mut prev_byte: u8 = 0;
        let mut buf = vec![0u8; 1024 * 1024];

        if file_size > 0 {
            offsets.push(0);
        }

        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            let slice = &buf[..n];
            // SWAR 8-byte-at-a-time scan for `delimiter`
            let delim_splat = u64::from_ne_bytes([delimiter; 8]);
            let mut i = 0usize;
            while i + 8 <= n {
                let word = u64::from_ne_bytes(slice[i..i + 8].try_into().unwrap());
                let x = word ^ delim_splat;
                let has_zero = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
                if has_zero == 0 {
                    prev_byte = slice[i + 7];
                    i += 8;
                    continue;
                }
                let end = i + 8;
                while i < end {
                    let b = slice[i];
                    if b == delimiter {
                        if delimiter == b'\n' && prev_byte == b'\r' {
                            has_crlf = true;
                        }
                        let next_pos = pos + (i as u64) + 1;
                        if next_pos < file_size {
                            offsets.push(next_pos);
                        }
                    }
                    prev_byte = b;
                    i += 1;
                }
            }
            while i < n {
                let b = slice[i];
                if b == delimiter {
                    if delimiter == b'\n' && prev_byte == b'\r' {
                        has_crlf = true;
                    }
                    let next_pos = pos + (i as u64) + 1;
                    if next_pos < file_size {
                        offsets.push(next_pos);
                    }
                }
                prev_byte = b;
                i += 1;
            }
            pos += n as u64;
        }

        let line_count = offsets.len() as u64;
        offsets.push(file_size);

        let use_u32 = compact_u32 && file_size <= u32::MAX as u64;
        let mut flags = 0u16;
        if use_u32 {
            flags |= LTIDX_FLAG_U32_OFFSETS;
        }
        if has_crlf {
            flags |= LTIDX_FLAG_HAS_CRLF;
        }
        let header = LineIndexHeader {
            version: LTIDX_VERSION,
            flags,
            line_count,
            source_file_size: file_size,
            source_fingerprint: fingerprint,
            delimiter,
        };

        let out_file = File::create(out_path)?;
        let mut writer = BufWriter::with_capacity(1024 * 1024, out_file);
        writer.write_all(&header.encode())?;
        if use_u32 {
            for &off in &offsets {
                writer.write_all(&(off as u32).to_le_bytes())?;
            }
        } else {
            for &off in &offsets {
                writer.write_all(&off.to_le_bytes())?;
            }
        }
        writer.flush()?;
        Ok(header)
    }

    /// Loads a `.ltidx` file from disk into memory.
    pub fn load_index_file(path: &Path) -> io::Result<LineIndex> {
        let bytes = std::fs::read(path)?;
        LineIndex::parse(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Random-access line reader over an on-disk source file + `LineIndex`.
    /// Uses `Seek + Read` (thread-safe when each worker opens its own `File` handle).
    pub struct IndexedFileReader {
        file: File,
        delimiter: u8,
        max_line_bytes: usize,
    }

    impl IndexedFileReader {
        pub fn open(path: &Path, delimiter: u8, max_line_bytes: usize) -> io::Result<Self> {
            let file = File::open(path)?;
            Ok(Self {
                file,
                delimiter,
                max_line_bytes,
            })
        }

        /// Reads line `idx` into `buf` (trimmed of trailing `\r?\n` and capped at `max_line_bytes`).
        pub fn read_line_into(
            &mut self,
            index: &LineIndex,
            idx: usize,
            buf: &mut Vec<u8>,
        ) -> io::Result<()> {
            let (start, raw_len) = index.line_span(idx).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "line index out of bounds")
            })?;
            let read_len = (raw_len as usize).min(self.max_line_bytes);
            buf.resize(read_len, 0);
            if read_len > 0 {
                self.file.seek(SeekFrom::Start(start))?;
                self.file.read_exact(buf)?;
            }
            if (read_len as u64) == raw_len {
                let trimmed_len = strip_line_ending(buf, self.delimiter).len();
                buf.truncate(trimmed_len);
            }
            Ok(())
        }

        /// Reads the exact raw bytes of line `idx` (untrimmed, uncapped).
        pub fn read_raw_line_into(
            &mut self,
            index: &LineIndex,
            idx: usize,
            buf: &mut Vec<u8>,
        ) -> io::Result<()> {
            let (start, raw_len) = index.line_span(idx).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "line index out of bounds")
            })?;
            let len = raw_len as usize;
            buf.resize(len, 0);
            if len > 0 {
                self.file.seek(SeekFrom::Start(start))?;
                self.file.read_exact(buf)?;
            }
            Ok(())
        }
    }

    /// Builds a unified `.ltidx` file across an ordered list of source files (virtual concatenated
    /// byte-offset space). Each file's final line ends strictly at the file boundary.
    pub fn build_multi_index_file(
        source_paths: &[std::path::PathBuf],
        out_path: &Path,
        delimiter: u8,
        compact_u32: bool,
    ) -> io::Result<(LineIndexHeader, Vec<SourceFileEntry>)> {
        if source_paths.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "no source files provided",
            ));
        }
        if source_paths.len() == 1 {
            let hdr = build_index_file(&source_paths[0], out_path, delimiter, compact_u32)?;
            let fname = source_paths[0]
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| source_paths[0].to_string_lossy().into_owned());
            let entry = SourceFileEntry {
                filename: fname,
                file_size: hdr.source_file_size,
                offset_start: 0,
                line_start: 0,
                line_count: hdr.line_count,
                fingerprint: hdr.source_fingerprint,
            };
            return Ok((hdr, vec![entry]));
        }

        let mut offsets: Vec<u64> = Vec::new();
        let mut entries: Vec<SourceFileEntry> = Vec::with_capacity(source_paths.len());
        let mut fp_parts: Vec<(u64, u64)> = Vec::with_capacity(source_paths.len());
        let mut has_crlf = false;
        let mut base_offset: u64 = 0;
        let mut buf = vec![0u8; 1024 * 1024];

        for path in source_paths {
            let (file_size, fp) = fingerprint_file(path)?;
            fp_parts.push((file_size, fp));
            let line_start = offsets.len() as u64;

            if file_size > 0 {
                offsets.push(base_offset);
                let src = File::open(path)?;
                let mut reader = BufReader::with_capacity(1024 * 1024, src);
                let mut pos: u64 = 0;
                let mut prev_byte: u8 = 0;
                let delim_splat = u64::from_ne_bytes([delimiter; 8]);

                loop {
                    let n = reader.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    let slice = &buf[..n];
                    let mut i = 0usize;
                    while i + 8 <= n {
                        let word = u64::from_ne_bytes(slice[i..i + 8].try_into().unwrap());
                        let x = word ^ delim_splat;
                        let has_zero =
                            x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
                        if has_zero == 0 {
                            prev_byte = slice[i + 7];
                            i += 8;
                            continue;
                        }
                        let end = i + 8;
                        while i < end {
                            let b = slice[i];
                            if b == delimiter {
                                if delimiter == b'\n' && prev_byte == b'\r' {
                                    has_crlf = true;
                                }
                                let next_pos = pos + (i as u64) + 1;
                                if next_pos < file_size {
                                    offsets.push(base_offset + next_pos);
                                }
                            }
                            prev_byte = b;
                            i += 1;
                        }
                    }
                    while i < n {
                        let b = slice[i];
                        if b == delimiter {
                            if delimiter == b'\n' && prev_byte == b'\r' {
                                has_crlf = true;
                            }
                            let next_pos = pos + (i as u64) + 1;
                            if next_pos < file_size {
                                offsets.push(base_offset + next_pos);
                            }
                        }
                        prev_byte = b;
                        i += 1;
                    }
                    pos += n as u64;
                }
            }

            let line_count = (offsets.len() as u64) - line_start;
            let fname = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.to_string_lossy().into_owned());
            entries.push(SourceFileEntry {
                filename: fname,
                file_size,
                offset_start: base_offset,
                line_start,
                line_count,
                fingerprint: fp,
            });
            base_offset += file_size;
        }

        let total_lines = offsets.len() as u64;
        offsets.push(base_offset);

        let use_u32 = compact_u32 && base_offset <= u32::MAX as u64;
        let mut flags = 0u16;
        if use_u32 {
            flags |= LTIDX_FLAG_U32_OFFSETS;
        }
        if has_crlf {
            flags |= LTIDX_FLAG_HAS_CRLF;
        }
        let header = LineIndexHeader {
            version: LTIDX_VERSION,
            flags,
            line_count: total_lines,
            source_file_size: base_offset,
            source_fingerprint: compute_multi_fingerprint(&fp_parts),
            delimiter,
        };

        let out_file = File::create(out_path)?;
        let mut writer = BufWriter::with_capacity(1024 * 1024, out_file);
        writer.write_all(&header.encode())?;
        if use_u32 {
            for &off in &offsets {
                writer.write_all(&(off as u32).to_le_bytes())?;
            }
        } else {
            for &off in &offsets {
                writer.write_all(&off.to_le_bytes())?;
            }
        }
        writer.flush()?;
        Ok((header, entries))
    }

    /// Random-access line reader spanning multiple source shard files.
    pub struct MultiFileIndexedReader {
        files: Vec<File>,
        starts: Vec<u64>,
        delimiter: u8,
        max_line_bytes: usize,
    }

    impl MultiFileIndexedReader {
        pub fn open(
            paths: &[std::path::PathBuf],
            entries: &[SourceFileEntry],
            delimiter: u8,
            max_line_bytes: usize,
        ) -> io::Result<Self> {
            let mut files = Vec::with_capacity(paths.len());
            let mut starts = Vec::with_capacity(entries.len());
            for (p, e) in paths.iter().zip(entries.iter()) {
                files.push(File::open(p)?);
                starts.push(e.offset_start);
            }
            Ok(Self {
                files,
                starts,
                delimiter,
                max_line_bytes,
            })
        }

        #[inline]
        fn locate_file(&self, virtual_offset: u64) -> usize {
            match self.starts.binary_search(&virtual_offset) {
                Ok(mut idx) => {
                    // Skip zero-length files sharing the same offset_start
                    while idx + 1 < self.starts.len() && self.starts[idx + 1] == virtual_offset {
                        idx += 1;
                    }
                    idx
                }
                Err(ins) => ins.saturating_sub(1),
            }
        }

        pub fn read_line_into(
            &mut self,
            index: &LineIndex,
            idx: usize,
            buf: &mut Vec<u8>,
        ) -> io::Result<()> {
            let (v_start, raw_len) = index.line_span(idx).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "line index out of bounds")
            })?;
            let read_len = (raw_len as usize).min(self.max_line_bytes);
            buf.resize(read_len, 0);
            if read_len > 0 {
                let fidx = self.locate_file(v_start);
                let local_off = v_start - self.starts[fidx];
                self.files[fidx].seek(SeekFrom::Start(local_off))?;
                self.files[fidx].read_exact(buf)?;
            }
            if (read_len as u64) == raw_len {
                let trimmed_len = strip_line_ending(buf, self.delimiter).len();
                buf.truncate(trimmed_len);
            }
            Ok(())
        }

        pub fn read_raw_line_into(
            &mut self,
            index: &LineIndex,
            idx: usize,
            buf: &mut Vec<u8>,
        ) -> io::Result<()> {
            let (v_start, raw_len) = index.line_span(idx).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "line index out of bounds")
            })?;
            let len = raw_len as usize;
            buf.resize(len, 0);
            if len > 0 {
                let fidx = self.locate_file(v_start);
                let local_off = v_start - self.starts[fidx];
                self.files[fidx].seek(SeekFrom::Start(local_off))?;
                self.files[fidx].read_exact(buf)?;
            }
            Ok(())
        }
    }
}
