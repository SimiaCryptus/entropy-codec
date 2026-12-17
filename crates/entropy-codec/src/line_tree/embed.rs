//! Per-line × per-leaf-codec bits-per-byte (`bpb`) embedding matrix (`.ltemb`, `.npy`, `.csv`).
//!
//! Each row `i` (`0..N`) is a line in the dataset, and each column `c` (`0..L`) is a leaf `.ecdc`
//! codec. Entry `E[i, c] = line_surprisal_bits(C_c, line_i) / max(1, len(line_i))`.
//!
//! `.ltemb` binary layout (all little-endian):
//! - Bytes `0..4`:   magic `b"LTEM"`
//! - Bytes `4..6`:   version `u16` (`1`)
//! - Bytes `6..8`:   flags `u16` (`0` = `f32`)
//! - Bytes `8..16`:  `num_lines: u64` ($N$)
//! - Bytes `16..20`: `num_codecs: u32` ($L$)
//! - Bytes `20..24`: reserved (`0u32`)
//! - Bytes `24..32`: `source_fingerprint: u64`
//! - Bytes `32..32+4L`: `leaf_node_ids: [u32; L]`
//! - Bytes `32+4L..`:   row-major `f32` matrix `[f32; N * L]`

use crate::codec::CompiledCodec;
use crate::error::CodecError;
use crate::line_tree::em::line_surprisal_bits;
use crate::line_tree::tree::LineSource;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

pub const LTEMB_MAGIC: [u8; 4] = *b"LTEM";
pub const LTEMB_VERSION: u16 = 1;
pub const LTEMB_HEADER_LEN: usize = 32;

/// Output format for the BPB embedding matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbeddingFormat {
    /// Compact binary `.ltemb` with header, `leaf_node_ids`, and row-major `f32` payload.
    #[default]
    Ltemb,
    /// Standard NumPy `.npy` v1.0 (`<f4`, C-order, shape `(N, L)`).
    Npy,
    /// Headered CSV (`line_id,node_<id>,...`).
    Csv,
}

impl EmbeddingFormat {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Ltemb => "ltemb",
            Self::Npy => "npy",
            Self::Csv => "csv",
        }
    }

    pub fn from_extension(path: &str) -> Self {
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".npy") {
            Self::Npy
        } else if lower.ends_with(".csv") {
            Self::Csv
        } else {
            Self::Ltemb
        }
    }
}

/// In-memory row-major `N × L` BPB embedding matrix.
#[derive(Debug, Clone)]
pub struct EmbeddingMatrix {
    pub num_lines: usize,
    pub leaf_node_ids: Vec<u32>,
    pub source_fingerprint: u64,
    /// Row-major `f32` values (`data[line_id * num_codecs + col]`).
    pub data: Vec<f32>,
}

impl EmbeddingMatrix {
    #[inline]
    pub fn num_codecs(&self) -> usize {
        self.leaf_node_ids.len()
    }

    #[inline]
    pub fn row(&self, line_id: usize) -> &[f32] {
        let cols = self.num_codecs();
        &self.data[line_id * cols..(line_id + 1) * cols]
    }

    #[inline]
    pub fn get(&self, line_id: usize, col: usize) -> f32 {
        self.data[line_id * self.num_codecs() + col]
    }

    /// Serializes to `.ltemb` binary format.
    pub fn encode_ltemb(&self) -> Vec<u8> {
        let hdr = encode_ltemb_header(
            self.num_lines as u64,
            &self.leaf_node_ids,
            self.source_fingerprint,
        );
        let mut out = Vec::with_capacity(hdr.len() + self.data.len() * 4);
        out.extend_from_slice(&hdr);
        for &v in &self.data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Parses `.ltemb` binary bytes.
    pub fn decode_ltemb(bytes: &[u8]) -> Result<Self, CodecError> {
        if bytes.len() < LTEMB_HEADER_LEN {
            return Err(CodecError::InvalidFormat("ltemb header truncated"));
        }
        if bytes[0..4] != LTEMB_MAGIC {
            return Err(CodecError::InvalidFormat("invalid ltemb magic"));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != LTEMB_VERSION {
            return Err(CodecError::InvalidFormat("unsupported ltemb version"));
        }
        let num_lines = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let num_codecs = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let source_fingerprint = u64::from_le_bytes(bytes[24..32].try_into().unwrap());

        let ids_end = LTEMB_HEADER_LEN + num_codecs * 4;
        let total_floats = num_lines
            .checked_mul(num_codecs)
            .ok_or(CodecError::InvalidFormat("ltemb dimensions overflow"))?;
        let data_end = ids_end
            .checked_add(
                total_floats
                    .checked_mul(4)
                    .ok_or(CodecError::InvalidFormat("ltemb byte size overflow"))?,
            )
            .ok_or(CodecError::InvalidFormat("ltemb byte size overflow"))?;
        if bytes.len() < data_end {
            return Err(CodecError::InvalidFormat("ltemb payload truncated"));
        }

        let mut leaf_node_ids = Vec::with_capacity(num_codecs);
        for chunk in bytes[LTEMB_HEADER_LEN..ids_end].chunks_exact(4) {
            leaf_node_ids.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let mut data = Vec::with_capacity(total_floats);
        for chunk in bytes[ids_end..data_end].chunks_exact(4) {
            data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(Self {
            num_lines,
            leaf_node_ids,
            source_fingerprint,
            data,
        })
    }

    /// Serializes to NumPy `.npy` v1.0 (`<f4`, C-order, shape `(N, L)`).
    pub fn encode_npy(&self) -> Vec<u8> {
        let hdr = encode_npy_header(self.num_lines, self.num_codecs());
        let mut out = Vec::with_capacity(hdr.len() + self.data.len() * 4);
        out.extend_from_slice(&hdr);
        for &v in &self.data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Serializes to CSV (`line_id,node_<id>,...`).
    pub fn encode_csv(&self) -> String {
        let mut out = encode_csv_header(&self.leaf_node_ids);
        let cols = self.num_codecs();
        for i in 0..self.num_lines {
            let _ = write!(out, "{}", i);
            for c in 0..cols {
                let _ = write!(out, ",{:.5}", self.data[i * cols + c]);
            }
            out.push('\n');
        }
        out
    }
}

/// Encodes the `.ltemb` 32-byte header + `[u32; L]` leaf node ID table.
pub fn encode_ltemb_header(
    num_lines: u64,
    leaf_node_ids: &[u32],
    source_fingerprint: u64,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(LTEMB_HEADER_LEN + leaf_node_ids.len() * 4);
    out.extend_from_slice(&LTEMB_MAGIC);
    out.extend_from_slice(&LTEMB_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // flags = f32
    out.extend_from_slice(&num_lines.to_le_bytes());
    out.extend_from_slice(&(leaf_node_ids.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&source_fingerprint.to_le_bytes());
    for &nid in leaf_node_ids {
        out.extend_from_slice(&nid.to_le_bytes());
    }
    out
}

/// Encodes a standard NumPy `.npy` v1.0 header for `<f4` C-order `(rows, cols)` aligned to 64 bytes.
pub fn encode_npy_header(rows: usize, cols: usize) -> Vec<u8> {
    let mut dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}), }}",
        rows, cols
    );
    // Prefix is 10 bytes: magic(6) + ver(2) + header_len(u16, 2).
    // Total header length (10 + dict.len() + 1 newline) must be a multiple of 64.
    let unpadded = 10 + dict.len() + 1;
    let pad = (64 - (unpadded % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');

    let mut out = Vec::with_capacity(10 + dict.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out
}

/// Encodes the CSV header row `line_id,node_<id0>,...\n`.
pub fn encode_csv_header(leaf_node_ids: &[u32]) -> String {
    let mut out = String::from("line_id");
    for &nid in leaf_node_ids {
        let _ = write!(out, ",node_{}", nid);
    }
    out.push('\n');
    out
}

#[inline]
fn score_line_bpb_row(
    line: &[u8],
    codecs: &[CompiledCodec],
    out_row: &mut [f32],
) -> Result<(), CodecError> {
    let denom = line.len().max(1) as f64;
    for (c, codec) in codecs.iter().enumerate() {
        let bits = line_surprisal_bits(codec, line)?;
        out_row[c] = (bits / denom) as f32;
    }
    Ok(())
}

/// Computes the full `N × L` BPB embedding matrix in memory.
pub fn compute_bpb_embeddings<S: LineSource + Sync>(
    source: &S,
    leaf_node_ids: &[u32],
    leaf_codecs: &[CompiledCodec],
    max_line_bytes: usize,
    threads: usize,
) -> Result<EmbeddingMatrix, CodecError> {
    let n = source.line_count();
    let cols = leaf_codecs.len();
    if leaf_node_ids.len() != cols {
        return Err(CodecError::InvalidConfig(
            "leaf_node_ids length must match leaf_codecs length",
        ));
    }
    let cap = if max_line_bytes == 0 {
        usize::MAX
    } else {
        max_line_bytes
    };
    let mut data = vec![0.0f32; n * cols];
    if n == 0 || cols == 0 {
        return Ok(EmbeddingMatrix {
            num_lines: n,
            leaf_node_ids: leaf_node_ids.to_vec(),
            source_fingerprint: source.source_fingerprint(),
            data,
        });
    }

    #[cfg(feature = "std")]
    if threads > 1 && n >= 64 {
        let chunk_rows = ((n + threads - 1) / threads).max(16);
        let results: Vec<Result<(), CodecError>> = std::thread::scope(|s| {
            let handles: Vec<_> = data
                .chunks_mut(chunk_rows * cols)
                .enumerate()
                .map(|(chunk_idx, slice)| {
                    let start_row = chunk_idx * chunk_rows;
                    s.spawn(move || {
                        let rows_in_chunk = slice.len() / cols;
                        for r in 0..rows_in_chunk {
                            let line = source.read_line_trimmed(start_row + r, cap)?;
                            score_line_bpb_row(
                                &line,
                                leaf_codecs,
                                &mut slice[r * cols..(r + 1) * cols],
                            )?;
                        }
                        Ok(())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for r in results {
            r?;
        }
        return Ok(EmbeddingMatrix {
            num_lines: n,
            leaf_node_ids: leaf_node_ids.to_vec(),
            source_fingerprint: source.source_fingerprint(),
            data,
        });
    }

    #[cfg(not(feature = "std"))]
    let _ = threads;

    for i in 0..n {
        let line = source.read_line_trimmed(i, cap)?;
        score_line_bpb_row(&line, leaf_codecs, &mut data[i * cols..(i + 1) * cols])?;
    }
    Ok(EmbeddingMatrix {
        num_lines: n,
        leaf_node_ids: leaf_node_ids.to_vec(),
        source_fingerprint: source.source_fingerprint(),
        data,
    })
}

/// Streams the `N × L` BPB embedding matrix to `writer` in bounded-memory parallel batches.
#[cfg(feature = "std")]
pub fn write_bpb_embeddings_streaming<S: LineSource + Sync, W: std::io::Write>(
    source: &S,
    leaf_node_ids: &[u32],
    leaf_codecs: &[CompiledCodec],
    max_line_bytes: usize,
    threads: usize,
    format: EmbeddingFormat,
    writer: &mut W,
) -> std::io::Result<()> {
    let n = source.line_count();
    let cols = leaf_codecs.len();
    let cap = if max_line_bytes == 0 {
        usize::MAX
    } else {
        max_line_bytes
    };

    // Write format header.
    match format {
        EmbeddingFormat::Ltemb => {
            let hdr = encode_ltemb_header(n as u64, leaf_node_ids, source.source_fingerprint());
            writer.write_all(&hdr)?;
        }
        EmbeddingFormat::Npy => {
            let hdr = encode_npy_header(n, cols);
            writer.write_all(&hdr)?;
        }
        EmbeddingFormat::Csv => {
            let hdr = encode_csv_header(leaf_node_ids);
            writer.write_all(hdr.as_bytes())?;
        }
    }

    if n == 0 || cols == 0 {
        writer.flush()?;
        return Ok(());
    }

    let workers = threads.max(1);
    let batch_rows = (workers * 64).min(2048).max(64);
    let mut batch_buf = vec![0.0f32; batch_rows * cols];
    let mut byte_buf: Vec<u8> = Vec::with_capacity(batch_rows * cols * 4);
    let mut csv_buf = String::new();

    let mut start_row = 0usize;
    while start_row < n {
        let count = (n - start_row).min(batch_rows);
        let active = &mut batch_buf[..count * cols];

        if workers > 1 && count >= 16 {
            let sub_rows = (count + workers - 1) / workers;
            let results: Vec<Result<(), CodecError>> = std::thread::scope(|s| {
                let handles: Vec<_> = active
                    .chunks_mut(sub_rows * cols)
                    .enumerate()
                    .map(|(ci, slice)| {
                        let row_base = start_row + ci * sub_rows;
                        s.spawn(move || {
                            let rc = slice.len() / cols;
                            for r in 0..rc {
                                let line = source.read_line_trimmed(row_base + r, cap)?;
                                score_line_bpb_row(
                                    &line,
                                    leaf_codecs,
                                    &mut slice[r * cols..(r + 1) * cols],
                                )?;
                            }
                            Ok(())
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for res in results {
                res.map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            }
        } else {
            for r in 0..count {
                let line = source
                    .read_line_trimmed(start_row + r, cap)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
                score_line_bpb_row(&line, leaf_codecs, &mut active[r * cols..(r + 1) * cols])
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            }
        }

        match format {
            EmbeddingFormat::Ltemb | EmbeddingFormat::Npy => {
                byte_buf.clear();
                for &v in active.iter() {
                    byte_buf.extend_from_slice(&v.to_le_bytes());
                }
                writer.write_all(&byte_buf)?;
            }
            EmbeddingFormat::Csv => {
                csv_buf.clear();
                for r in 0..count {
                    let _ = write!(csv_buf, "{}", start_row + r);
                    for c in 0..cols {
                        let _ = write!(csv_buf, ",{:.5}", active[r * cols + c]);
                    }
                    csv_buf.push('\n');
                }
                writer.write_all(csv_buf.as_bytes())?;
            }
        }

        start_row += count;
    }

    writer.flush()?;
    Ok(())
}
