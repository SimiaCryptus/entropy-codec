//! Compact entropy-coded archive format (`.ecar`).
//!
//! Unlike POSIX `tar` (which pads every file to 512-byte blocks and spends a 512-byte
//! header per entry), `.ecar` trains a small [`CompiledCodec`] on the archive's
//! filenames and embeds that codec once in the header.
//!
//! ## Version 2 (Block-Indexed Stream — Default)
//!
//! Version 2 reserves incremental **1 KiB (1024-byte)** blocks on the stream for
//! compressed file name indexes, linked via `next_block_offset`. Each index block
//! compresses a batch of NUL-delimited filenames together using the filename codec
//! (enabling effective LZ77 backreferences across adjacent paths), followed
//! immediately by the aligned, length-delimited data blocks for those entries:
//!
//! ```text
//! Header:
//!   magic          : [u8; 4] = b"ECAR"
//!   version        : u8      = 2
//!   flags          : u8      = 0
//!   name_codec_len : u32 LE
//!   name_codec     : [u8; name_codec_len]   (serialized .ecdc CompiledCodec)
//!
//! Index Block b (fixed 1024 bytes):
//!   next_block_offset : u64 LE              (file offset of Index Block b+1, or 0 if last)
//!   entry_count       : u16 LE              (number of entries N in this block)
//!   payload_len       : u16 LE              (byte length of compressed names payload)
//!   exec_bitset       : [u8; ceil(N / 8)]   (bit i = 1 if entry i is executable)
//!   enc_names         : [u8; payload_len]   (name_codec.encode_bytes_eos("n0\0n1\0..."))
//!   padding           : [u8; remaining]     (zero bytes to 1024 bytes)
//!
//! Data Blocks for Index Block b (N length-delimited items, aligned with Index Block b):
//!   data_len       : u64 LEB128 varint
//!   data           : [u8; data_len]         (raw payload bytes, no padding)
//! ```
//!
//! Readers that only need the file index jump directly from Index Block `b` to
//! `next_block_offset` in 1 KiB reads without touching any payload bytes.
//!
//! ## Version 1 (Legacy Flat Record Stream — Supported for Reading)
//!
//! ```text
//! Records (repeated until EOF):
//!   rec_flags      : u8                     (bit 0 = executable)
//!   enc_name_len   : u64 LEB128 varint
//!   enc_name       : [u8; enc_name_len]     (UTF-8 name encoded via name_codec, EOS-delimited)
//!   data_len       : u64 LEB128 varint
//!   data           : [u8; data_len]         (raw payload bytes, no padding)
//! ```

use alloc::string::String;
use alloc::vec::Vec;

use crate::alphabet::AlphabetKind;
use crate::code::CodeStrategy;
use crate::codec::{CodecConfig, CompiledCodec, Framing};
use crate::error::CodecError;
use crate::lz77::Lz77Config;
use crate::model::{MarkovConfig, MarkovTrainer, SmoothingStrategy};

/// 4-byte magic prefix for `.ecar` archives.
pub const ECAR_MAGIC: [u8; 4] = *b"ECAR";
/// Legacy `.ecar` format version 1 (interleaved flat records).
pub const ECAR_VERSION_V1: u8 = 1;
/// Block-indexed `.ecar` format version 2 (incremental 1 KiB filename index blocks).
pub const ECAR_VERSION_V2: u8 = 2;
/// Current default `.ecar` format version.
pub const ECAR_VERSION: u8 = ECAR_VERSION_V2;
/// Fixed header prefix size before the embedded filename codec (`magic + version + flags + codec_len`).
pub const ECAR_HEADER_PREFIX_LEN: usize = 10;

/// Record flag bit: file is executable (`0o755` on Unix).
pub const ECAR_FLAG_EXECUTABLE: u8 = 0x01;

/// Fixed byte size of each incremental filename index block in ECAR v2 (1 KiB).
pub const ECAR_INDEX_BLOCK_SIZE: usize = 1024;
/// Fixed header size at the start of each ECAR v2 index block
/// (`next_block_offset: u64` + `entry_count: u16` + `payload_len: u16`).
pub const ECAR_INDEX_BLOCK_HEADER_LEN: usize = 12;

/// Default LZ77 configuration tuned for 1 KiB ECAR v2 filename index blocks.
pub fn default_filename_lz77() -> Lz77Config {
    Lz77Config {
        window_size: 4096,
        min_match: 3,
        max_match: 258,
        max_chain: 32,
        lazy_match: true,
    }
}

/// Encodes an unsigned 64-bit integer as unsigned LEB128.
pub fn encode_varint(mut val: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Decodes an unsigned LEB128 integer from `buf`, returning `(value, bytes_consumed)`.
pub fn decode_varint(buf: &[u8]) -> Result<(u64, usize), CodecError> {
    let mut val: u64 = 0;
    let mut shift: u32 = 0;
    for (i, &b) in buf.iter().enumerate() {
        if i >= 10 {
            return Err(CodecError::InvalidFormat("ECAR varint overflow"));
        }
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok((val, i + 1));
        }
        shift += 7;
    }
    Err(CodecError::UnexpectedEof)
}

/// Returns the maximum compressed payload bytes available inside a 1 KiB index block
/// holding `entry_count` entries (accounting for the 12-byte header and executable bitset).
#[inline]
pub fn index_block_max_payload(entry_count: usize) -> usize {
    let bitset_len = entry_count.div_ceil(8);
    ECAR_INDEX_BLOCK_SIZE.saturating_sub(ECAR_INDEX_BLOCK_HEADER_LEN + bitset_len)
}

/// Trains a compact filename codec suitable for embedding in an `.ecar` archive,
/// with optional LZ77 configuration.
///
/// Feeds filenames in NUL-delimited ~3 KiB chunks matching ECAR v2's 1 KiB compressed
/// index blocks, teaching the Markov model cross-filename boundaries (`\0`) and block
/// EOS transitions while letting LZ77 capture repeated directory prefixes and suffixes.
pub fn train_filename_codec_with_lz77<S: AsRef<str>>(
    names: &[S],
    order: usize,
    max_states: usize,
    strategy: CodeStrategy,
    lz77: Option<Lz77Config>,
) -> Result<CompiledCodec, CodecError> {
    let markov_cfg = MarkovConfig {
        alphabet: AlphabetKind::Bytes,
        order,
        max_states,
        min_context_count: 2,
        max_symbols_per_state: 256,
        smoothing: SmoothingStrategy::WittenBell,
    };

    let mut trainer = MarkovTrainer::new(markov_cfg)?;
    if names.is_empty() {
        trainer.feed_bytes(b"file.txt");
    } else {
        // Feed NUL-separated chunks (~3 KiB raw, roughly matching one 1 KiB compressed block)
        const TARGET_CHUNK_RAW: usize = 3072;
        let mut chunk = Vec::with_capacity(TARGET_CHUNK_RAW + 128);
        for name in names {
            let nb = name.as_ref().as_bytes();
            if !chunk.is_empty() && chunk.len() + 1 + nb.len() > TARGET_CHUNK_RAW {
                trainer.feed_bytes(&chunk);
                chunk.clear();
            }
            if !chunk.is_empty() {
                chunk.push(0);
            }
            chunk.extend_from_slice(nb);
        }
        if !chunk.is_empty() {
            trainer.feed_bytes(&chunk);
        }
    }
    let model = trainer.build()?;

    let mut codec_cfg = CodecConfig {
        strategy,
        framing: Framing::EosDelimited,
        ..CodecConfig::default()
    };
    if let Some(lz) = lz77 {
        codec_cfg = codec_cfg.with_lz77(lz);
    }

    CompiledCodec::compile(&model, codec_cfg)
}

/// Trains a compact filename codec suitable for embedding in an `.ecar` v2 archive.
///
/// Enables LZ77 by default (`default_filename_lz77()`) so 1 KiB filename index blocks
/// compress repeated path prefixes and suffixes efficiently.
pub fn train_filename_codec<S: AsRef<str>>(
    names: &[S],
    order: usize,
    max_states: usize,
    strategy: CodeStrategy,
) -> Result<CompiledCodec, CodecError> {
    train_filename_codec_with_lz77(
        names,
        order,
        max_states,
        strategy,
        Some(default_filename_lz77()),
    )
}

/// Parsed `.ecar` archive header.
#[derive(Debug, Clone)]
pub struct ArchiveHeader {
    pub version: u8,
    pub flags: u8,
    pub name_codec_len: usize,
    pub name_codec: CompiledCodec,
}

/// Metadata for a single record in an `.ecar` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveRecordMeta {
    pub name: String,
    pub flags: u8,
    pub enc_name_len: usize,
    pub data_offset: usize,
    pub data_len: usize,
    pub next_offset: usize,
}

impl ArchiveRecordMeta {
    pub fn is_executable(&self) -> bool {
        (self.flags & ECAR_FLAG_EXECUTABLE) != 0
    }
}

/// A single filename + flags entry decoded from an ECAR v2 1 KiB index block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexBlockEntry {
    pub name: String,
    pub flags: u8,
}

impl IndexBlockEntry {
    pub fn is_executable(&self) -> bool {
        (self.flags & ECAR_FLAG_EXECUTABLE) != 0
    }
}

/// Decoded contents of a single 1 KiB ECAR v2 index block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedIndexBlock {
    pub next_block_offset: u64,
    pub entry_count: usize,
    pub payload_len: usize,
    pub entries: Vec<IndexBlockEntry>,
}

/// Summary of an ECAR v2 index block's position on the stream and its decoded entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocatedIndexBlock {
    pub block_offset: u64,
    pub data_start_offset: u64,
    pub next_block_offset: u64,
    pub payload_len: usize,
    pub entries: Vec<IndexBlockEntry>,
}

/// Encodes an `.ecar` header with an explicit format version (`ECAR_VERSION_V1` or `ECAR_VERSION_V2`).
pub fn encode_archive_header_with_version(name_codec: &CompiledCodec, version: u8) -> Vec<u8> {
    let codec_bytes = name_codec.to_bytes();
    let mut out = Vec::with_capacity(ECAR_HEADER_PREFIX_LEN + codec_bytes.len());
    out.extend_from_slice(&ECAR_MAGIC);
    out.push(version);
    out.push(0); // flags
    out.extend_from_slice(&(codec_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&codec_bytes);
    out
}

/// Encodes an ECAR v1 header containing the embedded filename codec.
///
/// Matches [`encode_archive_record`] and [`encode_archive_record_header`].
/// For ECAR v2 block-indexed archives, use [`encode_archive_header_with_version`]
/// with [`ECAR_VERSION_V2`], [`pack_archive_entries`], or [`EcarV2StreamWriter`].
pub fn encode_archive_header(name_codec: &CompiledCodec) -> Vec<u8> {
    encode_archive_header_with_version(name_codec, ECAR_VERSION_V1)
}

/// Encodes a single ECAR v1 record (header + raw payload) using `name_codec`.
pub fn encode_archive_record(
    name_codec: &CompiledCodec,
    name: &str,
    data: &[u8],
    executable: bool,
) -> Result<Vec<u8>, CodecError> {
    let enc_name = name_codec.encode_bytes_eos(name.as_bytes())?;
    let mut out = Vec::with_capacity(1 + 4 + enc_name.len() + 5 + data.len());
    out.push(if executable { ECAR_FLAG_EXECUTABLE } else { 0 });
    encode_varint(enc_name.len() as u64, &mut out);
    out.extend_from_slice(&enc_name);
    encode_varint(data.len() as u64, &mut out);
    out.extend_from_slice(data);
    Ok(out)
}

/// Encodes only an ECAR v1 record header (`flags`, `enc_name_len`, `enc_name`, `data_len`),
/// useful for legacy v1 streaming writers.
pub fn encode_archive_record_header(
    name_codec: &CompiledCodec,
    name: &str,
    data_len: u64,
    executable: bool,
) -> Result<Vec<u8>, CodecError> {
    let enc_name = name_codec.encode_bytes_eos(name.as_bytes())?;
    let mut out = Vec::with_capacity(1 + 4 + enc_name.len() + 5);
    out.push(if executable { ECAR_FLAG_EXECUTABLE } else { 0 });
    encode_varint(enc_name.len() as u64, &mut out);
    out.extend_from_slice(&enc_name);
    encode_varint(data_len, &mut out);
    Ok(out)
}

/// Encodes a sequence of filenames (NUL-delimited) using `name_codec`.
pub fn encode_index_names_payload<S: AsRef<str>>(
    name_codec: &CompiledCodec,
    names: &[S],
    extra: Option<&str>,
) -> Result<Vec<u8>, CodecError> {
    let total_raw: usize = names.iter().map(|s| s.as_ref().len() + 1).sum::<usize>()
        + extra.map(|s| s.len() + 1).unwrap_or(0);
    if total_raw == 0 {
        return Ok(Vec::new());
    }
    let mut raw = Vec::with_capacity(total_raw);
    for (i, s) in names.iter().enumerate() {
        let nb = s.as_ref().as_bytes();
        if nb.contains(&0) {
            return Err(CodecError::InvalidFormat(
                "ECAR v2 filename cannot contain NUL byte",
            ));
        }
        if i > 0 {
            raw.push(0);
        }
        raw.extend_from_slice(nb);
    }
    if let Some(ex) = extra {
        let nb = ex.as_bytes();
        if nb.contains(&0) {
            return Err(CodecError::InvalidFormat(
                "ECAR v2 filename cannot contain NUL byte",
            ));
        }
        if !names.is_empty() {
            raw.push(0);
        }
        raw.extend_from_slice(nb);
    }
    name_codec.encode_bytes_eos(&raw)
}

/// Serializes an already-encoded filename payload and executable flags into a fixed
/// 1024-byte ECAR v2 index block.
pub fn pack_index_block_bytes(
    next_block_offset: u64,
    exec_flags: &[bool],
    encoded_payload: &[u8],
) -> Result<[u8; ECAR_INDEX_BLOCK_SIZE], CodecError> {
    let entry_count = exec_flags.len();
    if entry_count > u16::MAX as usize {
        return Err(CodecError::InvalidFormat(
            "ECAR v2 index block entry_count exceeds u16::MAX",
        ));
    }
    let max_payload = index_block_max_payload(entry_count);
    if encoded_payload.len() > max_payload {
        return Err(CodecError::InvalidFormat(
            "ECAR v2 index block payload exceeds 1 KiB capacity",
        ));
    }
    let mut block = [0u8; ECAR_INDEX_BLOCK_SIZE];
    block[0..8].copy_from_slice(&next_block_offset.to_le_bytes());
    block[8..10].copy_from_slice(&(entry_count as u16).to_le_bytes());
    block[10..12].copy_from_slice(&(encoded_payload.len() as u16).to_le_bytes());

    let bitset_len = entry_count.div_ceil(8);
    for (i, &exec) in exec_flags.iter().enumerate() {
        if exec {
            block[ECAR_INDEX_BLOCK_HEADER_LEN + (i / 8)] |= 1u8 << (i % 8);
        }
    }
    let payload_start = ECAR_INDEX_BLOCK_HEADER_LEN + bitset_len;
    block[payload_start..payload_start + encoded_payload.len()].copy_from_slice(encoded_payload);
    Ok(block)
}

/// Decodes a 1024-byte ECAR v2 index block using `name_codec`.
pub fn decode_index_block(
    name_codec: &CompiledCodec,
    block: &[u8],
) -> Result<ParsedIndexBlock, CodecError> {
    if block.len() < ECAR_INDEX_BLOCK_SIZE {
        return Err(CodecError::UnexpectedEof);
    }
    let next_block_offset = u64::from_le_bytes([
        block[0], block[1], block[2], block[3], block[4], block[5], block[6], block[7],
    ]);
    let entry_count = u16::from_le_bytes([block[8], block[9]]) as usize;
    let payload_len = u16::from_le_bytes([block[10], block[11]]) as usize;

    let bitset_len = entry_count.div_ceil(8);
    let payload_start = ECAR_INDEX_BLOCK_HEADER_LEN + bitset_len;
    let payload_end = payload_start
        .checked_add(payload_len)
        .ok_or(CodecError::InvalidFormat(
            "ECAR v2 index block length overflow",
        ))?;
    if payload_end > ECAR_INDEX_BLOCK_SIZE {
        return Err(CodecError::InvalidFormat(
            "ECAR v2 index block payload exceeds 1 KiB block size",
        ));
    }

    if entry_count == 0 {
        return Ok(ParsedIndexBlock {
            next_block_offset,
            entry_count: 0,
            payload_len,
            entries: Vec::new(),
        });
    }

    let raw = name_codec.decode_bytes_eos(&block[payload_start..payload_end])?;
    let mut entries = Vec::with_capacity(entry_count);
    for (i, part) in raw.split(|&b| b == 0).enumerate() {
        let name = String::from_utf8(part.to_vec())
            .map_err(|_| CodecError::InvalidFormat("ECAR v2 filename is not valid UTF-8"))?;
        let exec = (block[ECAR_INDEX_BLOCK_HEADER_LEN + (i / 8)] & (1u8 << (i % 8))) != 0;
        entries.push(IndexBlockEntry {
            name,
            flags: if exec { ECAR_FLAG_EXECUTABLE } else { 0 },
        });
    }
    if entries.len() != entry_count {
        return Err(CodecError::InvalidFormat(
            "ECAR v2 index block entry count mismatch",
        ));
    }

    Ok(ParsedIndexBlock {
        next_block_offset,
        entry_count,
        payload_len,
        entries,
    })
}

/// Parses the `.ecar` header from `bytes`, returning `(ArchiveHeader, records_start_offset)`.
/// Supports both ECAR v1 and ECAR v2.
pub fn parse_archive_header(bytes: &[u8]) -> Result<(ArchiveHeader, usize), CodecError> {
    if bytes.len() < ECAR_HEADER_PREFIX_LEN {
        return Err(CodecError::UnexpectedEof);
    }
    if bytes[0..4] != ECAR_MAGIC {
        return Err(CodecError::InvalidFormat("Not an ECAR archive (bad magic)"));
    }
    let version = bytes[4];
    if version != ECAR_VERSION_V1 && version != ECAR_VERSION_V2 {
        return Err(CodecError::InvalidFormat("Unsupported ECAR version"));
    }
    let flags = bytes[5];
    let name_codec_len = u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]) as usize;
    let records_offset = ECAR_HEADER_PREFIX_LEN
        .checked_add(name_codec_len)
        .ok_or(CodecError::InvalidFormat("ECAR codec length overflow"))?;
    if bytes.len() < records_offset {
        return Err(CodecError::UnexpectedEof);
    }
    let name_codec = CompiledCodec::from_bytes(&bytes[ECAR_HEADER_PREFIX_LEN..records_offset])?;
    Ok((
        ArchiveHeader {
            version,
            flags,
            name_codec_len,
            name_codec,
        },
        records_offset,
    ))
}

/// Parses a single ECAR v1 record header at `offset` within `bytes`.
/// Returns `Ok(None)` if `offset == bytes.len()`.
pub fn read_record_meta(
    name_codec: &CompiledCodec,
    bytes: &[u8],
    offset: usize,
) -> Result<Option<ArchiveRecordMeta>, CodecError> {
    if offset >= bytes.len() {
        return Ok(None);
    }
    let flags = bytes[offset];
    let mut pos = offset + 1;

    let (enc_name_len_u64, n1) = decode_varint(&bytes[pos..])?;
    let enc_name_len = enc_name_len_u64 as usize;
    pos += n1;
    let enc_name_end = pos
        .checked_add(enc_name_len)
        .ok_or(CodecError::InvalidFormat("ECAR name length overflow"))?;
    if enc_name_end > bytes.len() {
        return Err(CodecError::UnexpectedEof);
    }
    let raw_name = name_codec.decode_bytes_eos(&bytes[pos..enc_name_end])?;
    let name = String::from_utf8(raw_name)
        .map_err(|_| CodecError::InvalidFormat("ECAR filename is not valid UTF-8"))?;
    pos = enc_name_end;

    let (data_len_u64, n2) = decode_varint(&bytes[pos..])?;
    let data_len = data_len_u64 as usize;
    pos += n2;

    let data_offset = pos;
    let next_offset = data_offset
        .checked_add(data_len)
        .ok_or(CodecError::InvalidFormat("ECAR data length overflow"))?;
    if next_offset > bytes.len() {
        return Err(CodecError::UnexpectedEof);
    }

    Ok(Some(ArchiveRecordMeta {
        name,
        flags,
        enc_name_len,
        data_offset,
        data_len,
        next_offset,
    }))
}

/// Reads ONLY the 1 KiB filename index blocks of an in-memory ECAR v2 archive,
/// jumping via `next_block_offset` without touching any data blocks.
pub fn list_archive_index_v2(
    bytes: &[u8],
) -> Result<(ArchiveHeader, Vec<LocatedIndexBlock>), CodecError> {
    let (header, records_offset) = parse_archive_header(bytes)?;
    if header.version != ECAR_VERSION_V2 {
        return Err(CodecError::InvalidFormat(
            "list_archive_index_v2 requires an ECAR v2 archive",
        ));
    }
    let mut blocks = Vec::new();
    let mut block_offset = records_offset;
    while block_offset < bytes.len() {
        let block_end = block_offset
            .checked_add(ECAR_INDEX_BLOCK_SIZE)
            .ok_or(CodecError::InvalidFormat("ECAR v2 block offset overflow"))?;
        if block_end > bytes.len() {
            return Err(CodecError::UnexpectedEof);
        }
        let parsed = decode_index_block(&header.name_codec, &bytes[block_offset..block_end])?;
        if parsed.next_block_offset != 0
            && (parsed.next_block_offset < block_end as u64
                || parsed.next_block_offset as usize >= bytes.len())
        {
            return Err(CodecError::InvalidFormat(
                "ECAR v2 next_block_offset out of bounds",
            ));
        }
        blocks.push(LocatedIndexBlock {
            block_offset: block_offset as u64,
            data_start_offset: block_end as u64,
            next_block_offset: parsed.next_block_offset,
            payload_len: parsed.payload_len,
            entries: parsed.entries,
        });
        if parsed.next_block_offset == 0 {
            break;
        }
        block_offset = parsed.next_block_offset as usize;
    }
    Ok((header, blocks))
}

/// Parses all record headers in an in-memory `.ecar` buffer (supports both v1 and v2).
pub fn list_archive_entries(
    bytes: &[u8],
) -> Result<(ArchiveHeader, Vec<ArchiveRecordMeta>), CodecError> {
    let (header, mut offset) = parse_archive_header(bytes)?;
    let mut entries = Vec::new();

    if header.version == ECAR_VERSION_V1 {
        while let Some(rec) = read_record_meta(&header.name_codec, bytes, offset)? {
            offset = rec.next_offset;
            entries.push(rec);
        }
        return Ok((header, entries));
    }

    // ECAR v2: walk 1 KiB index blocks and their aligned length-delimited data blocks
    while offset < bytes.len() {
        let block_end = offset
            .checked_add(ECAR_INDEX_BLOCK_SIZE)
            .ok_or(CodecError::InvalidFormat("ECAR v2 block offset overflow"))?;
        if block_end > bytes.len() {
            return Err(CodecError::UnexpectedEof);
        }
        let parsed = decode_index_block(&header.name_codec, &bytes[offset..block_end])?;
        let mut data_pos = block_end;

        for entry in parsed.entries {
            let (data_len_u64, n) = decode_varint(&bytes[data_pos..])?;
            let data_len = data_len_u64 as usize;
            let data_offset = data_pos + n;
            let next_offset = data_offset
                .checked_add(data_len)
                .ok_or(CodecError::InvalidFormat("ECAR v2 data length overflow"))?;
            if next_offset > bytes.len() {
                return Err(CodecError::UnexpectedEof);
            }
            entries.push(ArchiveRecordMeta {
                name: entry.name,
                flags: entry.flags,
                enc_name_len: 0,
                data_offset,
                data_len,
                next_offset,
            });
            data_pos = next_offset;
        }

        if parsed.next_block_offset == 0 {
            if data_pos != bytes.len() {
                return Err(CodecError::InvalidFormat(
                    "ECAR v2 trailing bytes after final index block",
                ));
            }
            break;
        }
        if parsed.next_block_offset != data_pos as u64 {
            return Err(CodecError::InvalidFormat(
                "ECAR v2 next_block_offset does not match end of data blocks",
            ));
        }
        offset = data_pos;
    }

    Ok((header, entries))
}

/// Packs an in-memory list of `(name, data, executable)` entries into a legacy ECAR v1 buffer.
pub fn pack_archive_entries_v1(
    entries: &[(&str, &[u8], bool)],
    order: usize,
    max_states: usize,
    strategy: CodeStrategy,
) -> Result<Vec<u8>, CodecError> {
    let names: Vec<&str> = entries.iter().map(|(n, _, _)| *n).collect();
    let name_codec = train_filename_codec_with_lz77(&names, order, max_states, strategy, None)?;
    let mut out = encode_archive_header_with_version(&name_codec, ECAR_VERSION_V1);
    for &(name, data, executable) in entries {
        let rec = encode_archive_record(&name_codec, name, data, executable)?;
        out.extend_from_slice(&rec);
    }
    Ok(out)
}

/// Packs an in-memory list of `(name, data, executable)` entries into an ECAR v2 buffer
/// using incremental 1 KiB compressed filename index blocks and aligned data blocks.
pub fn pack_archive_entries(
    entries: &[(&str, &[u8], bool)],
    order: usize,
    max_states: usize,
    strategy: CodeStrategy,
) -> Result<Vec<u8>, CodecError> {
    let names: Vec<&str> = entries.iter().map(|(n, _, _)| *n).collect();
    let name_codec = train_filename_codec(&names, order, max_states, strategy)?;
    pack_archive_entries_v2_with_codec(&name_codec, entries)
}

/// Packs an in-memory list of `(name, data, executable)` entries into an ECAR v2 buffer
/// using a pre-trained `name_codec`.
pub fn pack_archive_entries_v2_with_codec(
    name_codec: &CompiledCodec,
    entries: &[(&str, &[u8], bool)],
) -> Result<Vec<u8>, CodecError> {
    let mut out = encode_archive_header_with_version(name_codec, ECAR_VERSION_V2);
    if entries.is_empty() {
        return Ok(out);
    }

    let mut cur_block_offset = out.len();
    out.resize(cur_block_offset + ECAR_INDEX_BLOCK_SIZE, 0);

    let mut pending_names: Vec<&str> = Vec::new();
    let mut pending_exec: Vec<bool> = Vec::new();
    let mut last_encoded: Vec<u8> = Vec::new();
    let mut last_encoded_count: usize = 0;
    let mut unencoded_raw_bytes: usize = 0;

    for &(name, data, executable) in entries {
        if name.is_empty() {
            return Err(CodecError::InvalidFormat("ECAR filename cannot be empty"));
        }
        if name.as_bytes().contains(&0) {
            return Err(CodecError::InvalidFormat(
                "ECAR v2 filename cannot contain NUL byte",
            ));
        }

        let new_count = pending_names.len() + 1;
        let max_payload = index_block_max_payload(new_count);
        let conservative_est = last_encoded.len() + (unencoded_raw_bytes + name.len() + 1) * 4 + 32;

        if new_count > u16::MAX as usize || conservative_est > max_payload {
            let trial = encode_index_names_payload(name_codec, &pending_names, Some(name))?;
            if new_count <= u16::MAX as usize && trial.len() <= max_payload {
                pending_names.push(name);
                pending_exec.push(executable);
                last_encoded = trial;
                last_encoded_count = pending_names.len();
                unencoded_raw_bytes = 0;
            } else {
                if pending_names.is_empty() {
                    return Err(CodecError::InvalidFormat(
                        "ECAR v2 filename too long for a single 1 KiB index block",
                    ));
                }
                if last_encoded_count < pending_names.len() {
                    last_encoded = encode_index_names_payload(name_codec, &pending_names, None)?;
                }
                let next_block_offset = out.len() as u64;
                let block =
                    pack_index_block_bytes(next_block_offset, &pending_exec, &last_encoded)?;
                out[cur_block_offset..cur_block_offset + ECAR_INDEX_BLOCK_SIZE]
                    .copy_from_slice(&block);

                // Reserve next 1 KiB index block at current end of buffer
                cur_block_offset = out.len();
                out.resize(cur_block_offset + ECAR_INDEX_BLOCK_SIZE, 0);
                pending_names.clear();
                pending_exec.clear();

                let single = encode_index_names_payload(name_codec, &[] as &[&str], Some(name))?;
                if single.len() > index_block_max_payload(1) {
                    return Err(CodecError::InvalidFormat(
                        "ECAR v2 filename too long for a single 1 KiB index block",
                    ));
                }
                pending_names.push(name);
                pending_exec.push(executable);
                last_encoded = single;
                last_encoded_count = 1;
                unencoded_raw_bytes = 0;
            }
        } else {
            pending_names.push(name);
            pending_exec.push(executable);
            unencoded_raw_bytes += name.len() + 1;
        }

        encode_varint(data.len() as u64, &mut out);
        out.extend_from_slice(data);
    }

    // Finalize the last index block with next_block_offset = 0
    if !pending_names.is_empty() {
        if last_encoded_count < pending_names.len() {
            last_encoded = encode_index_names_payload(name_codec, &pending_names, None)?;
        }
        let block = pack_index_block_bytes(0, &pending_exec, &last_encoded)?;
        out[cur_block_offset..cur_block_offset + ECAR_INDEX_BLOCK_SIZE].copy_from_slice(&block);
    }

    Ok(out)
}

/// Statistics returned when finishing an [`EcarV2StreamWriter`].
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy, Default)]
pub struct EcarV2WriteStats {
    pub entry_count: u64,
    pub index_blocks: u64,
    pub total_index_payload_bytes: u64,
    pub total_raw_name_bytes: u64,
    pub total_data_bytes: u64,
    pub total_data_varint_bytes: u64,
    pub header_bytes: u64,
    pub total_bytes: u64,
}

/// Streaming ECAR v2 archive writer over any `Write + Seek` sink.
///
/// Automatically reserves 1 KiB filename index blocks on the stream whenever the
/// previous index block fills up, back-patching `next_block_offset` and the
/// compressed filename payload in place while streaming payloads in O(1) memory.
#[cfg(feature = "std")]
pub struct EcarV2StreamWriter<'a, W: std::io::Write + std::io::Seek> {
    writer: W,
    name_codec: &'a CompiledCodec,
    current_block_offset: Option<u64>,
    pending_names: Vec<String>,
    pending_exec: Vec<bool>,
    last_encoded: Vec<u8>,
    last_encoded_count: usize,
    unencoded_raw_bytes: usize,
    stats: EcarV2WriteStats,
}

#[cfg(feature = "std")]
impl<'a, W: std::io::Write + std::io::Seek> EcarV2StreamWriter<'a, W> {
    /// Writes the ECAR v2 archive header and returns a ready streaming writer.
    pub fn create(mut writer: W, name_codec: &'a CompiledCodec) -> std::io::Result<Self> {
        let header_bytes = encode_archive_header_with_version(name_codec, ECAR_VERSION_V2);
        writer.write_all(&header_bytes)?;
        let header_len = header_bytes.len() as u64;
        Ok(Self {
            writer,
            name_codec,
            current_block_offset: None,
            pending_names: Vec::new(),
            pending_exec: Vec::new(),
            last_encoded: Vec::new(),
            last_encoded_count: 0,
            unencoded_raw_bytes: 0,
            stats: EcarV2WriteStats {
                header_bytes: header_len,
                ..EcarV2WriteStats::default()
            },
        })
    }

    fn reserve_new_block(&mut self) -> std::io::Result<u64> {
        let pos = self.writer.stream_position()?;
        self.writer.write_all(&[0u8; ECAR_INDEX_BLOCK_SIZE])?;
        self.current_block_offset = Some(pos);
        Ok(pos)
    }

    fn flush_current_block(&mut self, next_block_offset: u64) -> std::io::Result<()> {
        let Some(block_offset) = self.current_block_offset else {
            return Ok(());
        };
        if self.pending_names.is_empty() {
            return Ok(());
        }
        if self.last_encoded_count < self.pending_names.len() {
            self.last_encoded =
                encode_index_names_payload(self.name_codec, &self.pending_names, None).map_err(
                    |e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()),
                )?;
            self.last_encoded_count = self.pending_names.len();
        }
        let block =
            pack_index_block_bytes(next_block_offset, &self.pending_exec, &self.last_encoded)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;

        let end_pos = self.writer.stream_position()?;
        self.writer.seek(std::io::SeekFrom::Start(block_offset))?;
        self.writer.write_all(&block)?;
        self.writer.seek(std::io::SeekFrom::Start(end_pos))?;

        self.stats.index_blocks += 1;
        self.stats.total_index_payload_bytes += self.last_encoded.len() as u64;
        self.pending_names.clear();
        self.pending_exec.clear();
        self.last_encoded.clear();
        self.last_encoded_count = 0;
        self.unencoded_raw_bytes = 0;
        Ok(())
    }

    fn begin_entry(&mut self, name: &str, data_len: u64, executable: bool) -> std::io::Result<()> {
        if name.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "ECAR filename cannot be empty",
            ));
        }
        if name.as_bytes().contains(&0) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "ECAR v2 filename cannot contain NUL byte",
            ));
        }

        if self.current_block_offset.is_none() {
            self.reserve_new_block()?;
        }

        let new_count = self.pending_names.len() + 1;
        let max_payload = index_block_max_payload(new_count);
        let conservative_est =
            self.last_encoded.len() + (self.unencoded_raw_bytes + name.len() + 1) * 4 + 32;

        if new_count > u16::MAX as usize || conservative_est > max_payload {
            let trial =
                encode_index_names_payload(self.name_codec, &self.pending_names, Some(name))
                    .map_err(|e| {
                        std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
                    })?;
            if new_count <= u16::MAX as usize && trial.len() <= max_payload {
                self.pending_names.push(String::from(name));
                self.pending_exec.push(executable);
                self.last_encoded = trial;
                self.last_encoded_count = self.pending_names.len();
                self.unencoded_raw_bytes = 0;
            } else {
                if self.pending_names.is_empty() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "ECAR v2 filename too long for a single 1 KiB index block",
                    ));
                }
                let next_block_offset = self.writer.stream_position()?;
                self.flush_current_block(next_block_offset)?;
                self.reserve_new_block()?;

                let single =
                    encode_index_names_payload(self.name_codec, &[] as &[&str], Some(name))
                        .map_err(|e| {
                            std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
                        })?;
                if single.len() > index_block_max_payload(1) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "ECAR v2 filename too long for a single 1 KiB index block",
                    ));
                }
                self.pending_names.push(String::from(name));
                self.pending_exec.push(executable);
                self.last_encoded = single;
                self.last_encoded_count = 1;
                self.unencoded_raw_bytes = 0;
            }
        } else {
            self.pending_names.push(String::from(name));
            self.pending_exec.push(executable);
            self.unencoded_raw_bytes += name.len() + 1;
        }

        let mut len_buf = Vec::with_capacity(10);
        encode_varint(data_len, &mut len_buf);
        self.writer.write_all(&len_buf)?;

        self.stats.entry_count += 1;
        self.stats.total_raw_name_bytes += name.len() as u64;
        self.stats.total_data_varint_bytes += len_buf.len() as u64;
        self.stats.total_data_bytes += data_len;
        Ok(())
    }

    /// Writes a complete in-memory entry payload to the archive.
    pub fn write_entry(
        &mut self,
        name: &str,
        data: &[u8],
        executable: bool,
    ) -> std::io::Result<()> {
        self.begin_entry(name, data.len() as u64, executable)?;
        self.writer.write_all(data)
    }

    /// Streams exactly `data_len` payload bytes from `src` using `copy_buf`.
    pub fn write_entry_from_reader<R: std::io::Read>(
        &mut self,
        name: &str,
        data_len: u64,
        executable: bool,
        src: &mut R,
        copy_buf: &mut [u8],
    ) -> std::io::Result<()> {
        self.begin_entry(name, data_len, executable)?;
        let mut remaining = data_len;
        while remaining > 0 {
            let to_read = (remaining as usize).min(copy_buf.len());
            let n = src.read(&mut copy_buf[..to_read])?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "Source stream ended before expected data_len",
                ));
            }
            self.writer.write_all(&copy_buf[..n])?;
            remaining -= n as u64;
        }
        Ok(())
    }

    /// Finalizes the last 1 KiB index block (with `next_block_offset = 0`), flushes the
    /// underlying writer, and returns archive write statistics.
    pub fn finish(mut self) -> std::io::Result<EcarV2WriteStats> {
        self.flush_current_block(0)?;
        self.writer.flush()?;
        self.stats.total_bytes = self.writer.stream_position()?;
        Ok(self.stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn varint_roundtrip() {
        let cases = [0u64, 1, 127, 128, 255, 16383, 16384, 1_000_000, u64::MAX];
        for &v in &cases {
            let mut buf = Vec::new();
            encode_varint(v, &mut buf);
            let (dec, consumed) = decode_varint(&buf).unwrap();
            assert_eq!(dec, v);
            assert_eq!(consumed, buf.len());
        }
    }

    #[test]
    fn ecar_v2_pack_and_list_roundtrip() {
        let entries: Vec<(&str, &[u8], bool)> = vec![
            (
                "codecs/archive-general.ecdc",
                b"ECDC-dummy-codec-payload",
                false,
            ),
            (
                "0",
                b"#!/bin/sh\nexec ecdc --codec codecs/archive-general.ecdc \"$@\"\n",
                true,
            ),
            (
                "articles/aa/AaA__1.sfx",
                b"#!../../0\ncompressed-bytes-1",
                true,
            ),
            (
                "articles/am/American_Samoa__6.sfx",
                b"#!../../0\ncompressed-bytes-2",
                true,
            ),
            ("articles/unicode/Caf\u{00e9}__42.sfx", b"", false),
        ];

        let archive =
            pack_archive_entries(&entries, 2, 128, CodeStrategy::CanonicalHuffman).unwrap();
        let (header, listed) = list_archive_entries(&archive).unwrap();
        assert_eq!(header.version, ECAR_VERSION_V2);
        assert_eq!(listed.len(), entries.len());

        for (meta, &(exp_name, exp_data, exp_exec)) in listed.iter().zip(entries.iter()) {
            assert_eq!(meta.name, exp_name);
            assert_eq!(meta.is_executable(), exp_exec);
            assert_eq!(
                &archive[meta.data_offset..meta.data_offset + meta.data_len],
                exp_data
            );
        }
    }

    #[test]
    fn ecar_v1_backward_compat_read() {
        let entries: Vec<(&str, &[u8], bool)> = vec![
            ("articles/aa/Alpha__1.sfx", b"payload-alpha", true),
            ("articles/ab/Beta__2.sfx", b"payload-beta", false),
        ];
        let v1_archive =
            pack_archive_entries_v1(&entries, 2, 128, CodeStrategy::CanonicalHuffman).unwrap();
        let (header, listed) = list_archive_entries(&v1_archive).unwrap();
        assert_eq!(header.version, ECAR_VERSION_V1);
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].name, "articles/aa/Alpha__1.sfx");
        assert!(listed[0].is_executable());
        assert_eq!(
            &v1_archive[listed[0].data_offset..listed[0].data_offset + listed[0].data_len],
            b"payload-alpha"
        );
        assert_eq!(listed[1].name, "articles/ab/Beta__2.sfx");
        assert!(!listed[1].is_executable());
    }

    #[test]
    fn ecar_v2_multi_block_index_and_lz77_efficiency() {
        // Generate 400 realistic Wikipedia-style paths so multiple 1 KiB index blocks are allocated
        let mut owned: Vec<(String, Vec<u8>, bool)> = Vec::new();
        for i in 0..400usize {
            let bucket = match i % 4 {
                0 => "al",
                1 => "am",
                2 => "an",
                _ => "ar",
            };
            let name = format!("articles/{bucket}/Article_Title_Example_{i:04}__{i}.sfx");
            let data = format!("payload-{i}-{}", "x".repeat((i % 17) * 5)).into_bytes();
            owned.push((name, data, i % 3 != 0));
        }
        let entries: Vec<(&str, &[u8], bool)> = owned
            .iter()
            .map(|(n, d, e)| (n.as_str(), d.as_slice(), *e))
            .collect();

        let archive = pack_archive_entries(&entries, 2, 256, CodeStrategy::Range).unwrap();

        // 1. Block-only index scan (never touches data blocks)
        let (hdr_idx, blocks) = list_archive_index_v2(&archive).unwrap();
        assert_eq!(hdr_idx.version, ECAR_VERSION_V2);
        assert!(
            blocks.len() >= 2,
            "expected multiple 1 KiB index blocks, got {}",
            blocks.len()
        );
        let total_indexed: usize = blocks.iter().map(|b| b.entries.len()).sum();
        assert_eq!(total_indexed, entries.len());
        assert_eq!(blocks.last().unwrap().next_block_offset, 0);

        // 2. Full listing + exact payload verification
        let (_, listed) = list_archive_entries(&archive).unwrap();
        assert_eq!(listed.len(), entries.len());
        for (meta, &(exp_name, exp_data, exp_exec)) in listed.iter().zip(entries.iter()) {
            assert_eq!(meta.name, exp_name);
            assert_eq!(meta.is_executable(), exp_exec);
            assert_eq!(
                &archive[meta.data_offset..meta.data_offset + meta.data_len],
                exp_data
            );
        }

        // 3. Verify LZ77 filename compression beats raw names substantially
        let raw_name_bytes: usize = entries.iter().map(|(n, _, _)| n.len()).sum();
        let compressed_index_payload: usize = blocks.iter().map(|b| b.payload_len).sum();
        assert!(
            compressed_index_payload * 3 < raw_name_bytes,
            "expected >3x LZ77 filename compression (raw={raw_name_bytes}, enc={compressed_index_payload})"
        );
    }

    #[test]
    fn ecar_v2_empty_archive_roundtrip() {
        let archive = pack_archive_entries(&[], 2, 64, CodeStrategy::CanonicalHuffman).unwrap();
        let (hdr, listed) = list_archive_entries(&archive).unwrap();
        assert_eq!(hdr.version, ECAR_VERSION_V2);
        assert!(listed.is_empty());
        let (_, blocks) = list_archive_index_v2(&archive).unwrap();
        assert!(blocks.is_empty());
    }

    #[cfg(feature = "std")]
    #[test]
    fn ecar_v2_stream_writer_matches_in_memory() {
        let mut owned: Vec<(String, Vec<u8>, bool)> = Vec::new();
        for i in 0..600usize {
            let name = format!(
                "dir/sub_{}/article_entry_{i:04}_section_{:x}.sfx",
                i % 11,
                i * 2654435761 % 65536
            );
            let data = format!("data-block-{i}").into_bytes();
            owned.push((name, data, i % 2 == 0));
        }
        let names: Vec<&str> = owned.iter().map(|(n, _, _)| n.as_str()).collect();
        let codec = train_filename_codec(&names, 2, 256, CodeStrategy::CanonicalHuffman).unwrap();

        let mut cursor = std::io::Cursor::new(Vec::new());
        let mut writer = EcarV2StreamWriter::create(&mut cursor, &codec).unwrap();
        for (name, data, exec) in &owned {
            writer.write_entry(name, data, *exec).unwrap();
        }
        let stats = writer.finish().unwrap();
        assert_eq!(stats.entry_count, owned.len() as u64);
        assert!(stats.index_blocks >= 2);

        let buf = cursor.into_inner();
        assert_eq!(stats.total_bytes as usize, buf.len());

        let (hdr, listed) = list_archive_entries(&buf).unwrap();
        assert_eq!(hdr.version, ECAR_VERSION_V2);
        assert_eq!(listed.len(), owned.len());
        for (meta, (exp_name, exp_data, exp_exec)) in listed.iter().zip(owned.iter()) {
            assert_eq!(&meta.name, exp_name);
            assert_eq!(meta.is_executable(), *exp_exec);
            assert_eq!(
                &buf[meta.data_offset..meta.data_offset + meta.data_len],
                exp_data.as_slice()
            );
        }
    }
}
