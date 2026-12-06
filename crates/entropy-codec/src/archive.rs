//! Compact entropy-coded archive format (`.ecar`).
//!
//! Unlike POSIX `tar` (which pads every file to 512-byte blocks and spends a 512-byte
//! header per entry), `.ecar` trains a small [`CompiledCodec`] on the archive's
//! filenames, embeds that codec once in the header, and stores each entry as a
//! compact length-delimited record with zero block padding:
//!
//! ```text
//! Header:
//!   magic          : [u8; 4] = b"ECAR"
//!   version        : u8      = 1
//!   flags          : u8      = 0
//!   name_codec_len : u32 LE
//!   name_codec     : [u8; name_codec_len]   (serialized .ecdc CompiledCodec)
//!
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
use crate::model::{MarkovConfig, MarkovTrainer, SmoothingStrategy};

/// 4-byte magic prefix for `.ecar` archives.
pub const ECAR_MAGIC: [u8; 4] = *b"ECAR";
/// Current `.ecar` format version.
pub const ECAR_VERSION: u8 = 1;
/// Fixed header prefix size before the embedded filename codec (`magic + version + flags + codec_len`).
pub const ECAR_HEADER_PREFIX_LEN: usize = 10;

/// Record flag bit: file is executable (`0o755` on Unix).
pub const ECAR_FLAG_EXECUTABLE: u8 = 0x01;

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

/// Trains a compact filename codec suitable for embedding in an `.ecar` archive.
///
/// Uses EOS-delimited framing so each record only needs `enc_name_len` without
/// storing a separate uncompressed name length.
pub fn train_filename_codec<S: AsRef<str>>(
    names: &[S],
    order: usize,
    max_states: usize,
    strategy: CodeStrategy,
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
        for name in names {
            trainer.feed_bytes(name.as_ref().as_bytes());
        }
    }
    let model = trainer.build()?;

    let codec_cfg = CodecConfig {
        strategy,
        framing: Framing::EosDelimited,
        ..CodecConfig::default()
    };

    CompiledCodec::compile(&model, codec_cfg)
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

/// Encodes an `.ecar` header containing the embedded filename codec.
pub fn encode_archive_header(name_codec: &CompiledCodec) -> Vec<u8> {
    let codec_bytes = name_codec.to_bytes();
    let mut out = Vec::with_capacity(ECAR_HEADER_PREFIX_LEN + codec_bytes.len());
    out.extend_from_slice(&ECAR_MAGIC);
    out.push(ECAR_VERSION);
    out.push(0); // flags
    out.extend_from_slice(&(codec_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&codec_bytes);
    out
}

/// Encodes a single `.ecar` record (header + raw payload) using `name_codec`.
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

/// Encodes only the record header (`flags`, `enc_name_len`, `enc_name`, `data_len`),
/// useful for streaming writers that copy payload bytes separately.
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

/// Parses the `.ecar` header from `bytes`, returning `(ArchiveHeader, records_start_offset)`.
pub fn parse_archive_header(bytes: &[u8]) -> Result<(ArchiveHeader, usize), CodecError> {
    if bytes.len() < ECAR_HEADER_PREFIX_LEN {
        return Err(CodecError::UnexpectedEof);
    }
    if bytes[0..4] != ECAR_MAGIC {
        return Err(CodecError::InvalidFormat("Not an ECAR archive (bad magic)"));
    }
    let version = bytes[4];
    if version != ECAR_VERSION {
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

/// Parses a single record header at `offset` within `bytes`.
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

/// Parses all record headers in an in-memory `.ecar` buffer.
pub fn list_archive_entries(
    bytes: &[u8],
) -> Result<(ArchiveHeader, Vec<ArchiveRecordMeta>), CodecError> {
    let (header, mut offset) = parse_archive_header(bytes)?;
    let mut entries = Vec::new();
    while let Some(rec) = read_record_meta(&header.name_codec, bytes, offset)? {
        offset = rec.next_offset;
        entries.push(rec);
    }
    Ok((header, entries))
}

/// Packs an in-memory list of `(name, data, executable)` entries into a complete `.ecar` buffer.
pub fn pack_archive_entries(
    entries: &[(&str, &[u8], bool)],
    order: usize,
    max_states: usize,
    strategy: CodeStrategy,
) -> Result<Vec<u8>, CodecError> {
    let names: Vec<&str> = entries.iter().map(|(n, _, _)| *n).collect();
    let name_codec = train_filename_codec(&names, order, max_states, strategy)?;
    let mut out = encode_archive_header(&name_codec);
    for &(name, data, executable) in entries {
        let rec = encode_archive_record(&name_codec, name, data, executable)?;
        out.extend_from_slice(&rec);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn ecar_pack_and_list_roundtrip() {
        let entries: Vec<(&str, &[u8], bool)> = vec![
            ("codecs/archive-general.ecdc", b"ECDC-dummy-codec-payload", false),
            ("0", b"#!/bin/sh\nexec ecdc --codec codecs/archive-general.ecdc \"$@\"\n", true),
            ("articles/aa/AaA__1.sfx", b"#!../../0\ncompressed-bytes-1", true),
            ("articles/am/American_Samoa__6.sfx", b"#!../../0\ncompressed-bytes-2", true),
            ("articles/unicode/Caf\u{00e9}__42.sfx", b"", false),
        ];

        let archive =
            pack_archive_entries(&entries, 2, 128, CodeStrategy::CanonicalHuffman).unwrap();
        let (header, listed) = list_archive_entries(&archive).unwrap();
        assert_eq!(header.version, ECAR_VERSION);
        assert_eq!(listed.len(), entries.len());

        for (meta, &(exp_name, exp_data, exp_exec)) in listed.iter().zip(entries.iter()) {
            assert_eq!(meta.name, exp_name);
            assert_eq!(meta.is_executable(), exp_exec);
            assert_eq!(&archive[meta.data_offset..meta.data_offset + meta.data_len], exp_data);
        }
    }
}
