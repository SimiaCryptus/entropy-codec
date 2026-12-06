use alloc::vec;
use alloc::vec::Vec;
use crate::alphabet::bits_needed;
use crate::bits::{BitReader, BitWriter, SliceBitWriter};
use crate::error::CodecError;

/// Default sliding-window size in symbols (32 KiB, matching Deflate).
pub const DEFAULT_LZ77_WINDOW_SIZE: u32 = 32_768;
/// Minimum allowed sliding-window size in symbols.
pub const MIN_LZ77_WINDOW_SIZE: u32 = 64;
/// Maximum allowed sliding-window size in symbols.
pub const MAX_LZ77_WINDOW_SIZE: u32 = 65_536;
/// Default minimum match length in symbols.
pub const DEFAULT_LZ77_MIN_MATCH: u16 = 4;
/// Default maximum match length in symbols (matching Deflate's 258).
pub const DEFAULT_LZ77_MAX_MATCH: u16 = 258;
/// Default maximum hash-chain probe depth per position.
pub const DEFAULT_LZ77_MAX_CHAIN: u16 = 32;
/// Maximum supported match length in symbols.
pub const MAX_LZ77_MATCH_LIMIT: u16 = 4096;

/// Configuration for integrated LZ77 / sliding-window backreference compression.
///
/// When enabled on a `CodecConfig`, `CompiledCodec` adds a `CodeLeaf::Match` token
/// to every Markov state and runs a cost-aware hash-chain sliding-window matcher
/// ahead of the entropy coder. Repeated substrings are emitted as `(Match, length, distance)`
/// directly into the sub-byte bitstream while literals continue to benefit from the
/// trained Markov / neural entropy model.
///
/// Note: LZ77 backreferences depend on prior occurrences in the stream, so enabling LZ77
/// disables lexicographical sort-preservation (`is_sort_preserving() == false`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lz77Config {
    /// Sliding window size in symbols (`64..=65536`, default `32768`).
    pub window_size: u32,
    /// Minimum match length in symbols (`2..=16`, default `4`).
    pub min_match: u16,
    /// Maximum match length in symbols (`min_match..=4096`, default `258`).
    pub max_match: u16,
    /// Maximum hash-chain steps per position (`1..=512`, default `32`).
    pub max_chain: u16,
    /// Enable lazy matching (check `pos + 1` for a better match before committing at `pos`).
    pub lazy_match: bool,
}

impl Default for Lz77Config {
    fn default() -> Self {
        Self {
            window_size: DEFAULT_LZ77_WINDOW_SIZE,
            min_match: DEFAULT_LZ77_MIN_MATCH,
            max_match: DEFAULT_LZ77_MAX_MATCH,
            max_chain: DEFAULT_LZ77_MAX_CHAIN,
            lazy_match: true,
        }
    }
}

impl Lz77Config {
    /// Fast preset with smaller hash-chain depth and greedy matching for high throughput.
    pub fn fast() -> Self {
        Self {
            window_size: 16_384,
            min_match: 4,
            max_match: 258,
            max_chain: 8,
            lazy_match: false,
        }
    }

    /// Compact window preset suitable for small/medium payloads or constrained memory.
    pub fn small_window(window_size: u32) -> Self {
        Self {
            window_size: window_size.clamp(MIN_LZ77_WINDOW_SIZE, MAX_LZ77_WINDOW_SIZE),
            ..Self::default()
        }
    }

    pub fn with_window_size(mut self, window_size: u32) -> Self {
        self.window_size = window_size;
        self
    }

    pub fn with_min_match(mut self, min_match: u16) -> Self {
        self.min_match = min_match;
        self
    }

    pub fn with_max_match(mut self, max_match: u16) -> Self {
        self.max_match = max_match;
        self
    }

    pub fn with_max_chain(mut self, max_chain: u16) -> Self {
        self.max_chain = max_chain;
        self
    }

    pub fn with_lazy_match(mut self, lazy_match: bool) -> Self {
        self.lazy_match = lazy_match;
        self
    }

    pub fn validate(&self) -> Result<(), CodecError> {
        if self.window_size < MIN_LZ77_WINDOW_SIZE || self.window_size > MAX_LZ77_WINDOW_SIZE {
            return Err(CodecError::InvalidConfig(
                "lz77 window_size must be in 64..=65536",
            ));
        }
        if self.min_match < 2 || self.min_match > 16 {
            return Err(CodecError::InvalidConfig(
                "lz77 min_match must be in 2..=16",
            ));
        }
        if self.max_match < self.min_match || self.max_match > MAX_LZ77_MATCH_LIMIT {
            return Err(CodecError::InvalidConfig(
                "lz77 max_match must be in min_match..=4096",
            ));
        }
        if self.max_chain == 0 || self.max_chain > 512 {
            return Err(CodecError::InvalidConfig(
                "lz77 max_chain must be in 1..=512",
            ));
        }
        Ok(())
    }

    /// Number of bits needed to encode the log2-distance bucket index for `window_size`.
    #[inline]
    pub(crate) fn distance_bucket_bits(&self) -> u8 {
        let max_d = self.window_size.saturating_sub(1);
        let num_buckets = if max_d == 0 {
            1u64
        } else {
            (32 - max_d.leading_zeros()) as u64 + 1
        };
        bits_needed(num_buckets).max(1)
    }
}

/// Bit-level sink used to emit LZ77 match length and distance codes across all backends.
pub(crate) trait LzBitSink {
    fn write_lz_bits(&mut self, bits: u32, len: u8) -> Result<(), CodecError>;
}

/// Bit-level source used to decode LZ77 match length and distance codes across all backends.
pub(crate) trait LzBitSource {
    fn read_lz_bits(&mut self, len: u8) -> Result<u32, CodecError>;
}

impl LzBitSink for BitWriter {
    #[inline]
    fn write_lz_bits(&mut self, bits: u32, len: u8) -> Result<(), CodecError> {
        self.write_bits(bits, len);
        Ok(())
    }
}

impl<'a> LzBitSink for SliceBitWriter<'a> {
    #[inline]
    fn write_lz_bits(&mut self, bits: u32, len: u8) -> Result<(), CodecError> {
        self.write_bits(bits, len)
    }
}

impl<'a> LzBitSource for BitReader<'a> {
    #[inline]
    fn read_lz_bits(&mut self, len: u8) -> Result<u32, CodecError> {
        self.read_bits(len)
    }
}

/// Exact bit length to encode `(length, distance)` parameters (excluding the `CodeLeaf::Match` token).
#[inline]
pub(crate) fn match_params_bit_len(length: usize, distance: usize, cfg: &Lz77Config) -> usize {
    let delta = (length - cfg.min_match as usize) as u32;
    let len_bits: usize = if delta < 4 {
        3
    } else if delta < 12 {
        5
    } else if delta < 28 {
        7
    } else if delta < 60 {
        9
    } else if delta < 316 {
        13
    } else {
        17
    };

    let d = (distance - 1) as u32;
    let bucket_bits = cfg.distance_bucket_bits() as usize;
    let extra_bits = if d < 2 {
        0
    } else {
        (31 - d.leading_zeros()) as usize
    };
    len_bits + bucket_bits + extra_bits
}

/// Writes prefix-free `(length, distance)` parameters into `sink` and returns total bits written.
#[inline]
pub(crate) fn encode_match_params<S: LzBitSink>(
    length: usize,
    distance: usize,
    cfg: &Lz77Config,
    sink: &mut S,
) -> Result<usize, CodecError> {
    let delta = (length - cfg.min_match as usize) as u32;
    let len_bits: usize = if delta < 4 {
        // 0 + 2 bits
        sink.write_lz_bits(0, 1)?;
        sink.write_lz_bits(delta, 2)?;
        3
    } else if delta < 12 {
        // 1, 0 + 3 bits
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(0, 1)?;
        sink.write_lz_bits(delta - 4, 3)?;
        5
    } else if delta < 28 {
        // 1, 1, 0 + 4 bits
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(0, 1)?;
        sink.write_lz_bits(delta - 12, 4)?;
        7
    } else if delta < 60 {
        // 1, 1, 1, 0 + 5 bits
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(0, 1)?;
        sink.write_lz_bits(delta - 28, 5)?;
        9
    } else if delta < 316 {
        // 1, 1, 1, 1, 0 + 8 bits
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(0, 1)?;
        sink.write_lz_bits(delta - 60, 8)?;
        13
    } else {
        // 1, 1, 1, 1, 1 + 12 bits
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(1, 1)?;
        sink.write_lz_bits(delta - 316, 12)?;
        17
    };

    let d = (distance - 1) as u32;
    let bucket_bits = cfg.distance_bucket_bits();
    let (bucket, extra_bits, extra_val) = if d < 2 {
        (d, 0u8, 0u32)
    } else {
        let eb = (31 - d.leading_zeros()) as u8;
        let b = (eb + 1) as u32;
        let ev = d - (1u32 << eb);
        (b, eb, ev)
    };
    sink.write_lz_bits(bucket, bucket_bits)?;
    if extra_bits > 0 {
        sink.write_lz_bits(extra_val, extra_bits)?;
    }
    Ok(len_bits + bucket_bits as usize + extra_bits as usize)
}

/// Reads prefix-free `(length, distance)` parameters from `src` and validates against `cfg`.
#[inline]
pub(crate) fn decode_match_params<S: LzBitSource>(
    cfg: &Lz77Config,
    src: &mut S,
) -> Result<(usize, usize), CodecError> {
    let delta: u32 = if src.read_lz_bits(1)? == 0 {
        src.read_lz_bits(2)?
    } else if src.read_lz_bits(1)? == 0 {
        4 + src.read_lz_bits(3)?
    } else if src.read_lz_bits(1)? == 0 {
        12 + src.read_lz_bits(4)?
    } else if src.read_lz_bits(1)? == 0 {
        28 + src.read_lz_bits(5)?
    } else if src.read_lz_bits(1)? == 0 {
        60 + src.read_lz_bits(8)?
    } else {
        316 + src.read_lz_bits(12)?
    };
    let length = cfg.min_match as usize + delta as usize;
    if length > cfg.max_match as usize {
        return Err(CodecError::InvalidCodeword);
    }

    let bucket_bits = cfg.distance_bucket_bits();
    let bucket = src.read_lz_bits(bucket_bits)?;
    let d: u32 = if bucket < 2 {
        bucket
    } else {
        let extra_bits = (bucket - 1) as u8;
        if extra_bits >= 16 {
            return Err(CodecError::InvalidCodeword);
        }
        let extra = src.read_lz_bits(extra_bits)?;
        (1u32 << extra_bits) | extra
    };
    let distance = (d as usize) + 1;
    if distance == 0 || distance > cfg.window_size as usize {
        return Err(CodecError::InvalidCodeword);
    }
    Ok((length, distance))
}

const NONE_U32: u32 = u32::MAX;
const NONE_U16: u16 = u16::MAX;

/// Adaptive hash-chain LZ77 matcher over byte slices.
///
/// Uses a zero-allocation stack table for payloads `<= 256` bytes and a scaled heap
/// hash table for larger payloads.
pub(crate) enum ByteLz77Matcher<'a> {
    Empty,
    Small {
        data: &'a [u8],
        cfg: Lz77Config,
        head: [u16; 256],
        prev: [u16; 256],
    },
    Large {
        data: &'a [u8],
        cfg: Lz77Config,
        hash_bits: u32,
        win_mask: usize,
        head: Vec<u32>,
        prev: Vec<u32>,
    },
}

impl<'a> ByteLz77Matcher<'a> {
    pub(crate) fn new(data: &'a [u8], cfg: Lz77Config) -> Self {
        let min_m = cfg.min_match as usize;
        if data.len() < min_m * 2 {
            return Self::Empty;
        }
        if data.len() <= 256 {
            return Self::Small {
                data,
                cfg,
                head: [NONE_U16; 256],
                prev: [NONE_U16; 256],
            };
        }
        let hash_bits = data.len().next_power_of_two().trailing_zeros().clamp(8, 15);
        let hash_size = 1usize << hash_bits;
        let win_cap = (cfg.window_size as usize)
            .min(data.len())
            .next_power_of_two();
        Self::Large {
            data,
            cfg,
            hash_bits,
            win_mask: win_cap - 1,
            head: vec![NONE_U32; hash_size],
            prev: vec![NONE_U32; win_cap],
        }
    }

    #[inline]
    fn hash_bytes(data: &[u8], pos: usize, min_match: u16, hash_bits: u32) -> usize {
        if min_match >= 3 {
            let v = ((data[pos] as u32) << 16)
                | ((data[pos + 1] as u32) << 8)
                | (data[pos + 2] as u32);
            (v.wrapping_mul(0x1E35_A7BD) >> (32 - hash_bits)) as usize
        } else {
            let v = ((data[pos] as u32) << 8) | (data[pos + 1] as u32);
            (v.wrapping_mul(0x9E37_79B9) >> (32 - hash_bits)) as usize
        }
    }

    /// Inserts `pos` into the hash chain and returns the longest match `(distance, length)`
    /// ending at or before `pos`, if one of length `>= min_match` exists.
    #[inline]
    pub(crate) fn find_and_insert(&mut self, pos: usize) -> Option<(usize, usize)> {
        match self {
            Self::Empty => None,
            Self::Small {
                data,
                cfg,
                head,
                prev,
            } => {
                let min_m = cfg.min_match as usize;
                let max_m = (cfg.max_match as usize).min(data.len() - pos);
                if max_m < min_m {
                    return None;
                }
                let h = Self::hash_bytes(data, pos, cfg.min_match, 8);
                let mut cur = head[h];
                prev[pos] = cur;
                head[h] = pos as u16;

                let min_pos = pos.saturating_sub(cfg.window_size as usize);
                let mut best_len = min_m - 1;
                let mut best_dist = 0usize;
                let mut steps = cfg.max_chain;

                while cur != NONE_U16 && steps > 0 {
                    let cand = cur as usize;
                    if cand < min_pos {
                        break;
                    }
                    // Quick check: last byte of best_len + first byte
                    if data[cand + best_len] == data[pos + best_len] && data[cand] == data[pos] {
                        let mut l = 1usize;
                        while l < max_m && data[cand + l] == data[pos + l] {
                            l += 1;
                        }
                        if l > best_len {
                            best_len = l;
                            best_dist = pos - cand;
                            if best_len == max_m {
                                break;
                            }
                        }
                    }
                    cur = prev[cand];
                    steps -= 1;
                }

                if best_dist > 0 {
                    Some((best_dist, best_len))
                } else {
                    None
                }
            }
            Self::Large {
                data,
                cfg,
                hash_bits,
                win_mask,
                head,
                prev,
            } => {
                let min_m = cfg.min_match as usize;
                let max_m = (cfg.max_match as usize).min(data.len() - pos);
                if max_m < min_m {
                    return None;
                }
                let h = Self::hash_bytes(data, pos, cfg.min_match, *hash_bits);
                let mut cur = head[h];
                prev[pos & *win_mask] = cur;
                head[h] = pos as u32;

                let min_pos = pos.saturating_sub(cfg.window_size as usize);
                let mut best_len = min_m - 1;
                let mut best_dist = 0usize;
                let mut steps = cfg.max_chain;

                while cur != NONE_U32 && steps > 0 {
                    let cand = cur as usize;
                    if cand < min_pos {
                        break;
                    }
                    if data[cand + best_len] == data[pos + best_len] && data[cand] == data[pos] {
                        let mut l = 1usize;
                        while l < max_m && data[cand + l] == data[pos + l] {
                            l += 1;
                        }
                        if l > best_len {
                            best_len = l;
                            best_dist = pos - cand;
                            if best_len == max_m {
                                break;
                            }
                        }
                    }
                    let next = prev[cand & *win_mask];
                    if next >= cur {
                        break;
                    }
                    cur = next;
                    steps -= 1;
                }

                if best_dist > 0 {
                    Some((best_dist, best_len))
                } else {
                    None
                }
            }
        }
    }

    /// Inserts positions `start..end` into the hash table without searching (for skipped match bytes).
    #[inline]
    pub(crate) fn insert_range(&mut self, start: usize, end: usize) {
        match self {
            Self::Empty => {}
            Self::Small {
                data,
                cfg,
                head,
                prev,
            } => {
                let limit = data.len().saturating_sub(cfg.min_match as usize);
                let stop = end.min(limit + 1);
                for p in start..stop {
                    let h = Self::hash_bytes(data, p, cfg.min_match, 8);
                    prev[p] = head[h];
                    head[h] = p as u16;
                }
            }
            Self::Large {
                data,
                cfg,
                hash_bits,
                win_mask,
                head,
                prev,
            } => {
                // Skip full chain insertion for very long matches to avoid O(N^2) on RLE runs.
                if end.saturating_sub(start) > 64 {
                    return;
                }
                let limit = data.len().saturating_sub(cfg.min_match as usize);
                let stop = end.min(limit + 1);
                for p in start..stop {
                    let h = Self::hash_bytes(data, p, cfg.min_match, *hash_bits);
                    prev[p & *win_mask] = head[h];
                    head[h] = p as u32;
                }
            }
        }
    }
}

/// Adaptive hash-chain LZ77 matcher over generic `u32` symbol slices (UTF-8, BPE tokens, Words).
pub(crate) struct SymLz77Matcher<'a> {
    data: &'a [u32],
    cfg: Lz77Config,
    hash_bits: u32,
    win_mask: usize,
    head: Vec<u32>,
    prev: Vec<u32>,
}

impl<'a> SymLz77Matcher<'a> {
    pub(crate) fn new(data: &'a [u32], cfg: Lz77Config) -> Self {
        let min_m = cfg.min_match as usize;
        if data.len() < min_m * 2 {
            return Self {
                data,
                cfg,
                hash_bits: 0,
                win_mask: 0,
                head: Vec::new(),
                prev: Vec::new(),
            };
        }
        let hash_bits = data.len().next_power_of_two().trailing_zeros().clamp(7, 15);
        let hash_size = 1usize << hash_bits;
        let win_cap = (cfg.window_size as usize)
            .min(data.len())
            .next_power_of_two();
        Self {
            data,
            cfg,
            hash_bits,
            win_mask: win_cap - 1,
            head: vec![NONE_U32; hash_size],
            prev: vec![NONE_U32; win_cap],
        }
    }

    #[inline]
    fn hash_syms(data: &[u32], pos: usize, min_match: u16, hash_bits: u32) -> usize {
        let v = if min_match >= 3 {
            data[pos]
                .wrapping_mul(0x9E37_79B1)
                ^ data[pos + 1].wrapping_mul(0x85EB_CA77)
                ^ data[pos + 2].wrapping_mul(0xC2B2_AE3D)
        } else {
            data[pos].wrapping_mul(0x9E37_79B1) ^ data[pos + 1].wrapping_mul(0x85EB_CA77)
        };
        (v.wrapping_mul(0x27D4_EB2F) >> (32 - hash_bits)) as usize
    }

    #[inline]
    pub(crate) fn find_and_insert(&mut self, pos: usize) -> Option<(usize, usize)> {
        if self.head.is_empty() {
            return None;
        }
        let min_m = self.cfg.min_match as usize;
        let max_m = (self.cfg.max_match as usize).min(self.data.len() - pos);
        if max_m < min_m {
            return None;
        }
        let h = Self::hash_syms(self.data, pos, self.cfg.min_match, self.hash_bits);
        let mut cur = self.head[h];
        self.prev[pos & self.win_mask] = cur;
        self.head[h] = pos as u32;

        let min_pos = pos.saturating_sub(self.cfg.window_size as usize);
        let mut best_len = min_m - 1;
        let mut best_dist = 0usize;
        let mut steps = self.cfg.max_chain;

        while cur != NONE_U32 && steps > 0 {
            let cand = cur as usize;
            if cand < min_pos {
                break;
            }
            if self.data[cand + best_len] == self.data[pos + best_len]
                && self.data[cand] == self.data[pos]
            {
                let mut l = 1usize;
                while l < max_m && self.data[cand + l] == self.data[pos + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_dist = pos - cand;
                    if best_len == max_m {
                        break;
                    }
                }
            }
            let next = self.prev[cand & self.win_mask];
            if next >= cur {
                break;
            }
            cur = next;
            steps -= 1;
        }

        if best_dist > 0 {
            Some((best_dist, best_len))
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn insert_range(&mut self, start: usize, end: usize) {
        if self.head.is_empty() || end.saturating_sub(start) > 64 {
            return;
        }
        let limit = self.data.len().saturating_sub(self.cfg.min_match as usize);
        let stop = end.min(limit + 1);
        for p in start..stop {
            let h = Self::hash_syms(self.data, p, self.cfg.min_match, self.hash_bits);
            self.prev[p & self.win_mask] = self.head[h];
            self.head[h] = p as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_params_roundtrip_all_ranges() {
        let cfg = Lz77Config::default();
        let test_lens = [4, 5, 7, 8, 15, 16, 31, 32, 63, 64, 128, 258];
        let test_dists = [1, 2, 3, 4, 7, 8, 15, 16, 100, 1024, 4096, 16384, 32768];
        for &l in &test_lens {
            for &d in &test_dists {
                let mut w = BitWriter::with_capacity(8);
                let written = encode_match_params(l, d, &cfg, &mut w).unwrap();
                assert_eq!(written, match_params_bit_len(l, d, &cfg));
                let bytes = w.finish();
                let mut r = BitReader::new(&bytes);
                let (dl, dd) = decode_match_params(&cfg, &mut r).unwrap();
                assert_eq!((dl, dd), (l, d));
            }
        }
    }

    #[test]
    fn byte_matcher_finds_exact_and_rle_matches() {
        let cfg = Lz77Config::default().with_min_match(4);
        let data = b"abcdefgh_abcdefgh_aaaaaaaaaa";
        let mut m = ByteLz77Matcher::new(data, cfg);
        for i in 0..9 {
            let _ = m.find_and_insert(i);
        }
        let found = m.find_and_insert(9);
        // "abcdefgh_a" (10 bytes) matches at distance 9
        assert_eq!(found, Some((9, 10)));
    }
}
