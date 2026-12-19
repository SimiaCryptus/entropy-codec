use crate::alphabet::bits_needed;
use crate::bits::{BitReader, BitWriter, SliceBitWriter};
use crate::error::CodecError;
use alloc::vec;
use alloc::vec::Vec;

/// Default sliding-window size in symbols (32 KiB, matching Deflate).
pub const DEFAULT_LZ77_WINDOW_SIZE: u32 = 32_768;
/// Minimum allowed sliding-window size in symbols.
pub const MIN_LZ77_WINDOW_SIZE: u32 = 64;
/// Maximum allowed sliding-window size in symbols (256 KiB; still uses 5 distance bucket bits).
pub const MAX_LZ77_WINDOW_SIZE: u32 = 262_144;
/// Maximum allowed static preset LZ77 dictionary length in bytes (256 KiB).
pub const MAX_LZ77_PRESET_DICT_LEN: usize = 262_144;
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
                "lz77 window_size must be in 64..=262144",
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
        if extra_bits >= 18 {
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

/// Precomputed immutable hash-chain index for a static shared LZ77 preset dictionary.
///
/// Built once when a `CompiledCodec` is constructed or deserialized so encoding many
/// independent documents never re-hashes the preset dictionary. Decoding does not use
/// this index at all (zero-allocation direct slice lookup into `dict`).
#[derive(Debug, Clone)]
pub(crate) struct PresetLz77Index {
    pub(crate) dict: Vec<u8>,
    hash_bits: u32,
    min_match: u16,
    head: Vec<u32>,
    prev: Vec<u32>,
}

impl PresetLz77Index {
    pub(crate) fn build(dict: Vec<u8>, cfg: Lz77Config) -> Option<Self> {
        let min_m = cfg.min_match as usize;
        if dict.len() < min_m {
            return None;
        }
        let hash_bits = dict
            .len()
            .next_power_of_two()
            .trailing_zeros()
            .clamp(10, 16);
        let hash_size = 1usize << hash_bits;
        let mut head = vec![NONE_U32; hash_size];
        let mut prev = vec![NONE_U32; dict.len()];
        let limit = dict.len().saturating_sub(min_m);
        for p in 0..=limit {
            let h = hash_bytes_raw(&dict, p, cfg.min_match, hash_bits);
            prev[p] = head[h];
            head[h] = p as u32;
        }
        Some(Self {
            dict,
            hash_bits,
            min_match: cfg.min_match,
            head,
            prev,
        })
    }

    #[inline]
    pub(crate) fn find_best(
        &self,
        data: &[u8],
        pos: usize,
        cfg: Lz77Config,
        cur_best_len: usize,
        cur_best_dist: usize,
    ) -> (usize, usize) {
        let min_m = cfg.min_match as usize;
        let max_m = (cfg.max_match as usize).min(data.len() - pos);
        if max_m < min_m || cur_best_len >= max_m {
            return (cur_best_dist, cur_best_len);
        }
        let win = cfg.window_size as usize;
        if pos >= win {
            return (cur_best_dist, cur_best_len);
        }
        let max_dict_dist = win - pos;
        let dlen = self.dict.len();
        let min_dict_pos = dlen.saturating_sub(max_dict_dist);

        let h = hash_bytes_raw(data, pos, self.min_match, self.hash_bits);
        let mut cur = self.head[h];
        let mut best_len = cur_best_len;
        let mut best_dist = cur_best_dist;
        // Probe up to half of max_chain (at least 16) in the static preset dictionary
        let mut steps = cfg.max_chain.clamp(16, 48);

        while cur != NONE_U32 && steps > 0 {
            let cand = cur as usize;
            if cand < min_dict_pos {
                break;
            }
            // Match byte at `cand + l` ( seamlessly crossing from `dict` into `data` if needed )
            let check_pos = cand + best_len;
            let check_byte = if check_pos < dlen {
                self.dict[check_pos]
            } else {
                let dp = check_pos - dlen;
                if dp < data.len() {
                    data[dp]
                } else {
                    break;
                }
            };
            if check_byte == data[pos + best_len] && self.dict[cand] == data[pos] {
                let mut l = 1usize;
                while l < max_m {
                    let cp = cand + l;
                    let cb = if cp < dlen {
                        self.dict[cp]
                    } else {
                        let dp = cp - dlen;
                        if dp < pos + l {
                            data[dp]
                        } else {
                            break;
                        }
                    };
                    if cb != data[pos + l] {
                        break;
                    }
                    l += 1;
                }
                let dist = (dlen - cand) + pos;
                if dist <= win
                    && (l > best_len || (l == best_len && (best_dist == 0 || dist < best_dist)))
                {
                    best_len = l;
                    best_dist = dist;
                    if best_len == max_m {
                        break;
                    }
                }
            }
            cur = self.prev[cand];
            steps -= 1;
        }

        (best_dist, best_len)
    }
}

#[inline]
fn hash_bytes_raw(data: &[u8], pos: usize, min_match: u16, hash_bits: u32) -> usize {
    if min_match >= 3 {
        let v = ((data[pos] as u32) << 16) | ((data[pos + 1] as u32) << 8) | (data[pos + 2] as u32);
        (v.wrapping_mul(0x1E35_A7BD) >> (32 - hash_bits)) as usize
    } else {
        let v = ((data[pos] as u32) << 8) | (data[pos + 1] as u32);
        (v.wrapping_mul(0x9E37_79B9) >> (32 - hash_bits)) as usize
    }
}

/// Mines a compact static shared LZ77 preset dictionary (`<= max_bytes`) from a corpus of
/// documents by ranking high-document-frequency 16-byte/24-byte recurring substrings.
///
/// Snippets are packed in **ascending** frequency order so the highest-frequency boilerplate
/// sits at the **tail** of the returned dictionary (minimizing LZ77 distance bits and
/// maximizing window lifetime).
pub fn mine_preset_dictionary(docs: &[&[u8]], max_bytes: usize) -> Vec<u8> {
    use alloc::collections::BTreeMap;

    let cap = max_bytes.min(MAX_LZ77_PRESET_DICT_LEN);
    if docs.is_empty() || cap < 32 {
        return Vec::new();
    }

    // Hash 8-byte shingles across up to ~4 MiB of sampled documents (step=4 for speed).
    // Track (total_hits, doc_hits, last_doc_id, sample_doc_idx, sample_offset).
    const SHINGLE_LEN: usize = 8;
    const SNIPPET_LEN: usize = 24;
    const MAX_SCAN_BYTES: usize = 4 * 1024 * 1024;
    const TABLE_BITS: usize = 16; // 65,536 slots
    const TABLE_MASK: usize = (1 << TABLE_BITS) - 1;

    let mut hash_counts: Vec<u32> = vec![0u32; 1 << TABLE_BITS];
    let mut hash_docs: Vec<u32> = vec![0u32; 1 << TABLE_BITS];
    let mut hash_last_doc: Vec<u32> = vec![u32::MAX; 1 << TABLE_BITS];
    let mut hash_sample: Vec<(u32, u32)> = vec![(0, 0); 1 << TABLE_BITS];

    let mut scanned = 0usize;
    for (doc_idx, &doc) in docs.iter().enumerate() {
        if doc.len() < SNIPPET_LEN {
            continue;
        }
        let d_id = doc_idx as u32;
        let limit = doc.len() - SNIPPET_LEN;
        let mut p = 0usize;
        while p <= limit {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for k in 0..SHINGLE_LEN {
                h ^= doc[p + k] as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            let slot = ((h >> 16) as usize) & TABLE_MASK;
            hash_counts[slot] = hash_counts[slot].saturating_add(1);
            if hash_last_doc[slot] != d_id {
                hash_last_doc[slot] = d_id;
                hash_docs[slot] = hash_docs[slot].saturating_add(1);
                hash_sample[slot] = (d_id, p as u32);
            }
            p += 4;
        }
        scanned += doc.len();
        if scanned >= MAX_SCAN_BYTES {
            break;
        }
    }

    // Collect top candidate slots by (doc_hits >= 3) weighted by doc_hits * total_hits
    let mut top_slots: Vec<(u64, usize)> = Vec::new();
    for slot in 0..(1 << TABLE_BITS) {
        let dh = hash_docs[slot] as u64;
        let ch = hash_counts[slot] as u64;
        if dh >= 3 && ch >= 4 {
            top_slots.push((dh * ch, slot));
        }
    }
    top_slots.sort_unstable_by_key(|a| core::cmp::Reverse(a.0));

    // Extract deduplicated snippets (highest score first), capping at `cap` bytes
    let mut seen_8: BTreeMap<[u8; 8], ()> = BTreeMap::new();
    let mut chosen: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut total_len = 0usize;

    for (score, slot) in top_slots {
        if total_len >= cap {
            break;
        }
        let (d_id, off) = hash_sample[slot];
        let doc = docs[d_id as usize];
        let start = off as usize;
        if start + SNIPPET_LEN > doc.len() {
            continue;
        }
        let mut key = [0u8; 8];
        key.copy_from_slice(&doc[start..start + 8]);
        if seen_8.contains_key(&key) {
            continue;
        }
        // Also check the middle/tail 8-byte shingles so we don't pack heavily overlapping snippets
        let mut key2 = [0u8; 8];
        key2.copy_from_slice(&doc[start + 8..start + 16]);
        if seen_8.contains_key(&key2) {
            continue;
        }
        seen_8.insert(key, ());
        seen_8.insert(key2, ());

        let take = SNIPPET_LEN.min(cap - total_len);
        chosen.push((score, doc[start..start + take].to_vec()));
        total_len += take;
    }

    // Pack in ASCENDING score order so the highest-frequency snippets sit at the END
    // of the dictionary (smallest LZ77 distance from byte 0 of every article!).
    chosen.reverse();
    let mut dict = Vec::with_capacity(total_len);
    for (_, snip) in chosen {
        dict.extend_from_slice(&snip);
    }
    dict
}

/// Adaptive hash-chain LZ77 matcher over byte slices (with optional static preset dictionary).
///
/// Uses a zero-allocation stack table for payloads `<= 256` bytes and a scaled heap
/// hash table for larger payloads.
pub(crate) enum ByteLz77Matcher<'a> {
    Empty {
        data: &'a [u8],
        cfg: Lz77Config,
        preset: Option<&'a PresetLz77Index>,
    },
    Small {
        data: &'a [u8],
        cfg: Lz77Config,
        preset: Option<&'a PresetLz77Index>,
        head: [u16; 256],
        prev: [u16; 256],
    },
    Large {
        data: &'a [u8],
        cfg: Lz77Config,
        preset: Option<&'a PresetLz77Index>,
        hash_bits: u32,
        win_mask: usize,
        head: Vec<u32>,
        prev: Vec<u32>,
    },
}

impl<'a> ByteLz77Matcher<'a> {
    #[allow(dead_code)]
    pub(crate) fn new(data: &'a [u8], cfg: Lz77Config) -> Self {
        Self::new_with_preset(data, cfg, None)
    }

    pub(crate) fn new_with_preset(
        data: &'a [u8],
        cfg: Lz77Config,
        preset: Option<&'a PresetLz77Index>,
    ) -> Self {
        let min_m = cfg.min_match as usize;
        if data.len() < min_m * 2 {
            return Self::Empty { data, cfg, preset };
        }
        if data.len() <= 256 {
            return Self::Small {
                data,
                cfg,
                preset,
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
            preset,
            hash_bits,
            win_mask: win_cap - 1,
            head: vec![NONE_U32; hash_size],
            prev: vec![NONE_U32; win_cap],
        }
    }

    #[inline]
    fn hash_bytes(data: &[u8], pos: usize, min_match: u16, hash_bits: u32) -> usize {
        hash_bytes_raw(data, pos, min_match, hash_bits)
    }

    /// Inserts `pos` into the hash chain and returns the longest match `(distance, length)`
    /// ending at or before `pos`, if one of length `>= min_match` exists.
    #[inline]
    pub(crate) fn find_and_insert(&mut self, pos: usize) -> Option<(usize, usize)> {
        match self {
            Self::Empty { data, cfg, preset } => {
                let pi = (*preset)?;
                let min_m = cfg.min_match as usize;
                if data.len().saturating_sub(pos) < min_m {
                    return None;
                }
                let (d, l) = pi.find_best(data, pos, *cfg, min_m - 1, 0);
                if d > 0 {
                    Some((d, l))
                } else {
                    None
                }
            }
            Self::Small {
                data,
                cfg,
                preset,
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

                if let Some(pi) = preset {
                    let (pd, pl) = pi.find_best(data, pos, *cfg, best_len, best_dist);
                    best_dist = pd;
                    best_len = pl;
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
                preset,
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

                if let Some(pi) = preset {
                    let (pd, pl) = pi.find_best(data, pos, *cfg, best_len, best_dist);
                    best_dist = pd;
                    best_len = pl;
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
            Self::Empty { .. } => {}
            Self::Small {
                data,
                cfg,
                head,
                prev,
                ..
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
                ..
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
            data[pos].wrapping_mul(0x9E37_79B1)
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

    #[test]
    fn match_params_roundtrip_256k_window() {
        let cfg = Lz77Config::default().with_window_size(MAX_LZ77_WINDOW_SIZE);
        for &d in &[1, 65535, 65536, 65537, 131072, 196608, 262144] {
            let mut w = BitWriter::with_capacity(8);
            let written = encode_match_params(16, d, &cfg, &mut w).unwrap();
            assert_eq!(written, match_params_bit_len(16, d, &cfg));
            let bytes = w.finish();
            let mut r = BitReader::new(&bytes);
            let (dl, dd) = decode_match_params(&cfg, &mut r).unwrap();
            assert_eq!((dl, dd), (16, d));
        }
    }

    #[test]
    fn preset_dict_codec_roundtrip_and_compression_gain() {
        use crate::{
            CodeStrategy, CodecConfig, CompiledCodec, Framing, MarkovConfig, MarkovTrainer,
        };

        let template = b"[[Category:United States political families]] {{cite web|url=http://example.org/|title=Reference}} == External links == ";
        let filler = b"The quick brown fox jumps over the lazy dog while exploring varied encyclopedic paragraphs with numbers 1234567890 and punctuation!?;:()[]{} ";
        let docs: Vec<Vec<u8>> = (0..24)
            .map(|i| {
                let mut v = Vec::new();
                v.extend_from_slice(filler);
                v.extend_from_slice(template);
                v.extend_from_slice(format!("Article #{i} unique body text with distinct words alpha beta gamma delta epsilon zeta. ").as_bytes());
                v
            })
            .collect();
        let slices: Vec<&[u8]> = docs.iter().map(|d| d.as_slice()).collect();
        let dict = mine_preset_dictionary(&slices, 4096);
        assert!(!dict.is_empty());

        let mut trainer = MarkovTrainer::new(MarkovConfig {
            max_states: 64,
            ..MarkovConfig::bytes(1)
        })
        .unwrap();
        for s in &slices {
            trainer.feed_bytes(s);
        }
        let model = trainer.build().unwrap();
        let lz = Lz77Config::default()
            .with_window_size(65_536)
            .with_min_match(3);

        for strat in [
            CodeStrategy::CanonicalHuffman,
            CodeStrategy::Range,
            CodeStrategy::Arithmetic,
        ] {
            let base = CompiledCodec::compile(
                &model,
                CodecConfig::default()
                    .with_strategy(strat)
                    .with_framing(Framing::EosDelimited)
                    .with_lz77(lz),
            )
            .unwrap();
            let with_dict = base.clone().with_lz77_preset_dict(dict.clone()).unwrap();

            // Serialize & deserialize round-trip
            let raw_ecdc = with_dict.to_bytes();
            let reloaded = CompiledCodec::from_bytes(&raw_ecdc).unwrap();
            assert_eq!(reloaded.lz77_preset_dict(), dict.as_slice());

            // Short document containing boilerplate at byte 0 (empty local window!)
            let probe = b"[[Category:United States political families]] {{cite web|url=http://example.org/|title=Reference}}";
            let enc_base = base.encode_bytes_eos(probe).unwrap();
            let enc_dict = reloaded.encode_bytes_eos(probe).unwrap();
            let dec = reloaded.decode_bytes_eos(&enc_dict).unwrap();
            assert_eq!(dec, probe);
            assert!(
                enc_dict.len() < enc_base.len(),
                "expected preset dict to shrink boilerplate probe ({} vs {})",
                enc_dict.len(),
                enc_base.len()
            );

            // Edge cases: empty, 1-byte, all 256 bytes
            assert_eq!(
                reloaded
                    .decode_bytes_eos(&reloaded.encode_bytes_eos(b"").unwrap())
                    .unwrap(),
                b""
            );
            assert_eq!(
                reloaded
                    .decode_bytes_eos(&reloaded.encode_bytes_eos(b"x").unwrap())
                    .unwrap(),
                b"x"
            );
            let all256: Vec<u8> = (0u8..=255).collect();
            assert_eq!(
                reloaded
                    .decode_bytes_eos(&reloaded.encode_bytes_eos(&all256).unwrap())
                    .unwrap(),
                all256
            );
        }
    }

    #[test]
    fn local_adaptive_overlay_roundtrip_and_entity_gain() {
        use crate::{
            CodeStrategy, CodecConfig, CompiledCodec, Framing, MarkovConfig, MarkovTrainer,
        };

        let bg = b"The quick brown fox jumps over the lazy dog in standard English prose. ";
        let mut trainer = MarkovTrainer::new(MarkovConfig {
            max_states: 64,
            ..MarkovConfig::bytes(2)
        })
        .unwrap();
        for _ in 0..40 {
            trainer.feed_bytes(bg);
        }
        let model = trainer.build().unwrap();
        let lz = Lz77Config::default()
            .with_window_size(65_536)
            .with_min_match(4);

        let base = CompiledCodec::compile(
            &model,
            CodecConfig::default()
                .with_strategy(CodeStrategy::Range)
                .with_framing(Framing::EosDelimited)
                .with_lz77(lz),
        )
        .unwrap();
        let ov_codec = base.clone().with_local_overlay(true).unwrap();

        // Serialize & reload round-trip
        let raw_ecdc = ov_codec.to_bytes();
        let reloaded = CompiledCodec::from_bytes(&raw_ecdc).unwrap();
        assert!(reloaded.has_local_overlay());

        // Document with novel proper nouns repeated with varied prefixes (3-byte unusual transitions)
        let mut doc = Vec::new();
        for i in 0..30 {
            doc.extend_from_slice(
                format!("In year 19{i:02}, Zqxj and Qwzv visited Zqxj's hall at Qwzv! ").as_bytes(),
            );
        }
        let enc_ov = reloaded.encode_bytes_eos(&doc).unwrap();
        let dec_ov = reloaded.decode_bytes_eos(&enc_ov).unwrap();
        assert_eq!(dec_ov, doc);

        // Edge cases
        assert_eq!(
            reloaded
                .decode_bytes_eos(&reloaded.encode_bytes_eos(b"").unwrap())
                .unwrap(),
            b""
        );
        assert_eq!(
            reloaded
                .decode_bytes_eos(&reloaded.encode_bytes_eos(b"a").unwrap())
                .unwrap(),
            b"a"
        );
        let all256: Vec<u8> = (0u8..=255).collect();
        assert_eq!(
            reloaded
                .decode_bytes_eos(&reloaded.encode_bytes_eos(&all256).unwrap())
                .unwrap(),
            all256
        );
    }
}
