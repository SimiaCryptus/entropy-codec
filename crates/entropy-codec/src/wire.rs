use alloc::string::String;
use alloc::vec::Vec;
use crate::error::CodecError;

/// 64-character URL-safe, strictly ASCII-ascending alphabet for sort-preserving Base64.
///
/// Codepoint order:
/// - `'-'` (ASCII 45): value `0`
/// - `'0'..='9'` (ASCII 48..=57): values `1..=10`
/// - `'A'..='Z'` (ASCII 65..=90): values `11..=36`
/// - `'_'` (ASCII 95): value `37`
/// - `'a'..='z'` (ASCII 97..=122): values `38..=63`
///
/// Because every symbol is in strictly increasing ASCII order and the encoding is **unpadded**
/// (no `'='` suffix), big-endian 6-bit grouping is a strict order-isomorphism over all byte
/// slices of arbitrary length:
///
/// `a < b  <=>  encode_sorted_base64(a) < encode_sorted_base64(b)`
pub const SORTED_BASE64_ALPHABET: &[u8; 64] =
    b"-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz";

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

const SORTED_BASE64_DECODE: [u8; 256] = {
    let mut table = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 64 {
        table[SORTED_BASE64_ALPHABET[i] as usize] = i as u8;
        i += 1;
    }
    table
};

/// Wire representation for encoded bitstreams (CLI, API, and storage).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    /// Raw binary bytes (100% density, default).
    Binary,
    /// Lowercase hexadecimal (`0-9a-f`, 2x expansion, strictly sort-preserving).
    Hex,
    /// Unpadded sort-preserving Base64 (`-0-9A-Z_a-z`, 4/3x expansion, strictly sort-preserving).
    SortedBase64,
}

impl Default for OutputFormat {
    fn default() -> Self {
        OutputFormat::Binary
    }
}

impl OutputFormat {
    /// Parses a case-insensitive format name (`binary`, `hex`, `sorted-base64` / `sbase64` / `s64`).
    pub fn parse(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("binary")
            || s.eq_ignore_ascii_case("bin")
            || s.eq_ignore_ascii_case("raw")
        {
            Some(OutputFormat::Binary)
        } else if s.eq_ignore_ascii_case("hex") || s.eq_ignore_ascii_case("hexadecimal") {
            Some(OutputFormat::Hex)
        } else if s.eq_ignore_ascii_case("sorted-base64")
            || s.eq_ignore_ascii_case("sorted_base64")
            || s.eq_ignore_ascii_case("sorted-base-64")
            || s.eq_ignore_ascii_case("sbase64")
            || s.eq_ignore_ascii_case("s64")
        {
            Some(OutputFormat::SortedBase64)
        } else {
            None
        }
    }

    #[inline]
    pub fn as_str(&self) -> &'static str {
        match self {
            OutputFormat::Binary => "binary",
            OutputFormat::Hex => "hex",
            OutputFormat::SortedBase64 => "sorted-base64",
        }
    }

    /// Encodes raw bytes into the wire representation.
    pub fn encode(&self, data: &[u8]) -> Vec<u8> {
        match self {
            OutputFormat::Binary => data.to_vec(),
            OutputFormat::Hex => encode_hex(data).into_bytes(),
            OutputFormat::SortedBase64 => encode_sorted_base64(data).into_bytes(),
        }
    }

    /// Decodes wire-formatted bytes back into raw binary bytes.
    ///
    /// Text formats (`Hex`, `SortedBase64`) ignore ASCII whitespace so trailing newlines or
    /// line-wrapped CLI outputs decode cleanly.
    pub fn decode(&self, data: &[u8]) -> Result<Vec<u8>, CodecError> {
        match self {
            OutputFormat::Binary => Ok(data.to_vec()),
            OutputFormat::Hex => decode_hex(data),
            OutputFormat::SortedBase64 => decode_sorted_base64(data),
        }
    }
}

/// Encodes `data` as lowercase hexadecimal (`0-9a-f`), preserving lexicographical byte order.
pub fn encode_hex(data: &[u8]) -> String {
    let mut out = Vec::with_capacity(data.len() * 2);
    for &b in data {
        out.push(HEX_LOWER[(b >> 4) as usize]);
        out.push(HEX_LOWER[(b & 0x0F) as usize]);
    }
    // Safety: HEX_LOWER contains only ASCII bytes.
    unsafe { String::from_utf8_unchecked(out) }
}

/// Decodes hexadecimal bytes (case-insensitive, ignoring ASCII whitespace).
pub fn decode_hex(input: &[u8]) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::with_capacity(input.len() / 2);
    let mut hi: Option<u8> = None;
    for &b in input {
        if b.is_ascii_whitespace() {
            continue;
        }
        let nibble = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return Err(CodecError::InvalidFormat("invalid hex character")),
        };
        if let Some(h) = hi.take() {
            out.push((h << 4) | nibble);
        } else {
            hi = Some(nibble);
        }
    }
    if hi.is_some() {
        return Err(CodecError::InvalidFormat("odd number of hex digits"));
    }
    Ok(out)
}

/// Encodes `data` into unpadded **Sorted-Base64** (`-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz`).
///
/// Strictly preserves unsigned lexicographical byte order across arbitrary-length byte slices:
/// for all `a, b: &[u8]`, `a.cmp(b) == encode_sorted_base64(a).cmp(&encode_sorted_base64(b))`.
pub fn encode_sorted_base64(data: &[u8]) -> String {
    let out_len = (data.len() * 4 + 2) / 3;
    let mut out = Vec::with_capacity(out_len);

    let mut chunks = data.chunks_exact(3);
    for chunk in &mut chunks {
        let b0 = chunk[0];
        let b1 = chunk[1];
        let b2 = chunk[2];
        out.push(SORTED_BASE64_ALPHABET[(b0 >> 2) as usize]);
        out.push(SORTED_BASE64_ALPHABET[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize]);
        out.push(SORTED_BASE64_ALPHABET[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize]);
        out.push(SORTED_BASE64_ALPHABET[(b2 & 0x3F) as usize]);
    }

    let rem = chunks.remainder();
    match rem.len() {
        1 => {
            let b0 = rem[0];
            out.push(SORTED_BASE64_ALPHABET[(b0 >> 2) as usize]);
            out.push(SORTED_BASE64_ALPHABET[((b0 & 0x03) << 4) as usize]);
        }
        2 => {
            let b0 = rem[0];
            let b1 = rem[1];
            out.push(SORTED_BASE64_ALPHABET[(b0 >> 2) as usize]);
            out.push(SORTED_BASE64_ALPHABET[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize]);
            out.push(SORTED_BASE64_ALPHABET[((b1 & 0x0F) << 2) as usize]);
        }
        _ => {}
    }

    // Safety: SORTED_BASE64_ALPHABET contains only ASCII bytes.
    unsafe { String::from_utf8_unchecked(out) }
}

/// Decodes unpadded **Sorted-Base64** bytes back into raw binary bytes (ignoring ASCII whitespace).
pub fn decode_sorted_base64(input: &[u8]) -> Result<Vec<u8>, CodecError> {
    let mut vals = Vec::with_capacity(input.len());
    for &b in input {
        if b.is_ascii_whitespace() {
            continue;
        }
        let v = SORTED_BASE64_DECODE[b as usize];
        if v == 0xFF {
            return Err(CodecError::InvalidFormat("invalid sorted-base64 character"));
        }
        vals.push(v);
    }

    let rem_len = vals.len() % 4;
    if rem_len == 1 {
        return Err(CodecError::InvalidFormat(
            "invalid sorted-base64 length (len % 4 == 1)",
        ));
    }

    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let mut chunks = vals.chunks_exact(4);
    for c in &mut chunks {
        out.push((c[0] << 2) | (c[1] >> 4));
        out.push((c[1] << 4) | (c[2] >> 2));
        out.push((c[2] << 6) | c[3]);
    }

    let rem = chunks.remainder();
    match rem.len() {
        2 => {
            if (rem[1] & 0x0F) != 0 {
                return Err(CodecError::InvalidFormat(
                    "non-zero trailing bits in sorted-base64",
                ));
            }
            out.push((rem[0] << 2) | (rem[1] >> 4));
        }
        3 => {
            if (rem[2] & 0x03) != 0 {
                return Err(CodecError::InvalidFormat(
                    "non-zero trailing bits in sorted-base64",
                ));
            }
            out.push((rem[0] << 2) | (rem[1] >> 4));
            out.push((rem[1] << 4) | (rem[2] >> 2));
        }
        _ => {}
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn sorted_base64_alphabet_is_strictly_ascending_ascii() {
        for i in 1..64 {
            assert!(
                SORTED_BASE64_ALPHABET[i - 1] < SORTED_BASE64_ALPHABET[i],
                "alphabet not strictly ascending at index {}",
                i
            );
        }
    }

    #[test]
    fn hex_and_sorted_base64_roundtrip_all_lengths() {
        for len in 0..=64usize {
            let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();

            let h = encode_hex(&data);
            assert_eq!(decode_hex(h.as_bytes()).unwrap(), data);
            assert_eq!(decode_hex(alloc::format!(" {}\n\t", h).as_bytes()).unwrap(), data);

            let s = encode_sorted_base64(&data);
            assert_eq!(decode_sorted_base64(s.as_bytes()).unwrap(), data);
            assert_eq!(
                decode_sorted_base64(alloc::format!("  {}\r\n", s).as_bytes()).unwrap(),
                data
            );
        }
    }

    #[test]
    fn sorted_base64_strictly_preserves_lexicographical_order() {
        let mut samples: Vec<Vec<u8>> = vec![
            vec![],
            vec![0x00],
            vec![0x00, 0x00],
            vec![0x00, 0x00, 0x00],
            vec![0x00, 0x00, 0x01],
            vec![0x00, 0x01],
            vec![0x00, 0x0F],
            vec![0x00, 0x10],
            vec![0x00, 0x3F],
            vec![0x00, 0x40],
            vec![0x00, 0xFF],
            vec![0x01],
            vec![0x01, 0x00],
            vec![0x01, 0x00, 0x00],
            vec![0x03],
            vec![0x03, 0xFF],
            vec![0x04],
            vec![0x7F],
            vec![0x7F, 0xFF],
            vec![0x80],
            vec![0x80, 0x00],
            vec![0xFE],
            vec![0xFF],
            vec![0xFF, 0x00],
            vec![0xFF, 0xFF],
            vec![0xFF, 0xFF, 0x00],
            vec![0xFF, 0xFF, 0xFF],
        ];
        // Add all single-byte values and deterministic pseudo-random variable-length blobs
        for b in 0..=255u8 {
            samples.push(vec![b]);
        }
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..200 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            let len = ((x >> 56) as usize) % 9;
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                v.push((x >> 56) as u8);
            }
            samples.push(v);
        }
        samples.sort();
        samples.dedup();

        let encoded_s64: Vec<String> = samples.iter().map(|s| encode_sorted_base64(s)).collect();
        let encoded_hex: Vec<String> = samples.iter().map(|s| encode_hex(s)).collect();

        for i in 0..samples.len() {
            for j in (i + 1)..samples.len() {
                assert!(
                    encoded_s64[i] < encoded_s64[j],
                    "sorted-base64 order violation: {:02x?} ({}) vs {:02x?} ({})",
                    samples[i],
                    encoded_s64[i],
                    samples[j],
                    encoded_s64[j]
                );
                assert!(
                    encoded_hex[i] < encoded_hex[j],
                    "hex order violation: {:02x?} ({}) vs {:02x?} ({})",
                    samples[i],
                    encoded_hex[i],
                    samples[j],
                    encoded_hex[j]
                );
            }
        }
    }

    #[test]
    fn decode_rejects_malformed_inputs() {
        assert!(decode_hex(b"0").is_err());
        assert!(decode_hex(b"zz").is_err());
        assert!(decode_sorted_base64(b"A").is_err());
        assert!(decode_sorted_base64(b"A=").is_err());
        assert!(decode_sorted_base64(b"++").is_err());
        // Trailing non-zero pad bits in 2-char and 3-char remainders
        assert!(decode_sorted_base64(b"-0").is_err()); // val 1 has low 4 bits != 0
        assert!(decode_sorted_base64(b"--0").is_err()); // val 1 has low 2 bits != 0
    }
}
