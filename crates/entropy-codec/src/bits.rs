use crate::error::CodecError;
use alloc::vec::Vec;

/// MSB-first 64-bit buffered bit writer targeting a growable `Vec<u8>`.
#[derive(Debug, Clone)]
pub struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    #[inline]
    pub fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            out: Vec::with_capacity(bytes),
            buf: 0,
            bits: 0,
        }
    }

    /// Writes the lowest `len` bits of `val` in MSB-first order (`0 <= len <= 32`).
    #[inline]
    pub fn write_bits(&mut self, val: u32, len: u8) {
        if len == 0 {
            return;
        }
        debug_assert!(len <= 32);
        let len32 = len as u32;
        let masked = if len32 == 32 {
            val as u64
        } else {
            (val as u64) & ((1u64 << len32) - 1)
        };
        self.buf |= masked << (64 - self.bits - len32);
        self.bits += len32;
        if self.bits >= 32 {
            self.flush_u32();
        }
    }

    /// Writes a single bit (`false` = 0, `true` = 1).
    #[inline]
    pub fn write_bit(&mut self, bit: bool) {
        self.write_bits(bit as u32, 1);
    }

    /// Writes an entire byte (8 bits).
    #[inline]
    pub fn write_byte(&mut self, byte: u8) {
        self.write_bits(byte as u32, 8);
    }

    #[inline]
    fn flush_u32(&mut self) {
        let word = (self.buf >> 32) as u32;
        self.out.extend_from_slice(&word.to_be_bytes());
        self.buf <<= 32;
        self.bits -= 32;
    }

    /// Total number of bits written so far.
    #[inline]
    pub fn bits_written(&self) -> usize {
        self.out.len() * 8 + self.bits as usize
    }

    /// Pads any remaining partial byte with zero bits and returns the output bytes.
    pub fn finish(mut self) -> Vec<u8> {
        while self.bits >= 8 {
            self.out.push((self.buf >> 56) as u8);
            self.buf <<= 8;
            self.bits -= 8;
        }
        if self.bits > 0 {
            self.out.push((self.buf >> 56) as u8);
            self.buf = 0;
            self.bits = 0;
        }
        self.out
    }
}

impl Default for BitWriter {
    fn default() -> Self {
        Self::new()
    }
}

/// Zero-allocation MSB-first 64-bit buffered bit writer targeting a caller-provided `&mut [u8]`.
pub struct SliceBitWriter<'a> {
    out: &'a mut [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> SliceBitWriter<'a> {
    #[inline]
    pub fn new(out: &'a mut [u8]) -> Self {
        Self {
            out,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    /// Writes the lowest `len` bits of `val` in MSB-first order (`0 <= len <= 32`).
    #[inline]
    pub fn write_bits(&mut self, val: u32, len: u8) -> Result<(), CodecError> {
        if len == 0 {
            return Ok(());
        }
        debug_assert!(len <= 32);
        let len32 = len as u32;
        let masked = if len32 == 32 {
            val as u64
        } else {
            (val as u64) & ((1u64 << len32) - 1)
        };
        self.buf |= masked << (64 - self.bits - len32);
        self.bits += len32;
        if self.bits >= 32 {
            self.flush_u32()?;
        }
        Ok(())
    }

    #[inline]
    pub fn write_byte(&mut self, byte: u8) -> Result<(), CodecError> {
        self.write_bits(byte as u32, 8)
    }

    #[inline]
    fn flush_u32(&mut self) -> Result<(), CodecError> {
        if self.pos + 4 <= self.out.len() {
            let word = (self.buf >> 32) as u32;
            self.out[self.pos..self.pos + 4].copy_from_slice(&word.to_be_bytes());
            self.pos += 4;
            self.buf <<= 32;
            self.bits -= 32;
            Ok(())
        } else {
            while self.bits >= 8 {
                if self.pos >= self.out.len() {
                    return Err(CodecError::OutputBufferTooSmall {
                        needed: self.pos + 1,
                        available: self.out.len(),
                    });
                }
                self.out[self.pos] = (self.buf >> 56) as u8;
                self.pos += 1;
                self.buf <<= 8;
                self.bits -= 8;
            }
            Ok(())
        }
    }

    /// Flushes remaining bits (zero-padded to byte boundary) and returns bytes written.
    pub fn finish(mut self) -> Result<usize, CodecError> {
        while self.bits >= 8 {
            if self.pos >= self.out.len() {
                return Err(CodecError::OutputBufferTooSmall {
                    needed: self.pos + 1,
                    available: self.out.len(),
                });
            }
            self.out[self.pos] = (self.buf >> 56) as u8;
            self.pos += 1;
            self.buf <<= 8;
            self.bits -= 8;
        }
        if self.bits > 0 {
            if self.pos >= self.out.len() {
                return Err(CodecError::OutputBufferTooSmall {
                    needed: self.pos + 1,
                    available: self.out.len(),
                });
            }
            self.out[self.pos] = (self.buf >> 56) as u8;
            self.pos += 1;
            self.buf = 0;
            self.bits = 0;
        }
        Ok(self.pos)
    }
}

/// MSB-first 64-bit buffered bit reader with branch-light lookahead.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        let mut r = Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        };
        r.refill();
        r
    }

    /// Refills the 64-bit shift buffer with up to 56..64 valid bits.
    #[inline]
    pub fn refill(&mut self) {
        if self.bits <= 32 && self.pos + 4 <= self.data.len() {
            let word = u32::from_be_bytes([
                self.data[self.pos],
                self.data[self.pos + 1],
                self.data[self.pos + 2],
                self.data[self.pos + 3],
            ]) as u64;
            self.buf |= word << (32 - self.bits);
            self.bits += 32;
            self.pos += 4;
        }
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << (56 - self.bits);
            self.bits += 8;
            self.pos += 1;
        }
    }

    /// Total number of unread bits remaining in the input slice.
    #[inline]
    pub fn bits_remaining(&self) -> usize {
        self.bits as usize + (self.data.len() - self.pos) * 8
    }

    /// Peeks the next `n` bits (`1 <= n <= 32`) as a right-aligned `u32`.
    /// If fewer than `n` bits remain, the missing low bits are zero-padded.
    #[inline]
    pub fn peek_bits(&mut self, n: u8) -> u32 {
        debug_assert!((1..=32).contains(&n));
        if self.bits < n as u32 {
            self.refill();
        }
        (self.buf >> (64 - n as u32)) as u32
    }

    /// Consumes `n` bits from the stream. Returns `Err(UnexpectedEof)` if fewer than `n` bits exist.
    #[inline]
    pub fn consume_bits(&mut self, n: u8) -> Result<(), CodecError> {
        let n32 = n as u32;
        if self.bits < n32 {
            self.refill();
            if self.bits < n32 {
                return Err(CodecError::UnexpectedEof);
            }
        }
        if n32 == 64 {
            self.buf = 0;
        } else {
            self.buf <<= n32;
        }
        self.bits -= n32;
        Ok(())
    }

    /// Reads and consumes `n` bits (`0 <= n <= 32`).
    #[inline]
    pub fn read_bits(&mut self, n: u8) -> Result<u32, CodecError> {
        if n == 0 {
            return Ok(0);
        }
        debug_assert!(n <= 32);
        let n32 = n as u32;
        if self.bits < n32 {
            self.refill();
            if self.bits < n32 {
                return Err(CodecError::UnexpectedEof);
            }
        }
        let val = (self.buf >> (64 - n32)) as u32;
        self.buf <<= n32;
        self.bits -= n32;
        Ok(val)
    }

    /// Reads a single bit.
    #[inline]
    pub fn read_bit(&mut self) -> Result<bool, CodecError> {
        Ok(self.read_bits(1)? != 0)
    }

    /// Reads a full byte (8 bits).
    #[inline]
    pub fn read_byte(&mut self) -> Result<u8, CodecError> {
        Ok(self.read_bits(8)? as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_various_bit_widths() {
        let mut w = BitWriter::new();
        let items: &[(u32, u8)] = &[
            (0b1, 1),
            (0b010, 3),
            (0xABCD, 16),
            (0b11011, 5),
            (0x12345678, 32),
            (0b1010101, 7),
            (0, 0),
            (0b11, 2),
        ];
        for &(v, l) in items {
            w.write_bits(v, l);
        }
        let bytes = w.finish();

        let mut r = BitReader::new(&bytes);
        for &(v, l) in items {
            assert_eq!(r.read_bits(l).unwrap(), v);
        }
    }

    #[test]
    fn slice_bit_writer_matches_vec_writer() {
        let mut w1 = BitWriter::new();
        let mut buf = [0u8; 64];
        let mut w2 = SliceBitWriter::new(&mut buf);

        for i in 0..40u32 {
            let len = ((i % 13) + 1) as u8;
            let mask = (1u32 << len) - 1;
            let val = i.wrapping_mul(2654435761) & mask;
            w1.write_bits(val, len);
            w2.write_bits(val, len).unwrap();
        }
        let v1 = w1.finish();
        let n2 = w2.finish().unwrap();
        assert_eq!(v1.as_slice(), &buf[..n2]);
    }

    #[test]
    fn slice_bit_writer_overflow_returns_error() {
        let mut buf = [0u8; 2];
        let mut w = SliceBitWriter::new(&mut buf);
        w.write_bits(0xFFFF, 16).unwrap();
        w.write_bits(0x1, 1).unwrap();
        assert!(matches!(
            w.finish(),
            Err(CodecError::OutputBufferTooSmall { .. })
        ));
    }
}
