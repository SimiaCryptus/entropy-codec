use core::fmt;

/// Errors produced during model training, code compilation, serialization, or coding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecError {
    /// Destination buffer was too small to hold the output.
    OutputBufferTooSmall { needed: usize, available: usize },
    /// Input bitstream ended unexpectedly before decoding completed.
    UnexpectedEof,
    /// Input bitstream contained an invalid or unmapped codeword.
    InvalidCodeword,
    /// Input contained a symbol that cannot be represented by this codec.
    InvalidSymbol(u32),
    /// Invalid UTF-8 sequence encountered when decoding UTF-8 symbols.
    InvalidUtf8,
    /// Invalid configuration parameter.
    InvalidConfig(&'static str),
    /// Serialized `.ecdc` data is malformed, truncated, or has a bad checksum.
    InvalidFormat(&'static str),
    /// Attempted an EOS-delimited operation on a length-declared codec (or vice versa).
    FramingMismatch,
    /// Attempted to compile a model with no symbols.
    EmptyModel,
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodecError::OutputBufferTooSmall { needed, available } => {
                write!(
                    f,
                    "output buffer too small: needed at least {} bytes, got {}",
                    needed, available
                )
            }
            CodecError::UnexpectedEof => write!(f, "unexpected end of bitstream"),
            CodecError::InvalidCodeword => write!(f, "invalid or unmapped codeword in bitstream"),
            CodecError::InvalidSymbol(s) => write!(f, "symbol {} is out of range for codec", s),
            CodecError::InvalidUtf8 => write!(f, "invalid UTF-8 scalar value or byte sequence"),
            CodecError::InvalidConfig(msg) => write!(f, "invalid configuration: {}", msg),
            CodecError::InvalidFormat(msg) => write!(f, "invalid .ecdc format: {}", msg),
            CodecError::FramingMismatch => write!(f, "codec framing mode mismatch"),
            CodecError::EmptyModel => write!(f, "cannot compile an empty model"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for CodecError {}
