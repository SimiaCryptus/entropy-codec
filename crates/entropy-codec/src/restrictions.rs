//! Codec capability restrictions and automatic strategy downgrading.
//!
//! Allows callers and CLI tools (such as `ecar optimize`) to restrict or downgrade
//! codecs to strategies with specific abilities:
//! - **Bit/byte-boundary fidelity** ([`BoundaryFidelity`])
//! - **Sort invariance** (`require_sortable`)
//! - **Speed vs. compression ratio** ([`SpeedProfile`]) and **family banning** ([`CodecFamily`])
//! - **LZ77 policy** ([`Lz77Policy`])
//! - **Input coder / alphabet** ([`InputCoder`])

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::alphabet::AlphabetKind;
use crate::code::CodeStrategy;
use crate::codec::CompiledCodec;
use crate::error::CodecError;
use crate::interleaved::InterleavedCodec;

/// Required bitstream/renormalization boundary fidelity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BoundaryFidelity {
    /// Any boundary granularity (fractional-bit arithmetic, range, neural, or prefix-free).
    #[default]
    Any,
    /// Exact per-symbol bit boundaries (integer-bit prefix-free codes only:
    /// `CanonicalHuffman`, `FuzzyHuffman`, `GarsiaWachs`, `GilbertMoore`).
    /// Bans carry-propagating fractional-bit coders (`Arithmetic`, `Range`, `Neural`).
    BitBoundary,
    /// Byte-renormalizing output emission (`Range` coder).
    /// Bans bit-renormalizing arithmetic/neural and sub-byte prefix-free bitstreams.
    ByteBoundary,
}

impl BoundaryFidelity {
    pub fn as_str(&self) -> &'static str {
        match self {
            BoundaryFidelity::Any => "any",
            BoundaryFidelity::BitBoundary => "bit",
            BoundaryFidelity::ByteBoundary => "byte",
        }
    }
}

/// High-level codec strategy/implementation family for allow/ban filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CodecFamily {
    /// Neural / MLP / Self-Attention autoregressive models (`CodeStrategy::Neural`).
    Neural,
    /// Bit-renormalizing arithmetic coder (`CodeStrategy::Arithmetic`).
    Arithmetic,
    /// Byte-renormalizing range coder (`CodeStrategy::Range`).
    Range,
    /// Prefix-free LUT coders (`CanonicalHuffman`, `FuzzyHuffman`, `GarsiaWachs`, `GilbertMoore`).
    Prefix,
    /// Multi-codec cyclic interleaved bundles (`.ecic`).
    Interleaved,
}

impl CodecFamily {
    #[inline]
    pub fn from_strategy(strategy: CodeStrategy) -> Self {
        match strategy {
            CodeStrategy::Neural => CodecFamily::Neural,
            CodeStrategy::Arithmetic => CodecFamily::Arithmetic,
            CodeStrategy::Range => CodecFamily::Range,
            CodeStrategy::CanonicalHuffman
            | CodeStrategy::FuzzyHuffman
            | CodeStrategy::GilbertMoore
            | CodeStrategy::GarsiaWachs => CodecFamily::Prefix,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            CodecFamily::Neural => "neural/mlp",
            CodecFamily::Arithmetic => "arithmetic",
            CodecFamily::Range => "range",
            CodecFamily::Prefix => "prefix",
            CodecFamily::Interleaved => "interleaved",
        }
    }
}

/// Speed vs. compression ratio operating profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeedProfile {
    /// Prioritize maximum compression ratio (permits all non-banned families).
    Ratio,
    /// Balanced speed and ratio (bans slow Neural/MLP family; prefers Range).
    Balanced,
    /// Prioritize encode/decode speed (Prefix-free LUT coders only; bans Neural/MLP,
    /// Arithmetic, Range, and Interleaved).
    Fast,
}

impl SpeedProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            SpeedProfile::Ratio => "ratio",
            SpeedProfile::Balanced => "balanced",
            SpeedProfile::Fast => "fast",
        }
    }
}

/// Policy for LZ77 sliding-window backreferences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lz77Policy {
    /// Leave existing codecs' LZ77 setting untouched; use tool default for new codecs.
    #[default]
    Auto,
    /// Require LZ77 enabled on all codecs (retrains non-LZ77 codecs with LZ77).
    Force,
    /// Require LZ77 disabled on all codecs (retrains LZ77 codecs without LZ77).
    Disable,
}

impl Lz77Policy {
    pub fn as_str(&self) -> &'static str {
        match self {
            Lz77Policy::Auto => "auto",
            Lz77Policy::Force => "force",
            Lz77Policy::Disable => "disable",
        }
    }
}

/// Forced input coder / source alphabet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InputCoder {
    /// Preserve existing codecs' alphabets; use tool default (`Bytes`) for new codecs.
    #[default]
    Auto,
    /// Raw 8-bit bytes (`AlphabetKind::Bytes`).
    Bytes,
    /// Unicode scalar values (`AlphabetKind::Utf8`).
    Utf8,
    /// Byte-level BPE token stream (`AlphabetKind::Tokens` + `ByteBpeTokenizer`).
    LlmBpe,
    /// Prefix-free word dictionary (`AlphabetKind::Words`).
    Words,
}

impl InputCoder {
    pub fn as_str(&self) -> &'static str {
        match self {
            InputCoder::Auto => "auto",
            InputCoder::Bytes => "bytes",
            InputCoder::Utf8 => "utf8",
            InputCoder::LlmBpe => "llm-bpe",
            InputCoder::Words => "words",
        }
    }

    /// Returns `true` if `alphabet` matches this `InputCoder` constraint.
    #[inline]
    pub fn matches_alphabet(&self, alphabet: AlphabetKind) -> bool {
        match self {
            InputCoder::Auto => true,
            InputCoder::Bytes => matches!(alphabet, AlphabetKind::Bytes),
            InputCoder::Utf8 => matches!(alphabet, AlphabetKind::Utf8),
            InputCoder::LlmBpe => matches!(alphabet, AlphabetKind::Tokens { .. }),
            InputCoder::Words => matches!(alphabet, AlphabetKind::Words { .. }),
        }
    }
}

/// Declarative capability restrictions used to validate, filter, or downgrade codecs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CodecRestrictions {
    /// Required bit/byte-boundary fidelity.
    pub boundary: BoundaryFidelity,
    /// Require strict lexicographical sort invariance (`is_sort_preserving()`).
    pub require_sortable: bool,
    /// Optional speed vs. compression ratio profile.
    pub profile: Option<SpeedProfile>,
    /// Explicitly banned strategy families (e.g., `CodecFamily::Neural` for MLP/neural).
    pub banned_families: BTreeSet<CodecFamily>,
    /// Force or disable LZ77 sliding-window backreferences.
    pub lz77: Lz77Policy,
    /// Force a specific input coder / alphabet (`bytes`, `utf8`, `llm-bpe`, `words`).
    pub input_coder: InputCoder,
    /// Optional explicitly forced entropy coding strategy.
    pub forced_strategy: Option<CodeStrategy>,
    /// Optional explicit override for multi-codec interleaving (`.ecic`).
    pub allow_interleave: Option<bool>,
}

impl CodecRestrictions {
    /// Creates an unrestricted (no-op) restriction set.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_boundary(mut self, boundary: BoundaryFidelity) -> Self {
        self.boundary = boundary;
        self
    }

    pub fn with_sortable(mut self, sortable: bool) -> Self {
        self.require_sortable = sortable;
        self
    }

    pub fn with_profile(mut self, profile: SpeedProfile) -> Self {
        self.profile = Some(profile);
        self
    }

    pub fn ban_family(mut self, family: CodecFamily) -> Self {
        self.banned_families.insert(family);
        self
    }

    pub fn with_lz77(mut self, policy: Lz77Policy) -> Self {
        self.lz77 = policy;
        self
    }

    pub fn with_input_coder(mut self, coder: InputCoder) -> Self {
        self.input_coder = coder;
        self
    }

    pub fn with_forced_strategy(mut self, strategy: CodeStrategy) -> Self {
        self.forced_strategy = Some(strategy);
        self
    }

    pub fn with_interleave(mut self, allow: bool) -> Self {
        self.allow_interleave = Some(allow);
        self
    }

    /// Returns `true` if any restriction or downgrade rule is active.
    pub fn is_active(&self) -> bool {
        self.boundary != BoundaryFidelity::Any
            || self.require_sortable
            || self.profile.is_some()
            || !self.banned_families.is_empty()
            || self.lz77 != Lz77Policy::Auto
            || self.input_coder != InputCoder::Auto
            || self.forced_strategy.is_some()
            || self.allow_interleave == Some(false)
    }

    /// Returns `true` if `family` is banned either explicitly or by the active [`SpeedProfile`].
    pub fn is_family_banned(&self, family: CodecFamily) -> bool {
        if self.banned_families.contains(&family) {
            return true;
        }
        match self.profile {
            Some(SpeedProfile::Fast) => matches!(
                family,
                CodecFamily::Neural
                    | CodecFamily::Arithmetic
                    | CodecFamily::Range
                    | CodecFamily::Interleaved
            ),
            Some(SpeedProfile::Balanced) => matches!(family, CodecFamily::Neural),
            Some(SpeedProfile::Ratio) | None => false,
        }
    }

    /// Returns `true` if `strategy` satisfies all active restrictions.
    pub fn allows_strategy(&self, strategy: CodeStrategy) -> bool {
        if let Some(forced) = self.forced_strategy {
            if strategy != forced {
                return false;
            }
        }
        if self.require_sortable && !strategy.is_sort_preserving() {
            return false;
        }
        match self.boundary {
            BoundaryFidelity::Any => {}
            BoundaryFidelity::BitBoundary => {
                if !strategy.is_prefix_free() {
                    return false;
                }
            }
            BoundaryFidelity::ByteBoundary => {
                if !strategy.is_byte_renormalizing() {
                    return false;
                }
            }
        }
        if self.is_family_banned(CodecFamily::from_strategy(strategy)) {
            return false;
        }
        true
    }

    /// Returns whether LZ77 should be enabled given a caller default.
    #[inline]
    pub fn effective_lz77(&self, default_enabled: bool) -> bool {
        if self.require_sortable {
            return false;
        }
        match self.lz77 {
            Lz77Policy::Force => true,
            Lz77Policy::Disable => false,
            Lz77Policy::Auto => default_enabled,
        }
    }

    /// Returns whether multi-codec cyclic interleaving (`.ecic`) is allowed.
    #[inline]
    pub fn allows_interleave(&self, default_enabled: bool) -> bool {
        if self.require_sortable || self.is_family_banned(CodecFamily::Interleaved) {
            return false;
        }
        self.allow_interleave.unwrap_or(default_enabled)
    }

    /// Validates that the restriction combination is internally consistent and has
    /// at least one permitted [`CodeStrategy`].
    pub fn validate(&self) -> Result<(), CodecError> {
        if self.require_sortable && self.lz77 == Lz77Policy::Force {
            return Err(CodecError::InvalidConfig(
                "conflicting restrictions: --sortable cannot be combined with forced LZ77",
            ));
        }
        if self.require_sortable && self.input_coder == InputCoder::Words {
            return Err(CodecError::InvalidConfig(
                "conflicting restrictions: --sortable cannot be combined with --words (OOV words break sort order)",
            ));
        }
        if self.require_sortable && self.allow_interleave == Some(true) {
            return Err(CodecError::InvalidConfig(
                "conflicting restrictions: --sortable cannot be combined with forced --interleave",
            ));
        }
        if self.allow_interleave == Some(true)
            && self.is_family_banned(CodecFamily::Interleaved)
        {
            return Err(CodecError::InvalidConfig(
                "conflicting restrictions: --interleave cannot be combined with banned interleaved family / --fast",
            ));
        }
        if let Some(forced) = self.forced_strategy {
            if !self.allows_strategy(forced) {
                return Err(CodecError::InvalidConfig(
                    "conflicting restrictions: explicitly requested --strategy violates active restrictions",
                ));
            }
        }
        // Ensure at least one strategy is permitted
        let _ = self.resolve_strategy(None)?;
        Ok(())
    }

    /// Picks the best permitted [`CodeStrategy`], keeping `preferred` if it is allowed
    /// and otherwise downgrading according to the active profile and restrictions.
    pub fn resolve_strategy(
        &self,
        preferred: Option<CodeStrategy>,
    ) -> Result<CodeStrategy, CodecError> {
        if let Some(p) = preferred {
            if self.allows_strategy(p) {
                return Ok(p);
            }
        }
        if let Some(forced) = self.forced_strategy {
            if self.allows_strategy(forced) {
                return Ok(forced);
            }
        }
        let order: &[CodeStrategy] = match self.profile {
            Some(SpeedProfile::Fast) => &[
                CodeStrategy::CanonicalHuffman,
                CodeStrategy::GarsiaWachs,
                CodeStrategy::GilbertMoore,
                CodeStrategy::FuzzyHuffman,
                CodeStrategy::Range,
                CodeStrategy::Arithmetic,
                CodeStrategy::Neural,
            ],
            Some(SpeedProfile::Ratio) => &[
                CodeStrategy::Range,
                CodeStrategy::Arithmetic,
                CodeStrategy::Neural,
                CodeStrategy::CanonicalHuffman,
                CodeStrategy::GarsiaWachs,
                CodeStrategy::GilbertMoore,
                CodeStrategy::FuzzyHuffman,
            ],
            Some(SpeedProfile::Balanced) | None => &[
                CodeStrategy::Range,
                CodeStrategy::Arithmetic,
                CodeStrategy::CanonicalHuffman,
                CodeStrategy::GarsiaWachs,
                CodeStrategy::GilbertMoore,
                CodeStrategy::FuzzyHuffman,
                CodeStrategy::Neural,
            ],
        };
        for &cand in order {
            if self.allows_strategy(cand) {
                return Ok(cand);
            }
        }
        Err(CodecError::InvalidConfig(
            "no CodeStrategy satisfies the active CodecRestrictions",
        ))
    }

    /// Downgrades `current` to a compliant [`CodeStrategy`], keeping `current` if already compliant.
    #[inline]
    pub fn downgrade_strategy(&self, current: CodeStrategy) -> Result<CodeStrategy, CodecError> {
        self.resolve_strategy(Some(current))
    }

    /// Audits a [`CompiledCodec`] against all active restrictions.
    ///
    /// Returns `Ok(())` if compliant, or `Err(reasons)` describing every violated rule.
    pub fn check_compiled_codec(&self, codec: &CompiledCodec) -> Result<(), Vec<String>> {
        let mut reasons = Vec::new();
        let strat = codec.strategy();
        if !self.allows_strategy(strat) {
            if let Some(forced) = self.forced_strategy {
                if strat != forced {
                    reasons.push(format!(
                        "strategy={} (required {})",
                        strat.as_str(),
                        forced.as_str()
                    ));
                }
            }
            if self.require_sortable && !strat.is_sort_preserving() {
                reasons.push(format!("strategy={} is not sortable", strat.as_str()));
            }
            if self.boundary == BoundaryFidelity::BitBoundary && !strat.is_prefix_free() {
                reasons.push(format!(
                    "strategy={} lacks bit-boundary fidelity",
                    strat.as_str()
                ));
            }
            if self.boundary == BoundaryFidelity::ByteBoundary && !strat.is_byte_renormalizing() {
                reasons.push(format!(
                    "strategy={} lacks byte-boundary fidelity",
                    strat.as_str()
                ));
            }
            let fam = CodecFamily::from_strategy(strat);
            if self.is_family_banned(fam) {
                reasons.push(format!("family={} is banned", fam.as_str()));
            }
        }
        if self.require_sortable && !codec.is_sort_preserving() {
            if codec.lz77().is_some() {
                reasons.push("lz77 breaks sort invariance".to_string());
            } else if matches!(codec.alphabet(), AlphabetKind::Words { .. }) {
                reasons.push("words alphabet breaks sort invariance".to_string());
            } else if reasons.is_empty() {
                reasons.push("not sort-preserving".to_string());
            }
        }
        match self.lz77 {
            Lz77Policy::Force if codec.lz77().is_none() => {
                reasons.push("lz77 disabled (required by --lz77)".to_string());
            }
            Lz77Policy::Disable if codec.lz77().is_some() => {
                if !reasons.iter().any(|r| r.contains("lz77")) {
                    reasons.push("lz77 enabled (banned by --no-lz77)".to_string());
                }
            }
            _ => {}
        }
        if !self.input_coder.matches_alphabet(codec.alphabet()) {
            reasons.push(format!(
                "alphabet={:?} (required {})",
                codec.alphabet(),
                self.input_coder.as_str()
            ));
        }
        if reasons.is_empty() {
            Ok(())
        } else {
            Err(reasons)
        }
    }

    /// Audits an [`InterleavedCodec`] (`.ecic`) against all active restrictions.
    pub fn check_interleaved_codec(&self, ic: &InterleavedCodec) -> Result<(), Vec<String>> {
        let mut reasons = Vec::new();
        if self.require_sortable {
            reasons.push("interleaved .ecic is not sortable".to_string());
        } else if !self.allows_interleave(true) {
            reasons.push("interleaved .ecic is banned".to_string());
        }
        match self.lz77 {
            Lz77Policy::Force if ic.config().lz77.is_none() => {
                reasons.push("lz77 disabled (required by --lz77)".to_string());
            }
            Lz77Policy::Disable if ic.config().lz77.is_some() => {
                reasons.push("lz77 enabled (banned by --no-lz77)".to_string());
            }
            _ => {}
        }
        if !self.input_coder.matches_alphabet(ic.alphabet()) {
            reasons.push(format!(
                "alphabet={:?} (required {})",
                ic.alphabet(),
                self.input_coder.as_str()
            ));
        }
        for c in ic.codecs() {
            if !self.allows_strategy(c.strategy()) {
                reasons.push(format!(
                    "constituent strategy={} disallowed",
                    c.strategy().as_str()
                ));
                break;
            }
        }
        if reasons.is_empty() {
            Ok(())
        } else {
            Err(reasons)
        }
    }

    /// Formats a concise human-readable summary of all active restrictions.
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if self.require_sortable {
            parts.push("sortable".to_string());
        }
        if self.boundary != BoundaryFidelity::Any {
            parts.push(format!("boundary={}", self.boundary.as_str()));
        }
        if let Some(p) = self.profile {
            parts.push(format!("profile={}", p.as_str()));
        }
        if !self.banned_families.is_empty() {
            let fams: Vec<&str> = self.banned_families.iter().map(|f| f.as_str()).collect();
            parts.push(format!("ban=[{}]", fams.join(",")));
        }
        if self.lz77 != Lz77Policy::Auto {
            parts.push(format!("lz77={}", self.lz77.as_str()));
        }
        if self.input_coder != InputCoder::Auto {
            parts.push(format!("input={}", self.input_coder.as_str()));
        }
        if let Some(s) = self.forced_strategy {
            parts.push(format!("strategy={}", s.as_str()));
        }
        if self.allow_interleave == Some(false) {
            parts.push("no-interleave".to_string());
        }
        if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join(", ")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{CodecConfig, Framing};
    use crate::lz77::Lz77Config;
    use crate::model::{MarkovConfig, MarkovTrainer};

    fn dummy_codec(strategy: CodeStrategy, lz77: bool) -> CompiledCodec {
        let mut trainer = MarkovTrainer::new(MarkovConfig::bytes(1)).unwrap();
        trainer.feed_bytes(b"hello world hello world hello world");
        let model = trainer.build().unwrap();
        let mut cfg = CodecConfig::huffman()
            .with_strategy(strategy)
            .with_framing(Framing::EosDelimited);
        if lz77 {
            cfg = cfg.with_lz77(Lz77Config::default());
        }
        CompiledCodec::compile(&model, cfg).unwrap()
    }

    #[test]
    fn sortable_and_boundary_downgrades() {
        let r_bit_sort = CodecRestrictions::new()
            .with_sortable(true)
            .with_boundary(BoundaryFidelity::BitBoundary);
        assert!(r_bit_sort.validate().is_ok());
        assert_eq!(
            r_bit_sort.downgrade_strategy(CodeStrategy::Range).unwrap(),
            CodeStrategy::GarsiaWachs
        );
        assert_eq!(
            r_bit_sort
                .downgrade_strategy(CodeStrategy::CanonicalHuffman)
                .unwrap(),
            CodeStrategy::GarsiaWachs
        );
        assert!(!r_bit_sort.effective_lz77(true));
        assert!(!r_bit_sort.allows_interleave(true));

        let r_byte = CodecRestrictions::new().with_boundary(BoundaryFidelity::ByteBoundary);
        assert!(r_byte.validate().is_ok());
        assert_eq!(
            r_byte.downgrade_strategy(CodeStrategy::Arithmetic).unwrap(),
            CodeStrategy::Range
        );
        assert_eq!(
            r_byte
                .downgrade_strategy(CodeStrategy::CanonicalHuffman)
                .unwrap(),
            CodeStrategy::Range
        );
    }

    #[test]
    fn fast_profile_and_family_banning() {
        let r_fast = CodecRestrictions::new().with_profile(SpeedProfile::Fast);
        assert!(r_fast.validate().is_ok());
        assert_eq!(
            r_fast.downgrade_strategy(CodeStrategy::Range).unwrap(),
            CodeStrategy::CanonicalHuffman
        );
        assert!(!r_fast.allows_interleave(true));

        let r_fast_sort = r_fast.clone().with_sortable(true);
        assert!(r_fast_sort.validate().is_ok());
        assert_eq!(
            r_fast_sort
                .downgrade_strategy(CodeStrategy::Range)
                .unwrap(),
            CodeStrategy::GarsiaWachs
        );

        let r_no_mlp = CodecRestrictions::new().ban_family(CodecFamily::Neural);
        assert!(r_no_mlp.validate().is_ok());
        assert!(!r_no_mlp.allows_strategy(CodeStrategy::Neural));
        assert_eq!(
            r_no_mlp.downgrade_strategy(CodeStrategy::Neural).unwrap(),
            CodeStrategy::Range
        );
    }

    #[test]
    fn detects_conflicting_restrictions() {
        let conflict_lz = CodecRestrictions::new()
            .with_sortable(true)
            .with_lz77(Lz77Policy::Force);
        assert!(conflict_lz.validate().is_err());

        let conflict_words = CodecRestrictions::new()
            .with_sortable(true)
            .with_input_coder(InputCoder::Words);
        assert!(conflict_words.validate().is_err());

        let conflict_strat = CodecRestrictions::new()
            .with_sortable(true)
            .with_forced_strategy(CodeStrategy::CanonicalHuffman);
        assert!(conflict_strat.validate().is_err());

        let conflict_empty = CodecRestrictions::new()
            .with_boundary(BoundaryFidelity::ByteBoundary)
            .ban_family(CodecFamily::Range);
        assert!(conflict_empty.validate().is_err());
    }

    #[test]
    fn check_compiled_codec_reports_violations() {
        let c_range_lz = dummy_codec(CodeStrategy::Range, true);
        let r = CodecRestrictions::new()
            .with_sortable(true)
            .with_lz77(Lz77Policy::Disable)
            .with_input_coder(InputCoder::LlmBpe);
        let errs = r.check_compiled_codec(&c_range_lz).unwrap_err();
        assert!(errs.iter().any(|e| e.contains("lz77")));
        assert!(errs.iter().any(|e| e.contains("llm-bpe")));

        let c_huff = dummy_codec(CodeStrategy::CanonicalHuffman, false);
        let r_sort = CodecRestrictions::new().with_sortable(true);
        let errs2 = r_sort.check_compiled_codec(&c_huff).unwrap_err();
        assert!(errs2.iter().any(|e| e.contains("sortable")));

        let c_gw = dummy_codec(CodeStrategy::GarsiaWachs, false);
        assert!(r_sort.check_compiled_codec(&c_gw).is_ok());
    }
}
