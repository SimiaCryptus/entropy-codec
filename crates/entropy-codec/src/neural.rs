//! Small 1-3 layer neural network (with 0-1 multi-head self-attention layers)
//! for autoregressive next-symbol probability modeling and lossless arithmetic coding.
//!
//! Pure `#![no_std]` (`core` + `alloc`) with deterministic software math (`exp`, `sqrt`, `tanh`)
//! so that models trained on one platform (e.g. native x86_64 CLI) produce bit-identical
//! quantized CDFs and lossless round-trips on any other platform (e.g. browser WebAssembly).

use alloc::vec;
use alloc::vec::Vec;

use crate::alphabet::{
    bits_needed, is_delim_byte, is_prefix_free_word, raw_word_bit_len, AlphabetKind,
    WordDictionary, MAX_WORD_LEN,
};
use crate::analysis::log2_f64;
use crate::arith::{
    choose_cdf_bits, ArithBitSink, BitArithDecoder, BitArithEncoder, DEFAULT_CDF_BITS,
    MAX_CDF_BITS, MIN_CDF_BITS,
};
use crate::code::CodeLeaf;
use crate::error::CodecError;

// ---------------------------------------------------------------------------
// Deterministic pure no_std f32 math
// ---------------------------------------------------------------------------

/// Pure `no_std` IEEE-754 `sqrt(x)` for non-negative `f32`.
#[inline]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    // Initial guess from halving the IEEE-754 exponent
    let i = (x.to_bits() >> 1) + 0x1FC0_0000;
    let mut y = f32::from_bits(i);
    // 4 Newton-Raphson iterations -> full 24-bit mantissa precision
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

/// Pure `no_std` deterministic `exp(x)` for `f32`.
#[inline]
pub(crate) fn exp_f32(x: f32) -> f32 {
    if x < -87.0 {
        return 0.0;
    }
    if x > 88.0 {
        return 1.651_636_3e38; // ~exp(88)
    }
    const LN2: f32 = core::f32::consts::LN_2;
    const INV_LN2: f32 = core::f32::consts::LOG2_E;
    // Range reduction: x = k * ln(2) + r, |r| <= ln(2)/2
    let kf = x * INV_LN2;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i32
    } else {
        (kf - 0.5) as i32
    };
    let r = x - (k as f32) * LN2;
    // Degree-6 Taylor polynomial for exp(r)
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    // Multiply by 2^k via IEEE-754 exponent
    let exp_bits = ((k + 127).clamp(1, 254) as u32) << 23;
    p * f32::from_bits(exp_bits)
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + exp_f32(-x))
    } else {
        let e = exp_f32(x);
        e / (1.0 + e)
    }
}

#[inline]
pub(crate) fn tanh_f32(x: f32) -> f32 {
    let xc = x.clamp(-10.0, 10.0);
    if xc >= 0.0 {
        let e = exp_f32(-2.0 * xc);
        (1.0 - e) / (1.0 + e)
    } else {
        let e = exp_f32(2.0 * xc);
        (e - 1.0) / (e + 1.0)
    }
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG
// ---------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[-1.0, 1.0]`.
    #[inline]
    fn next_signed_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

// ---------------------------------------------------------------------------
// Configuration types
// ---------------------------------------------------------------------------

/// Nonlinear activation function for the neural MLP layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NeuralActivation {
    /// Fast sigmoid-approximated GELU: `x * sigmoid(1.702 * x)`.
    #[default]
    Gelu,
    /// Rectified Linear Unit: `max(0, x)`.
    Relu,
    /// Hyperbolic tangent: `tanh(x)`.
    Tanh,
    /// Sigmoid Linear Unit (Swish): `x * sigmoid(x)`.
    Silu,
}

impl NeuralActivation {
    pub fn to_id(self) -> u8 {
        match self {
            NeuralActivation::Gelu => 0,
            NeuralActivation::Relu => 1,
            NeuralActivation::Tanh => 2,
            NeuralActivation::Silu => 3,
        }
    }

    pub fn from_id(id: u8) -> Result<Self, CodecError> {
        match id {
            0 => Ok(NeuralActivation::Gelu),
            1 => Ok(NeuralActivation::Relu),
            2 => Ok(NeuralActivation::Tanh),
            3 => Ok(NeuralActivation::Silu),
            _ => Err(CodecError::InvalidFormat("unknown neural activation id")),
        }
    }

    pub fn parse_str(s: &str) -> Result<Self, CodecError> {
        match s {
            "gelu" | "GELU" => Ok(NeuralActivation::Gelu),
            "relu" | "ReLU" | "RELU" => Ok(NeuralActivation::Relu),
            "tanh" | "Tanh" | "TANH" => Ok(NeuralActivation::Tanh),
            "silu" | "SiLU" | "SILU" | "swish" => Ok(NeuralActivation::Silu),
            _ => Err(CodecError::InvalidConfig(
                "activation must be one of: gelu, relu, tanh, silu",
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            NeuralActivation::Gelu => "gelu",
            NeuralActivation::Relu => "relu",
            NeuralActivation::Tanh => "tanh",
            NeuralActivation::Silu => "silu",
        }
    }

    #[inline]
    fn forward(self, x: f32) -> f32 {
        match self {
            NeuralActivation::Gelu => x * sigmoid_f32(1.702 * x),
            NeuralActivation::Relu => {
                if x > 0.0 {
                    x
                } else {
                    0.0
                }
            }
            NeuralActivation::Tanh => tanh_f32(x),
            NeuralActivation::Silu => x * sigmoid_f32(x),
        }
    }

    #[inline]
    fn backward(self, x: f32) -> f32 {
        match self {
            NeuralActivation::Gelu => {
                let s = sigmoid_f32(1.702 * x);
                s + x * 1.702 * s * (1.0 - s)
            }
            NeuralActivation::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            NeuralActivation::Tanh => {
                let t = tanh_f32(x);
                1.0 - t * t
            }
            NeuralActivation::Silu => {
                let s = sigmoid_f32(x);
                s + x * s * (1.0 - s)
            }
        }
    }
}

/// Configuration for training and running the small neural entropy model.
#[derive(Debug, Clone, PartialEq)]
pub struct NeuralConfig {
    /// Number of MLP hidden layers (`1..=3`, default `2`).
    pub num_layers: usize,
    /// Number of multi-head self-attention layers (`0..=1`, default `1`).
    pub attention_layers: usize,
    /// Number of attention heads when `attention_layers == 1` (`1..=8`, must divide `embed_dim`, default `2`).
    pub num_heads: usize,
    /// Context window length in symbols (`1..=16`, default `6`).
    pub context_len: usize,
    /// Symbol embedding dimension (`4..=64`, default `16`).
    pub embed_dim: usize,
    /// Hidden layer width (`8..=256`, default `48`).
    pub hidden_dim: usize,
    /// Activation function for hidden layers (default `NeuralActivation::Gelu`).
    pub activation: NeuralActivation,
    /// Adam learning rate (default `0.01`).
    pub learning_rate: f32,
    /// Number of training epochs over the corpus (`1..=100`, default `6`).
    pub epochs: usize,
    /// Mini-batch size for Adam updates (`1..=256`, default `32`).
    pub batch_size: usize,
    /// L2 weight decay coefficient (default `1e-4`).
    pub weight_decay: f32,
    /// Deterministic PRNG seed for weight init and mini-batch shuffling (default `42`).
    pub seed: u64,
    /// Quantized CDF precision in bits (`10..=15`, default `14`).
    pub cdf_bits: u8,
}

impl Default for NeuralConfig {
    fn default() -> Self {
        Self {
            num_layers: 2,
            attention_layers: 1,
            num_heads: 2,
            context_len: 6,
            embed_dim: 16,
            hidden_dim: 48,
            activation: NeuralActivation::Gelu,
            learning_rate: 0.01,
            epochs: 6,
            batch_size: 32,
            weight_decay: 1e-4,
            seed: 42,
            cdf_bits: DEFAULT_CDF_BITS,
        }
    }
}

impl NeuralConfig {
    /// Ultra-compact 1-layer MLP preset (0 attention layers, ReLU, context=4, emb=8, hid=24).
    pub fn tiny_mlp() -> Self {
        Self {
            num_layers: 1,
            attention_layers: 0,
            num_heads: 1,
            context_len: 4,
            embed_dim: 8,
            hidden_dim: 24,
            activation: NeuralActivation::Relu,
            learning_rate: 0.015,
            epochs: 6,
            batch_size: 32,
            weight_decay: 1e-4,
            seed: 42,
            cdf_bits: DEFAULT_CDF_BITS,
        }
    }

    /// Fast 2-layer residual MLP preset (0 attention layers, GELU, context=6, emb=12, hid=32).
    pub fn fast_mlp() -> Self {
        Self {
            num_layers: 2,
            attention_layers: 0,
            num_heads: 1,
            context_len: 6,
            embed_dim: 12,
            hidden_dim: 32,
            activation: NeuralActivation::Gelu,
            learning_rate: 0.012,
            epochs: 6,
            batch_size: 32,
            weight_decay: 1e-4,
            seed: 42,
            cdf_bits: DEFAULT_CDF_BITS,
        }
    }

    /// Balanced 2-layer residual MLP + 1 multi-head self-attention layer preset (2 heads, GELU).
    pub fn small_attention() -> Self {
        Self::default()
    }

    /// Higher-capacity 3-layer residual MLP + 1 multi-head self-attention layer preset (4 heads, SiLU).
    pub fn deep_attention() -> Self {
        Self {
            num_layers: 3,
            attention_layers: 1,
            num_heads: 4,
            context_len: 8,
            embed_dim: 24,
            hidden_dim: 64,
            activation: NeuralActivation::Silu,
            learning_rate: 0.008,
            epochs: 8,
            batch_size: 32,
            weight_decay: 1e-4,
            seed: 42,
            cdf_bits: DEFAULT_CDF_BITS,
        }
    }

    /// Parses a named standard preset (`tiny-mlp`, `fast-mlp`, `small-attention`, `deep-attention`).
    pub fn from_preset(name: &str) -> Result<Self, CodecError> {
        match name {
            "tiny-mlp" | "tiny_mlp" => Ok(Self::tiny_mlp()),
            "fast-mlp" | "fast_mlp" => Ok(Self::fast_mlp()),
            "small-attention" | "small_attention" => Ok(Self::small_attention()),
            "deep-attention" | "deep_attention" => Ok(Self::deep_attention()),
            _ => Err(CodecError::InvalidConfig(
                "neural preset must be one of: tiny-mlp, fast-mlp, small-attention, deep-attention",
            )),
        }
    }

    /// Validates all configuration parameters.
    pub fn validate(&self) -> Result<(), CodecError> {
        if !(1..=3).contains(&self.num_layers) {
            return Err(CodecError::InvalidConfig(
                "neural num_layers must be in 1..=3",
            ));
        }
        if self.attention_layers > 1 {
            return Err(CodecError::InvalidConfig(
                "neural attention_layers must be 0 or 1",
            ));
        }
        if !(1..=16).contains(&self.context_len) {
            return Err(CodecError::InvalidConfig(
                "neural context_len must be in 1..=16",
            ));
        }
        if !(4..=64).contains(&self.embed_dim) {
            return Err(CodecError::InvalidConfig(
                "neural embed_dim must be in 4..=64",
            ));
        }
        if !(8..=256).contains(&self.hidden_dim) {
            return Err(CodecError::InvalidConfig(
                "neural hidden_dim must be in 8..=256",
            ));
        }
        if self.attention_layers == 1
            && (!(1..=8).contains(&self.num_heads)
                || !self.embed_dim.is_multiple_of(self.num_heads))
        {
            return Err(CodecError::InvalidConfig(
                "neural num_heads must be in 1..=8 and divide embed_dim",
            ));
        }
        if !(1e-5..=1.0).contains(&self.learning_rate) || !self.learning_rate.is_finite() {
            return Err(CodecError::InvalidConfig(
                "neural learning_rate must be finite and in 1e-5..=1.0",
            ));
        }
        if !(1..=100).contains(&self.epochs) {
            return Err(CodecError::InvalidConfig(
                "neural epochs must be in 1..=100",
            ));
        }
        if !(1..=256).contains(&self.batch_size) {
            return Err(CodecError::InvalidConfig(
                "neural batch_size must be in 1..=256",
            ));
        }
        if self.weight_decay < 0.0 || self.weight_decay > 1.0 || !self.weight_decay.is_finite() {
            return Err(CodecError::InvalidConfig(
                "neural weight_decay must be in 0.0..=1.0",
            ));
        }
        if !(MIN_CDF_BITS..=MAX_CDF_BITS).contains(&self.cdf_bits) {
            return Err(CodecError::InvalidConfig(
                "neural cdf_bits must be in 10..=15",
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Model weights
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `[out_dim][in_dim]`.
    pub weight: Vec<f32>,
    /// Length `out_dim`.
    pub bias: Vec<f32>,
}

impl LinearLayer {
    fn new(in_dim: usize, out_dim: usize, rng: &mut SplitMix64) -> Self {
        let scale = sqrt_f32(2.0 / (in_dim + out_dim) as f32);
        let mut weight = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            weight.push(rng.next_signed_f32() * scale);
        }
        Self {
            in_dim,
            out_dim,
            weight,
            bias: vec![0.0; out_dim],
        }
    }

    fn param_count(&self) -> usize {
        self.weight.len() + self.bias.len()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct AttentionWeights {
    pub num_heads: usize,
    /// Pre-RMSNorm scale `[embed_dim]`.
    pub norm_gamma: Vec<f32>,
    /// Query projection `[embed_dim * embed_dim]`, row-major `[out][in]`.
    pub wq: Vec<f32>,
    /// Key projection `[embed_dim * embed_dim]`.
    pub wk: Vec<f32>,
    /// Value projection `[embed_dim * embed_dim]`.
    pub wv: Vec<f32>,
    /// Output projection `[embed_dim * embed_dim]`.
    pub wo: Vec<f32>,
}

impl AttentionWeights {
    fn new(embed_dim: usize, num_heads: usize, rng: &mut SplitMix64) -> Self {
        let scale = sqrt_f32(1.0 / embed_dim as f32);
        let make_mat = |rng: &mut SplitMix64| {
            let mut v = Vec::with_capacity(embed_dim * embed_dim);
            for _ in 0..(embed_dim * embed_dim) {
                v.push(rng.next_signed_f32() * scale);
            }
            v
        };
        Self {
            num_heads,
            norm_gamma: vec![1.0; embed_dim],
            wq: make_mat(rng),
            wk: make_mat(rng),
            wv: make_mat(rng),
            wo: make_mat(rng),
        }
    }

    fn param_count(&self) -> usize {
        self.norm_gamma.len() + self.wq.len() + self.wk.len() + self.wv.len() + self.wo.len()
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct NeuralInterval {
    pub start: u32,
    pub end: u32,
    pub leaf_idx: usize,
    pub offset_bits: u8,
}

/// Trained small neural language model for arithmetic entropy coding.
#[derive(Debug, Clone)]
pub struct NeuralModel {
    pub(crate) config: NeuralConfig,
    pub(crate) leaves: Vec<CodeLeaf>,
    pub(crate) cdf_bits: u8,
    /// Token embeddings `[(leaves.len() + 1) * embed_dim]` (last row is `<BOS>`).
    pub(crate) token_emb: Vec<f32>,
    /// Positional embeddings `[context_len * embed_dim]`.
    pub(crate) pos_emb: Vec<f32>,
    /// Optional multi-head self-attention block.
    pub(crate) attention: Option<AttentionWeights>,
    /// 1 to 3 MLP hidden layers.
    pub(crate) mlp_layers: Vec<LinearLayer>,
    /// Output projection `hidden_dim -> leaves.len()`.
    pub(crate) lm_head: LinearLayer,
    /// Final training cross-entropy loss in bits/symbol.
    pub(crate) final_train_loss: f32,
    /// When `true`, weights are quantized to symmetric per-tensor INT8 (1 byte/param in `.ecdc` v3).
    pub(crate) quantized_int8: bool,

    // Precomputed leaf lookup structures (rebuilt on construction / deserialization)
    pub(crate) dense_leaf_map: Option<Vec<u32>>,
    pub(crate) sparse_leaf_map: Vec<(u32, u32)>,
    pub(crate) intervals: Vec<NeuralInterval>,
    pub(crate) eos_leaf: Option<usize>,
    pub(crate) escape_leaf: Option<usize>,
}

impl NeuralModel {
    pub fn config(&self) -> &NeuralConfig {
        &self.config
    }

    pub fn num_leaves(&self) -> usize {
        self.leaves.len()
    }

    pub fn bos_id(&self) -> usize {
        self.leaves.len()
    }

    pub fn final_train_loss_bits(&self) -> f32 {
        self.final_train_loss
    }

    /// Returns `true` if this neural model is quantized to symmetric per-tensor INT8.
    pub fn is_quantized_int8(&self) -> bool {
        self.quantized_int8
    }

    /// Quantizes all weight tensors in-place to symmetric per-tensor INT8 (and dequantizes back
    /// to exact quantized `f32` values so encoder and decoder stay 100% bit-identical).
    /// Serializing this model in `.ecdc` v3 uses 1 byte/param (~4x smaller on disk).
    pub fn quantize_int8(&mut self) {
        fn q_tensor(v: &mut [f32]) {
            let mut max_abs = 0.0f32;
            for &x in v.iter() {
                let a = if x < 0.0 { -x } else { x };
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs == 0.0 {
                return;
            }
            let scale = max_abs / 127.0;
            let inv_scale = 127.0 / max_abs;
            for x in v.iter_mut() {
                let scaled = *x * inv_scale;
                let q = if scaled >= 0.0 {
                    (scaled + 0.5) as i32
                } else {
                    (scaled - 0.5) as i32
                }
                .clamp(-127, 127) as i8;
                *x = (q as f32) * scale;
            }
        }

        q_tensor(&mut self.token_emb);
        q_tensor(&mut self.pos_emb);
        if let Some(ref mut attn) = self.attention {
            q_tensor(&mut attn.norm_gamma);
            q_tensor(&mut attn.wq);
            q_tensor(&mut attn.wk);
            q_tensor(&mut attn.wv);
            q_tensor(&mut attn.wo);
        }
        for layer in &mut self.mlp_layers {
            q_tensor(&mut layer.weight);
            q_tensor(&mut layer.bias);
        }
        q_tensor(&mut self.lm_head.weight);
        q_tensor(&mut self.lm_head.bias);
        self.quantized_int8 = true;
    }

    /// Total number of trainable float32 parameters in this neural network.
    pub fn param_count(&self) -> usize {
        let mut n = self.token_emb.len() + self.pos_emb.len();
        if let Some(ref a) = self.attention {
            n += a.param_count();
        }
        for l in &self.mlp_layers {
            n += l.param_count();
        }
        n += self.lm_head.param_count();
        n
    }

    /// Approximate in-memory footprint in bytes.
    pub fn memory_footprint_bytes(&self) -> usize {
        let mut total = core::mem::size_of::<Self>();
        total += self.leaves.len() * core::mem::size_of::<CodeLeaf>();
        total += self.param_count() * core::mem::size_of::<f32>();
        if let Some(ref d) = self.dense_leaf_map {
            total += d.len() * core::mem::size_of::<u32>();
        }
        total += self.sparse_leaf_map.len() * core::mem::size_of::<(u32, u32)>();
        total += self.intervals.len() * core::mem::size_of::<NeuralInterval>();
        total
    }

    pub(crate) fn rebuild_lookup_tables(&mut self, alphabet: AlphabetKind) {
        let mut eos_leaf = None;
        let mut escape_leaf = None;
        let mut dense = if alphabet == AlphabetKind::Bytes {
            Some(vec![u32::MAX; 256])
        } else {
            None
        };
        let mut sparse = Vec::new();
        let mut intervals = Vec::new();

        for (idx, &leaf) in self.leaves.iter().enumerate() {
            match leaf {
                CodeLeaf::Eos => eos_leaf = Some(idx),
                CodeLeaf::Escape => escape_leaf = Some(idx),
                CodeLeaf::Symbol(sym) => {
                    if let Some(ref mut d) = dense {
                        if (sym as usize) < 256 {
                            d[sym as usize] = idx as u32;
                        }
                    } else {
                        sparse.push((sym, idx as u32));
                    }
                }
                CodeLeaf::Interval { start, end } => {
                    let span = (end as u64) - (start as u64) + 1;
                    let offset_bits = bits_needed(span);
                    intervals.push(NeuralInterval {
                        start,
                        end,
                        leaf_idx: idx,
                        offset_bits,
                    });
                }
                CodeLeaf::Match => {}
            }
        }
        sparse.sort_unstable_by_key(|&(s, _)| s);
        intervals.sort_unstable_by_key(|iv| iv.start);

        self.dense_leaf_map = dense;
        self.sparse_leaf_map = sparse;
        self.intervals = intervals;
        self.eos_leaf = eos_leaf;
        self.escape_leaf = escape_leaf;
    }

    /// Maps an input symbol to `(leaf_idx, Option<(offset_val, offset_bits)>)`.
    #[inline]
    pub(crate) fn lookup_symbol(&self, sym: u32) -> Result<(usize, Option<(u32, u8)>), CodecError> {
        if let Some(ref dense) = self.dense_leaf_map {
            if sym > 255 {
                return Err(CodecError::InvalidSymbol(sym));
            }
            let idx = dense[sym as usize];
            if idx == u32::MAX {
                return Err(CodecError::InvalidSymbol(sym));
            }
            return Ok((idx as usize, None));
        }
        if let Ok(pos) = self.sparse_leaf_map.binary_search_by_key(&sym, |&(s, _)| s) {
            return Ok((self.sparse_leaf_map[pos].1 as usize, None));
        }
        if !self.intervals.is_empty() {
            let pos = self.intervals.partition_point(|iv| iv.end < sym);
            if pos < self.intervals.len() {
                let iv = self.intervals[pos];
                if iv.start <= sym && sym <= iv.end {
                    return Ok((iv.leaf_idx, Some((sym - iv.start, iv.offset_bits))));
                }
            }
        }
        if let Some(esc) = self.escape_leaf {
            return Ok((esc, None));
        }
        Err(CodecError::InvalidSymbol(sym))
    }

    /// Allocates a reusable scratch workspace for zero-allocation inference.
    pub(crate) fn new_workspace(&self) -> NeuralWorkspace {
        let c = self.config.context_len;
        let d = self.config.embed_dim;
        let h = self.config.hidden_dim;
        let v = self.leaves.len();
        let heads = if self.attention.is_some() {
            self.config.num_heads
        } else {
            1
        };
        let n_layers = self.mlp_layers.len();
        NeuralWorkspace {
            x0: vec![0.0; c * d],
            xn: vec![0.0; c * d],
            rms: vec![0.0; c],
            q: vec![0.0; c * d],
            k: vec![0.0; c * d],
            v: vec![0.0; c * d],
            attn_w: vec![0.0; heads * c * c],
            attn_ctx: vec![0.0; c * d],
            x1: vec![0.0; c * d],
            pre_acts: vec![vec![0.0; h]; n_layers],
            hiddens: vec![vec![0.0; h]; n_layers],
            logits: vec![0.0; v],
            probs: vec![0.0; v],
            freqs: vec![0u16; v],
            cdf: vec![0u32; v + 1],
        }
    }

    /// Runs a deterministic forward pass on `ctx` (length `config.context_len`) and populates
    /// `ws.probs`, `ws.freqs`, and `ws.cdf`.
    pub(crate) fn forward_cdf(&self, ctx: &[usize], ws: &mut NeuralWorkspace) {
        self.forward_probs(ctx, ws);
        quantize_probs_to_cdf(&ws.probs, self.cdf_bits, &mut ws.freqs, &mut ws.cdf);
    }

    /// Runs a deterministic forward pass on `ctx` and populates `ws.probs`.
    pub(crate) fn forward_probs(&self, ctx: &[usize], ws: &mut NeuralWorkspace) {
        let c = self.config.context_len;
        let d = self.config.embed_dim;
        let act = self.config.activation;

        // 1. Token + positional embeddings
        for p in 0..c {
            let tok = ctx[p];
            let t_off = tok * d;
            let p_off = p * d;
            for j in 0..d {
                ws.x0[p_off + j] = self.token_emb[t_off + j] + self.pos_emb[p_off + j];
            }
        }

        // 2. Optional self-attention layer (pre-RMSNorm + multi-head attention + residual)
        if let Some(ref attn) = self.attention {
            let heads = attn.num_heads;
            let hd = d / heads;
            let inv_sqrt_hd = 1.0 / sqrt_f32(hd as f32);

            // RMSNorm per position
            for p in 0..c {
                let off = p * d;
                let mut sq = 0.0f32;
                for j in 0..d {
                    let v = ws.x0[off + j];
                    sq += v * v;
                }
                let rms = sqrt_f32(sq / (d as f32) + 1e-5);
                ws.rms[p] = rms;
                let inv = 1.0 / rms;
                for j in 0..d {
                    ws.xn[off + j] = ws.x0[off + j] * inv * attn.norm_gamma[j];
                }
            }

            // Q, K, V projections: out[p, o] = sum_i xn[p, i] * W[o, i]
            for p in 0..c {
                let off = p * d;
                let x_slice = &ws.xn[off..off + d];
                for o in 0..d {
                    let row = o * d;
                    let mut sq = 0.0f32;
                    let mut sk = 0.0f32;
                    let mut sv = 0.0f32;
                    for i in 0..d {
                        let xi = x_slice[i];
                        sq += xi * attn.wq[row + i];
                        sk += xi * attn.wk[row + i];
                        sv += xi * attn.wv[row + i];
                    }
                    ws.q[off + o] = sq;
                    ws.k[off + o] = sk;
                    ws.v[off + o] = sv;
                }
            }

            // Multi-head scaled dot-product attention over context window 0..c
            ws.attn_ctx.fill(0.0);
            for h in 0..heads {
                let h_off = h * hd;
                for qi in 0..c {
                    let q_base = qi * d + h_off;
                    let w_base = (h * c + qi) * c;
                    let mut max_s = f32::NEG_INFINITY;
                    for ki in 0..c {
                        let k_base = ki * d + h_off;
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += ws.q[q_base + j] * ws.k[k_base + j];
                        }
                        let s = dot * inv_sqrt_hd;
                        ws.attn_w[w_base + ki] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for ki in 0..c {
                        let e = exp_f32(ws.attn_w[w_base + ki] - max_s);
                        ws.attn_w[w_base + ki] = e;
                        sum_e += e;
                    }
                    let inv_sum = 1.0 / sum_e;
                    for ki in 0..c {
                        let w = ws.attn_w[w_base + ki] * inv_sum;
                        ws.attn_w[w_base + ki] = w;
                        let v_base = ki * d + h_off;
                        let out_base = qi * d + h_off;
                        for j in 0..hd {
                            ws.attn_ctx[out_base + j] += w * ws.v[v_base + j];
                        }
                    }
                }
            }

            // Output projection + residual
            for p in 0..c {
                let off = p * d;
                let c_slice = &ws.attn_ctx[off..off + d];
                for o in 0..d {
                    let row = o * d;
                    let mut acc = 0.0f32;
                    for i in 0..d {
                        acc += c_slice[i] * attn.wo[row + i];
                    }
                    ws.x1[off + o] = ws.x0[off + o] + acc;
                }
            }
        } else {
            ws.x1.copy_from_slice(&ws.x0);
        }

        // 3. 1..=3 MLP layers
        let n_layers = self.mlp_layers.len();
        for l in 0..n_layers {
            let layer = &self.mlp_layers[l];
            let in_dim = layer.in_dim;
            let out_dim = layer.out_dim;
            if l == 0 {
                let inp = &ws.x1[..in_dim];
                for o in 0..out_dim {
                    let row = o * in_dim;
                    let mut acc = layer.bias[o];
                    for i in 0..in_dim {
                        acc += inp[i] * layer.weight[row + i];
                    }
                    ws.pre_acts[0][o] = acc;
                    ws.hiddens[0][o] = act.forward(acc);
                }
            } else {
                let (prev_slice, cur_slice) = ws.hiddens.split_at_mut(l);
                let inp = &prev_slice[l - 1];
                let out_h = &mut cur_slice[0];
                let pre = &mut ws.pre_acts[l];
                for o in 0..out_dim {
                    let row = o * in_dim;
                    let mut acc = layer.bias[o];
                    for i in 0..in_dim {
                        acc += inp[i] * layer.weight[row + i];
                    }
                    pre[o] = acc;
                    // Residual connection for layers 2 & 3
                    out_h[o] = inp[o] + act.forward(acc);
                }
            }
        }

        // 4. Output LM head
        let h_last = &ws.hiddens[n_layers - 1];
        let v_out = self.lm_head.out_dim;
        let h_dim = self.lm_head.in_dim;
        let mut max_logit = f32::NEG_INFINITY;
        for o in 0..v_out {
            let row = o * h_dim;
            let mut acc = self.lm_head.bias[o];
            for i in 0..h_dim {
                acc += h_last[i] * self.lm_head.weight[row + i];
            }
            ws.logits[o] = acc;
            if acc > max_logit {
                max_logit = acc;
            }
        }

        // 5. Softmax
        let mut sum_e = 0.0f32;
        for o in 0..v_out {
            let e = exp_f32(ws.logits[o] - max_logit);
            ws.probs[o] = e;
            sum_e += e;
        }
        let inv_sum = 1.0 / sum_e;
        for o in 0..v_out {
            ws.probs[o] *= inv_sum;
        }
    }
}

/// Reusable scratch buffer for zero-allocation forward passes.
pub(crate) struct NeuralWorkspace {
    pub x0: Vec<f32>,
    pub xn: Vec<f32>,
    pub rms: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_w: Vec<f32>,
    pub attn_ctx: Vec<f32>,
    pub x1: Vec<f32>,
    pub pre_acts: Vec<Vec<f32>>,
    pub hiddens: Vec<Vec<f32>>,
    pub logits: Vec<f32>,
    pub probs: Vec<f32>,
    pub freqs: Vec<u16>,
    pub cdf: Vec<u32>,
}

impl NeuralWorkspace {
    /// Finds leaf index `i` such that `cdf[i] <= target < cdf[i + 1]` via binary search.
    #[inline]
    pub fn lookup_target(&self, target: u32) -> usize {
        let n = self.freqs.len();
        let mut lo = 0usize;
        let mut hi = n;
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if self.cdf[mid] <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

/// Quantizes `probs` (summing to ~1.0) into integer `freqs` summing to `1 << cdf_bits`
/// with every `freqs[i] >= 1`, and fills `cdf` of length `probs.len() + 1`.
pub(crate) fn quantize_probs_to_cdf(
    probs: &[f32],
    cdf_bits: u8,
    freqs: &mut [u16],
    cdf: &mut [u32],
) {
    let n = probs.len();
    let total = 1u32 << cdf_bits;
    let avail = (total - n as u32) as f32;
    let mut sum = 0u32;
    let mut max_idx = 0usize;
    let mut max_f = 0u32;

    for i in 0..n {
        let p = probs[i].clamp(0.0, 1.0);
        let f = 1u32 + (p * avail) as u32;
        freqs[i] = f as u16;
        sum += f;
        if f > max_f {
            max_f = f;
            max_idx = i;
        }
    }

    if sum < total {
        freqs[max_idx] = (freqs[max_idx] as u32 + (total - sum)) as u16;
    } else if sum > total {
        let mut excess = sum - total;
        if (freqs[max_idx] as u32) > excess + 1 {
            freqs[max_idx] -= excess as u16;
        } else {
            for f in freqs.iter_mut() {
                if excess == 0 {
                    break;
                }
                let take = ((*f as u32).saturating_sub(1)).min(excess);
                *f -= take as u16;
                excess -= take;
            }
        }
    }

    let mut acc = 0u32;
    for i in 0..n {
        cdf[i] = acc;
        acc += freqs[i] as u32;
    }
    cdf[n] = acc;
}

// ---------------------------------------------------------------------------
// Gradient buffers & Adam optimizer
// ---------------------------------------------------------------------------

struct GradBuffers {
    token_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    attn_gamma: Vec<f32>,
    attn_wq: Vec<f32>,
    attn_wk: Vec<f32>,
    attn_wv: Vec<f32>,
    attn_wo: Vec<f32>,
    mlp_w: Vec<Vec<f32>>,
    mlp_b: Vec<Vec<f32>>,
    lm_w: Vec<f32>,
    lm_b: Vec<f32>,
    // Backward scratch
    d_logits: Vec<f32>,
    d_h: Vec<f32>,
    d_h_next: Vec<f32>,
    d_x1: Vec<f32>,
    d_x0: Vec<f32>,
    d_attn_ctx: Vec<f32>,
    d_q: Vec<f32>,
    d_k: Vec<f32>,
    d_v: Vec<f32>,
    d_xn: Vec<f32>,
    d_scores: Vec<f32>,
}

impl GradBuffers {
    fn new(model: &NeuralModel) -> Self {
        let c = model.config.context_len;
        let d = model.config.embed_dim;
        let h = model.config.hidden_dim;
        let v = model.leaves.len();
        let has_attn = model.attention.is_some();
        Self {
            token_emb: vec![0.0; model.token_emb.len()],
            pos_emb: vec![0.0; model.pos_emb.len()],
            attn_gamma: vec![0.0; if has_attn { d } else { 0 }],
            attn_wq: vec![0.0; if has_attn { d * d } else { 0 }],
            attn_wk: vec![0.0; if has_attn { d * d } else { 0 }],
            attn_wv: vec![0.0; if has_attn { d * d } else { 0 }],
            attn_wo: vec![0.0; if has_attn { d * d } else { 0 }],
            mlp_w: model
                .mlp_layers
                .iter()
                .map(|l| vec![0.0; l.weight.len()])
                .collect(),
            mlp_b: model
                .mlp_layers
                .iter()
                .map(|l| vec![0.0; l.bias.len()])
                .collect(),
            lm_w: vec![0.0; model.lm_head.weight.len()],
            lm_b: vec![0.0; model.lm_head.bias.len()],
            d_logits: vec![0.0; v],
            d_h: vec![0.0; h],
            d_h_next: vec![0.0; h],
            d_x1: vec![0.0; c * d],
            d_x0: vec![0.0; c * d],
            d_attn_ctx: vec![0.0; c * d],
            d_q: vec![0.0; c * d],
            d_k: vec![0.0; c * d],
            d_v: vec![0.0; c * d],
            d_xn: vec![0.0; c * d],
            d_scores: vec![0.0; c],
        }
    }

    fn zero_grads(&mut self) {
        self.token_emb.fill(0.0);
        self.pos_emb.fill(0.0);
        self.attn_gamma.fill(0.0);
        self.attn_wq.fill(0.0);
        self.attn_wk.fill(0.0);
        self.attn_wv.fill(0.0);
        self.attn_wo.fill(0.0);
        for w in &mut self.mlp_w {
            w.fill(0.0);
        }
        for b in &mut self.mlp_b {
            b.fill(0.0);
        }
        self.lm_w.fill(0.0);
        self.lm_b.fill(0.0);
    }
}

struct AdamState {
    step: u32,
    m_token_emb: Vec<f32>,
    v_token_emb: Vec<f32>,
    m_pos_emb: Vec<f32>,
    v_pos_emb: Vec<f32>,
    m_attn_gamma: Vec<f32>,
    v_attn_gamma: Vec<f32>,
    m_attn_wq: Vec<f32>,
    v_attn_wq: Vec<f32>,
    m_attn_wk: Vec<f32>,
    v_attn_wk: Vec<f32>,
    m_attn_wv: Vec<f32>,
    v_attn_wv: Vec<f32>,
    m_attn_wo: Vec<f32>,
    v_attn_wo: Vec<f32>,
    m_mlp_w: Vec<Vec<f32>>,
    v_mlp_w: Vec<Vec<f32>>,
    m_mlp_b: Vec<Vec<f32>>,
    v_mlp_b: Vec<Vec<f32>>,
    m_lm_w: Vec<f32>,
    v_lm_w: Vec<f32>,
    m_lm_b: Vec<f32>,
    v_lm_b: Vec<f32>,
}

impl AdamState {
    fn new(model: &NeuralModel) -> Self {
        let d = model.config.embed_dim;
        let has_attn = model.attention.is_some();
        Self {
            step: 0,
            m_token_emb: vec![0.0; model.token_emb.len()],
            v_token_emb: vec![0.0; model.token_emb.len()],
            m_pos_emb: vec![0.0; model.pos_emb.len()],
            v_pos_emb: vec![0.0; model.pos_emb.len()],
            m_attn_gamma: vec![0.0; if has_attn { d } else { 0 }],
            v_attn_gamma: vec![0.0; if has_attn { d } else { 0 }],
            m_attn_wq: vec![0.0; if has_attn { d * d } else { 0 }],
            v_attn_wq: vec![0.0; if has_attn { d * d } else { 0 }],
            m_attn_wk: vec![0.0; if has_attn { d * d } else { 0 }],
            v_attn_wk: vec![0.0; if has_attn { d * d } else { 0 }],
            m_attn_wv: vec![0.0; if has_attn { d * d } else { 0 }],
            v_attn_wv: vec![0.0; if has_attn { d * d } else { 0 }],
            m_attn_wo: vec![0.0; if has_attn { d * d } else { 0 }],
            v_attn_wo: vec![0.0; if has_attn { d * d } else { 0 }],
            m_mlp_w: model
                .mlp_layers
                .iter()
                .map(|l| vec![0.0; l.weight.len()])
                .collect(),
            v_mlp_w: model
                .mlp_layers
                .iter()
                .map(|l| vec![0.0; l.weight.len()])
                .collect(),
            m_mlp_b: model
                .mlp_layers
                .iter()
                .map(|l| vec![0.0; l.bias.len()])
                .collect(),
            v_mlp_b: model
                .mlp_layers
                .iter()
                .map(|l| vec![0.0; l.bias.len()])
                .collect(),
            m_lm_w: vec![0.0; model.lm_head.weight.len()],
            v_lm_w: vec![0.0; model.lm_head.weight.len()],
            m_lm_b: vec![0.0; model.lm_head.bias.len()],
            v_lm_b: vec![0.0; model.lm_head.bias.len()],
        }
    }

    fn apply_step(
        &mut self,
        model: &mut NeuralModel,
        grads: &GradBuffers,
        inv_batch: f32,
        lr: f32,
        weight_decay: f32,
    ) {
        self.step += 1;
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;

        // Bias corrections
        let mut b1_pow = 1.0f32;
        let mut b2_pow = 1.0f32;
        // Fast power for small step counts, converges quickly to 0
        if self.step < 200 {
            for _ in 0..self.step {
                b1_pow *= beta1;
            }
        } else {
            b1_pow = 0.0;
        }
        if self.step < 4000 {
            let mut base = beta2;
            let mut e = self.step;
            while e > 0 {
                if (e & 1) != 0 {
                    b2_pow *= base;
                }
                base *= base;
                e >>= 1;
            }
        } else {
            b2_pow = 0.0;
        }
        let inv_bc1 = 1.0 / (1.0 - b1_pow);
        let inv_bc2 = 1.0 / (1.0 - b2_pow);

        #[inline]
        fn adam_update(
            params: &mut [f32],
            grad: &[f32],
            m: &mut [f32],
            v: &mut [f32],
            inv_batch: f32,
            lr: f32,
            wd: f32,
            inv_bc1: f32,
            inv_bc2: f32,
            eps: f32,
        ) {
            for i in 0..params.len() {
                let g = (grad[i] * inv_batch).clamp(-5.0, 5.0);
                let mi = 0.9 * m[i] + 0.1 * g;
                let vi = 0.999 * v[i] + 0.001 * g * g;
                m[i] = mi;
                v[i] = vi;
                let m_hat = mi * inv_bc1;
                let v_hat = vi * inv_bc2;
                let p = params[i];
                params[i] = p - lr * (m_hat / (sqrt_f32(v_hat) + eps) + wd * p);
            }
        }

        adam_update(
            &mut model.token_emb,
            &grads.token_emb,
            &mut self.m_token_emb,
            &mut self.v_token_emb,
            inv_batch,
            lr,
            weight_decay,
            inv_bc1,
            inv_bc2,
            eps,
        );
        adam_update(
            &mut model.pos_emb,
            &grads.pos_emb,
            &mut self.m_pos_emb,
            &mut self.v_pos_emb,
            inv_batch,
            lr,
            weight_decay,
            inv_bc1,
            inv_bc2,
            eps,
        );
        if let Some(ref mut attn) = model.attention {
            adam_update(
                &mut attn.norm_gamma,
                &grads.attn_gamma,
                &mut self.m_attn_gamma,
                &mut self.v_attn_gamma,
                inv_batch,
                lr,
                0.0,
                inv_bc1,
                inv_bc2,
                eps,
            );
            adam_update(
                &mut attn.wq,
                &grads.attn_wq,
                &mut self.m_attn_wq,
                &mut self.v_attn_wq,
                inv_batch,
                lr,
                weight_decay,
                inv_bc1,
                inv_bc2,
                eps,
            );
            adam_update(
                &mut attn.wk,
                &grads.attn_wk,
                &mut self.m_attn_wk,
                &mut self.v_attn_wk,
                inv_batch,
                lr,
                weight_decay,
                inv_bc1,
                inv_bc2,
                eps,
            );
            adam_update(
                &mut attn.wv,
                &grads.attn_wv,
                &mut self.m_attn_wv,
                &mut self.v_attn_wv,
                inv_batch,
                lr,
                weight_decay,
                inv_bc1,
                inv_bc2,
                eps,
            );
            adam_update(
                &mut attn.wo,
                &grads.attn_wo,
                &mut self.m_attn_wo,
                &mut self.v_attn_wo,
                inv_batch,
                lr,
                weight_decay,
                inv_bc1,
                inv_bc2,
                eps,
            );
        }
        for l in 0..model.mlp_layers.len() {
            adam_update(
                &mut model.mlp_layers[l].weight,
                &grads.mlp_w[l],
                &mut self.m_mlp_w[l],
                &mut self.v_mlp_w[l],
                inv_batch,
                lr,
                weight_decay,
                inv_bc1,
                inv_bc2,
                eps,
            );
            adam_update(
                &mut model.mlp_layers[l].bias,
                &grads.mlp_b[l],
                &mut self.m_mlp_b[l],
                &mut self.v_mlp_b[l],
                inv_batch,
                lr,
                0.0,
                inv_bc1,
                inv_bc2,
                eps,
            );
        }
        adam_update(
            &mut model.lm_head.weight,
            &grads.lm_w,
            &mut self.m_lm_w,
            &mut self.v_lm_w,
            inv_batch,
            lr,
            weight_decay,
            inv_bc1,
            inv_bc2,
            eps,
        );
        adam_update(
            &mut model.lm_head.bias,
            &grads.lm_b,
            &mut self.m_lm_b,
            &mut self.v_lm_b,
            inv_batch,
            lr,
            0.0,
            inv_bc1,
            inv_bc2,
            eps,
        );
    }
}

/// Runs backpropagation for one `(ctx, target)` sample, accumulating gradients into `grads`.
/// Returns the sample's cross-entropy loss in bits (`-log2(probs[target])`).
fn backward_sample(
    model: &NeuralModel,
    ctx: &[usize],
    target: usize,
    ws: &NeuralWorkspace,
    grads: &mut GradBuffers,
) -> f64 {
    let c = model.config.context_len;
    let d = model.config.embed_dim;
    let h = model.config.hidden_dim;
    let v_out = model.leaves.len();
    let act = model.config.activation;
    let n_layers = model.mlp_layers.len();

    let p_target = (ws.probs[target] as f64).max(1e-12);
    let loss_bits = -log2_f64(p_target);

    // 1. Softmax + cross-entropy gradient: dL/dlogits = probs - one_hot(target)
    for o in 0..v_out {
        grads.d_logits[o] = ws.probs[o];
    }
    grads.d_logits[target] -= 1.0;

    // 2. LM head backward
    let h_last = &ws.hiddens[n_layers - 1];
    grads.d_h.fill(0.0);
    for o in 0..v_out {
        let dl = grads.d_logits[o];
        grads.lm_b[o] += dl;
        let row = o * h;
        for i in 0..h {
            grads.lm_w[row + i] += dl * h_last[i];
            grads.d_h[i] += dl * model.lm_head.weight[row + i];
        }
    }

    // 3. MLP layers backward (from top layer down to 0)
    for l in (0..n_layers).rev() {
        let layer = &model.mlp_layers[l];
        let in_dim = layer.in_dim;
        let out_dim = layer.out_dim;
        if l > 0 {
            let inp = &ws.hiddens[l - 1];
            // Residual connection: h_l = h_{l-1} + act(z_l)
            grads.d_h_next.copy_from_slice(&grads.d_h);
            for o in 0..out_dim {
                let dz = grads.d_h[o] * act.backward(ws.pre_acts[l][o]);
                grads.mlp_b[l][o] += dz;
                let row = o * in_dim;
                for i in 0..in_dim {
                    grads.mlp_w[l][row + i] += dz * inp[i];
                    grads.d_h_next[i] += dz * layer.weight[row + i];
                }
            }
            core::mem::swap(&mut grads.d_h, &mut grads.d_h_next);
        } else {
            let inp = &ws.x1[..in_dim];
            grads.d_x1.fill(0.0);
            for o in 0..out_dim {
                let dz = grads.d_h[o] * act.backward(ws.pre_acts[0][o]);
                grads.mlp_b[0][o] += dz;
                let row = o * in_dim;
                for i in 0..in_dim {
                    grads.mlp_w[0][row + i] += dz * inp[i];
                    grads.d_x1[i] += dz * layer.weight[row + i];
                }
            }
        }
    }

    // 4. Optional attention layer backward
    if let Some(ref attn) = model.attention {
        let heads = attn.num_heads;
        let hd = d / heads;
        let inv_sqrt_hd = 1.0 / sqrt_f32(hd as f32);

        // Residual copy: x1 = x0 + attn_out
        grads.d_x0.copy_from_slice(&grads.d_x1);

        // Output projection backward: attn_out[p, o] = sum_i attn_ctx[p, i] * Wo[o, i]
        grads.d_attn_ctx.fill(0.0);
        for p in 0..c {
            let off = p * d;
            for o in 0..d {
                let dy = grads.d_x1[off + o];
                let row = o * d;
                for i in 0..d {
                    grads.attn_wo[row + i] += dy * ws.attn_ctx[off + i];
                    grads.d_attn_ctx[off + i] += dy * attn.wo[row + i];
                }
            }
        }

        // Multi-head attention backward
        grads.d_q.fill(0.0);
        grads.d_k.fill(0.0);
        grads.d_v.fill(0.0);
        for h_idx in 0..heads {
            let h_off = h_idx * hd;
            for qi in 0..c {
                let q_base = qi * d + h_off;
                let w_base = (h_idx * c + qi) * c;
                let out_base = qi * d + h_off;

                // d_attn_w[ki] = dot(d_attn_ctx[qi], V[ki]), d_V[ki] += attn_w[ki] * d_attn_ctx[qi]
                let mut dot_wdw = 0.0f32;
                for ki in 0..c {
                    let w = ws.attn_w[w_base + ki];
                    let v_base = ki * d + h_off;
                    let mut dw = 0.0f32;
                    for j in 0..hd {
                        let dc = grads.d_attn_ctx[out_base + j];
                        dw += dc * ws.v[v_base + j];
                        grads.d_v[v_base + j] += w * dc;
                    }
                    grads.d_scores[ki] = dw;
                    dot_wdw += w * dw;
                }

                // Softmax backward + scaled dot-product backward
                for ki in 0..c {
                    let w = ws.attn_w[w_base + ki];
                    let ds = w * (grads.d_scores[ki] - dot_wdw) * inv_sqrt_hd;
                    let k_base = ki * d + h_off;
                    for j in 0..hd {
                        grads.d_q[q_base + j] += ds * ws.k[k_base + j];
                        grads.d_k[k_base + j] += ds * ws.q[q_base + j];
                    }
                }
            }
        }

        // Q, K, V projections backward -> d_xn
        grads.d_xn.fill(0.0);
        for p in 0..c {
            let off = p * d;
            for o in 0..d {
                let dq = grads.d_q[off + o];
                let dk = grads.d_k[off + o];
                let dv = grads.d_v[off + o];
                let row = o * d;
                for i in 0..d {
                    let xi = ws.xn[off + i];
                    grads.attn_wq[row + i] += dq * xi;
                    grads.attn_wk[row + i] += dk * xi;
                    grads.attn_wv[row + i] += dv * xi;
                    grads.d_xn[off + i] +=
                        dq * attn.wq[row + i] + dk * attn.wk[row + i] + dv * attn.wv[row + i];
                }
            }
        }

        // RMSNorm backward: xn[p, j] = x0[p, j] / rms * gamma[j]
        let inv_d = 1.0 / (d as f32);
        for p in 0..c {
            let off = p * d;
            let rms = ws.rms[p];
            let inv_rms = 1.0 / rms;
            let mut dot_gx = 0.0f32;
            for j in 0..d {
                let x = ws.x0[off + j];
                let dy = grads.d_xn[off + j];
                grads.attn_gamma[j] += dy * x * inv_rms;
                dot_gx += dy * attn.norm_gamma[j] * x;
            }
            let coeff = dot_gx * inv_d * inv_rms * inv_rms * inv_rms;
            for j in 0..d {
                let dy = grads.d_xn[off + j];
                grads.d_x0[off + j] += dy * attn.norm_gamma[j] * inv_rms - ws.x0[off + j] * coeff;
            }
        }
    } else {
        grads.d_x0.copy_from_slice(&grads.d_x1);
    }

    // 5. Embedding gradients
    for p in 0..c {
        let tok = ctx[p];
        let t_off = tok * d;
        let p_off = p * d;
        for j in 0..d {
            let g = grads.d_x0[p_off + j];
            grads.token_emb[t_off + j] += g;
            grads.pos_emb[p_off + j] += g;
        }
    }

    loss_bits
}

// ---------------------------------------------------------------------------
// Training entry point
// ---------------------------------------------------------------------------

/// Builds the ordered leaf table for a neural model over `alphabet`.
pub(crate) fn build_neural_leaves(
    alphabet: AlphabetKind,
    include_eos: bool,
    symbols: &[u32],
) -> Vec<CodeLeaf> {
    let mut leaves = Vec::new();
    if include_eos {
        leaves.push(CodeLeaf::Eos);
    }
    match alphabet {
        AlphabetKind::Bytes => {
            for b in 0..=255u32 {
                leaves.push(CodeLeaf::Symbol(b));
            }
        }
        AlphabetKind::Words { vocab_size } => {
            for id in 0..vocab_size {
                leaves.push(CodeLeaf::Symbol(id));
            }
            leaves.push(CodeLeaf::Escape);
        }
        AlphabetKind::Utf8 | AlphabetKind::Tokens { .. } => {
            let max_sym = alphabet.max_symbol();
            let mut observed: Vec<u32> = symbols.to_vec();
            observed.sort_unstable();
            observed.dedup();
            // Cap observed individual leaves to keep neural LM head tractable on huge Unicode sets
            let mut cursor: u64 = 0;
            let max_sym_u64 = max_sym as u64;
            for sym in observed {
                let s64 = sym as u64;
                if s64 > max_sym_u64 {
                    continue;
                }
                if cursor < s64 {
                    leaves.push(CodeLeaf::Interval {
                        start: cursor as u32,
                        end: (s64 - 1) as u32,
                    });
                }
                leaves.push(CodeLeaf::Symbol(sym));
                cursor = s64 + 1;
            }
            if cursor <= max_sym_u64 {
                leaves.push(CodeLeaf::Interval {
                    start: cursor as u32,
                    end: max_sym,
                });
            }
        }
    }
    leaves
}

/// Trains a `NeuralModel` on a sequence of symbol IDs for `alphabet`.
pub(crate) fn train_neural_model(
    alphabet: AlphabetKind,
    include_eos: bool,
    symbols: &[u32],
    config: &NeuralConfig,
) -> Result<NeuralModel, CodecError> {
    config.validate()?;
    if symbols.is_empty() {
        return Err(CodecError::EmptyModel);
    }

    let leaves = build_neural_leaves(alphabet, include_eos, symbols);
    let cdf_bits = choose_cdf_bits(leaves.len(), config.cdf_bits)?;
    let num_leaves = leaves.len();

    let mut rng = SplitMix64::new(config.seed);
    let c = config.context_len;
    let d = config.embed_dim;
    let h = config.hidden_dim;

    // Initialize embeddings
    let emb_scale = 0.25f32;
    let mut token_emb = Vec::with_capacity((num_leaves + 1) * d);
    for _ in 0..((num_leaves + 1) * d) {
        token_emb.push(rng.next_signed_f32() * emb_scale);
    }
    let mut pos_emb = Vec::with_capacity(c * d);
    for _ in 0..(c * d) {
        pos_emb.push(rng.next_signed_f32() * emb_scale);
    }

    let attention = if config.attention_layers == 1 {
        Some(AttentionWeights::new(d, config.num_heads, &mut rng))
    } else {
        None
    };

    let mut mlp_layers = Vec::with_capacity(config.num_layers);
    mlp_layers.push(LinearLayer::new(c * d, h, &mut rng));
    for _ in 1..config.num_layers {
        mlp_layers.push(LinearLayer::new(h, h, &mut rng));
    }

    let lm_head = LinearLayer::new(h, num_leaves, &mut rng);

    let mut model = NeuralModel {
        config: config.clone(),
        leaves,
        cdf_bits,
        token_emb,
        pos_emb,
        attention,
        mlp_layers,
        lm_head,
        final_train_loss: 0.0,
        quantized_int8: false,
        dense_leaf_map: None,
        sparse_leaf_map: Vec::new(),
        intervals: Vec::new(),
        eos_leaf: None,
        escape_leaf: None,
    };
    model.rebuild_lookup_tables(alphabet);

    // Map corpus symbols to leaf indices
    let mut leaf_seq: Vec<usize> = Vec::with_capacity(symbols.len() + usize::from(include_eos));
    for &sym in symbols {
        let (leaf_idx, _) = model.lookup_symbol(sym)?;
        leaf_seq.push(leaf_idx);
    }
    if include_eos {
        if let Some(eos_idx) = model.eos_leaf {
            leaf_seq.push(eos_idx);
        }
    }

    let n_samples = leaf_seq.len();
    let bos = model.bos_id();
    let mut ws = model.new_workspace();
    let mut grads = GradBuffers::new(&model);
    let mut adam = AdamState::new(&model);

    let mut indices: Vec<usize> = (0..n_samples).collect();
    let mut ctx_buf = vec![bos; c];
    let mut last_epoch_loss = 0.0f64;

    let total_epochs = config.epochs;
    for epoch in 0..total_epochs {
        // Fisher-Yates shuffle
        for i in (1..n_samples).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            indices.swap(i, j);
        }

        // Linear LR decay from learning_rate down to 10% over epochs
        let progress = if total_epochs > 1 {
            (epoch as f32) / ((total_epochs - 1) as f32)
        } else {
            0.0
        };
        let lr = config.learning_rate * (1.0 - 0.9 * progress);

        let mut epoch_loss = 0.0f64;
        let mut batch_start = 0usize;
        while batch_start < n_samples {
            let batch_end = (batch_start + config.batch_size).min(n_samples);
            let bsz = batch_end - batch_start;
            grads.zero_grads();

            for &pos in &indices[batch_start..batch_end] {
                for p in 0..c {
                    let back = c - p;
                    ctx_buf[p] = if pos >= back {
                        leaf_seq[pos - back]
                    } else {
                        bos
                    };
                }
                let target = leaf_seq[pos];
                model.forward_probs(&ctx_buf, &mut ws);
                epoch_loss += backward_sample(&model, &ctx_buf, target, &ws, &mut grads);
            }

            adam.apply_step(
                &mut model,
                &grads,
                1.0 / (bsz as f32),
                lr,
                config.weight_decay,
            );
            batch_start = batch_end;
        }
        last_epoch_loss = epoch_loss / (n_samples as f64);
    }

    model.final_train_loss = last_epoch_loss as f32;
    Ok(model)
}

// ---------------------------------------------------------------------------
// Arithmetic coding & surprisal helpers for NeuralModel
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn push_ctx(ctx: &mut [usize], leaf_idx: usize) {
    let c = ctx.len();
    if c > 1 {
        ctx.copy_within(1..c, 0);
    }
    if c > 0 {
        ctx[c - 1] = leaf_idx;
    }
}

#[inline]
fn raw_sym_bits(alphabet: AlphabetKind, sym: u32) -> Result<u8, CodecError> {
    match alphabet {
        AlphabetKind::Bytes => {
            if sym > 255 {
                return Err(CodecError::InvalidSymbol(sym));
            }
            Ok(8)
        }
        AlphabetKind::Utf8 => {
            if char::from_u32(sym).is_none() {
                return Err(CodecError::InvalidUtf8);
            }
            Ok(21)
        }
        AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
            if sym >= vocab_size {
                return Err(CodecError::InvalidSymbol(sym));
            }
            Ok(bits_needed(vocab_size as u64))
        }
    }
}

pub(crate) fn encode_symbol_neural<S: ArithBitSink>(
    model: &NeuralModel,
    alphabet: AlphabetKind,
    ctx: &mut [usize],
    ws: &mut NeuralWorkspace,
    sym: u32,
    enc: &mut BitArithEncoder,
    sink: &mut S,
) -> Result<f64, CodecError> {
    model.forward_cdf(ctx, ws);
    let total = (1u32 << model.cdf_bits) as f64;
    let (leaf_idx, interval_opt) = model.lookup_symbol(sym)?;
    let cum_low = ws.cdf[leaf_idx];
    let freq = ws.freqs[leaf_idx] as u32;
    enc.encode_pow2(cum_low, freq, model.cdf_bits, sink)?;

    let extra_bits = if let Some((offset, offset_bits)) = interval_opt {
        enc.encode_uniform_bits(offset, offset_bits, sink)?;
        offset_bits as f64
    } else if model.leaves[leaf_idx] == CodeLeaf::Escape {
        let rb = raw_sym_bits(alphabet, sym)?;
        enc.encode_uniform_bits(sym, rb, sink)?;
        rb as f64
    } else {
        0.0
    };

    push_ctx(ctx, leaf_idx);
    Ok(-log2_f64((freq as f64) / total) + extra_bits)
}

pub(crate) fn encode_eos_neural<S: ArithBitSink>(
    model: &NeuralModel,
    ctx: &[usize],
    ws: &mut NeuralWorkspace,
    enc: &mut BitArithEncoder,
    sink: &mut S,
) -> Result<(), CodecError> {
    let eos_idx = model.eos_leaf.ok_or(CodecError::FramingMismatch)?;
    model.forward_cdf(ctx, ws);
    let cum_low = ws.cdf[eos_idx];
    let freq = ws.freqs[eos_idx] as u32;
    enc.encode_pow2(cum_low, freq, model.cdf_bits, sink)
}

pub(crate) fn decode_symbol_neural(
    model: &NeuralModel,
    alphabet: AlphabetKind,
    ctx: &mut [usize],
    ws: &mut NeuralWorkspace,
    dec: &mut BitArithDecoder<'_>,
) -> Result<Option<u32>, CodecError> {
    model.forward_cdf(ctx, ws);
    let target = dec.target_pow2(model.cdf_bits);
    let idx = ws.lookup_target(target);
    let cum_low = ws.cdf[idx];
    let freq = ws.freqs[idx] as u32;
    dec.consume_pow2(cum_low, freq, model.cdf_bits);

    match model.leaves[idx] {
        CodeLeaf::Eos => Ok(None),
        CodeLeaf::Symbol(sym) => {
            push_ctx(ctx, idx);
            Ok(Some(sym))
        }
        CodeLeaf::Interval { start, end } => {
            let span = (end as u64) - (start as u64) + 1;
            let offset_bits = bits_needed(span);
            let offset = dec.decode_uniform_bits(offset_bits);
            let sym = start.saturating_add(offset);
            if sym > end || sym > alphabet.max_symbol() {
                return Err(CodecError::InvalidCodeword);
            }
            push_ctx(ctx, idx);
            Ok(Some(sym))
        }
        CodeLeaf::Escape => {
            let raw_bits = match alphabet {
                AlphabetKind::Bytes => 8,
                AlphabetKind::Utf8 => 21,
                AlphabetKind::Tokens { vocab_size } | AlphabetKind::Words { vocab_size } => {
                    bits_needed(vocab_size as u64)
                }
            };
            let sym = dec.decode_uniform_bits(raw_bits);
            if sym > alphabet.max_symbol() {
                return Err(CodecError::InvalidCodeword);
            }
            push_ctx(ctx, idx);
            Ok(Some(sym))
        }
        CodeLeaf::Match => Err(CodecError::InvalidCodeword),
    }
}

pub(crate) fn encode_word_neural<S: ArithBitSink>(
    model: &NeuralModel,
    dict: &WordDictionary,
    ctx: &mut [usize],
    ws: &mut NeuralWorkspace,
    word: &[u8],
    enc: &mut BitArithEncoder,
    sink: &mut S,
) -> Result<f64, CodecError> {
    model.forward_cdf(ctx, ws);
    let total = (1u32 << model.cdf_bits) as f64;
    if let Some(sym) = dict.lookup(word) {
        if let Ok(pos) = model
            .sparse_leaf_map
            .binary_search_by_key(&sym, |&(s, _)| s)
        {
            let idx = model.sparse_leaf_map[pos].1 as usize;
            let cum_low = ws.cdf[idx];
            let freq = ws.freqs[idx] as u32;
            enc.encode_pow2(cum_low, freq, model.cdf_bits, sink)?;
            push_ctx(ctx, idx);
            return Ok(-log2_f64((freq as f64) / total));
        }
    }
    let esc_idx = model.escape_leaf.ok_or(CodecError::InvalidCodeword)?;
    let cum_low = ws.cdf[esc_idx];
    let freq = ws.freqs[esc_idx] as u32;
    enc.encode_pow2(cum_low, freq, model.cdf_bits, sink)?;
    if is_prefix_free_word(word) {
        enc.encode_pow2(0, 1, 1, sink)?;
        for &b in word {
            enc.encode_pow2(b as u32, 1, 8, sink)?;
        }
    } else {
        enc.encode_pow2(1, 1, 1, sink)?;
        enc.encode_uniform_bits((word.len() - 1) as u32, 5, sink)?;
        for &b in word {
            enc.encode_pow2(b as u32, 1, 8, sink)?;
        }
    }
    push_ctx(ctx, esc_idx);
    Ok(-log2_f64((freq as f64) / total) + (raw_word_bit_len(word) as f64))
}

pub(crate) fn decode_word_neural(
    model: &NeuralModel,
    dict: &WordDictionary,
    ctx: &mut [usize],
    ws: &mut NeuralWorkspace,
    dec: &mut BitArithDecoder<'_>,
) -> Result<Option<Vec<u8>>, CodecError> {
    model.forward_cdf(ctx, ws);
    let target = dec.target_pow2(model.cdf_bits);
    let idx = ws.lookup_target(target);
    let cum_low = ws.cdf[idx];
    let freq = ws.freqs[idx] as u32;
    dec.consume_pow2(cum_low, freq, model.cdf_bits);

    match model.leaves[idx] {
        CodeLeaf::Eos => Ok(None),
        CodeLeaf::Symbol(sym) => {
            let word = dict
                .word_bytes(sym)
                .ok_or(CodecError::InvalidSymbol(sym))?
                .to_vec();
            push_ctx(ctx, idx);
            Ok(Some(word))
        }
        CodeLeaf::Escape => {
            let is_unterminated = dec.decode_uniform_bits(1) != 0;
            let mut word = Vec::with_capacity(8);
            if is_unterminated {
                let len = (dec.decode_uniform_bits(5) as usize) + 1;
                if len > MAX_WORD_LEN {
                    return Err(CodecError::InvalidCodeword);
                }
                for _ in 0..len {
                    word.push(dec.decode_uniform_bits(8) as u8);
                }
            } else {
                for _ in 0..MAX_WORD_LEN {
                    let b = dec.decode_uniform_bits(8) as u8;
                    word.push(b);
                    if is_delim_byte(b) {
                        break;
                    }
                }
            }
            push_ctx(ctx, idx);
            Ok(Some(word))
        }
        CodeLeaf::Interval { .. } | CodeLeaf::Match => Err(CodecError::InvalidCodeword),
    }
}

pub(crate) fn surprisal_symbol_neural(
    model: &NeuralModel,
    alphabet: AlphabetKind,
    ctx: &mut [usize],
    ws: &mut NeuralWorkspace,
    sym: u32,
) -> Result<f64, CodecError> {
    model.forward_cdf(ctx, ws);
    let total = (1u32 << model.cdf_bits) as f64;
    let (leaf_idx, interval_opt) = model.lookup_symbol(sym)?;
    let freq = ws.freqs[leaf_idx] as f64;
    let extra = if let Some((_, offset_bits)) = interval_opt {
        offset_bits as f64
    } else if model.leaves[leaf_idx] == CodeLeaf::Escape {
        raw_sym_bits(alphabet, sym)? as f64
    } else {
        0.0
    };
    push_ctx(ctx, leaf_idx);
    Ok(-log2_f64(freq / total) + extra)
}

pub(crate) fn surprisal_word_neural(
    model: &NeuralModel,
    dict: &WordDictionary,
    ctx: &mut [usize],
    ws: &mut NeuralWorkspace,
    word: &[u8],
) -> Result<(f64, Option<u32>), CodecError> {
    model.forward_cdf(ctx, ws);
    let total = (1u32 << model.cdf_bits) as f64;
    let dict_id = dict.lookup(word);
    if let Some(sym) = dict_id {
        if let Ok(pos) = model
            .sparse_leaf_map
            .binary_search_by_key(&sym, |&(s, _)| s)
        {
            let idx = model.sparse_leaf_map[pos].1 as usize;
            let freq = ws.freqs[idx] as f64;
            push_ctx(ctx, idx);
            return Ok((-log2_f64(freq / total), Some(sym)));
        }
    }
    let esc_idx = model.escape_leaf.ok_or(CodecError::InvalidCodeword)?;
    let freq = ws.freqs[esc_idx] as f64;
    push_ctx(ctx, esc_idx);
    Ok((
        -log2_f64(freq / total) + (raw_word_bit_len(word) as f64),
        dict_id,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_std_math_accuracy() {
        for &x in &[-5.0f32, -1.0, -0.25, 0.0, 0.25, 1.0, 3.5, 10.0] {
            let e = exp_f32(x);
            let expected = x.exp();
            let rel = (e - expected).abs() / expected.max(1e-6);
            assert!(rel < 1e-4, "exp({}) = {}, expected {}", x, e, expected);
        }
        for &x in &[0.0f32, 0.01, 0.5, 1.0, 2.0, 16.0, 1234.5] {
            let s = sqrt_f32(x);
            let expected = x.sqrt();
            let rel = (s - expected).abs() / expected.max(1e-6);
            assert!(rel < 1e-5, "sqrt({}) = {}, expected {}", x, s, expected);
        }
        for &x in &[-4.0f32, -1.0, -0.1, 0.0, 0.1, 1.0, 4.0] {
            let t = tanh_f32(x);
            let expected = x.tanh();
            assert!(
                (t - expected).abs() < 1e-4,
                "tanh({}) = {}, expected {}",
                x,
                t,
                expected
            );
        }
    }

    #[test]
    fn finite_difference_gradient_check_mlp_and_attention() {
        for &(num_layers, attention_layers, act) in &[
            (1, 0, NeuralActivation::Relu),
            (2, 0, NeuralActivation::Tanh),
            (3, 1, NeuralActivation::Gelu),
            (2, 1, NeuralActivation::Silu),
        ] {
            let cfg = NeuralConfig {
                num_layers,
                attention_layers,
                num_heads: 2,
                context_len: 3,
                embed_dim: 4,
                hidden_dim: 8,
                activation: act,
                learning_rate: 0.01,
                epochs: 1,
                batch_size: 4,
                weight_decay: 0.0,
                seed: 123,
                cdf_bits: 12,
            };
            let leaves: Vec<CodeLeaf> = (0..6).map(CodeLeaf::Symbol).collect();
            let mut rng = SplitMix64::new(cfg.seed);
            let d = cfg.embed_dim;
            let c = cfg.context_len;
            let h = cfg.hidden_dim;
            let v = leaves.len();

            let mut mlp_layers = vec![LinearLayer::new(c * d, h, &mut rng)];
            for _ in 1..num_layers {
                mlp_layers.push(LinearLayer::new(h, h, &mut rng));
            }
            let mut model = NeuralModel {
                config: cfg.clone(),
                leaves,
                cdf_bits: 12,
                token_emb: (0..((v + 1) * d))
                    .map(|_| rng.next_signed_f32() * 0.3)
                    .collect(),
                pos_emb: (0..(c * d)).map(|_| rng.next_signed_f32() * 0.3).collect(),
                attention: if attention_layers == 1 {
                    Some(AttentionWeights::new(d, 2, &mut rng))
                } else {
                    None
                },
                mlp_layers,
                lm_head: LinearLayer::new(h, v, &mut rng),
                final_train_loss: 0.0,
                quantized_int8: false,
                dense_leaf_map: None,
                sparse_leaf_map: Vec::new(),
                intervals: Vec::new(),
                eos_leaf: None,
                escape_leaf: None,
            };

            let ctx = [0usize, 2, 4];
            let target = 3usize;
            let mut ws = model.new_workspace();
            let mut grads = GradBuffers::new(&model);
            model.forward_probs(&ctx, &mut ws);
            backward_sample(&model, &ctx, target, &ws, &mut grads);

            let eps = 1e-3f32;
            let ln2 = core::f64::consts::LN_2;

            // Check a sample of parameters across token_emb, attention, mlp, lm_head
            let check_param = |m: &mut NeuralModel,
                               get_mut: fn(&mut NeuralModel, usize) -> &mut f32,
                               idx: usize,
                               analytic: f32,
                               name: &str| {
                let mut w = m.new_workspace();
                let orig = *get_mut(m, idx);
                *get_mut(m, idx) = orig + eps;
                m.forward_probs(&ctx, &mut w);
                let l_plus = -log2_f64(w.probs[target] as f64) * ln2;
                *get_mut(m, idx) = orig - eps;
                m.forward_probs(&ctx, &mut w);
                let l_minus = -log2_f64(w.probs[target] as f64) * ln2;
                *get_mut(m, idx) = orig;
                let numeric = ((l_plus - l_minus) / (2.0 * eps as f64)) as f32;
                let diff = (analytic - numeric).abs();
                assert!(
                    diff < 2e-2,
                    "grad mismatch for {} (layers={}, attn={}, act={:?}): analytic={}, numeric={}, diff={}",
                    name, num_layers, attention_layers, act, analytic, numeric, diff
                );
            };

            check_param(
                &mut model,
                |m, i| &mut m.token_emb[i],
                2 * d + 1,
                grads.token_emb[2 * d + 1],
                "token_emb",
            );
            check_param(
                &mut model,
                |m, i| &mut m.pos_emb[i],
                d + 2,
                grads.pos_emb[d + 2],
                "pos_emb",
            );
            check_param(
                &mut model,
                |m, i| &mut m.mlp_layers[0].weight[i],
                5,
                grads.mlp_w[0][5],
                "mlp0.w",
            );
            check_param(
                &mut model,
                |m, i| &mut m.lm_head.weight[i],
                7,
                grads.lm_w[7],
                "lm_head.w",
            );
            if attention_layers == 1 {
                check_param(
                    &mut model,
                    |m, i| &mut m.attention.as_mut().unwrap().wq[i],
                    3,
                    grads.attn_wq[3],
                    "attn.wq",
                );
                check_param(
                    &mut model,
                    |m, i| &mut m.attention.as_mut().unwrap().wk[i],
                    5,
                    grads.attn_wk[5],
                    "attn.wk",
                );
                check_param(
                    &mut model,
                    |m, i| &mut m.attention.as_mut().unwrap().wv[i],
                    6,
                    grads.attn_wv[6],
                    "attn.wv",
                );
                check_param(
                    &mut model,
                    |m, i| &mut m.attention.as_mut().unwrap().wo[i],
                    2,
                    grads.attn_wo[2],
                    "attn.wo",
                );
                check_param(
                    &mut model,
                    |m, i| &mut m.attention.as_mut().unwrap().norm_gamma[i],
                    1,
                    grads.attn_gamma[1],
                    "attn.gamma",
                );
            }
        }
    }

    #[test]
    fn quantize_probs_sums_exactly() {
        let probs = [0.5f32, 0.25, 0.125, 0.124, 0.001];
        let mut freqs = [0u16; 5];
        let mut cdf = [0u32; 6];
        quantize_probs_to_cdf(&probs, 14, &mut freqs, &mut cdf);
        assert_eq!(cdf[5], 1u32 << 14);
        assert!(freqs.iter().all(|&f| f >= 1));
    }

    #[test]
    fn neural_int8_quantization_roundtrip_and_shrink() {
        use crate::{CompiledCodec, Framing};

        let corpus = b"The United States is a country in North America. \
                       The United States declared independence in 1776. \
                       North America contains the United States and Canada. ";
        let mut cfg = NeuralConfig::small_attention();
        cfg.epochs = 4;
        let codec_f32 =
            CompiledCodec::train_neural_bytes(corpus, cfg, Framing::EosDelimited).unwrap();
        let bytes_f32 = codec_f32.to_bytes();

        let codec_q8 = codec_f32.clone().quantize_neural_int8().unwrap();
        let bytes_q8 = codec_q8.to_bytes();

        // INT8 should shrink serialized .ecdc by > 3.2x
        assert!(
            bytes_q8.len() * 3 < bytes_f32.len(),
            "expected >3x INT8 shrink: f32={} B, q8={} B",
            bytes_f32.len(),
            bytes_q8.len()
        );

        let reloaded = CompiledCodec::from_bytes(&bytes_q8).unwrap();
        assert!(reloaded.neural_model().unwrap().is_quantized_int8());

        // Exact lossless round-trip + near-identical compression ratio
        let enc_f32 = codec_f32.encode_bytes_eos(corpus).unwrap();
        let enc_q8 = reloaded.encode_bytes_eos(corpus).unwrap();
        let dec_q8 = reloaded.decode_bytes_eos(&enc_q8).unwrap();
        assert_eq!(dec_q8.as_slice(), corpus.as_slice());
        assert!(
            (enc_q8.len() as isize - enc_f32.len() as isize).abs() <= 8,
            "INT8 compression drift too large: f32={} B, q8={} B",
            enc_f32.len(),
            enc_q8.len()
        );
    }
}
