use crate::alphabet::{AlphabetKind, WordDictionary, MAX_WORD_LEN};
use crate::arith::{MAX_CDF_BITS, MIN_CDF_BITS};
use crate::code::{mix_fuzzy_seed, CodeLeaf, CodeStrategy, Codebook, Codeword};
use crate::codec::{CodecBackend, CompiledCodec, Framing};
use crate::error::CodecError;
use crate::lz77::{Lz77Config, MAX_LZ77_PRESET_DICT_LEN};
use crate::neural::{AttentionWeights, LinearLayer, NeuralActivation, NeuralConfig, NeuralModel};
use alloc::vec::Vec;

const MAGIC: &[u8; 4] = b"ECDC";
const FORMAT_VERSION_V1: u8 = 1;
const FORMAT_VERSION_V2: u8 = 2;
const FORMAT_VERSION_V3: u8 = 3;
const FLAG_LZ77_ENABLED: u8 = 1 << 5;
const FLAG_LZ77_PRESET_DICT: u8 = 1 << 6;
const FLAG_LOCAL_OVERLAY: u8 = 1 << 7;

impl CompiledCodec {
    /// Serializes this compiled codec into the versioned `.ecdc` binary format with CRC-32 integrity check.
    ///
    /// Prefix-free strategies (`CanonicalHuffman`, `GilbertMoore`, `GarsiaWachs`) emit v1 for
    /// backward compatibility; `Arithmetic` and `Range` emit v2 with quantized CDF frequencies.
    pub fn to_bytes(&self) -> Vec<u8> {
        let num_states = self.num_states();
        let mut out = Vec::with_capacity(256 + num_states * 64);

        let is_v2 = self.strategy.is_arithmetic() || self.strategy == CodeStrategy::FuzzyHuffman;
        let is_v3 = self.strategy.is_neural();
        let version = if is_v3 {
            FORMAT_VERSION_V3
        } else if is_v2 {
            FORMAT_VERSION_V2
        } else {
            FORMAT_VERSION_V1
        };

        // Header
        out.extend_from_slice(MAGIC);
        out.push(version);

        let strategy_id = match self.strategy {
            CodeStrategy::CanonicalHuffman => 0u8,
            CodeStrategy::GilbertMoore => 1u8,
            CodeStrategy::GarsiaWachs => 2u8,
            CodeStrategy::Arithmetic => 3u8,
            CodeStrategy::Range => 4u8,
            CodeStrategy::Neural => 5u8,
            CodeStrategy::FuzzyHuffman => 6u8,
        };
        let strategy_bits = if is_v2 || is_v3 { 0u8 } else { strategy_id };
        let (alpha_bits, vocab_size) = match self.alphabet {
            AlphabetKind::Bytes => (0u8, 0u32),
            AlphabetKind::Utf8 => (1u8, 0u32),
            AlphabetKind::Tokens { vocab_size } => (2u8, vocab_size),
            AlphabetKind::Words { vocab_size } => (3u8, vocab_size),
        };
        let eos_bit = if self.framing == Framing::EosDelimited {
            1u8
        } else {
            0u8
        };
        let lz77_bit = if self.lz77.is_some() {
            FLAG_LZ77_ENABLED
        } else {
            0u8
        };
        let preset_dict = self.lz77_preset_dict();
        let preset_bit = if self.lz77.is_some() && !preset_dict.is_empty() {
            FLAG_LZ77_PRESET_DICT
        } else {
            0u8
        };
        let overlay_bit = if self.local_overlay {
            FLAG_LOCAL_OVERLAY
        } else {
            0u8
        };
        let flags = eos_bit
            | (strategy_bits << 1)
            | (alpha_bits << 3)
            | lz77_bit
            | preset_bit
            | overlay_bit;

        out.push(flags);
        out.push(self.order.min(255) as u8);
        out.push(self.max_code_len);
        out.push(self.root_bits);
        if is_v2 || is_v3 {
            out.push(strategy_id);
            out.push(self.cdf_bits);
            let q_flag = match &self.backend {
                CodecBackend::Neural(m) if m.quantized_int8 => 1u8,
                _ => 0u8,
            };
            out.push(q_flag);
        } else {
            out.extend_from_slice(&[0u8; 3]); // reserved
        }
        out.extend_from_slice(&vocab_size.to_le_bytes());
        out.extend_from_slice(&(num_states as u32).to_le_bytes());
        out.extend_from_slice(&(self.single_sym_states.len() as u32).to_le_bytes());

        // Optional LZ77 sliding-window configuration block (11 bytes) + optional preset dict
        if let Some(lz) = self.lz77 {
            out.extend_from_slice(&lz.window_size.to_le_bytes());
            out.extend_from_slice(&lz.min_match.to_le_bytes());
            out.extend_from_slice(&lz.max_match.to_le_bytes());
            out.extend_from_slice(&lz.max_chain.to_le_bytes());
            out.push(if lz.lazy_match { 1u8 } else { 0u8 });
            if !preset_dict.is_empty() {
                out.extend_from_slice(&(preset_dict.len() as u32).to_le_bytes());
                out.extend_from_slice(preset_dict);
            }
        }

        // Single-symbol fallback states
        for &(sym, st_id) in &self.single_sym_states {
            out.extend_from_slice(&sym.to_le_bytes());
            out.extend_from_slice(&st_id.to_le_bytes());
        }

        // Embedded frequent-word dictionary (for AlphabetKind::Words)
        if matches!(self.alphabet, AlphabetKind::Words { .. }) {
            if let Some(ref dict) = self.word_dict {
                for word in dict.entries() {
                    out.push(word.len() as u8);
                    out.extend_from_slice(word);
                }
            }
        }

        // Per-state payload and transitions
        match &self.backend {
            CodecBackend::Prefix(states) => {
                if self.strategy == CodeStrategy::FuzzyHuffman {
                    out.extend_from_slice(&self.fuzzy_seed.to_le_bytes());
                }
                let store_explicit_bits = self.strategy == CodeStrategy::GilbertMoore;
                for st in states {
                    let entries = &st.codebook.entries;
                    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
                    for &(leaf, cw) in entries {
                        write_leaf(&mut out, leaf);
                        out.push(cw.len);
                        if store_explicit_bits {
                            out.extend_from_slice(&cw.bits.to_le_bytes());
                        }
                    }

                    out.extend_from_slice(&(st.transitions.len() as u32).to_le_bytes());
                    for &(sym, next) in &st.transitions {
                        out.extend_from_slice(&sym.to_le_bytes());
                        out.extend_from_slice(&next.to_le_bytes());
                    }
                }
            }
            CodecBackend::Arithmetic(states) => {
                for st in states {
                    out.extend_from_slice(&(st.leaves.len() as u32).to_le_bytes());
                    for (&leaf, &freq) in st.leaves.iter().zip(st.freqs.iter()) {
                        write_leaf(&mut out, leaf);
                        out.extend_from_slice(&freq.to_le_bytes());
                    }

                    out.extend_from_slice(&(st.transitions.len() as u32).to_le_bytes());
                    for &(sym, next) in &st.transitions {
                        out.extend_from_slice(&sym.to_le_bytes());
                        out.extend_from_slice(&next.to_le_bytes());
                    }
                }
            }
            CodecBackend::Neural(model) => {
                let cfg = &model.config;
                out.push(cfg.num_layers as u8);
                out.push(cfg.attention_layers as u8);
                out.push(cfg.num_heads as u8);
                out.push(cfg.context_len as u8);
                out.extend_from_slice(&(cfg.embed_dim as u16).to_le_bytes());
                out.extend_from_slice(&(cfg.hidden_dim as u16).to_le_bytes());
                out.push(cfg.activation.to_id());
                out.extend_from_slice(&cfg.learning_rate.to_le_bytes());
                out.extend_from_slice(&(cfg.epochs as u16).to_le_bytes());
                out.extend_from_slice(&(cfg.batch_size as u16).to_le_bytes());
                out.extend_from_slice(&cfg.weight_decay.to_le_bytes());
                out.extend_from_slice(&cfg.seed.to_le_bytes());
                out.extend_from_slice(&model.final_train_loss.to_le_bytes());

                out.extend_from_slice(&(model.leaves.len() as u32).to_le_bytes());
                for &leaf in &model.leaves {
                    write_leaf(&mut out, leaf);
                }

                let write_tensor = |buf: &mut Vec<u8>, slice: &[f32]| {
                    if model.quantized_int8 {
                        write_q8_slice(buf, slice);
                    } else {
                        write_f32_slice(buf, slice);
                    }
                };

                write_tensor(&mut out, &model.token_emb);
                write_tensor(&mut out, &model.pos_emb);
                if let Some(ref attn) = model.attention {
                    write_tensor(&mut out, &attn.norm_gamma);
                    write_tensor(&mut out, &attn.wq);
                    write_tensor(&mut out, &attn.wk);
                    write_tensor(&mut out, &attn.wv);
                    write_tensor(&mut out, &attn.wo);
                }
                for layer in &model.mlp_layers {
                    write_tensor(&mut out, &layer.weight);
                    write_tensor(&mut out, &layer.bias);
                }
                write_tensor(&mut out, &model.lm_head.weight);
                write_tensor(&mut out, &model.lm_head.bias);
            }
        }

        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Deserializes and validates a `CompiledCodec` from `.ecdc` (v1 or v2) bytes.
    pub fn from_bytes(data: &[u8]) -> Result<Self, CodecError> {
        if data.len() < 28 {
            return Err(CodecError::InvalidFormat("file too short"));
        }
        let payload = &data[..data.len() - 4];
        let expected_crc = u32::from_le_bytes([
            data[data.len() - 4],
            data[data.len() - 3],
            data[data.len() - 2],
            data[data.len() - 1],
        ]);
        if crc32(payload) != expected_crc {
            return Err(CodecError::InvalidFormat("CRC-32 checksum mismatch"));
        }

        let mut cur = Reader::new(payload);
        let magic = cur.read_bytes(4)?;
        if magic != MAGIC {
            return Err(CodecError::InvalidFormat("bad magic bytes"));
        }
        let version = cur.read_u8()?;
        if version != FORMAT_VERSION_V1
            && version != FORMAT_VERSION_V2
            && version != FORMAT_VERSION_V3
        {
            return Err(CodecError::InvalidFormat("unsupported format version"));
        }

        let flags = cur.read_u8()?;
        let framing = if (flags & 1) != 0 {
            Framing::EosDelimited
        } else {
            Framing::LengthDeclared
        };
        let alpha_kind_id = (flags >> 3) & 0x03;
        let has_lz77 = (flags & FLAG_LZ77_ENABLED) != 0;
        let has_lz77_preset = (flags & FLAG_LZ77_PRESET_DICT) != 0;
        let has_local_overlay = (flags & FLAG_LOCAL_OVERLAY) != 0;

        let order = cur.read_u8()? as usize;
        let max_code_len = cur.read_u8()?;
        let root_bits = cur.read_u8()?;
        let reserved = cur.read_bytes(3)?;
        let vocab_size = cur.read_u32()?;
        let num_states = cur.read_u32()? as usize;
        let single_sym_count = cur.read_u32()? as usize;

        let (lz77, lz77_preset_dict) = if has_lz77 {
            let window_size = cur.read_u32()?;
            let min_match = cur.read_u16()?;
            let max_match = cur.read_u16()?;
            let max_chain = cur.read_u16()?;
            let lz_flags = cur.read_u8()?;
            let cfg = Lz77Config {
                window_size,
                min_match,
                max_match,
                max_chain,
                lazy_match: (lz_flags & 1) != 0,
            };
            cfg.validate()
                .map_err(|_| CodecError::InvalidFormat("invalid lz77 config in .ecdc header"))?;
            let preset = if has_lz77_preset {
                let dlen = cur.read_u32()? as usize;
                if dlen > MAX_LZ77_PRESET_DICT_LEN {
                    return Err(CodecError::InvalidFormat(
                        "lz77 preset dictionary exceeds maximum length",
                    ));
                }
                Some(cur.read_bytes(dlen)?.to_vec())
            } else {
                None
            };
            (Some(cfg), preset)
        } else {
            (None, None)
        };

        let strategy = if version == FORMAT_VERSION_V1 {
            match (flags >> 1) & 0x03 {
                0 => CodeStrategy::CanonicalHuffman,
                1 => CodeStrategy::GilbertMoore,
                2 => CodeStrategy::GarsiaWachs,
                _ => return Err(CodecError::InvalidFormat("unknown code strategy")),
            }
        } else {
            match reserved[0] {
                0 => CodeStrategy::CanonicalHuffman,
                1 => CodeStrategy::GilbertMoore,
                2 => CodeStrategy::GarsiaWachs,
                3 => CodeStrategy::Arithmetic,
                4 => CodeStrategy::Range,
                5 => CodeStrategy::Neural,
                6 => CodeStrategy::FuzzyHuffman,
                _ => return Err(CodecError::InvalidFormat("unknown v2/v3 code strategy")),
            }
        };

        if num_states == 0 || num_states > 1_000_000 {
            return Err(CodecError::InvalidFormat("invalid state count"));
        }

        let alphabet = match alpha_kind_id {
            0 => AlphabetKind::Bytes,
            1 => AlphabetKind::Utf8,
            2 => {
                if vocab_size == 0 {
                    return Err(CodecError::InvalidFormat("token vocab_size cannot be 0"));
                }
                AlphabetKind::Tokens { vocab_size }
            }
            3 => {
                if vocab_size == 0 {
                    return Err(CodecError::InvalidFormat("word vocab_size cannot be 0"));
                }
                AlphabetKind::Words { vocab_size }
            }
            _ => return Err(CodecError::InvalidFormat("unknown alphabet kind")),
        };

        let mut single_sym_states = Vec::with_capacity(single_sym_count.min(4096));
        for _ in 0..single_sym_count {
            let sym = cur.read_u32()?;
            let st_id = cur.read_u32()?;
            if (st_id as usize) >= num_states {
                return Err(CodecError::InvalidFormat("state id out of bounds"));
            }
            single_sym_states.push((sym, st_id));
        }
        single_sym_states.sort_unstable();

        let word_dict = if let AlphabetKind::Words { vocab_size } = alphabet {
            if vocab_size > 1_000_000 {
                return Err(CodecError::InvalidFormat("invalid word vocab_size"));
            }
            let mut entries = Vec::with_capacity((vocab_size as usize).min(4096));
            for _ in 0..vocab_size {
                let wlen = cur.read_u8()? as usize;
                if wlen == 0 || wlen > MAX_WORD_LEN {
                    return Err(CodecError::InvalidFormat("invalid word entry length"));
                }
                let bytes = cur.read_bytes(wlen)?;
                entries.push(bytes.to_vec());
            }
            Some(WordDictionary::from_entries(entries)?)
        } else {
            None
        };

        if strategy.is_neural() {
            let cdf_bits = reserved[1];
            if !(MIN_CDF_BITS..=MAX_CDF_BITS).contains(&cdf_bits) {
                return Err(CodecError::InvalidFormat("invalid cdf_bits in v3 header"));
            }
            let num_layers = cur.read_u8()? as usize;
            let attention_layers = cur.read_u8()? as usize;
            let num_heads = cur.read_u8()? as usize;
            let context_len = cur.read_u8()? as usize;
            let embed_dim = cur.read_u16()? as usize;
            let hidden_dim = cur.read_u16()? as usize;
            let activation = NeuralActivation::from_id(cur.read_u8()?)?;
            let learning_rate = cur.read_f32()?;
            let epochs = cur.read_u16()? as usize;
            let batch_size = cur.read_u16()? as usize;
            let weight_decay = cur.read_f32()?;
            let seed = cur.read_u64()?;
            let final_train_loss = cur.read_f32()?;

            let config = NeuralConfig {
                num_layers,
                attention_layers,
                num_heads,
                context_len,
                embed_dim,
                hidden_dim,
                activation,
                learning_rate,
                epochs,
                batch_size,
                weight_decay,
                seed,
                cdf_bits,
            };
            config
                .validate()
                .map_err(|_| CodecError::InvalidFormat("invalid neural config in v3 payload"))?;

            let num_leaves = cur.read_u32()? as usize;
            if num_leaves == 0 || num_leaves > (1usize << cdf_bits) {
                return Err(CodecError::InvalidFormat("invalid neural leaf count"));
            }
            let mut leaves = Vec::with_capacity(num_leaves.min(4096));
            for _ in 0..num_leaves {
                leaves.push(read_leaf(&mut cur)?);
            }

            let quantized_int8 = reserved[2] == 1;
            let read_tensor =
                |c: &mut Reader<'_>, expected: usize| -> Result<Vec<f32>, CodecError> {
                    if quantized_int8 {
                        read_q8_vec(c, expected)
                    } else {
                        read_f32_vec(c, expected)
                    }
                };

            let token_emb = read_tensor(&mut cur, (num_leaves + 1) * embed_dim)?;
            let pos_emb = read_tensor(&mut cur, context_len * embed_dim)?;
            let attention = if attention_layers == 1 {
                let norm_gamma = read_tensor(&mut cur, embed_dim)?;
                let wq = read_tensor(&mut cur, embed_dim * embed_dim)?;
                let wk = read_tensor(&mut cur, embed_dim * embed_dim)?;
                let wv = read_tensor(&mut cur, embed_dim * embed_dim)?;
                let wo = read_tensor(&mut cur, embed_dim * embed_dim)?;
                Some(AttentionWeights {
                    num_heads,
                    norm_gamma,
                    wq,
                    wk,
                    wv,
                    wo,
                })
            } else {
                None
            };

            let mut mlp_layers = Vec::with_capacity(num_layers);
            for l in 0..num_layers {
                let in_dim = if l == 0 {
                    context_len * embed_dim
                } else {
                    hidden_dim
                };
                let weight = read_tensor(&mut cur, hidden_dim * in_dim)?;
                let bias = read_tensor(&mut cur, hidden_dim)?;
                mlp_layers.push(LinearLayer {
                    in_dim,
                    out_dim: hidden_dim,
                    weight,
                    bias,
                });
            }

            let lm_weight = read_tensor(&mut cur, num_leaves * hidden_dim)?;
            let lm_bias = read_tensor(&mut cur, num_leaves)?;
            let lm_head = LinearLayer {
                in_dim: hidden_dim,
                out_dim: num_leaves,
                weight: lm_weight,
                bias: lm_bias,
            };

            if cur.remaining() != 0 {
                return Err(CodecError::InvalidFormat("trailing bytes in .ecdc payload"));
            }

            let mut model = NeuralModel {
                config,
                leaves,
                cdf_bits,
                token_emb,
                pos_emb,
                attention,
                mlp_layers,
                lm_head,
                final_train_loss,
                quantized_int8,
                dense_leaf_map: None,
                sparse_leaf_map: Vec::new(),
                intervals: Vec::new(),
                eos_leaf: None,
                escape_leaf: None,
            };
            model.rebuild_lookup_tables(alphabet);
            return Ok(CompiledCodec::from_neural_model(
                alphabet, framing, word_dict, model,
            ));
        }

        if strategy.is_arithmetic() {
            let cdf_bits = reserved[1];
            if !(MIN_CDF_BITS..=MAX_CDF_BITS).contains(&cdf_bits) {
                return Err(CodecError::InvalidFormat("invalid cdf_bits in v2 header"));
            }
            let mut state_parts = Vec::with_capacity(num_states.min(4096));
            for _ in 0..num_states {
                let num_leaves = cur.read_u32()? as usize;
                if num_leaves == 0 || num_leaves > 1_000_000 {
                    return Err(CodecError::InvalidFormat("invalid leaf count"));
                }
                let mut leaves = Vec::with_capacity(num_leaves.min(4096));
                let mut freqs = Vec::with_capacity(num_leaves.min(4096));
                for _ in 0..num_leaves {
                    let leaf = read_leaf(&mut cur)?;
                    let freq = cur.read_u16()?;
                    leaves.push(leaf);
                    freqs.push(freq);
                }

                let num_transitions = cur.read_u32()? as usize;
                if num_transitions > 1_000_000 {
                    return Err(CodecError::InvalidFormat("invalid transition count"));
                }
                let mut transitions = Vec::with_capacity(num_transitions.min(4096));
                for _ in 0..num_transitions {
                    let sym = cur.read_u32()?;
                    let next = cur.read_u32()?;
                    if (next as usize) >= num_states {
                        return Err(CodecError::InvalidFormat("transition target out of bounds"));
                    }
                    transitions.push((sym, next));
                }
                state_parts.push((leaves, freqs, transitions));
            }

            if cur.remaining() != 0 {
                return Err(CodecError::InvalidFormat("trailing bytes in .ecdc payload"));
            }

            let mut codec = CompiledCodec::from_arithmetic_parts(
                alphabet,
                order,
                strategy,
                framing,
                max_code_len,
                root_bits,
                cdf_bits,
                lz77,
                lz77_preset_dict,
                single_sym_states,
                word_dict,
                state_parts,
            )?;
            if has_local_overlay {
                codec = codec.with_local_overlay(true)?;
            }
            return Ok(codec);
        }

        if max_code_len == 0 || max_code_len > 24 {
            return Err(CodecError::InvalidFormat("invalid max_code_len"));
        }
        if !(4..=12).contains(&root_bits) {
            return Err(CodecError::InvalidFormat("invalid root_bits"));
        }

        let fuzzy_seed = if strategy == CodeStrategy::FuzzyHuffman {
            cur.read_u64()?
        } else {
            0
        };
        let explicit_bits = strategy == CodeStrategy::GilbertMoore;
        let mut state_parts = Vec::with_capacity(num_states.min(4096));

        for state_idx in 0..num_states {
            let num_leaves = cur.read_u32()? as usize;
            if num_leaves == 0 || num_leaves > 1_000_000 {
                return Err(CodecError::InvalidFormat("invalid leaf count"));
            }

            let codebook = if explicit_bits {
                let mut entries = Vec::with_capacity(num_leaves.min(4096));
                for _ in 0..num_leaves {
                    let leaf = read_leaf(&mut cur)?;
                    let len = cur.read_u8()?;
                    if len == 0 || len > max_code_len {
                        return Err(CodecError::InvalidFormat("invalid codeword length"));
                    }
                    let bits = cur.read_u32()?;
                    entries.push((leaf, Codeword { bits, len }));
                }
                Codebook {
                    strategy,
                    max_len: max_code_len,
                    entries,
                }
            } else {
                let mut leaf_lens = Vec::with_capacity(num_leaves.min(4096));
                for _ in 0..num_leaves {
                    let leaf = read_leaf(&mut cur)?;
                    let len = cur.read_u8()?;
                    if len == 0 || len > max_code_len {
                        return Err(CodecError::InvalidFormat("invalid codeword length"));
                    }
                    leaf_lens.push((leaf, len));
                }
                match strategy {
                    CodeStrategy::CanonicalHuffman => {
                        Codebook::from_canonical_lengths(&leaf_lens, max_code_len)?
                    }
                    CodeStrategy::FuzzyHuffman => {
                        let state_seed = mix_fuzzy_seed(fuzzy_seed, state_idx as u64);
                        Codebook::from_fuzzy_lengths(&leaf_lens, max_code_len, state_seed)?
                    }
                    CodeStrategy::GarsiaWachs => {
                        Codebook::from_alphabetic_lengths(&leaf_lens, strategy, max_code_len)?
                    }
                    _ => unreachable!(),
                }
            };

            let num_transitions = cur.read_u32()? as usize;
            if num_transitions > 1_000_000 {
                return Err(CodecError::InvalidFormat("invalid transition count"));
            }
            let mut transitions = Vec::with_capacity(num_transitions.min(4096));
            for _ in 0..num_transitions {
                let sym = cur.read_u32()?;
                let next = cur.read_u32()?;
                if (next as usize) >= num_states {
                    return Err(CodecError::InvalidFormat("transition target out of bounds"));
                }
                transitions.push((sym, next));
            }

            state_parts.push((codebook, transitions));
        }

        if cur.remaining() != 0 {
            return Err(CodecError::InvalidFormat("trailing bytes in .ecdc payload"));
        }

        CompiledCodec::from_parts(
            alphabet,
            order,
            strategy,
            framing,
            max_code_len,
            root_bits,
            fuzzy_seed,
            lz77,
            lz77_preset_dict,
            single_sym_states,
            word_dict,
            state_parts,
        )
    }
}

fn write_leaf(out: &mut Vec<u8>, leaf: CodeLeaf) {
    match leaf {
        CodeLeaf::Eos => out.push(0),
        CodeLeaf::Symbol(sym) => {
            out.push(1);
            out.extend_from_slice(&sym.to_le_bytes());
        }
        CodeLeaf::Interval { start, end } => {
            out.push(2);
            out.extend_from_slice(&start.to_le_bytes());
            out.extend_from_slice(&end.to_le_bytes());
        }
        CodeLeaf::Escape => out.push(3),
        CodeLeaf::Match => out.push(4),
    }
}

fn read_leaf(cur: &mut Reader<'_>) -> Result<CodeLeaf, CodecError> {
    match cur.read_u8()? {
        0 => Ok(CodeLeaf::Eos),
        1 => Ok(CodeLeaf::Symbol(cur.read_u32()?)),
        2 => {
            let start = cur.read_u32()?;
            let end = cur.read_u32()?;
            if start > end {
                return Err(CodecError::InvalidFormat("invalid interval range"));
            }
            Ok(CodeLeaf::Interval { start, end })
        }
        3 => Ok(CodeLeaf::Escape),
        4 => Ok(CodeLeaf::Match),
        _ => Err(CodecError::InvalidFormat("unknown leaf tag")),
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], CodecError> {
        if self.pos + n > self.data.len() {
            return Err(CodecError::InvalidFormat("unexpected EOF in .ecdc"));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, CodecError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, CodecError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, CodecError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, CodecError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, CodecError> {
        let v = f32::from_bits(self.read_u32()?);
        if !v.is_finite() {
            return Err(CodecError::InvalidFormat("non-finite float in .ecdc"));
        }
        Ok(v)
    }
}

fn write_f32_slice(out: &mut Vec<u8>, data: &[f32]) {
    out.reserve(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_q8_slice(out: &mut Vec<u8>, data: &[f32]) {
    out.reserve(4 + data.len());
    let mut max_abs = 0.0f32;
    for &x in data {
        let a = if x < 0.0 { -x } else { x };
        if a > max_abs {
            max_abs = a;
        }
    }
    let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
    let inv_scale = if max_abs == 0.0 { 0.0 } else { 127.0 / max_abs };
    out.extend_from_slice(&scale.to_le_bytes());
    for &x in data {
        let scaled = x * inv_scale;
        let q = if scaled >= 0.0 {
            (scaled + 0.5) as i32
        } else {
            (scaled - 0.5) as i32
        }
        .clamp(-127, 127) as i8;
        out.push(q as u8);
    }
}

fn read_q8_vec(cur: &mut Reader<'_>, len: usize) -> Result<Vec<f32>, CodecError> {
    let scale = cur.read_f32()?;
    let raw = cur.read_bytes(len)?;
    let mut out = Vec::with_capacity(len);
    for &b in raw {
        out.push((b as i8 as f32) * scale);
    }
    Ok(out)
}

fn read_f32_vec(cur: &mut Reader<'_>, len: usize) -> Result<Vec<f32>, CodecError> {
    let byte_len = len
        .checked_mul(4)
        .ok_or(CodecError::InvalidFormat("float array size overflow"))?;
    let bytes = cur.read_bytes(byte_len)?;
    let mut out = Vec::with_capacity(len);
    for chunk in bytes.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return Err(CodecError::InvalidFormat(
                "non-finite neural weight in .ecdc",
            ));
        }
        out.push(v);
    }
    Ok(out)
}

/// Standard IEEE 802.3 CRC-32 checksum (`no_std`, zero tables).
pub(crate) fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}
