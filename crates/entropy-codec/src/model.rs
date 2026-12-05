use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use crate::alphabet::{AlphabetKind, WordDictionary, OOV_WORD_SYM};
use crate::error::CodecError;

/// Smoothing strategy for handling unseen symbols in a Markov state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmoothingStrategy {
    /// Adds `alpha` pseudo-count to unseen symbols/intervals (dense bytes) or backoff mass.
    Laplace { alpha: u64 },
    /// Interpolates each state's distribution with its parent (shorter-suffix) state.
    WittenBell,
    /// Keeps observed symbols and allocates explicit escape/interval mass for unseen symbols.
    EscapeBackoff,
}

impl Default for SmoothingStrategy {
    fn default() -> Self {
        SmoothingStrategy::WittenBell
    }
}

/// Configuration for training an $n$-gram Markov model (`order = n - 1`).
#[derive(Debug, Clone)]
pub struct MarkovConfig {
    pub alphabet: AlphabetKind,
    /// Markov context order `k` (`0` = unigram, `1` = bigram, `2` = trigram, etc.).
    pub order: usize,
    /// Maximum number of Markov context states to retain (including root state 0).
    pub max_states: usize,
    /// Minimum observations required for a non-root context state to be retained.
    pub min_context_count: u64,
    /// Maximum distinct frequent symbols explicitly tracked per state in sparse alphabets.
    pub max_symbols_per_state: usize,
    /// Distribution smoothing strategy.
    pub smoothing: SmoothingStrategy,
}

impl Default for MarkovConfig {
    fn default() -> Self {
        Self {
            alphabet: AlphabetKind::Bytes,
            order: 1,
            max_states: 256,
            min_context_count: 4,
            max_symbols_per_state: 256,
            smoothing: SmoothingStrategy::WittenBell,
        }
    }
}

impl MarkovConfig {
    pub fn bytes(order: usize) -> Self {
        Self {
            alphabet: AlphabetKind::Bytes,
            order,
            ..Self::default()
        }
    }

    pub fn utf8(order: usize) -> Self {
        Self {
            alphabet: AlphabetKind::Utf8,
            order,
            max_states: 512,
            max_symbols_per_state: 256,
            ..Self::default()
        }
    }

    pub fn tokens(vocab_size: u32, order: usize) -> Self {
        Self {
            alphabet: AlphabetKind::Tokens { vocab_size },
            order,
            max_states: 512,
            max_symbols_per_state: 256,
            ..Self::default()
        }
    }

    pub fn words(vocab_size: u32, order: usize) -> Self {
        Self {
            alphabet: AlphabetKind::Words { vocab_size },
            order,
            max_states: if order == 0 { 1 } else { 128 },
            min_context_count: 4,
            max_symbols_per_state: (vocab_size as usize).max(256),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Default)]
struct RawStateCounts {
    total: u64,
    eos_count: u64,
    symbols: BTreeMap<u32, u64>,
}

/// Streaming $n$-gram frequency collector that builds a pruned `MarkovModel`.
#[derive(Debug, Clone)]
pub struct MarkovTrainer {
    config: MarkovConfig,
    contexts: BTreeMap<Vec<u32>, RawStateCounts>,
    total_symbols: u64,
    total_sequences: u64,
}

impl MarkovTrainer {
    pub fn new(config: MarkovConfig) -> Result<Self, CodecError> {
        if config.max_states == 0 {
            return Err(CodecError::InvalidConfig("max_states must be >= 1"));
        }
        if config.max_symbols_per_state == 0 {
            return Err(CodecError::InvalidConfig(
                "max_symbols_per_state must be >= 1",
            ));
        }
        Ok(Self {
            config,
            contexts: BTreeMap::new(),
            total_symbols: 0,
            total_sequences: 0,
        })
    }

    /// Feeds a byte sequence as one training document/record.
    pub fn feed_bytes(&mut self, data: &[u8]) {
        let syms: Vec<u32> = data.iter().map(|&b| b as u32).collect();
        self.feed_symbols(&syms);
    }

    /// Feeds a UTF-8 string as a sequence of Unicode scalar value symbols.
    pub fn feed_str(&mut self, text: &str) {
        let syms: Vec<u32> = text.chars().map(|c| c as u32).collect();
        self.feed_symbols(&syms);
    }

    /// Feeds raw bytes segmented into prefix-free words using `dict` (OOV words become `OOV_WORD_SYM`).
    pub fn feed_words(&mut self, data: &[u8], dict: &WordDictionary) {
        let syms = dict.encode_to_symbols(data);
        self.feed_symbols(&syms);
    }

    /// Feeds an arbitrary symbol sequence as one training document/record.
    pub fn feed_symbols(&mut self, symbols: &[u32]) {
        self.total_sequences += 1;
        let order = self.config.order;

        for i in 0..symbols.len() {
            let sym = symbols[i];
            self.total_symbols += 1;
            let max_ctx_len = order.min(i);
            for ctx_len in 0..=max_ctx_len {
                let ctx = &symbols[i - ctx_len..i];
                let entry = self.contexts.entry(ctx.to_vec()).or_default();
                entry.total += 1;
                *entry.symbols.entry(sym).or_insert(0) += 1;
            }
        }

        // Record EOS transition at end of sequence for every suffix context
        let max_ctx_len = order.min(symbols.len());
        for ctx_len in 0..=max_ctx_len {
            let ctx = &symbols[symbols.len() - ctx_len..];
            let entry = self.contexts.entry(ctx.to_vec()).or_default();
            entry.total += 1;
            entry.eos_count += 1;
        }
    }

    pub fn total_symbols(&self) -> u64 {
        self.total_symbols
    }

    pub fn total_sequences(&self) -> u64 {
        self.total_sequences
    }

    /// Prunes contexts and builds an immutable, deterministic `MarkovModel`.
    pub fn build(&self) -> Result<MarkovModel, CodecError> {
        if self.total_symbols == 0 && self.total_sequences == 0 {
            return Err(CodecError::EmptyModel);
        }

        // State 0 is always the root (empty context).
        let mut selected: Vec<Vec<u32>> = vec![Vec::new()];
        if self.config.order > 0 && self.config.max_states > 1 {
            let mut candidates: Vec<(&Vec<u32>, u64)> = self
                .contexts
                .iter()
                .filter(|(ctx, counts)| {
                    !ctx.is_empty()
                        && counts.total >= self.config.min_context_count
                        && !ctx.contains(&OOV_WORD_SYM)
                })
                .map(|(ctx, counts)| (ctx, counts.total))
                .collect();

            // Highest frequency first; tie-break by shorter context then lexicographically
            candidates.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| a.0.len().cmp(&b.0.len()))
                    .then_with(|| a.0.cmp(b.0))
            });

            let limit = self.config.max_states - 1;
            for (ctx, _) in candidates.into_iter().take(limit) {
                selected.push(ctx.clone());
            }
        }

        let mut ctx_to_id: BTreeMap<Vec<u32>, u32> = BTreeMap::new();
        for (id, ctx) in selected.iter().enumerate() {
            ctx_to_id.insert(ctx.clone(), id as u32);
        }

        let mut states = Vec::with_capacity(selected.len());
        for (id, ctx) in selected.iter().enumerate() {
            let raw = self.contexts.get(ctx).cloned().unwrap_or_default();
            // Longest proper suffix present in ctx_to_id is the parent/backoff state
            let parent = if id == 0 {
                0
            } else {
                let mut p = 0u32;
                for start in 1..ctx.len() {
                    if let Some(&pid) = ctx_to_id.get(&ctx[start..]) {
                        p = pid;
                        break;
                    }
                }
                p
            };

            // Collect transitions only for symbols that lead to a non-root state
            // (any symbol not in `transitions` transitions to the longest suffix of `[sym]` or 0)
            let mut transitions: BTreeMap<u32, u32> = BTreeMap::new();
            if self.config.order > 0 {
                // Check all symbols observed in root or this state that could extend ctx
                let mut candidate_syms: Vec<u32> = raw.symbols.keys().copied().collect();
                if let Some(root_raw) = self.contexts.get(&Vec::new()) {
                    for &s in root_raw.symbols.keys() {
                        candidate_syms.push(s);
                    }
                }
                candidate_syms.sort_unstable();
                candidate_syms.dedup();

                let mut next_ctx = Vec::with_capacity(self.config.order);
                for sym in candidate_syms {
                    if sym == OOV_WORD_SYM {
                        continue;
                    }
                    next_ctx.clear();
                    let keep = ctx.len().min(self.config.order - 1);
                    next_ctx.extend_from_slice(&ctx[ctx.len() - keep..]);
                    next_ctx.push(sym);

                    let mut target = 0u32;
                    for start in 0..next_ctx.len() {
                        if let Some(&tid) = ctx_to_id.get(&next_ctx[start..]) {
                            target = tid;
                            break;
                        }
                    }
                    if target != 0 {
                        transitions.insert(sym, target);
                    }
                }
            }

            states.push(MarkovState {
                context: ctx.clone(),
                parent,
                total: raw.total,
                eos_count: raw.eos_count,
                counts: raw.symbols,
                transitions,
            });
        }

        Ok(MarkovModel {
            config: self.config.clone(),
            states,
            ctx_to_id,
            total_symbols: self.total_symbols,
            total_sequences: self.total_sequences,
        })
    }
}

/// A single context state in a compiled `MarkovModel`.
#[derive(Debug, Clone)]
pub struct MarkovState {
    /// Suffix context symbols (oldest to newest; empty for root state 0).
    pub context: Vec<u32>,
    /// Backoff parent state index (0 for root).
    pub parent: u32,
    /// Total observations in this state (including EOS).
    pub total: u64,
    /// EOS observations in this state.
    pub eos_count: u64,
    /// Observed symbol counts in this state.
    pub counts: BTreeMap<u32, u64>,
    /// Non-zero next-state transitions `symbol -> next_state_id`.
    pub transitions: BTreeMap<u32, u32>,
}

/// Pruned, immutable $n$-gram Markov model ready for analysis or codec compilation.
#[derive(Debug, Clone)]
pub struct MarkovModel {
    pub config: MarkovConfig,
    pub states: Vec<MarkovState>,
    ctx_to_id: BTreeMap<Vec<u32>, u32>,
    pub total_symbols: u64,
    pub total_sequences: u64,
}

impl MarkovModel {
    #[inline]
    pub fn num_states(&self) -> usize {
        self.states.len()
    }

    /// Deterministically computes the next state ID from `(state, sym)`.
    #[inline]
    pub fn next_state(&self, state: u32, sym: u32) -> u32 {
        if self.config.order == 0 {
            return 0;
        }
        if let Some(&next) = self.states[state as usize].transitions.get(&sym) {
            return next;
        }
        // Fallback: check if single-symbol context `[sym]` is a state
        if let Some(&next) = self.ctx_to_id.get(&[sym][..]) {
            return next;
        }
        0
    }

    /// Computes smoothed integer weights for a given state (for compiling a codebook).
    ///
    /// Returns `(eos_weight, symbol_weights, unseen_weight)` where `symbol_weights` is
    /// sorted by ascending symbol ID.
    pub fn state_weights(&self, state_idx: usize, include_eos: bool) -> (u64, Vec<(u32, u64)>, u64) {
        let state = &self.states[state_idx];
        let root = &self.states[0];
        let is_dense_bytes = self.config.alphabet == AlphabetKind::Bytes;

        let eos_w = if include_eos {
            state.eos_count.max(1)
        } else {
            0
        };

        if is_dense_bytes {
            // Dense 256-byte alphabet: every byte gets a positive weight so no escape is needed.
            let mut weights = Vec::with_capacity(256);
            match self.config.smoothing {
                SmoothingStrategy::Laplace { alpha } => {
                    let a = alpha.max(1);
                    for b in 0..=255u32 {
                        let c = state.counts.get(&b).copied().unwrap_or(0);
                        weights.push((b, c.saturating_add(a)));
                    }
                }
                SmoothingStrategy::WittenBell => {
                    // Interpolate state counts with parent/root counts (scaled by 16 for precision)
                    let parent = &self.states[state.parent as usize];
                    let scale_state = 16u64;
                    let scale_parent = if state_idx == 0 { 0 } else { 4u64 };
                    let scale_root = if state_idx == 0 { 0 } else { 1u64 };
                    for b in 0..=255u32 {
                        let cs = state.counts.get(&b).copied().unwrap_or(0);
                        let cp = parent.counts.get(&b).copied().unwrap_or(0);
                        let cr = root.counts.get(&b).copied().unwrap_or(0);
                        let w = cs
                            .saturating_mul(scale_state)
                            .saturating_add(cp.saturating_mul(scale_parent))
                            .saturating_add(cr.saturating_mul(scale_root))
                            .max(1);
                        weights.push((b, w));
                    }
                }
                SmoothingStrategy::EscapeBackoff => {
                    for b in 0..=255u32 {
                        let c = state.counts.get(&b).copied().unwrap_or(0);
                        weights.push((b, c.max(1)));
                    }
                }
            }
            return (eos_w, weights, 0);
        }

        if matches!(self.config.alphabet, AlphabetKind::Words { .. }) {
            let mut oov_w = state
                .counts
                .get(&OOV_WORD_SYM)
                .copied()
                .unwrap_or(0)
                .saturating_mul(8);
            let mut combined: BTreeMap<u32, u64> = BTreeMap::new();
            for (&sym, &c) in &state.counts {
                if sym == OOV_WORD_SYM {
                    continue;
                }
                *combined.entry(sym).or_insert(0) += c.saturating_mul(8);
            }
            if state_idx != 0 && self.config.smoothing == SmoothingStrategy::WittenBell {
                for (&sym, &c) in &root.counts {
                    if sym == OOV_WORD_SYM {
                        oov_w = oov_w.saturating_add(c);
                    } else {
                        *combined.entry(sym).or_insert(0) += c;
                    }
                }
            }

            let limit = if state_idx == 0 {
                self.config.max_symbols_per_state
            } else {
                self.config.max_symbols_per_state.min(512)
            };
            let mut ranked: Vec<(u32, u64)> = combined.into_iter().collect();
            if ranked.len() > limit {
                ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for &(_, dropped_w) in &ranked[limit..] {
                    oov_w = oov_w.saturating_add(dropped_w);
                }
                ranked.truncate(limit);
            }
            ranked.sort_by_key(|&(sym, _)| sym);

            let unseen_w = oov_w.max(1);
            return (eos_w, ranked, unseen_w);
        }

        // Sparse large alphabet (UTF-8 or LLM tokens): retain up to `max_symbols_per_state`
        // most frequent symbols (interpolated with root if needed) and assign unseen mass.
        let mut combined: BTreeMap<u32, u64> = BTreeMap::new();
        for (&sym, &c) in &state.counts {
            *combined.entry(sym).or_insert(0) += c.saturating_mul(8);
        }
        if state_idx != 0 && self.config.smoothing == SmoothingStrategy::WittenBell {
            for (&sym, &c) in &root.counts {
                *combined.entry(sym).or_insert(0) += c;
            }
        }

        let mut ranked: Vec<(u32, u64)> = combined.into_iter().collect();
        if ranked.len() > self.config.max_symbols_per_state {
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked.truncate(self.config.max_symbols_per_state);
        }
        // Sort by ascending symbol ID (required for alphabetic codes and binary search)
        ranked.sort_by_key(|&(sym, _)| sym);

        let unseen_w = (ranked.len() as u64).max(1);
        (eos_w, ranked, unseen_w)
    }
}
