use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;
use crate::alphabet::{AlphabetKind, WordDictionary, OOV_WORD_SYM};
use crate::analysis::log2_f64;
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

    #[inline]
    fn record_symbol(&mut self, ctx: &[u32], sym: u32, count: u64) {
        if let Some(entry) = self.contexts.get_mut(ctx) {
            entry.total += count;
            *entry.symbols.entry(sym).or_insert(0) += count;
        } else {
            let mut entry = RawStateCounts::default();
            entry.total = count;
            entry.symbols.insert(sym, count);
            self.contexts.insert(ctx.to_vec(), entry);
        }
    }

    #[inline]
    fn record_eos(&mut self, ctx: &[u32]) {
        if let Some(entry) = self.contexts.get_mut(ctx) {
            entry.total += 1;
            entry.eos_count += 1;
        } else {
            let mut entry = RawStateCounts::default();
            entry.total = 1;
            entry.eos_count = 1;
            self.contexts.insert(ctx.to_vec(), entry);
        }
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
                self.record_symbol(ctx, sym, 1);
            }
        }

        // Record EOS transition at end of sequence for every suffix context
        let max_ctx_len = order.min(symbols.len());
        for ctx_len in 0..=max_ctx_len {
            let ctx = &symbols[symbols.len() - ctx_len..];
            self.record_eos(ctx);
        }
    }

    /// Feeds a byte sequence with a per-position boolean attribution mask (`Lockstep` EM).
    ///
    /// Slides the $n$-gram context window across the **entire** byte stream (preserving exact
    /// cross-regime transition contexts), but only increments emission counts at positions
    /// where `mask[i]` is `true`.
    pub fn feed_bytes_masked(&mut self, data: &[u8], mask: &[bool]) {
        let syms: Vec<u32> = data.iter().map(|&b| b as u32).collect();
        self.feed_symbols_masked(&syms, mask);
    }

    /// Feeds a symbol sequence with a per-position boolean attribution mask (`Lockstep` Hard EM).
    ///
    /// Contexts are sliced from the full `symbols` stream, while emission counts are only
    /// recorded at positions where `mask.get(i) == Some(&true)`.
    pub fn feed_symbols_masked(&mut self, symbols: &[u32], mask: &[bool]) {
        self.total_sequences += 1;
        let order = self.config.order;
        let n = symbols.len().min(mask.len());
        let mut any_recorded = false;

        for i in 0..n {
            if !mask[i] {
                continue;
            }
            any_recorded = true;
            let sym = symbols[i];
            self.total_symbols += 1;
            let max_ctx_len = order.min(i);
            for ctx_len in 0..=max_ctx_len {
                let ctx = &symbols[i - ctx_len..i];
                self.record_symbol(ctx, sym, 1);
            }
        }

        if any_recorded {
            let max_ctx_len = order.min(symbols.len());
            for ctx_len in 0..=max_ctx_len {
                let ctx = &symbols[symbols.len() - ctx_len..];
                self.record_eos(ctx);
            }
        }
    }

    /// Feeds a byte sequence with per-position fractional responsibilities (`Lockstep` Soft EM).
    pub fn feed_bytes_weighted(&mut self, data: &[u8], weights: &[f64]) {
        let syms: Vec<u32> = data.iter().map(|&b| b as u32).collect();
        self.feed_symbols_weighted(&syms, weights);
    }

    /// Feeds a symbol sequence with per-position fractional responsibilities in `[0.0, 1.0]`
    /// (`Lockstep` Soft EM). Weights are deterministically quantized to fixed-point counts
    /// (scale `256`) while the rolling $n$-gram context advances across the full stream.
    pub fn feed_symbols_weighted(&mut self, symbols: &[u32], weights: &[f64]) {
        const WEIGHT_SCALE: f64 = 256.0;
        self.total_sequences += 1;
        let order = self.config.order;
        let n = symbols.len().min(weights.len());
        let mut any_recorded = false;

        for i in 0..n {
            let w = weights[i];
            if !(w > 0.0) || !w.is_finite() {
                continue;
            }
            let count = ((w.clamp(0.0, 1.0) * WEIGHT_SCALE) + 0.5) as u64;
            if count == 0 {
                continue;
            }
            any_recorded = true;
            let sym = symbols[i];
            self.total_symbols += count;
            let max_ctx_len = order.min(i);
            for ctx_len in 0..=max_ctx_len {
                let ctx = &symbols[i - ctx_len..i];
                self.record_symbol(ctx, sym, count);
            }
        }

        if any_recorded {
            let max_ctx_len = order.min(symbols.len());
            for ctx_len in 0..=max_ctx_len {
                let ctx = &symbols[symbols.len() - ctx_len..];
                self.record_eos(ctx);
            }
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
            let mut candidates: Vec<(&Vec<u32>, f64, u64)> = self
                .contexts
                .iter()
                .filter(|(ctx, counts)| {
                    !ctx.is_empty()
                        && counts.total >= self.config.min_context_count
                        && !ctx.contains(&OOV_WORD_SYM)
                })
                .map(|(ctx, counts)| {
                    // Information gain (bits saved) over immediate suffix parent `ctx[1..]`:
                    // sum_x c(x) * log2((c(x) / N_ctx) / (c_parent(x) / N_parent))
                    let parent = self.contexts.get(&ctx[1..]);
                    let gain = if let Some(p) = parent {
                        if counts.total > 0 && p.total > 0 {
                            let log_n_ratio =
                                log2_f64(p.total as f64) - log2_f64(counts.total as f64);
                            let mut g = 0.0f64;
                            for (&sym, &c) in &counts.symbols {
                                if c > 0 {
                                    let pc = p.symbols.get(&sym).copied().unwrap_or(c).max(1);
                                    g += (c as f64)
                                        * (log2_f64(c as f64) - log2_f64(pc as f64) + log_n_ratio);
                                }
                            }
                            if counts.eos_count > 0 {
                                let pe = p.eos_count.max(counts.eos_count).max(1);
                                g += (counts.eos_count as f64)
                                    * (log2_f64(counts.eos_count as f64)
                                        - log2_f64(pe as f64)
                                        + log_n_ratio);
                            }
                            if g > 0.0 { g } else { 0.0 }
                        } else {
                            0.0
                        }
                    } else {
                        counts.total as f64
                    };
                    (ctx, gain, counts.total)
                })
                .collect();

            // Highest information gain first; tie-break by count, shorter context, then lexicographically
            candidates.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| a.0.len().cmp(&b.0.len()))
                    .then_with(|| a.0.cmp(b.0))
            });

            // Prefix-closed selection so every retained context is reachable from state 0.
            let mut selected_set: BTreeSet<Vec<u32>> = BTreeSet::new();
            selected_set.insert(Vec::new());
            for (ctx, _, _) in candidates {
                if selected.len() >= self.config.max_states {
                    break;
                }
                if selected_set.contains(ctx) {
                    continue;
                }
                let mut missing: Vec<Vec<u32>> = Vec::new();
                for len in 1..=ctx.len() {
                    let prefix = &ctx[..len];
                    if !selected_set.contains(prefix) {
                        missing.push(prefix.to_vec());
                    }
                }
                if selected.len() + missing.len() <= self.config.max_states {
                    for m in missing {
                        selected_set.insert(m.clone());
                        selected.push(m);
                    }
                }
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

    /// Walks the backoff chain `[state_idx, parent, ..., 0]` without cycles.
    fn backoff_chain(&self, state_idx: usize) -> Vec<usize> {
        let mut chain = Vec::new();
        let mut cur = state_idx;
        loop {
            chain.push(cur);
            if cur == 0 {
                break;
            }
            let p = self.states[cur].parent as usize;
            if p == cur || chain.len() > self.states.len() {
                break;
            }
            cur = p;
        }
        chain
    }

    /// Computes smoothed integer weights for a given state (for compiling a codebook).
    ///
    /// Returns `(eos_weight, symbol_weights, unseen_weight)` where `symbol_weights` is
    /// sorted by ascending symbol ID.
    pub fn state_weights(&self, state_idx: usize, include_eos: bool) -> (u64, Vec<(u32, u64)>, u64) {
        const WB_SCALE: u128 = 1u128 << 30;

        let state = &self.states[state_idx];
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
                    return (eos_w, weights, 0);
                }
                SmoothingStrategy::WittenBell => {
                    // Recursive Witten-Bell interpolation down the backoff chain:
                    // P_wb(x | s) = c_s(x) / (N_s + T_s) + (T_s / (N_s + T_s)) * P_wb(x | parent(s))
                    let chain = self.backoff_chain(state_idx);
                    let mut acc = [0u128; 256];
                    let mut eos_acc = 0u128;
                    let mut remaining = WB_SCALE;

                    for &idx in &chain {
                        let st = &self.states[idx];
                        let sym_total: u64 = st.counts.values().copied().sum();
                        let eos_c = if include_eos { st.eos_count } else { 0 };
                        let n_s = sym_total.saturating_add(eos_c);
                        let t_s = (st.counts.len() as u64)
                            .saturating_add(if eos_c > 0 { 1 } else { 0 });
                        if n_s == 0 {
                            continue;
                        }
                        let denom = (n_s as u128) + (t_s as u128);
                        for (&b, &c) in &st.counts {
                            if b < 256 {
                                acc[b as usize] += remaining * (c as u128) / denom;
                            }
                        }
                        if eos_c > 0 {
                            eos_acc += remaining * (eos_c as u128) / denom;
                        }
                        remaining = remaining * (t_s as u128) / denom;
                    }

                    let uniform_slots: u128 = if include_eos { 257 } else { 256 };
                    let per_slot = remaining / uniform_slots;
                    for b in 0..256 {
                        acc[b] += per_slot;
                    }
                    if include_eos {
                        eos_acc += per_slot;
                    }

                    for b in 0..=255u32 {
                        weights.push((b, (acc[b as usize] as u64).max(1)));
                    }
                    let wb_eos_w = if include_eos {
                        (eos_acc as u64).max(1)
                    } else {
                        0
                    };
                    return (wb_eos_w, weights, 0);
                }
                SmoothingStrategy::EscapeBackoff => {
                    for b in 0..=255u32 {
                        let c = state.counts.get(&b).copied().unwrap_or(0);
                        weights.push((b, c.max(1)));
                    }
                    return (eos_w, weights, 0);
                }
            }
        }

        if matches!(self.config.alphabet, AlphabetKind::Words { .. }) {
            let mut combined: BTreeMap<u32, u64> = BTreeMap::new();
            let (final_eos_w, mut oov_w) =
                if self.config.smoothing == SmoothingStrategy::WittenBell {
                    let chain = self.backoff_chain(state_idx);
                    let mut acc: BTreeMap<u32, u128> = BTreeMap::new();
                    let mut oov_acc = 0u128;
                    let mut eos_acc = 0u128;
                    let mut remaining = WB_SCALE;

                    for &idx in &chain {
                        let st = &self.states[idx];
                        let sym_total: u64 = st.counts.values().copied().sum();
                        let eos_c = if include_eos { st.eos_count } else { 0 };
                        let n_s = sym_total.saturating_add(eos_c);
                        let t_s = (st.counts.len() as u64)
                            .saturating_add(if eos_c > 0 { 1 } else { 0 });
                        if n_s == 0 {
                            continue;
                        }
                        let denom = (n_s as u128) + (t_s as u128);
                        for (&sym, &c) in &st.counts {
                            let w = remaining * (c as u128) / denom;
                            if sym == OOV_WORD_SYM {
                                oov_acc += w;
                            } else {
                                *acc.entry(sym).or_insert(0) += w;
                            }
                        }
                        if eos_c > 0 {
                            eos_acc += remaining * (eos_c as u128) / denom;
                        }
                        remaining = remaining * (t_s as u128) / denom;
                    }
                    oov_acc += remaining;

                    for (sym, w) in acc {
                        let w64 = w as u64;
                        if w64 > 0 {
                            combined.insert(sym, w64);
                        }
                    }
                    let wb_eos = if include_eos {
                        (eos_acc as u64).max(1)
                    } else {
                        0
                    };
                    (wb_eos, oov_acc as u64)
                } else {
                    let oov_raw = state
                        .counts
                        .get(&OOV_WORD_SYM)
                        .copied()
                        .unwrap_or(0)
                        .saturating_mul(8);
                    for (&sym, &c) in &state.counts {
                        if sym != OOV_WORD_SYM {
                            *combined.entry(sym).or_insert(0) += c.saturating_mul(8);
                        }
                    }
                    (eos_w, oov_raw)
                };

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
            return (final_eos_w, ranked, unseen_w);
        }

        // Sparse large alphabet (UTF-8 or LLM tokens): retain up to `max_symbols_per_state`
        // most frequent symbols and assign unseen mass.
        let mut combined: BTreeMap<u32, u64> = BTreeMap::new();
        let (final_eos_w, mut unseen_w) =
            if self.config.smoothing == SmoothingStrategy::WittenBell {
                let chain = self.backoff_chain(state_idx);
                let mut acc: BTreeMap<u32, u128> = BTreeMap::new();
                let mut eos_acc = 0u128;
                let mut remaining = WB_SCALE;

                for &idx in &chain {
                    let st = &self.states[idx];
                    let sym_total: u64 = st.counts.values().copied().sum();
                    let eos_c = if include_eos { st.eos_count } else { 0 };
                    let n_s = sym_total.saturating_add(eos_c);
                    let t_s = (st.counts.len() as u64)
                        .saturating_add(if eos_c > 0 { 1 } else { 0 });
                    if n_s == 0 {
                        continue;
                    }
                    let denom = (n_s as u128) + (t_s as u128);
                    for (&sym, &c) in &st.counts {
                        *acc.entry(sym).or_insert(0) += remaining * (c as u128) / denom;
                    }
                    if eos_c > 0 {
                        eos_acc += remaining * (eos_c as u128) / denom;
                    }
                    remaining = remaining * (t_s as u128) / denom;
                }

                for (sym, w) in acc {
                    let w64 = w as u64;
                    if w64 > 0 {
                        combined.insert(sym, w64);
                    }
                }
                let wb_eos = if include_eos {
                    (eos_acc as u64).max(1)
                } else {
                    0
                };
                (wb_eos, remaining as u64)
            } else {
                for (&sym, &c) in &state.counts {
                    *combined.entry(sym).or_insert(0) += c.saturating_mul(8);
                }
                (eos_w, (combined.len() as u64).max(1))
            };

        let mut ranked: Vec<(u32, u64)> = combined.into_iter().collect();
        if ranked.len() > self.config.max_symbols_per_state {
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(_, dropped_w) in &ranked[self.config.max_symbols_per_state..] {
                unseen_w = unseen_w.saturating_add(dropped_w);
            }
            ranked.truncate(self.config.max_symbols_per_state);
        }
        // Sort by ascending symbol ID (required for alphabetic codes and binary search)
        ranked.sort_by_key(|&(sym, _)| sym);

        (final_eos_w, ranked, unseen_w.max(1))
    }
}
