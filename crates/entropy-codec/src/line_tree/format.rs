//! Serialization for `.ltree.json` (tree definition) and `.ltmap` (binary Euler-tour assignments).

use crate::error::CodecError;
use crate::line_tree::em::EmRefinementMode;
use crate::line_tree::tree::{LineTree, SplitCriterion};
use crate::model::SmoothingStrategy;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

pub const LTMAP_MAGIC: [u8; 4] = *b"LTMP";
pub const LTMAP_VERSION: u16 = 1;
pub const LTMAP_HEADER_LEN: usize = 32;
pub const LTMAP_FLAG_U64_IDS: u16 = 1 << 0;
pub const LTMAP_FLAG_HAS_BPB: u16 = 1 << 1;

/// Threshold above which assignments default to external `.ltmap` instead of inline JSON.
pub const INLINE_ASSIGNMENT_LIMIT: usize = 250_000;

/// Parsed `.ltmap` binary assignment table.
#[derive(Debug, Clone)]
pub struct LineTreeMap {
    pub line_count: u64,
    pub source_fingerprint: u64,
    pub leaf_order: Vec<u32>,
    pub leaf_bpb: Option<Vec<f32>>,
}

impl LineTreeMap {
    /// Serializes `leaf_order` (and optional `leaf_bpb`) to `.ltmap` binary bytes.
    pub fn encode(
        source_fingerprint: u64,
        leaf_order: &[u32],
        leaf_bpb: Option<&[f32]>,
    ) -> Vec<u8> {
        let n = leaf_order.len();
        let has_bpb = leaf_bpb.map(|b| b.len() == n).unwrap_or(false);
        let mut flags = 0u16;
        if has_bpb {
            flags |= LTMAP_FLAG_HAS_BPB;
        }
        let total_len = LTMAP_HEADER_LEN + n * 4 + if has_bpb { n * 4 } else { 0 };
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&LTMAP_MAGIC);
        out.extend_from_slice(&LTMAP_VERSION.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(n as u64).to_le_bytes());
        out.extend_from_slice(&source_fingerprint.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        for &id in leaf_order {
            out.extend_from_slice(&id.to_le_bytes());
        }
        if has_bpb {
            for &b in leaf_bpb.unwrap() {
                out.extend_from_slice(&b.to_le_bytes());
            }
        }
        out
    }

    /// Parses `.ltmap` binary bytes.
    pub fn decode(data: &[u8]) -> Result<Self, CodecError> {
        if data.len() < LTMAP_HEADER_LEN {
            return Err(CodecError::InvalidFormat("ltmap header truncated"));
        }
        if data[0..4] != LTMAP_MAGIC {
            return Err(CodecError::InvalidFormat("invalid ltmap magic"));
        }
        let version = u16::from_le_bytes([data[4], data[5]]);
        if version != LTMAP_VERSION {
            return Err(CodecError::InvalidFormat("unsupported ltmap version"));
        }
        let flags = u16::from_le_bytes([data[6], data[7]]);
        let is_u64 = (flags & LTMAP_FLAG_U64_IDS) != 0;
        let has_bpb = (flags & LTMAP_FLAG_HAS_BPB) != 0;
        let line_count = u64::from_le_bytes(data[8..16].try_into().unwrap());
        let source_fingerprint = u64::from_le_bytes(data[16..24].try_into().unwrap());
        let n = line_count as usize;
        let id_stride = if is_u64 { 8 } else { 4 };
        let ids_end = LTMAP_HEADER_LEN + n * id_stride;
        let total_needed = ids_end + if has_bpb { n * 4 } else { 0 };
        if data.len() < total_needed {
            return Err(CodecError::InvalidFormat("ltmap payload truncated"));
        }
        let mut leaf_order = Vec::with_capacity(n);
        if is_u64 {
            for chunk in data[LTMAP_HEADER_LEN..ids_end].chunks_exact(8) {
                leaf_order.push(u64::from_le_bytes(chunk.try_into().unwrap()) as u32);
            }
        } else {
            for chunk in data[LTMAP_HEADER_LEN..ids_end].chunks_exact(4) {
                leaf_order.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        let leaf_bpb = if has_bpb {
            let mut bpb = Vec::with_capacity(n);
            for chunk in data[ids_end..total_needed].chunks_exact(4) {
                bpb.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Some(bpb)
        } else {
            None
        };
        Ok(Self {
            line_count,
            source_fingerprint,
            leaf_order,
            leaf_bpb,
        })
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn fmt_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{:.6}", v);
    } else {
        out.push_str("0.0");
    }
}

/// Serializes a `LineTree` to `.ltree.json`.
///
/// If `external_map_file` is `Some(filename)`, assignments are referenced externally via `.ltmap`;
/// otherwise `leaf_order` (and `leaf_bpb`) are embedded inline.
pub fn serialize_tree_json(tree: &LineTree, external_map_file: Option<&str>) -> String {
    let mut out = String::with_capacity(16_384);
    out.push_str("{\n");
    out.push_str("  \"format\": \"ecdc-line-tree\",\n");
    out.push_str("  \"version\": 1,\n");

    // source
    out.push_str("  \"source\": {\n");
    out.push_str("    \"filename\": ");
    push_json_str(&mut out, &tree.source_filename);
    out.push_str(",\n");
    let _ = writeln!(out, "    \"file_size\": {},", tree.source_file_size);
    let _ = writeln!(
        out,
        "    \"fingerprint\": \"{:016x}\",",
        tree.source_fingerprint
    );
    let _ = writeln!(out, "    \"line_count\": {},", tree.line_count);
    out.push_str("    \"index_file\": ");
    match &tree.index_file {
        Some(f) => push_json_str(&mut out, f),
        None => out.push_str("null"),
    }
    if !tree.source_files.is_empty() {
        out.push_str(",\n    \"files\": [\n");
        for (fi, fe) in tree.source_files.iter().enumerate() {
            out.push_str("      {\"filename\": ");
            push_json_str(&mut out, &fe.filename);
            let _ = write!(
                out,
                ", \"file_size\": {}, \"offset_start\": {}, \"line_start\": {}, \"line_count\": {}, \"fingerprint\": \"{:016x}\"}}",
                fe.file_size, fe.offset_start, fe.line_start, fe.line_count, fe.fingerprint
            );
            if fi + 1 < tree.source_files.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("    ]\n  },\n");
    } else {
        out.push_str("\n  },\n");
    }

    // config
    out.push_str("  \"config\": {\n");
    let _ = writeln!(
        out,
        "    \"branching_factor\": {},",
        tree.config.branching_factor
    );
    out.push_str("    \"extractor\": ");
    push_json_str(&mut out, &tree.config.extractor.label());
    out.push_str(",\n");
    let _ = writeln!(
        out,
        "    \"signature_bits\": {},",
        tree.config.signature_bits
    );
    let _ = writeln!(out, "    \"ppm_order\": {},", tree.config.ppm_order);
    let _ = writeln!(
        out,
        "    \"ppm_max_states\": {},",
        tree.config.ppm_max_states
    );
    let smoothing_str = match tree.config.smoothing {
        SmoothingStrategy::WittenBell => "witten-bell",
        SmoothingStrategy::EscapeBackoff => "escape-backoff",
        SmoothingStrategy::Laplace { .. } => "laplace",
    };
    let _ = writeln!(out, "    \"smoothing\": \"{}\",", smoothing_str);
    let em_mode_str = match tree.config.em_mode {
        EmRefinementMode::Hard => "hard",
        EmRefinementMode::Soft { .. } => "soft",
    };
    let _ = writeln!(out, "    \"em_mode\": \"{}\",", em_mode_str);
    let (crit_str, model_weight) = match tree.config.criterion {
        SplitCriterion::MdlTwoPart { model_weight, .. } => ("mdl", model_weight),
        SplitCriterion::DataBitsOnly { .. } => ("data-bits", 0.0),
        SplitCriterion::HeldOut { .. } => ("heldout", 0.0),
    };
    let _ = writeln!(out, "    \"criterion\": \"{}\",", crit_str);
    out.push_str("    \"model_weight\": ");
    fmt_f64(&mut out, model_weight);
    out.push_str(",\n");
    let _ = writeln!(out, "    \"max_depth\": {},", tree.config.max_depth);
    let _ = writeln!(out, "    \"max_leaves\": {},", tree.config.max_leaves);
    let _ = writeln!(
        out,
        "    \"min_leaf_records\": {},",
        tree.config.min_leaf_records
    );
    let _ = writeln!(
        out,
        "    \"normalize_digits\": {},",
        tree.config.normalize_digits
    );
    out.push_str("    \"merge_threshold_bpb\": ");
    fmt_f64(&mut out, tree.config.merge_threshold_bpb);
    out.push_str(",\n");
    let _ = writeln!(out, "    \"seed\": {}", tree.config.seed);
    out.push_str("  },\n");

    // summary
    out.push_str("  \"summary\": {\n");
    let _ = writeln!(out, "    \"node_count\": {},", tree.nodes.len());
    let _ = writeln!(out, "    \"leaf_count\": {},", tree.leaf_count());
    let _ = writeln!(
        out,
        "    \"max_depth_reached\": {},",
        tree.max_depth_reached()
    );
    out.push_str("    \"root_bpb\": ");
    fmt_f64(&mut out, tree.root_bpb());
    out.push_str(",\n");
    out.push_str("    \"tree_leaf_bpb\": ");
    fmt_f64(&mut out, tree.tree_leaf_bpb());
    out.push_str(",\n");
    let _ = writeln!(
        out,
        "    \"total_model_bytes\": {},",
        tree.total_leaf_model_bytes()
    );
    out.push_str("    \"total_mdl_savings_bits\": ");
    fmt_f64(&mut out, tree.total_mdl_savings_bits());
    out.push_str("\n  },\n");

    // assignments
    out.push_str("  \"assignments\": {\n");
    if let Some(map_file) = external_map_file {
        out.push_str("    \"storage\": \"external-ltmap\",\n");
        out.push_str("    \"file\": ");
        push_json_str(&mut out, map_file);
        out.push_str(",\n");
        out.push_str("    \"entry_type\": \"u32\",\n");
        out.push_str("    \"has_surprisal\": true,\n");
        out.push_str("    \"inline_leaf_order\": null,\n");
        out.push_str("    \"inline_leaf_bpb\": null\n");
    } else {
        out.push_str("    \"storage\": \"inline\",\n");
        out.push_str("    \"file\": null,\n");
        out.push_str("    \"entry_type\": \"u32\",\n");
        out.push_str("    \"has_surprisal\": true,\n");
        out.push_str("    \"inline_leaf_order\": [");
        for (i, &id) in tree.leaf_order.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{}", id);
        }
        out.push_str("],\n");
        out.push_str("    \"inline_leaf_bpb\": [");
        for (i, &b) in tree.leaf_bpb.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{:.4}", b);
        }
        out.push_str("]\n");
    }
    out.push_str("  },\n");

    // nodes
    out.push_str("  \"nodes\": [\n");
    for (idx, n) in tree.nodes.iter().enumerate() {
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"id\": {},", n.id);
        match n.parent_id {
            Some(pid) => {
                let _ = writeln!(out, "      \"parent_id\": {},", pid);
            }
            None => out.push_str("      \"parent_id\": null,\n"),
        }
        let _ = writeln!(out, "      \"depth\": {},", n.depth);
        let _ = writeln!(out, "      \"is_leaf\": {},", n.is_leaf);
        out.push_str("      \"children\": [");
        for (ci, &cid) in n.children.iter().enumerate() {
            if ci > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{}", cid);
        }
        out.push_str("],\n");
        let _ = writeln!(out, "      \"member_start\": {},", n.member_start);
        let _ = writeln!(out, "      \"record_count\": {},", n.record_count);
        let _ = writeln!(out, "      \"raw_bytes\": {},", n.raw_bytes);
        out.push_str("      \"line_bytes\": { ");
        let _ = write!(
            out,
            "\"min\": {}, \"p50\": {}, \"mean\": {:.2}, \"p95\": {}, \"max\": {}",
            n.line_bytes.min,
            n.line_bytes.p50,
            n.line_bytes.mean,
            n.line_bytes.p95,
            n.line_bytes.max
        );
        out.push_str(" },\n");
        out.push_str("      \"codec\": {\n");
        let _ = writeln!(out, "        \"model_bytes\": {},", n.model_bytes);
        out.push_str("        \"data_bits\": ");
        fmt_f64(&mut out, n.data_bits);
        out.push_str(",\n");
        out.push_str("        \"bpb\": ");
        fmt_f64(&mut out, n.bpb);
        out.push_str(",\n");
        out.push_str("        \"compression_ratio\": ");
        fmt_f64(&mut out, n.compression_ratio);
        out.push_str(",\n");
        out.push_str("        \"model_file\": ");
        match &n.model_file {
            Some(f) => push_json_str(&mut out, f),
            None => out.push_str("null"),
        }
        out.push_str("\n      },\n");

        out.push_str("      \"split\": ");
        if let Some(ref sp) = n.split {
            out.push_str("{\n        \"seed_words\": [");
            for (wi, w) in sp.seed_words.iter().enumerate() {
                if wi > 0 {
                    out.push_str(", ");
                }
                push_json_str(&mut out, w);
            }
            out.push_str("],\n");
            let _ = writeln!(out, "        \"em_iterations\": {},", sp.em_iterations);
            out.push_str("        \"em_final_reassigned_frac\": ");
            fmt_f64(&mut out, sp.em_final_reassigned_frac);
            out.push_str(",\n");
            out.push_str("        \"routing_bits\": ");
            fmt_f64(&mut out, sp.routing_bits);
            out.push_str(",\n");
            out.push_str("        \"data_gain_bits\": ");
            fmt_f64(&mut out, sp.data_gain_bits);
            out.push_str(",\n");
            out.push_str("        \"mdl_delta_bits\": ");
            fmt_f64(&mut out, sp.mdl_delta_bits);
            out.push_str("\n      },\n");
        } else {
            out.push_str("null,\n");
        }

        out.push_str("      \"top_words\": [");
        for (wi, ws) in n.top_words.iter().enumerate() {
            if wi > 0 {
                out.push_str(", ");
            }
            out.push_str("{\"word\": ");
            push_json_str(&mut out, &ws.word);
            let _ = write!(
                out,
                ", \"freq\": {:.4}, \"lift\": {:.3}}}",
                ws.freq, ws.lift
            );
        }
        out.push_str("],\n");

        out.push_str("      \"exemplar_line_ids\": [");
        for (ei, &eid) in n.exemplar_line_ids.iter().enumerate() {
            if ei > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{}", eid);
        }
        out.push_str("],\n");

        out.push_str("      \"outlier_line_ids\": [");
        for (oi, &oid) in n.outlier_line_ids.iter().enumerate() {
            if oi > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{}", oid);
        }
        out.push_str("]\n");

        out.push_str("    }");
        if idx + 1 < tree.nodes.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n");
    out.push_str("}\n");
    out
}
