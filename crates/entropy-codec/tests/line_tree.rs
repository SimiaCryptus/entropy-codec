use entropy_codec::line_tree::{
    bernoulli_entropy, build_line_tree, seed_cluster_lines, serialize_tree_json, EmRefinementMode,
    LineIndex, LineSource, LineTreeConfig, LineTreeMap, Rng64, SeedConfig, SliceLineSource,
    SplitCriterion, WordExtractor,
};
use std::collections::BTreeSet;

fn make_synthetic_3regime_jsonl(per_regime: usize) -> (Vec<u8>, Vec<usize>) {
    let mut data = Vec::new();
    let mut labels = Vec::new();
    let mut rng = Rng64::new(12345);
    let paths = [
        "/api/v1/users",
        "/api/v1/orders",
        "/api/v1/items",
        "/healthz",
    ];
    let tables = ["users", "orders", "invoices", "sessions"];
    let hosts = ["web-01", "web-02", "worker-03", "db-01"];

    for i in 0..per_regime {
        // Regime 0: HTTP access JSONL
        let p = paths[i % paths.len()];
        let status = if i % 7 == 0 { 504 } else { 200 };
        let lat = 10 + (rng.next_u64() % 200);
        let line0 = format!(
            "{{\"kind\":\"http_access\",\"method\":\"GET\",\"path\":\"{}\",\"http_status\":{},\"latency_ms\":{},\"req_id\":\"r{}\"}}\n",
            p, status, lat, i
        );
        data.extend_from_slice(line0.as_bytes());
        labels.push(0);

        // Regime 1: Database error log (plain text)
        let tbl = tables[i % tables.len()];
        let pid = 1000 + (rng.next_u64() % 9000);
        let line1 = format!(
            "2026-12-15 ERROR postgres[{}] deadlock detected while updating relation \"{}\" transaction aborted retry={}\n",
            pid, tbl, i % 5
        );
        data.extend_from_slice(line1.as_bytes());
        labels.push(1);

        // Regime 2: Telemetry metrics JSONL
        let h = hosts[i % hosts.len()];
        let cpu = 15 + (rng.next_u64() % 80);
        let mem = 1024 + (rng.next_u64() % 4096);
        let line2 = format!(
            "{{\"metric\":\"system_telemetry\",\"host\":\"{}\",\"cpu_pct\":{},\"mem_mb\":{},\"disk_iops\":{},\"uptime_sec\":{}}}\n",
            h, cpu, mem, 50 + (i % 100), 86400 + i
        );
        data.extend_from_slice(line2.as_bytes());
        labels.push(2);
    }
    (data, labels)
}

#[test]
fn ltidx_roundtrip_lf_crlf_empty_and_non_utf8() {
    let raw: Vec<u8> = b"alpha\nbeta\r\n\n\xff\xfe\xfd\ngamma".to_vec();
    for compact_u32 in [false, true] {
        let idx = LineIndex::from_bytes(&raw, b'\n', compact_u32);
        assert_eq!(idx.line_count(), 5);
        assert_eq!(idx.header.has_crlf(), true);
        assert_eq!(idx.header.is_u32_offsets(), compact_u32);

        let bytes = idx.to_bytes();
        let parsed = LineIndex::parse(&bytes).expect("parse ltidx");
        assert_eq!(parsed.header, idx.header);
        assert_eq!(parsed.offsets, idx.offsets);

        assert_eq!(parsed.slice_trimmed(&raw, 0).unwrap(), b"alpha");
        assert_eq!(parsed.slice_trimmed(&raw, 1).unwrap(), b"beta");
        assert_eq!(parsed.slice_trimmed(&raw, 2).unwrap(), b"");
        assert_eq!(parsed.slice_trimmed(&raw, 3).unwrap(), b"\xff\xfe\xfd");
        assert_eq!(parsed.slice_trimmed(&raw, 4).unwrap(), b"gamma");
    }
}

#[test]
fn word_extractors_and_entropy_filter() {
    assert!((bernoulli_entropy(0.5) - 1.0).abs() < 1e-6);
    assert_eq!(bernoulli_entropy(0.0), 0.0);
    assert_eq!(bernoulli_entropy(1.0), 0.0);

    let ascii = WordExtractor::ascii_default();
    let w = ascii.extract(b"{\"http_status\":200, \"path\":\"/api/users\"}");
    assert!(w.contains(b"http_status".as_slice()));
    assert!(w.contains(b"path".as_slice()));
    assert!(w.contains(b"users".as_slice()));
    // Numeric-only token "200" dropped by default
    assert!(!w.contains(b"200".as_slice()));

    let jsonl = WordExtractor::jsonl_default();
    let jw = jsonl.extract(b"{\"kind\":\"http\",\"status\":200,\"nested\":{\"ok\":true}}");
    assert!(jw.contains(b"k:kind".as_slice()));
    assert!(jw.contains(b"v:kind=http".as_slice()));
    assert!(jw.contains(b"v:status=200".as_slice()));
    assert!(jw.contains(b"v:nested.ok=true".as_slice()));

    // Truncated JSONL prefix (e.g., capped by seed_max_line_bytes) must keep extracted tokens.
    let trunc = jsonl.extract(b"{\"kind\":\"email\",\"folder\":\"Archived\",\"body\":\"very long truncated text without closing brace");
    assert!(trunc.contains(b"k:kind".as_slice()));
    assert!(trunc.contains(b"v:kind=email".as_slice()));
    assert!(trunc.contains(b"v:folder=Archived".as_slice()));
}

#[test]
fn seed_clustering_separates_planted_regimes() {
    let (data, labels) = make_synthetic_3regime_jsonl(80);
    let src = SliceLineSource::new(&data);
    let cfg = SeedConfig {
        k: 3,
        signature_bits: 64,
        ..SeedConfig::default()
    };
    let res = seed_cluster_lines(
        src.line_count(),
        |i| src.index.slice_trimmed(&data, i).unwrap().to_vec(),
        &WordExtractor::ascii_default(),
        &cfg,
    );
    assert_eq!(res.num_clusters, 3);
    // Every cluster should map predominantly to one true regime.
    let mut purity_hits = 0usize;
    for c in 0..res.num_clusters {
        let mut counts = [0usize; 3];
        for (i, &a) in res.assignments.iter().enumerate() {
            if a == c {
                counts[labels[i]] += 1;
            }
        }
        purity_hits += *counts.iter().max().unwrap();
    }
    let purity = (purity_hits as f64) / (labels.len() as f64);
    assert!(
        purity >= 0.98,
        "expected >= 0.98 seed purity, got {:.3}",
        purity
    );
}

#[test]
fn build_line_tree_recovers_3_regimes_and_valid_euler_tour() {
    let (data, labels) = make_synthetic_3regime_jsonl(200);
    let src = SliceLineSource::new(&data);
    let cfg = LineTreeConfig {
        branching_factor: 2,
        ppm_order: 2,
        ppm_max_states: 32,
        min_leaf_records: 32,
        min_leaf_bytes: 1024,
        max_depth: 5,
        max_leaves: 16,
        criterion: SplitCriterion::MdlTwoPart {
            model_weight: 0.05,
            min_gain_bits: 0.0,
            min_rel_gain: 0.02,
        },
        ..LineTreeConfig::default()
    };

    let tree = build_line_tree(
        &src,
        "synthetic.jsonl",
        Some("synthetic.ltidx".into()),
        &cfg,
    )
    .expect("build_line_tree");

    assert!(
        tree.leaf_count() >= 3,
        "expected >= 3 leaves, got {}",
        tree.leaf_count()
    );
    assert!(
        tree.tree_leaf_bpb() < tree.root_bpb(),
        "expected leaf bpb ({:.3}) < root bpb ({:.3})",
        tree.tree_leaf_bpb(),
        tree.root_bpb()
    );

    // Verify Euler-tour permutation is an exact bijection of 0..N.
    assert_eq!(tree.leaf_order.len(), src.line_count());
    let unique: BTreeSet<u32> = tree.leaf_order.iter().copied().collect();
    assert_eq!(unique.len(), src.line_count());

    // Verify leaf purity >= 0.95.
    let mut purity_hits = 0usize;
    for node in tree.nodes.iter().filter(|n| n.is_leaf) {
        let mut counts = [0usize; 3];
        for &id in &tree.leaf_order[node.member_start..node.member_start + node.record_count] {
            counts[labels[id as usize]] += 1;
        }
        purity_hits += *counts.iter().max().unwrap();
    }
    let purity = (purity_hits as f64) / (labels.len() as f64);
    assert!(
        purity >= 0.95,
        "expected leaf purity >= 0.95, got {:.3}",
        purity
    );

    // Verify JSON serialization and .ltmap round-trip.
    let json = serialize_tree_json(&tree, None);
    assert!(json.contains("\"format\": \"ecdc-line-tree\""));
    assert!(json.contains("\"inline_leaf_order\""));

    let map_bytes = LineTreeMap::encode(
        tree.source_fingerprint,
        &tree.leaf_order,
        Some(&tree.leaf_bpb),
    );
    let parsed_map = LineTreeMap::decode(&map_bytes).expect("decode ltmap");
    assert_eq!(parsed_map.leaf_order, tree.leaf_order);
    assert_eq!(parsed_map.leaf_bpb.unwrap().len(), tree.leaf_bpb.len());
}

#[test]
fn mdl_refuses_to_split_iid_random_noise() {
    let mut rng = Rng64::new(999);
    let mut data = Vec::new();
    for _ in 0..200 {
        for _ in 0..64 {
            let b = b'a' + (rng.next_u64() % 26) as u8;
            data.push(b);
        }
        data.push(b'\n');
    }
    let src = SliceLineSource::new(&data);
    let cfg = LineTreeConfig {
        ppm_order: 2,
        ppm_max_states: 256,
        min_leaf_records: 32,
        min_leaf_bytes: 512,
        criterion: SplitCriterion::MdlTwoPart {
            model_weight: 1.0,
            min_gain_bits: 0.0,
            min_rel_gain: 0.02,
        },
        ..LineTreeConfig::default()
    };
    let tree = build_line_tree(&src, "noise.txt", None, &cfg).expect("build noise tree");
    assert_eq!(
        tree.leaf_count(),
        1,
        "strict MDL should not split i.i.d. random noise"
    );
}

#[test]
fn soft_em_and_jsonl_extractor_and_heldout_criterion() {
    let (data, _labels) = make_synthetic_3regime_jsonl(90);
    let src = SliceLineSource::new(&data);
    let cfg = LineTreeConfig {
        extractor: WordExtractor::jsonl_default(),
        em_mode: EmRefinementMode::Soft { temperature: 1.5 },
        ppm_order: 2,
        ppm_max_states: 256,
        min_leaf_records: 30,
        min_leaf_bytes: 512,
        max_depth: 3,
        criterion: SplitCriterion::HeldOut {
            val_fraction: 0.15,
            min_val_bpb_gain: 0.05,
        },
        ..LineTreeConfig::default()
    };
    let tree = build_line_tree(&src, "jsonl.jsonl", None, &cfg).expect("build soft/heldout tree");
    assert!(tree.leaf_count() >= 2);
    assert!(tree.tree_leaf_bpb() < tree.root_bpb());
}

#[test]
fn bpb_embedding_matrix_ltemb_npy_and_csv() {
    use entropy_codec::line_tree::{compute_bpb_embeddings, EmbeddingMatrix};

    let (data, _labels) = make_synthetic_3regime_jsonl(60);
    let src = SliceLineSource::new(&data);
    let cfg = LineTreeConfig {
        ppm_order: 2,
        ppm_max_states: 32,
        min_leaf_records: 20,
        min_leaf_bytes: 512,
        criterion: SplitCriterion::DataBitsOnly {
            include_routing: true,
            min_gain_bits: 0.0,
            min_rel_gain: 0.0,
            min_bpb_gain: 0.0,
        },
        max_nodes: Some(7),
        ..LineTreeConfig::default()
    };
    let tree = build_line_tree(&src, "emb.jsonl", None, &cfg).expect("build tree");
    let leaf_ids: Vec<u32> = tree
        .nodes
        .iter()
        .filter(|n| n.is_leaf)
        .map(|n| n.id as u32)
        .collect();
    let leaf_codecs: Vec<_> = leaf_ids
        .iter()
        .map(|&id| tree.node_codecs[id as usize].clone())
        .collect();

    let mat = compute_bpb_embeddings(&src, &leaf_ids, &leaf_codecs, 4096, 2)
        .expect("compute_bpb_embeddings");
    assert_eq!(mat.num_lines, src.line_count());
    assert_eq!(mat.num_codecs(), leaf_ids.len());
    assert!(mat.data.iter().all(|&v| v > 0.0 && v.is_finite()));

    // .ltemb round-trip
    let ltemb = mat.encode_ltemb();
    let parsed = EmbeddingMatrix::decode_ltemb(&ltemb).expect("decode_ltemb");
    assert_eq!(parsed.num_lines, mat.num_lines);
    assert_eq!(parsed.leaf_node_ids, mat.leaf_node_ids);
    assert_eq!(parsed.data, mat.data);

    // .npy v1.0 header sanity
    let npy = mat.encode_npy();
    assert!(npy.starts_with(b"\x93NUMPY\x01\x00"));
    let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
    assert_eq!((10 + hdr_len) % 64, 0);
    assert_eq!(npy.len(), 10 + hdr_len + mat.data.len() * 4);

    // .csv sanity
    let csv = mat.encode_csv();
    let csv_lines: Vec<&str> = csv.lines().collect();
    assert_eq!(csv_lines.len(), mat.num_lines + 1);
    assert!(csv_lines[0].starts_with("line_id,node_"));
}

#[test]
fn interruptible_bfs_stops_cleanly_with_valid_euler_tour() {
    use entropy_codec::line_tree::{build_line_tree_interruptible, ExpansionOrder};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let (data, _labels) = make_synthetic_3regime_jsonl(60);
    let src = SliceLineSource::new(&data);
    let cfg = LineTreeConfig {
        ppm_order: 2,
        ppm_max_states: 32,
        min_leaf_records: 20,
        min_leaf_bytes: 512,
        criterion: SplitCriterion::DataBitsOnly {
            include_routing: true,
            min_gain_bits: 0.0,
            min_rel_gain: 0.0,
            min_bpb_gain: 0.0,
        },
        ..LineTreeConfig::default()
    };
    assert_eq!(cfg.expansion, ExpansionOrder::BreadthFirst);

    // Trigger interrupt after the first split completes.
    let checks = AtomicUsize::new(0);
    let tree = build_line_tree_interruptible(&src, "int.jsonl", None, &cfg, || {
        checks.fetch_add(1, Ordering::SeqCst) >= 3
    })
    .expect("interruptible build");

    assert!(tree.interrupted);
    assert_eq!(tree.leaf_order.len(), src.line_count());
    let unique: BTreeSet<u32> = tree.leaf_order.iter().copied().collect();
    assert_eq!(unique.len(), src.line_count());
}

#[test]
fn normalize_digits_folds_numeric_noise_without_altering_raw_metadata() {
    let mut data = Vec::new();
    let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
    for i in 0..160u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let ts = 1_700_000_000 + (rng % 9_999_999);
        let req_id = 100_000 + ((rng >> 16) % 899_999);
        let line = if i % 2 == 0 {
            format!(
                "{{\"type\":\"auth\",\"ts\":{},\"req\":{},\"ok\":true,\"user\":\"alice\"}}\n",
                ts, req_id
            )
        } else {
            format!(
                "{{\"type\":\"billing\",\"ts\":{},\"invoice\":{},\"currency\":\"USD\"}}\n",
                ts, req_id
            )
        };
        data.extend_from_slice(line.as_bytes());
    }
    let src = SliceLineSource::new(&data);

    let base_cfg = LineTreeConfig {
        ppm_order: 2,
        ppm_max_states: 128,
        min_leaf_records: 20,
        min_leaf_bytes: 256,
        criterion: SplitCriterion::DataBitsOnly {
            include_routing: true,
            min_gain_bits: 0.0,
            min_rel_gain: 0.0,
            min_bpb_gain: 0.0,
        },
        max_depth: 3,
        ..LineTreeConfig::default()
    };
    let mut norm_cfg = base_cfg.clone();
    norm_cfg.normalize_digits = true;

    let tree_raw = build_line_tree(&src, "digits.jsonl", None, &base_cfg).unwrap();
    let tree_norm = build_line_tree(&src, "digits.jsonl", None, &norm_cfg).unwrap();

    assert_eq!(tree_norm.source_file_size, tree_raw.source_file_size);
    assert_eq!(tree_norm.source_fingerprint, tree_raw.source_fingerprint);
    assert_eq!(tree_norm.leaf_order.len(), src.line_count());
    let unique: BTreeSet<u32> = tree_norm.leaf_order.iter().copied().collect();
    assert_eq!(unique.len(), src.line_count());
    assert!(
        tree_norm.root_bpb() < tree_raw.root_bpb(),
        "digit normalization should lower root bpb ({:.3} vs {:.3})",
        tree_norm.root_bpb(),
        tree_raw.root_bpb()
    );
    assert!(tree_norm.leaf_count() >= 2);
}

#[test]
fn bottom_up_leaf_consolidation_merges_similar_leaves_and_preserves_bijection() {
    let (data, _labels) = make_synthetic_3regime_jsonl(80);
    let src = SliceLineSource::new(&data);

    let mut cfg = LineTreeConfig {
        ppm_order: 2,
        ppm_max_states: 64,
        min_leaf_records: 16,
        min_leaf_bytes: 256,
        criterion: SplitCriterion::DataBitsOnly {
            include_routing: true,
            min_gain_bits: 0.0,
            min_rel_gain: 0.0,
            min_bpb_gain: 0.0,
        },
        max_depth: 5,
        max_leaves: 16,
        ..LineTreeConfig::default()
    };

    let unmerged = build_line_tree(&src, "merge.jsonl", None, &cfg).unwrap();
    assert!(
        unmerged.leaf_count() >= 3,
        "expected >= 3 leaves before consolidation, got {}",
        unmerged.leaf_count()
    );

    // High merge threshold should consolidate leaves down to fewer leaves while preserving tree invariants.
    cfg.merge_threshold_bpb = 5.0;
    let merged = build_line_tree(&src, "merge.jsonl", None, &cfg).unwrap();
    assert!(
        merged.leaf_count() < unmerged.leaf_count(),
        "expected consolidation to reduce leaf count ({} vs {})",
        merged.leaf_count(),
        unmerged.leaf_count()
    );
    assert_eq!(merged.leaf_order.len(), src.line_count());
    let unique: BTreeSet<u32> = merged.leaf_order.iter().copied().collect();
    assert_eq!(unique.len(), src.line_count());

    // Verify dense IDs, parent links, non-empty leaves, and root depth.
    assert_eq!(merged.nodes[0].id, 0);
    assert_eq!(merged.nodes[0].depth, 0);
    assert!(merged.nodes[0].parent_id.is_none());
    for (idx, n) in merged.nodes.iter().enumerate() {
        assert_eq!(n.id, idx);
        if n.is_leaf {
            assert!(n.children.is_empty());
            assert!(n.record_count > 0);
        } else {
            assert!(n.children.len() >= 2);
            for &cid in &n.children {
                assert_eq!(merged.nodes[cid].parent_id, Some(idx));
                assert_eq!(merged.nodes[cid].depth, n.depth + 1);
            }
        }
    }
}
