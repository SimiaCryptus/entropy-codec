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
    let paths = ["/api/v1/users", "/api/v1/orders", "/api/v1/items", "/healthz"];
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

    let tree = build_line_tree(&src, "synthetic.jsonl", Some("synthetic.ltidx".into()), &cfg)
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
    assert!(purity >= 0.95, "expected leaf purity >= 0.95, got {:.3}", purity);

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
