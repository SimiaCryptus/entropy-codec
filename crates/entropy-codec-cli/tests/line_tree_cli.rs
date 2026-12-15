use std::fs;
use std::process::Command;

#[test]
fn cli_line_tree_index_build_inspect_extract_roundtrip() {
    let tmp = std::env::temp_dir().join(format!("ecdc_lt_cli_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let src_path = tmp.join("events.jsonl");
    let idx_path = tmp.join("events.ltidx");
    let tree_path = tmp.join("events.ltree.json");
    let map_path = tmp.join("events.ltmap");
    let models_dir = tmp.join("models");

    let mut original_lines = Vec::new();
    let mut raw = String::new();
    for i in 0..100 {
        let l1 = format!(
            "{{\"type\":\"http\",\"method\":\"GET\",\"status\":200,\"path\":\"/items/{}\",\"ms\":{}}}\n",
            i % 10,
            15 + (i % 50)
        );
        let l2 = format!(
            "2026-12-15 WARN worker[{}] queue_depth={} retrying job_id=job_{}\n",
            100 + (i % 4),
            5 + (i % 20),
            i
        );
        raw.push_str(&l1);
        raw.push_str(&l2);
        original_lines.push(l1);
        original_lines.push(l2);
    }
    fs::write(&src_path, &raw).unwrap();

    let ecdc = env!("CARGO_BIN_EXE_ecdc");

    // 1. index
    let out = Command::new(ecdc)
        .args([
            "line-tree",
            "index",
            src_path.to_str().unwrap(),
            "-o",
            idx_path.to_str().unwrap(),
        ])
        .output()
        .expect("run ecdc line-tree index");
    assert!(
        out.status.success(),
        "index failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(idx_path.exists());

    // 2. build (with external .ltmap + saved models)
    let out = Command::new(ecdc)
        .args([
            "line-tree",
            "build",
            src_path.to_str().unwrap(),
            "--index",
            idx_path.to_str().unwrap(),
            "-o",
            tree_path.to_str().unwrap(),
            "--map-out",
            map_path.to_str().unwrap(),
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--order",
            "2",
            "--max-states",
            "256",
            "--min-leaf-records",
            "25",
            "--min-leaf-bytes",
            "512",
            "--model-weight",
            "0.25",
        ])
        .output()
        .expect("run ecdc line-tree build");
    assert!(
        out.status.success(),
        "build failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(tree_path.exists());
    assert!(map_path.exists());
    assert!(models_dir.join("node-0.ecdc").exists());

    // 3. inspect
    let out = Command::new(ecdc)
        .args(["line-tree", "inspect", tree_path.to_str().unwrap()])
        .output()
        .expect("run ecdc line-tree inspect");
    assert!(
        out.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let inspect_stdout = String::from_utf8_lossy(&out.stdout);
    assert!(inspect_stdout.contains("200 lines"));

    // 4. extract root (node 0) and verify exact line multiset match
    let extracted_path = tmp.join("root.jsonl");
    let out = Command::new(ecdc)
        .args([
            "line-tree",
            "extract",
            src_path.to_str().unwrap(),
            "--index",
            idx_path.to_str().unwrap(),
            "--tree",
            tree_path.to_str().unwrap(),
            "--node",
            "0",
            "-o",
            extracted_path.to_str().unwrap(),
        ])
        .output()
        .expect("run ecdc line-tree extract");
    assert!(
        out.status.success(),
        "extract failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let extracted = fs::read_to_string(&extracted_path).unwrap();
    let mut extracted_lines: Vec<String> = extracted.lines().map(|l| format!("{}\n", l)).collect();
    extracted_lines.sort();
    original_lines.sort();
    assert_eq!(extracted_lines, original_lines);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_line_tree_directory_and_multi_file_roundtrip() {
    let tmp = std::env::temp_dir().join(format!("ecdc_lt_dir_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let dump_dir = tmp.join("dump");
    let out_dir = tmp.join("out");
    fs::create_dir_all(&dump_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    let mut all_expected = Vec::new();
    for part in 0..4 {
        let mut content = String::new();
        for i in 0..40 {
            let line = if (part + i) % 2 == 0 {
                format!(
                    "{{\"kind\":\"header\",\"part\":{},\"status\":200,\"topic\":\"orders\",\"id\":{}}}\n",
                    part, i
                )
            } else {
                format!(
                    "{{\"kind\":\"alert\",\"part\":{},\"severity\":\"ERROR\",\"msg\":\"timeout\",\"id\":{}}}\n",
                    part, i
                )
            };
            content.push_str(&line);
            all_expected.push(line);
        }
        fs::write(
            dump_dir.join(format!("message_headers.part-{:05}.jsonl", part)),
            &content,
        )
        .unwrap();
    }

    let idx_path = out_dir.join("dump.ltidx");
    let tree_path = out_dir.join("dump.ltree.json");
    let extracted_path = out_dir.join("root.jsonl");
    let ecdc = env!("CARGO_BIN_EXE_ecdc");

    let out = Command::new(ecdc)
        .args([
            "line-tree",
            "build",
            dump_dir.to_str().unwrap(),
            "--ext",
            "jsonl",
            "--index",
            idx_path.to_str().unwrap(),
            "-o",
            tree_path.to_str().unwrap(),
            "--extractor",
            "jsonl",
            "--order",
            "2",
            "--max-states",
            "32",
            "--min-leaf-records",
            "20",
            "--min-leaf-bytes",
            "512",
            "--model-weight",
            "0.05",
        ])
        .output()
        .expect("run multi-file build");
    assert!(
        out.status.success(),
        "multi-file build failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let tree_json = fs::read_to_string(&tree_path).unwrap();
    assert!(tree_json.contains("\"files\": ["));
    assert!(tree_json.contains("message_headers.part-00000.jsonl"));
    assert!(tree_json.contains("message_headers.part-00003.jsonl"));

    let out = Command::new(ecdc)
        .args([
            "line-tree",
            "extract",
            dump_dir.to_str().unwrap(),
            "--ext",
            "jsonl",
            "--index",
            idx_path.to_str().unwrap(),
            "--tree",
            tree_path.to_str().unwrap(),
            "--node",
            "0",
            "-o",
            extracted_path.to_str().unwrap(),
        ])
        .output()
        .expect("run multi-file extract");
    assert!(
        out.status.success(),
        "multi-file extract failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let extracted = fs::read_to_string(&extracted_path).unwrap();
    let mut got: Vec<String> = extracted.lines().map(|l| format!("{}\n", l)).collect();
    got.sort();
    all_expected.sort();
    assert_eq!(got, all_expected);

    let _ = fs::remove_dir_all(&tmp);
}
