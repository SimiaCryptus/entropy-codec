use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn http_request(port: u16, req: &str) -> (u16, Vec<u8>) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to ecdc ui");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set_read_timeout");
    stream.write_all(req.as_bytes()).expect("write request");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).expect("read response");
    let split = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP header separator");
    let head = String::from_utf8_lossy(&buf[..split]);
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .expect("HTTP status code");
    (status, buf[split + 4..].to_vec())
}

#[test]
fn ui_server_embeds_studio_docs_and_serves_dataset_ranges() {
    let ecdc = env!("CARGO_BIN_EXE_ecdc");
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("ecdc-ui-ds-test-{}", nonce));
    fs::create_dir_all(&dir).unwrap();

    // Create a small synthetic JSONL corpus
    let corpus_path = dir.join("events.jsonl");
    let mut corpus = String::new();
    for i in 0..80 {
        if i % 2 == 0 {
            corpus.push_str(&format!(
                "{{\"type\":\"http\",\"method\":\"GET\",\"status\":200,\"path\":\"/api/items/{}\"}}\n",
                i
            ));
        } else {
            corpus.push_str(&format!(
                "{{\"type\":\"metric\",\"host\":\"node-{}\",\"cpu_pct\":42.5,\"mem_mb\":1024}}\n",
                i % 5
            ));
        }
    }
    fs::write(&corpus_path, &corpus).unwrap();

    let idx_path = dir.join("corpus.ltidx");
    let tree_path = dir.join("tree.ltree.json");
    let map_path = dir.join("tree.ltmap");

    let st = Command::new(ecdc)
        .args([
            "line-tree",
            "index",
            corpus_path.to_str().unwrap(),
            "-o",
            idx_path.to_str().unwrap(),
        ])
        .status()
        .expect("run line-tree index");
    assert!(st.success(), "line-tree index failed");

    let st = Command::new(ecdc)
        .args([
            "line-tree",
            "build",
            corpus_path.to_str().unwrap(),
            "--index",
            idx_path.to_str().unwrap(),
            "-o",
            tree_path.to_str().unwrap(),
            "--map-out",
            map_path.to_str().unwrap(),
            "--extractor",
            "jsonl",
            "--min-leaf-records",
            "10",
            "--target-nodes",
            "8",
        ])
        .status()
        .expect("run line-tree build");
    assert!(st.success(), "line-tree build failed");

    fs::write(
        dir.join("manifest.json"),
        r#"{"format":"ecdc-dataset","version":1,"name":"Test Events","tree":"tree.ltree.json","map":"tree.ltmap","source":{"kind":"indexed-lines","index":"corpus.ltidx","files":["events.jsonl"]}}"#,
    )
    .unwrap();

    // Pick a free ephemeral port
    let port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };

    let mut child = Command::new(ecdc)
        .args([
            "ui",
            "--dataset",
            dir.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn ecdc ui");

    // Wait for server to bind
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }

    let check = std::panic::catch_unwind(|| {
        let (st, body) = http_request(port, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 200);
        let html = String::from_utf8_lossy(&body);
        assert!(html.contains("Entropy Codec Studio"));
        assert!(html.contains("onboarding.md"));

        for path in [
            "/app.js",
            "/data/corpus-source.js",
            "/tree/wiki-tree-store.js",
            "/docs.html",
            "/onboarding.md",
            "/ecdc-analyze.mjs",
        ] {
            let req = format!("GET {} HTTP/1.1\r\nHost: localhost\r\n\r\n", path);
            let (code, b) = http_request(port, &req);
            assert_eq!(code, 200, "expected 200 for {}", path);
            assert!(!b.is_empty(), "expected non-empty body for {}", path);
        }

        let (st, body) = http_request(port, "GET /api/health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 200);
        let health = String::from_utf8_lossy(&body);
        assert!(
            health.contains("\"dataset_mounted\":true"),
            "health={}",
            health
        );

        let (st, body) = http_request(port, "GET /api/dataset HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(st, 200);
        let ds = String::from_utf8_lossy(&body);
        assert!(ds.contains("\"mounted\":true"));
        assert!(ds.contains("\"Test Events\""));

        // Verify HTTP 206 Range request on .ltidx header
        let (st, body) = http_request(
            port,
            "GET /dataset/corpus.ltidx HTTP/1.1\r\nHost: localhost\r\nRange: bytes=0-63\r\n\r\n",
        );
        assert_eq!(st, 206);
        assert_eq!(body.len(), 64);
        assert_eq!(&body[..4], b"LTIX");
    });

    let _ = child.kill();
    let _ = child.wait();
    let _ = fs::remove_dir_all(&dir);

    if let Err(e) = check {
        std::panic::resume_unwind(e);
    }
}
