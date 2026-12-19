mod line_tree_cli;
mod multi_cli;
mod server;

use std::collections::hash_map::RandomState;
use std::env;
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Read, Write};
use std::process;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use entropy_codec::{
    analyze_bytes, evaluate_codec_bytes, evaluate_codec_symbols, evaluate_codec_words,
    trace_surprisal, trace_word_surprisal, AlphabetKind, ByteBpeTokenizer, ByteCode, CodeStrategy,
    CodecConfig, CompiledCodec, Framing, HistogramFormat, InterleaveContextPolicy,
    InterleavedCodec, InterleavedConfig, Lz77Config, MarkovConfig, MarkovTrainer, MixtureCoder,
    NeuralActivation, NeuralConfig, OutputFormat, ThermoMixConfig, ThermoMixedCodec, Tokenizer,
    Transcoder, Utf8Code, VarIntCode, WordDictionary, DEFAULT_DECAY, DEFAULT_TEMPERATURE,
    ECIC_MAGIC, ECMC_MAGIC,
};

fn main() {
    if let Err(err) = run() {
        eprintln!("ecdc error: {}", err);
        process::exit(1);
    }
}

fn usage() {
    eprintln!(
        "\
ecdc — entropy-codec CLI (EOS-delimited framing by default)

USAGE:
  ecdc train <corpus>... -o <model.ecdc> [OPTIONS]
  ecdc encode (--codec <model.ecdc> | --codec-dir <dir> | --codecs <a.ecdc,b.ecdc,...>) [--bpe <merges.txt>] [input] [-o <output>] [--format <binary|hex|sorted-base64>] [--histogram <json|txt|svg>] [--sfx] [--max-k <K>] [--lz77] [--sidecar-dir <dir>] [-x|--exec|--raw]
  ecdc sfx (--codec <model.ecdc> | --codec-dir <dir> | --codecs <a.ecdc,b.ecdc,...>) [--bpe <merges.txt>] [input] [-o <output>] [--format <binary|hex|sorted-base64>] [--interpreter <path>] [--env] [--max-k <K>] [--lz77] [--sidecar-dir <dir>] [-x|--exec|--raw]
  ecdc decode --codec <model.ecdc> [--bpe <merges.txt>] [input] [-o <output>] [--format <binary|hex|sorted-base64>] [--length <N>] [--skip-shebang]
  ecdc <self-extracting-file> [-o <output>]
  ecdc transcode --from <bytes|utf8|varint> --to <bytes|utf8|varint> [input] [-o <output>] [--format <binary|hex|sorted-base64>]
  ecdc analyze --codec <model.ecdc> [--bpe <merges.txt>] <input> [--json] [--surprisal]
  ecdc bank-analyze (--codec-dir <dir> | --codecs <a.ecdc,b.ecdc,...>) <input> [--json] [--pca-preprocess <row-centered|excess-over-oracle|column-centered>] [--pca-window <N>] [--export-stats <json>] [--export-pca <json>] [--export-pca-scores] [--export-db <path> --db-format <ecdb|csv|jsonl> --db-window <N>]
  ecdc inspect <model.ecdc>
  ecdc bench --codec <model.ecdc> [--bpe <merges.txt>] <input> [--iters <N>]
  ecdc generate --codec <model.ecdc> [--bpe <merges.txt>] [--symbols <N>] [--seed <U64>] [--random-in <file>] [--stop-on-eos] [-o <output>]
  ecdc interleave-build --codecs <a.ecdc,b.ecdc,...> -o <bundle.ecic> [--context <lockstep|resume|reset>] [--golomb-k <N>] [--lookahead <N>] [--lz77] [--length-declared]
  ecdc interleave-encode (--codec <bundle.ecic> | --codecs <a.ecdc,b.ecdc,...>) [--bpe <merges.txt>] [input] [-o <output>] [--format <binary|hex|sorted-base64>] [--context <lockstep|resume|reset>] [--golomb-k <N>] [--lookahead <N>] [--lz77] [--length-declared]
  ecdc interleave-decode (--codec <bundle.ecic> | --codecs <a.ecdc,b.ecdc,...>) [--bpe <merges.txt>] [input] [-o <output>] [--format <binary|hex|sorted-base64>] [--length <N>] [--skip-shebang]
  ecdc interleave-trace (--codec <bundle.ecic> | --codecs <a.ecdc,b.ecdc,...>) [--bpe <merges.txt>] <input> [--json] [--context <lockstep|resume|reset>] [--golomb-k <N>] [--lookahead <N>] [--lz77]
  ecdc interleave-train --codecs <a.ecdc,b.ecdc,...> --train <file> [--val <file>] [-o <bundle.ecic>] [--out-dir <dir>] [--mode <hard|soft>] [--iters <N>] [--order <k>] [--max-states <S>] [--strategy <range|huffman|arith>] [--context <lockstep|resume|reset>] [--lz77]
  ecdc mix-build --codecs <a.ecdc,b.ecdc,...> -o <bundle.ecmc> [--coder <auto|range|arithmetic>] [--temperature <T>] [--decay <G>] [--length-declared]
  ecdc mix-encode (--codec <bundle.ecmc> | --codecs <a.ecdc,b.ecdc,...>) [--bpe <merges.txt>] [input] [-o <output>] [--format <binary|hex|sorted-base64>] [--coder <auto|range|arithmetic>] [--temperature <T>] [--decay <G>] [--length-declared]
  ecdc mix-decode (--codec <bundle.ecmc> | --codecs <a.ecdc,b.ecdc,...>) [--bpe <merges.txt>] [input] [-o <output>] [--format <binary|hex|sorted-base64>] [--coder <auto|range|arithmetic>] [--temperature <T>] [--decay <G>] [--length <N>]
  ecdc mix-trace (--codec <bundle.ecmc> | --codecs <a.ecdc,b.ecdc,...>) [--bpe <merges.txt>] <input> [--json] [--coder <auto|range|arithmetic>] [--temperature <T>] [--decay <G>]
  ecdc ui [--host 127.0.0.1] [--port 7878] [--dataset <dir>] [--source-dir <dir>] [--codec <model.ecdc>] [--web-dir <dir>]
  ecdc line-tree <index|build|inspect|extract|serve> [OPTIONS]

TRAIN OPTIONS:
  --order <N>                             Markov order (default: 1; use 0 or 1 for words)
  --alphabet <bytes|ascii|utf8|tokens|words>
                                          Alphabet type (default: bytes)
  --bpe-vocab <N>                         Target vocab size for --alphabet tokens (default: 512)
  --bpe-out <path>                        Output path for BPE merge table (default: <model>.bpe.txt)
  --word-vocab <N>                        Max dictionary size for --alphabet words (default: 2048)
  --fuzzy-huffman                         Use Fuzzy Huffman (randomizes 0/1 branch polarity per node)
  --fuzzy-seed <u64>                      Deterministic PRNG seed for --fuzzy-huffman (default: random)
  --sort-preserving                       Use Garsia-Wachs optimal alphabetic codes
  --gilbert-moore                         Use Gilbert-Moore alphabetic codes
  --arithmetic                            Use bit-renormalizing arithmetic coder (sort-preserving)
  --range                                 Use byte-renormalizing range coder (fast, sort-preserving)
  --neural                                Train a small 1-3 layer neural network + arithmetic coder
  --nn-preset <tiny-mlp|fast-mlp|small-attention|deep-attention>
                                          Load a standard neural architecture preset (implies --neural)
  --nn-layers <1..=3>                     Neural MLP hidden layers (default: 2)
  --nn-attention <0|1>                    Neural self-attention layers (default: 1)
  --nn-heads <1..=8>                      Attention heads when --nn-attention 1 (default: 2)
  --nn-context <1..=16>                   Neural context window length in symbols (default: 6)
  --nn-embed <4..=64>                     Symbol embedding dimension (default: 16)
  --nn-hidden <8..=256>                   MLP hidden layer width (default: 48)
  --nn-activation <gelu|relu|tanh|silu>   Hidden layer activation (default: gelu)
  --nn-lr <float>                         Adam learning rate (default: 0.01)
  --nn-epochs <1..=100>                   Training epochs (default: 6)
  --nn-batch <1..=256>                    Mini-batch size (default: 32)
  --nn-weight-decay <float>               L2 weight decay (default: 1e-4)
  --nn-seed <u64>                         Deterministic PRNG seed (default: 42)
  --cdf-bits <N>                          CDF precision bits for --arithmetic/--range/--neural (10..=15, default: 14)
  --max-states <N>                        Maximum Markov states (default: 256)
  --min-count <N>                         Minimum context count (default: 4)
  --max-code-len <N>                      Maximum codeword length in bits (default: 15)
  --length-declared                       Compile without EOS sentinel (default: EOS-delimited)
  --lz77                                  Enable integrated LZ77 sliding-window compression
  --lz77-window <N>                       LZ77 sliding window size in symbols (64..=65536, default: 32768; implies --lz77)
  --lz77-min-match <N>                    LZ77 minimum match length (2..=16, default: 4; implies --lz77)
  --lz77-max-match <N>                    LZ77 maximum match length (min..=4096, default: 258; implies --lz77)
  --lz77-max-chain <N>                    LZ77 hash-chain probe depth (1..=512, default: 32; implies --lz77)
  --lz77-no-lazy                          Disable LZ77 lazy matching for faster greedy encoding (implies --lz77)

WIRE FORMAT OPTIONS (encode / decode / transcode / sfx):
  -f, --format <binary|hex|sorted-base64> Output/input wire encoding (default: binary; aliases: bin, raw, sbase64, s64)

SELF-EXTRACTING OPTIONS (sfx / encode --sfx):
  --sfx, --self-extract                   Prepend a #! shebang header and mark output file executable (decompresses to stdout)
  --interpreter <path>                    Override the #! interpreter path (default: current ecdc binary path)
  --env                                   Use `#!/usr/bin/env -S ecdc` for PATH-portable self-extracting files

EXECUTABLE / SFX INPUT OPTIONS (train / encode / sfx):
  (default)                               ecdc self-extracting (#!) files are automatically decoded in-process
  -x, --exec, --exec-inputs               Also execute any other executable (+x) input file and read its stdout
  --raw, --no-exec                        Read literal file bytes without decoding #! SFX headers or executing files"
    );
}

fn is_known_subcommand(s: &str) -> bool {
    matches!(
        s,
        "train"
            | "encode"
            | "sfx"
            | "decode"
            | "transcode"
            | "analyze"
            | "bank-analyze"
            | "inspect"
            | "bench"
            | "generate"
            | "interleave-build"
            | "interleave-encode"
            | "interleave-decode"
            | "interleave-trace"
            | "interleave-train"
            | "mix-build"
            | "mix-encode"
            | "mix-decode"
            | "mix-trace"
            | "ui"
            | "line-tree"
    )
}

fn split_shebang_args(line: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = line.chars().peekable();

    while let Some(ch) = chars.next() {
        match quote {
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    cur.push(ch);
                }
            }
            Some('"') => {
                if ch == '"' {
                    quote = None;
                } else if ch == '\\' {
                    if let Some(esc) = chars.next() {
                        cur.push(esc);
                    }
                } else {
                    cur.push(ch);
                }
            }
            Some(_) => unreachable!(),
            None => {
                if ch.is_ascii_whitespace() {
                    if in_token {
                        out.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                } else if ch == '\'' || ch == '"' {
                    quote = Some(ch);
                    in_token = true;
                } else {
                    cur.push(ch);
                    in_token = true;
                }
            }
        }
    }
    if quote.is_some() {
        return Err("unterminated quote in shebang arguments".into());
    }
    if in_token {
        out.push(cur);
    }
    Ok(out)
}

pub(crate) fn quote_shebang_arg(arg: &str) -> String {
    if arg.is_empty()
        || arg
            .chars()
            .any(|c| c.is_ascii_whitespace() || c == '\'' || c == '"')
    {
        let escaped = arg.replace('\\', "\\\\").replace('"', "\\\"");
        format!("\"{}\"", escaped)
    } else {
        arg.to_string()
    }
}

fn strip_shebang_line(data: &[u8], force: bool) -> &[u8] {
    if !data.starts_with(b"#!") {
        return data;
    }
    if let Some(nl) = data.iter().position(|&b| b == b'\n') {
        let header = &data[2..nl];
        let is_ecdc_header = std::str::from_utf8(header)
            .map(|s| s.contains("ecdc"))
            .unwrap_or(false);
        if force || is_ecdc_header {
            return &data[nl + 1..];
        }
    }
    data
}

/// Resolves `decode` arguments from either a direct `#!...ecdc decode ...` header
/// or a compact runnable alias header like `#!../../0` whose target wrapper script
/// invokes `ecdc decode --skip-shebang --codec "$(dirname "$0")/codecs/<id>.ecdc"`.
fn resolve_shebang_decode_args(path: &str, raw: &[u8]) -> Option<(Vec<String>, usize)> {
    if !raw.starts_with(b"#!") {
        return None;
    }
    let nl = raw.iter().position(|&b| b == b'\n')?;
    let header_str = std::str::from_utf8(&raw[2..nl])
        .ok()?
        .trim_end_matches('\r')
        .trim();
    let tokens = split_shebang_args(header_str).ok()?;

    // Case 1: Direct `#!...ecdc decode ...`
    if header_str.contains("ecdc") {
        if let Some(decode_idx) = tokens.iter().position(|t| t == "decode") {
            return Some((tokens[decode_idx + 1..].to_vec(), nl + 1));
        }
    }

    // Case 2: Compact runnable alias `#!../../0` or `#!./0`
    if tokens.len() == 1 {
        let alias_ref = &tokens[0];
        let parent = std::path::Path::new(path)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let alias_path = if std::path::Path::new(alias_ref).is_absolute() {
            std::path::PathBuf::from(alias_ref)
        } else {
            parent.join(alias_ref)
        };
        if let Ok(wrapper_bytes) = fs::read(&alias_path) {
            if wrapper_bytes.len() <= 2048 {
                if let Ok(wrapper_text) = std::str::from_utf8(&wrapper_bytes) {
                    let alias_dir = alias_path
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or_else(|| std::path::Path::new("."));
                    let alias_dir_str = alias_dir.to_string_lossy().replace('\\', "/");
                    for line in wrapper_text.lines() {
                        let trimmed = line.trim();
                        if trimmed.starts_with('#') || trimmed.is_empty() {
                            continue;
                        }
                        if trimmed.contains("ecdc") && trimmed.contains("decode") {
                            let expanded = trimmed
                                .replace("$(dirname \"$0\")", &alias_dir_str)
                                .replace("$(dirname '$0')", &alias_dir_str)
                                .replace("\"$@\"", "")
                                .replace("$@", "");
                            if let Ok(wtoks) = split_shebang_args(&expanded) {
                                if let Some(d_idx) = wtoks.iter().position(|t| t == "decode") {
                                    return Some((wtoks[d_idx + 1..].to_vec(), nl + 1));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn cmd_run_shebang_file(path: &str, extra_args: &[String]) -> Result<(), String> {
    let raw = fs::read(path).map_err(|e| format!("failed to read '{}': {}", path, e))?;
    let (mut decode_args, _) = resolve_shebang_decode_args(path, &raw).ok_or_else(|| {
        format!(
            "unknown subcommand '{}' (not an ecdc self-extracting #! file). Run `ecdc --help`.",
            path
        )
    })?;
    if !decode_args.iter().any(|a| a == "--skip-shebang") {
        decode_args.push("--skip-shebang".to_string());
    }
    decode_args.extend_from_slice(extra_args);
    decode_args.push(path.to_string());
    cmd_decode(&decode_args)
}

fn run() -> Result<(), String> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    if raw_args.is_empty() || raw_args[0] == "-h" || raw_args[0] == "--help" {
        usage();
        return Ok(());
    }

    // Linux kernels pass all arguments on a `#!` line as a single `argv[1]` string
    // (e.g. `#!/path/to/ecdc decode --codec /path/to/model.ecdc`). Split it if needed.
    let args = if !is_known_subcommand(&raw_args[0])
        && raw_args[0].contains(|c: char| c.is_ascii_whitespace())
    {
        let mut expanded = split_shebang_args(&raw_args[0])?;
        expanded.extend_from_slice(&raw_args[1..]);
        expanded
    } else {
        raw_args
    };

    if args.is_empty() {
        usage();
        return Ok(());
    }

    match args[0].as_str() {
        "train" => cmd_train(&args[1..]),
        "encode" => cmd_encode(&args[1..], false),
        "sfx" => cmd_encode(&args[1..], true),
        "decode" => cmd_decode(&args[1..]),
        "transcode" => cmd_transcode(&args[1..]),
        "analyze" => cmd_analyze(&args[1..]),
        "bank-analyze" => multi_cli::cmd_bank_analyze(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "generate" => cmd_generate(&args[1..]),
        "interleave-build" => cmd_interleave_build(&args[1..]),
        "interleave-encode" => cmd_interleave_encode(&args[1..]),
        "interleave-decode" => cmd_interleave_decode(&args[1..]),
        "interleave-trace" => cmd_interleave_trace(&args[1..]),
        "interleave-train" => multi_cli::cmd_interleave_train(&args[1..]),
        "mix-build" => cmd_mix_build(&args[1..]),
        "mix-encode" => cmd_mix_encode(&args[1..]),
        "mix-decode" => cmd_mix_decode(&args[1..]),
        "mix-trace" => cmd_mix_trace(&args[1..]),
        "ui" => cmd_ui(&args[1..]),
        "line-tree" => line_tree_cli::cmd_line_tree(&args[1..]),
        other => {
            if std::path::Path::new(other).is_file() {
                cmd_run_shebang_file(other, &args[1..])
            } else {
                Err(format!(
                    "unknown subcommand '{}'. Run `ecdc --help`.",
                    other
                ))
            }
        }
    }
}

fn save_bpe_file(path: &str, bpe: &ByteBpeTokenizer) -> Result<(), String> {
    let mut out = String::new();
    out.push_str("# entropy-codec ByteBpeTokenizer merges (left right -> 256 + line_idx)\n");
    for &(a, b) in bpe.merges() {
        out.push_str(&format!("{} {}\n", a, b));
    }
    fs::write(path, out).map_err(|e| format!("failed to write BPE merges '{}': {}", path, e))
}

fn load_bpe_file(path: &str) -> Result<ByteBpeTokenizer, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read BPE merges '{}': {}", path, e))?;
    let mut merges = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let a: u32 = parts
            .next()
            .ok_or_else(|| format!("invalid BPE merge on line {}", lineno + 1))?
            .parse()
            .map_err(|_| format!("invalid token ID on line {}", lineno + 1))?;
        let b: u32 = parts
            .next()
            .ok_or_else(|| format!("invalid BPE merge on line {}", lineno + 1))?
            .parse()
            .map_err(|_| format!("invalid token ID on line {}", lineno + 1))?;
        merges.push((a, b));
    }
    ByteBpeTokenizer::from_merges(&merges).map_err(|e| e.to_string())
}

fn bytes_to_ascii_syms(data: &[u8]) -> Result<Vec<u32>, String> {
    let mut syms = Vec::with_capacity(data.len());
    for (idx, &b) in data.iter().enumerate() {
        if b >= 128 {
            return Err(format!("non-ASCII byte 0x{:02x} at offset {}", b, idx));
        }
        syms.push(b as u32);
    }
    Ok(syms)
}

fn ascii_syms_to_bytes(syms: &[u32]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(syms.len());
    for &s in syms {
        if s >= 128 {
            return Err(format!("decoded symbol {} out of 7-bit ASCII range", s));
        }
        out.push(s as u8);
    }
    Ok(out)
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let mut inputs = Vec::new();
    let mut output: Option<String> = None;
    let mut order = 1usize;
    let mut alphabet_mode = String::from("bytes");
    let mut bpe_vocab = 512u32;
    let mut bpe_out: Option<String> = None;
    let mut word_vocab = 2048u32;
    let mut strategy = CodeStrategy::CanonicalHuffman;
    let mut fuzzy_seed: Option<u64> = None;
    let mut max_states = 256usize;
    let mut min_count = 4u64;
    let mut max_code_len = 15u8;
    let mut cdf_bits = entropy_codec::DEFAULT_CDF_BITS;
    let mut framing = Framing::EosDelimited; // CLI default
    let mut nn_cfg = NeuralConfig::default();
    let mut lz77_enabled = false;
    let mut lz77_cfg = Lz77Config::default();
    let mut exec_mode = InputExecMode::AutoSfx;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output = Some(args.get(i).ok_or("missing value for -o")?.clone());
            }
            "--order" => {
                i += 1;
                order = args
                    .get(i)
                    .ok_or("missing value for --order")?
                    .parse()
                    .map_err(|_| "invalid --order")?;
            }
            "--alphabet" => {
                i += 1;
                alphabet_mode = args.get(i).ok_or("missing value for --alphabet")?.clone();
                if !matches!(
                    alphabet_mode.as_str(),
                    "bytes" | "ascii" | "utf8" | "tokens" | "words"
                ) {
                    return Err(format!("unsupported alphabet '{}'", alphabet_mode));
                }
            }
            "--word-vocab" => {
                i += 1;
                word_vocab = args
                    .get(i)
                    .ok_or("missing value for --word-vocab")?
                    .parse()
                    .map_err(|_| "invalid --word-vocab")?;
            }
            "--bpe-vocab" => {
                i += 1;
                bpe_vocab = args
                    .get(i)
                    .ok_or("missing value for --bpe-vocab")?
                    .parse()
                    .map_err(|_| "invalid --bpe-vocab")?;
            }
            "--bpe-out" => {
                i += 1;
                bpe_out = Some(args.get(i).ok_or("missing value for --bpe-out")?.clone());
            }
            "--fuzzy-huffman" => strategy = CodeStrategy::FuzzyHuffman,
            "--fuzzy-seed" => {
                i += 1;
                let s = args.get(i).ok_or("missing value for --fuzzy-seed")?;
                fuzzy_seed = Some(s.parse().map_err(|_| "invalid --fuzzy-seed")?);
            }
            "--sort-preserving" => strategy = CodeStrategy::GarsiaWachs,
            "--gilbert-moore" => strategy = CodeStrategy::GilbertMoore,
            "--arithmetic" => strategy = CodeStrategy::Arithmetic,
            "--range" => strategy = CodeStrategy::Range,
            "--neural" => strategy = CodeStrategy::Neural,
            "--nn-preset" => {
                i += 1;
                let s = args.get(i).ok_or("missing value for --nn-preset")?;
                nn_cfg = NeuralConfig::from_preset(s).map_err(|e| e.to_string())?;
                strategy = CodeStrategy::Neural;
            }
            "--nn-layers" => {
                i += 1;
                nn_cfg.num_layers = args
                    .get(i)
                    .ok_or("missing value for --nn-layers")?
                    .parse()
                    .map_err(|_| "invalid --nn-layers")?;
            }
            "--nn-attention" => {
                i += 1;
                nn_cfg.attention_layers = args
                    .get(i)
                    .ok_or("missing value for --nn-attention")?
                    .parse()
                    .map_err(|_| "invalid --nn-attention")?;
            }
            "--nn-heads" => {
                i += 1;
                nn_cfg.num_heads = args
                    .get(i)
                    .ok_or("missing value for --nn-heads")?
                    .parse()
                    .map_err(|_| "invalid --nn-heads")?;
            }
            "--nn-context" => {
                i += 1;
                nn_cfg.context_len = args
                    .get(i)
                    .ok_or("missing value for --nn-context")?
                    .parse()
                    .map_err(|_| "invalid --nn-context")?;
            }
            "--nn-embed" => {
                i += 1;
                nn_cfg.embed_dim = args
                    .get(i)
                    .ok_or("missing value for --nn-embed")?
                    .parse()
                    .map_err(|_| "invalid --nn-embed")?;
            }
            "--nn-hidden" => {
                i += 1;
                nn_cfg.hidden_dim = args
                    .get(i)
                    .ok_or("missing value for --nn-hidden")?
                    .parse()
                    .map_err(|_| "invalid --nn-hidden")?;
            }
            "--nn-activation" => {
                i += 1;
                let s = args.get(i).ok_or("missing value for --nn-activation")?;
                nn_cfg.activation = NeuralActivation::parse_str(s).map_err(|e| e.to_string())?;
            }
            "--nn-lr" => {
                i += 1;
                nn_cfg.learning_rate = args
                    .get(i)
                    .ok_or("missing value for --nn-lr")?
                    .parse()
                    .map_err(|_| "invalid --nn-lr")?;
            }
            "--nn-epochs" => {
                i += 1;
                nn_cfg.epochs = args
                    .get(i)
                    .ok_or("missing value for --nn-epochs")?
                    .parse()
                    .map_err(|_| "invalid --nn-epochs")?;
            }
            "--nn-batch" => {
                i += 1;
                nn_cfg.batch_size = args
                    .get(i)
                    .ok_or("missing value for --nn-batch")?
                    .parse()
                    .map_err(|_| "invalid --nn-batch")?;
            }
            "--nn-weight-decay" => {
                i += 1;
                nn_cfg.weight_decay = args
                    .get(i)
                    .ok_or("missing value for --nn-weight-decay")?
                    .parse()
                    .map_err(|_| "invalid --nn-weight-decay")?;
            }
            "--nn-seed" => {
                i += 1;
                nn_cfg.seed = args
                    .get(i)
                    .ok_or("missing value for --nn-seed")?
                    .parse()
                    .map_err(|_| "invalid --nn-seed")?;
            }
            "--cdf-bits" => {
                i += 1;
                cdf_bits = args
                    .get(i)
                    .ok_or("missing value for --cdf-bits")?
                    .parse()
                    .map_err(|_| "invalid --cdf-bits")?;
            }
            "--max-states" => {
                i += 1;
                max_states = args
                    .get(i)
                    .ok_or("missing value for --max-states")?
                    .parse()
                    .map_err(|_| "invalid --max-states")?;
            }
            "--min-count" => {
                i += 1;
                min_count = args
                    .get(i)
                    .ok_or("missing value for --min-count")?
                    .parse()
                    .map_err(|_| "invalid --min-count")?;
            }
            "--max-code-len" => {
                i += 1;
                max_code_len = args
                    .get(i)
                    .ok_or("missing value for --max-code-len")?
                    .parse()
                    .map_err(|_| "invalid --max-code-len")?;
            }
            "--length-declared" => framing = Framing::LengthDeclared,
            "--lz77" => lz77_enabled = true,
            "--lz77-window" => {
                i += 1;
                lz77_cfg.window_size = args
                    .get(i)
                    .ok_or("missing value for --lz77-window")?
                    .parse()
                    .map_err(|_| "invalid --lz77-window")?;
                lz77_enabled = true;
            }
            "--lz77-min-match" => {
                i += 1;
                lz77_cfg.min_match = args
                    .get(i)
                    .ok_or("missing value for --lz77-min-match")?
                    .parse()
                    .map_err(|_| "invalid --lz77-min-match")?;
                lz77_enabled = true;
            }
            "--lz77-max-match" => {
                i += 1;
                lz77_cfg.max_match = args
                    .get(i)
                    .ok_or("missing value for --lz77-max-match")?
                    .parse()
                    .map_err(|_| "invalid --lz77-max-match")?;
                lz77_enabled = true;
            }
            "--lz77-max-chain" => {
                i += 1;
                lz77_cfg.max_chain = args
                    .get(i)
                    .ok_or("missing value for --lz77-max-chain")?
                    .parse()
                    .map_err(|_| "invalid --lz77-max-chain")?;
                lz77_enabled = true;
            }
            "--lz77-no-lazy" => {
                lz77_cfg.lazy_match = false;
                lz77_enabled = true;
            }
            "-x" | "--exec" | "--exec-inputs" => exec_mode = InputExecMode::ExecAll,
            "--raw" | "--no-exec" => exec_mode = InputExecMode::Raw,
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            path => inputs.push(path.to_string()),
        }
        i += 1;
    }

    let out_path = output.ok_or("missing required -o <model.ecdc>")?;
    if inputs.is_empty() {
        return Err("at least one corpus input file is required".into());
    }

    let mut raw_chunks = Vec::with_capacity(inputs.len());
    for path in &inputs {
        let data = read_file_with_exec_mode(path, exec_mode)?;
        raw_chunks.push((path.as_str(), data));
    }

    let (alphabet, trained_bpe, trained_words) = match alphabet_mode.as_str() {
        "bytes" => (AlphabetKind::Bytes, None, None),
        "ascii" => (AlphabetKind::Tokens { vocab_size: 128 }, None, None),
        "utf8" => (AlphabetKind::Utf8, None, None),
        "tokens" => {
            if bpe_vocab < 257 {
                return Err("--bpe-vocab must be >= 257".into());
            }
            // Train BPE on up to 64 KiB of the corpus for fast, representative merge learning.
            let mut sample = Vec::new();
            for (_, chunk) in &raw_chunks {
                if sample.len() >= 65_536 {
                    break;
                }
                let take = (65_536 - sample.len()).min(chunk.len());
                sample.extend_from_slice(&chunk[..take]);
            }
            let bpe = ByteBpeTokenizer::train(&sample, bpe_vocab);
            let bpe_path = bpe_out.unwrap_or_else(|| {
                if let Some(stem) = out_path.strip_suffix(".ecdc") {
                    format!("{}.bpe.txt", stem)
                } else {
                    format!("{}.bpe.txt", out_path)
                }
            });
            save_bpe_file(&bpe_path, &bpe)?;
            eprintln!(
                "Trained Byte-BPE tokenizer -> {} (vocab_size={}, merges={})",
                bpe_path,
                bpe.vocab_size(),
                bpe.merges().len()
            );
            (
                AlphabetKind::Tokens {
                    vocab_size: bpe.vocab_size(),
                },
                Some(bpe),
                None,
            )
        }
        "words" => {
            if word_vocab == 0 {
                return Err("--word-vocab must be >= 1".into());
            }
            let chunk_slices: Vec<&[u8]> = raw_chunks.iter().map(|(_, d)| d.as_slice()).collect();
            let dict = WordDictionary::train_chunks(&chunk_slices, word_vocab, 2);
            eprintln!(
                "Trained prefix-free word dictionary (vocab_size={} frequent words, embedded in .ecdc)",
                dict.vocab_size()
            );
            (
                AlphabetKind::Words {
                    vocab_size: dict.vocab_size(),
                },
                None,
                Some(dict),
            )
        }
        _ => unreachable!(),
    };

    let codec = if strategy == CodeStrategy::Neural {
        if lz77_enabled {
            return Err("--lz77 is not supported with --neural".into());
        }
        nn_cfg.cdf_bits = cdf_bits;
        match alphabet {
            AlphabetKind::Bytes => {
                let mut all_bytes = Vec::new();
                for (_, data) in &raw_chunks {
                    all_bytes.extend_from_slice(data);
                }
                CompiledCodec::train_neural_bytes(&all_bytes, nn_cfg, framing)
                    .map_err(|e| e.to_string())?
            }
            AlphabetKind::Utf8 => {
                let mut all_text = String::new();
                for (path, data) in &raw_chunks {
                    let text = String::from_utf8(data.clone())
                        .map_err(|_| format!("'{}' is not valid UTF-8", path))?;
                    all_text.push_str(&text);
                }
                CompiledCodec::train_neural_str(&all_text, nn_cfg, framing)
                    .map_err(|e| e.to_string())?
            }
            AlphabetKind::Tokens { vocab_size } => {
                let mut all_syms = Vec::new();
                for (_, data) in &raw_chunks {
                    if let Some(ref bpe) = trained_bpe {
                        all_syms.extend(bpe.encode_bytes(data));
                    } else if vocab_size == 128 {
                        all_syms.extend(bytes_to_ascii_syms(data)?);
                    } else {
                        return Err("tokens alphabet requires BPE tokenizer".into());
                    }
                }
                CompiledCodec::train_neural_symbols(alphabet, &all_syms, nn_cfg, framing)
                    .map_err(|e| e.to_string())?
            }
            AlphabetKind::Words { .. } => {
                let dict = trained_words.unwrap();
                let mut all_bytes = Vec::new();
                for (_, data) in &raw_chunks {
                    all_bytes.extend_from_slice(data);
                }
                CompiledCodec::train_neural_words(&all_bytes, dict, nn_cfg, framing)
                    .map_err(|e| e.to_string())?
            }
        }
    } else {
        let mut mcfg = match alphabet {
            AlphabetKind::Words { vocab_size } => {
                let mut cfg = MarkovConfig::words(vocab_size, order);
                cfg.max_states = if order == 0 { 1 } else { max_states };
                cfg.min_context_count = min_count;
                cfg
            }
            _ => MarkovConfig {
                alphabet,
                order,
                max_states,
                min_context_count: min_count,
                ..MarkovConfig::default()
            },
        };
        if alphabet == AlphabetKind::Utf8 && max_states == 256 {
            mcfg.max_states = 512;
        }

        let mut trainer = MarkovTrainer::new(mcfg).map_err(|e| e.to_string())?;
        for (path, data) in &raw_chunks {
            match alphabet {
                AlphabetKind::Bytes => trainer.feed_bytes(data),
                AlphabetKind::Utf8 => {
                    let text = String::from_utf8(data.clone())
                        .map_err(|_| format!("'{}' is not valid UTF-8", path))?;
                    trainer.feed_str(&text);
                }
                AlphabetKind::Tokens { vocab_size } => {
                    if let Some(ref bpe) = trained_bpe {
                        let tokens = bpe.encode_bytes(data);
                        trainer.feed_symbols(&tokens);
                    } else if vocab_size == 128 {
                        let syms = bytes_to_ascii_syms(data)?;
                        trainer.feed_symbols(&syms);
                    } else {
                        return Err("tokens alphabet requires BPE tokenizer".into());
                    }
                }
                AlphabetKind::Words { .. } => {
                    let dict = trained_words.as_ref().unwrap();
                    trainer.feed_words(data, dict);
                }
            }
        }

        let model = trainer.build().map_err(|e| e.to_string())?;
        let resolved_fuzzy_seed = fuzzy_seed.unwrap_or_else(|| {
            let mut h = RandomState::new().build_hasher();
            h.write_u64(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0),
            );
            h.finish()
        });
        let ccfg = CodecConfig {
            strategy,
            framing,
            max_code_len,
            cdf_bits,
            fuzzy_seed: resolved_fuzzy_seed,
            lz77: if lz77_enabled { Some(lz77_cfg) } else { None },
            ..CodecConfig::default()
        };
        if let Some(dict) = trained_words {
            CompiledCodec::compile_words(&model, dict, ccfg).map_err(|e| e.to_string())?
        } else {
            CompiledCodec::compile(&model, ccfg).map_err(|e| e.to_string())?
        }
    };
    let serialized = codec.to_bytes();
    fs::write(&out_path, &serialized)
        .map_err(|e| format!("failed to write '{}': {}", out_path, e))?;

    let lz_desc = match codec.lz77() {
        Some(lz) => format!(
            ", lz77=(win={}, min={}, max={}, chain={}, lazy={})",
            lz.window_size, lz.min_match, lz.max_match, lz.max_chain, lz.lazy_match
        ),
        None => String::new(),
    };
    eprintln!(
        "Trained codec -> {} ({} bytes, {} states, order={}, strategy={:?}, framing={:?}{})",
        out_path,
        serialized.len(),
        codec.num_states(),
        codec.order(),
        codec.strategy(),
        codec.framing(),
        lz_desc
    );
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputExecMode {
    /// Automatically decode `ecdc` self-extracting (`#!`) files in-process; read other files literally.
    AutoSfx,
    /// Decode `ecdc` SFX files in-process AND execute any other executable (`+x`) input file, reading its stdout.
    ExecAll,
    /// Always read literal bytes from disk (disable SFX auto-decoding and execution).
    Raw,
}

fn is_file_executable(path: &str) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .map(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        false
    }
}

fn decode_ecdc_sfx_in_process(path: &str, raw: &[u8]) -> Result<Vec<u8>, String> {
    let (tokens, payload_start) = resolve_shebang_decode_args(path, raw)
        .ok_or_else(|| format!("shebang header in '{}' does not invoke `ecdc decode`", path))?;

    let mut codec_path: Option<String> = None;
    let mut bpe_path: Option<String> = None;
    let mut input_format = OutputFormat::Binary;
    let mut length: Option<usize> = None;

    let mut i = 0;
    while i < tokens.len() {
        match tokens[i].as_str() {
            "--codec" | "-c" => {
                i += 1;
                codec_path = Some(tokens.get(i).ok_or("missing --codec in #! header")?.clone());
            }
            "--bpe" => {
                i += 1;
                bpe_path = Some(tokens.get(i).ok_or("missing --bpe in #! header")?.clone());
            }
            "-f" | "--format" => {
                i += 1;
                let fmt_str = tokens.get(i).ok_or("missing --format in #! header")?;
                input_format = parse_output_format(fmt_str)?;
            }
            arg if arg.starts_with("--format=") => {
                input_format = parse_output_format(&arg["--format=".len()..])?;
            }
            "--length" | "-n" => {
                i += 1;
                length = Some(
                    tokens
                        .get(i)
                        .ok_or("missing --length in #! header")?
                        .parse()
                        .map_err(|_| "invalid --length in #! header")?,
                );
            }
            "--skip-shebang" => {}
            _ => {}
        }
        i += 1;
    }

    let codec_p = codec_path
        .as_deref()
        .ok_or_else(|| format!("missing --codec in #! header of '{}'", path))?;
    decode_payload_bytes(
        codec_p,
        bpe_path.as_deref(),
        input_format,
        length,
        &raw[payload_start..],
    )
}

fn read_file_with_exec_mode(path: &str, mode: InputExecMode) -> Result<Vec<u8>, String> {
    if mode == InputExecMode::Raw {
        return fs::read(path).map_err(|e| format!("failed to read '{}': {}", path, e));
    }

    let raw = fs::read(path).map_err(|e| format!("failed to read '{}': {}", path, e))?;
    if resolve_shebang_decode_args(path, &raw).is_some() {
        return decode_ecdc_sfx_in_process(path, &raw);
    }

    if mode == InputExecMode::ExecAll && is_file_executable(path) {
        let exe_path = fs::canonicalize(path)
            .map_err(|e| format!("failed to resolve executable '{}': {}", path, e))?;
        let output = process::Command::new(&exe_path)
            .output()
            .map_err(|e| format!("failed to execute '{}': {}", path, e))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "executable input '{}' exited with {}: {}",
                path,
                output.status,
                stderr.trim()
            ));
        }
        return Ok(output.stdout);
    }

    Ok(raw)
}

pub(crate) fn read_input_with_mode(
    path: Option<&str>,
    mode: InputExecMode,
) -> Result<Vec<u8>, String> {
    match path {
        Some(p) => read_file_with_exec_mode(p, mode),
        None => {
            let mut buf = Vec::new();
            io::stdin()
                .read_to_end(&mut buf)
                .map_err(|e| format!("stdin read failed: {}", e))?;
            Ok(buf)
        }
    }
}

fn decode_payload_bytes(
    codec_path: &str,
    bpe_path: Option<&str>,
    input_format: OutputFormat,
    length: Option<usize>,
    payload: &[u8],
) -> Result<Vec<u8>, String> {
    let codec = load_codec_file(codec_path)?;
    let input = input_format.decode(payload).map_err(|e| e.to_string())?;

    let decoded = match (codec.alphabet(), codec.framing(), length) {
        (AlphabetKind::Bytes, Framing::EosDelimited, None) => codec.decode_bytes_eos(&input),
        (AlphabetKind::Bytes, _, Some(n)) => codec.decode_bytes_exact(&input, n),
        (AlphabetKind::Bytes, Framing::LengthDeclared, None) => {
            return Err("length-declared codec requires --length <N> to decode".into());
        }
        (AlphabetKind::Utf8, Framing::EosDelimited, None) => {
            codec.decode_str_eos(&input).map(|s| s.into_bytes())
        }
        (AlphabetKind::Utf8, _, Some(n)) => {
            codec.decode_str_exact(&input, n).map(|s| s.into_bytes())
        }
        (AlphabetKind::Utf8, Framing::LengthDeclared, None) => {
            return Err("length-declared UTF-8 codec requires --length <chars>".into());
        }
        (AlphabetKind::Tokens { vocab_size }, framing, len) => {
            let syms = match (framing, len) {
                (Framing::EosDelimited, None) => codec.decode_symbols_eos(&input),
                (_, Some(n)) => codec.decode_symbols_exact(&input, n),
                (Framing::LengthDeclared, None) => {
                    return Err("length-declared tokens codec requires --length <N>".into());
                }
            }
            .map_err(|e| e.to_string())?;
            let bytes = if let Some(bp) = bpe_path {
                load_bpe_file(bp)?
                    .decode_bytes(&syms)
                    .map_err(|e| e.to_string())?
            } else if vocab_size == 128 {
                ascii_syms_to_bytes(&syms)?
            } else {
                return Err("tokens codec requires --bpe <merges.txt>".into());
            };
            Ok(bytes)
        }
        (AlphabetKind::Words { .. }, Framing::EosDelimited, None) => codec.decode_words_eos(&input),
        (AlphabetKind::Words { .. }, _, Some(n)) => codec.decode_words_exact(&input, n),
        (AlphabetKind::Words { .. }, Framing::LengthDeclared, None) => {
            return Err("length-declared words codec requires --length <words>".into());
        }
    }
    .map_err(|e| e.to_string())?;

    Ok(decoded)
}

fn read_input(path: Option<&str>) -> Result<Vec<u8>, String> {
    match path {
        Some(p) => fs::read(p).map_err(|e| format!("failed to read '{}': {}", p, e)),
        None => {
            let mut buf = Vec::new();
            io::stdin()
                .read_to_end(&mut buf)
                .map_err(|e| format!("stdin read failed: {}", e))?;
            Ok(buf)
        }
    }
}

pub(crate) fn write_output(path: Option<&str>, data: &[u8]) -> Result<(), String> {
    match path {
        Some(p) => fs::write(p, data).map_err(|e| format!("failed to write '{}': {}", p, e)),
        None => io::stdout()
            .write_all(data)
            .map_err(|e| format!("stdout write failed: {}", e)),
    }
}

pub(crate) fn load_codec_file(path: &str) -> Result<CompiledCodec, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read codec '{}': {}", path, e))?;
    CompiledCodec::from_bytes(&bytes).map_err(|e| e.to_string())
}

pub(crate) fn parse_output_format(s: &str) -> Result<OutputFormat, String> {
    OutputFormat::parse(s).ok_or_else(|| {
        format!(
            "invalid --format '{}' (expected binary, hex, or sorted-base64)",
            s
        )
    })
}

pub(crate) fn resolve_abs_path(p: &str) -> String {
    fs::canonicalize(p)
        .ok()
        .and_then(|pb| pb.into_os_string().into_string().ok())
        .unwrap_or_else(|| p.to_string())
}

pub(crate) fn build_sfx_shebang(
    interpreter_override: Option<&str>,
    use_env: bool,
    codec_path: &str,
    bpe_path: Option<&str>,
    output_format: OutputFormat,
    length_opt: Option<usize>,
) -> String {
    let interp = if let Some(custom) = interpreter_override {
        custom.to_string()
    } else if use_env {
        "/usr/bin/env -S ecdc".to_string()
    } else {
        let exe = env::current_exe()
            .ok()
            .and_then(|p| fs::canonicalize(&p).ok().or(Some(p)))
            .and_then(|p| p.into_os_string().into_string().ok());
        match exe {
            Some(path) if !path.chars().any(|c| c.is_ascii_whitespace()) => path,
            _ => "/usr/bin/env -S ecdc".to_string(),
        }
    };

    let abs_codec = resolve_abs_path(codec_path);
    let mut header = format!(
        "#!{} decode --skip-shebang --codec {}",
        interp,
        quote_shebang_arg(&abs_codec)
    );
    if let Some(bp) = bpe_path {
        let abs_bpe = resolve_abs_path(bp);
        header.push_str(&format!(" --bpe {}", quote_shebang_arg(&abs_bpe)));
    }
    if output_format != OutputFormat::Binary {
        header.push_str(&format!(" --format {}", output_format.as_str()));
    }
    if let Some(len) = length_opt {
        header.push_str(&format!(" --length {}", len));
    }
    header.push('\n');
    header
}

pub(crate) fn mark_executable(path: &str) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let meta = fs::metadata(path)
            .map_err(|e| format!("failed to stat '{}' for chmod +x: {}", path, e))?;
        let mut perms = meta.permissions();
        perms.set_mode(perms.mode() | 0o111);
        fs::set_permissions(path, perms)
            .map_err(|e| format!("failed to mark '{}' executable: {}", path, e))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

fn cmd_encode(args: &[String], default_sfx: bool) -> Result<(), String> {
    if args.iter().any(|a| a == "--codec-dir" || a == "--codecs") {
        return multi_cli::cmd_auto_encode(args, default_sfx);
    }
    let mut codec_path: Option<String> = None;
    let mut bpe_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut output_format = OutputFormat::Binary;
    let mut histogram_fmt: Option<HistogramFormat> = None;
    let mut self_extract = default_sfx;
    let mut interpreter: Option<String> = None;
    let mut use_env = false;
    let mut exec_mode = InputExecMode::AutoSfx;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec" | "-c" => {
                i += 1;
                codec_path = Some(args.get(i).ok_or("missing --codec")?.clone());
            }
            "--bpe" => {
                i += 1;
                bpe_path = Some(args.get(i).ok_or("missing --bpe")?.clone());
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing -o")?.clone());
            }
            "-f" | "--format" => {
                i += 1;
                let fmt_str = args
                    .get(i)
                    .ok_or("missing value for --format (expected binary, hex, or sorted-base64)")?;
                output_format = parse_output_format(fmt_str)?;
            }
            arg if arg.starts_with("--format=") => {
                output_format = parse_output_format(&arg["--format=".len()..])?;
            }
            "--histogram" => {
                i += 1;
                let fmt_str = args
                    .get(i)
                    .ok_or("missing value for --histogram (expected json, txt, or svg)")?;
                histogram_fmt = Some(HistogramFormat::parse(fmt_str).ok_or_else(|| {
                    format!(
                        "invalid --histogram format '{}' (expected json, txt, or svg)",
                        fmt_str
                    )
                })?);
            }
            arg if arg.starts_with("--histogram=") => {
                let fmt_str = &arg["--histogram=".len()..];
                histogram_fmt = Some(HistogramFormat::parse(fmt_str).ok_or_else(|| {
                    format!(
                        "invalid --histogram format '{}' (expected json, txt, or svg)",
                        fmt_str
                    )
                })?);
            }
            "--sfx" | "--self-extract" => self_extract = true,
            "--interpreter" => {
                i += 1;
                interpreter = Some(
                    args.get(i)
                        .ok_or("missing value for --interpreter")?
                        .clone(),
                );
                self_extract = true;
            }
            "--env" => {
                use_env = true;
                self_extract = true;
            }
            "-x" | "--exec" | "--exec-inputs" => exec_mode = InputExecMode::ExecAll,
            "--raw" | "--no-exec" => exec_mode = InputExecMode::Raw,
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            p => input_path = Some(p.to_string()),
        }
        i += 1;
    }

    let codec_path_str = codec_path.as_deref().ok_or("missing --codec")?;
    let codec = load_codec_file(codec_path_str)?;
    let input = read_input_with_mode(input_path.as_deref(), exec_mode)?;

    if let Some(fmt) = histogram_fmt {
        let hist = match codec.alphabet() {
            AlphabetKind::Bytes => codec.encode_bytes_histogram(&input),
            AlphabetKind::Utf8 => {
                let s = String::from_utf8(input).map_err(|_| "input is not valid UTF-8")?;
                codec.encode_str_histogram(&s)
            }
            AlphabetKind::Tokens { vocab_size } => {
                let syms = if let Some(bp) = bpe_path.as_deref() {
                    load_bpe_file(bp)?.encode_bytes(&input)
                } else if vocab_size == 128 {
                    bytes_to_ascii_syms(&input)?
                } else {
                    return Err("tokens codec requires --bpe <merges.txt>".into());
                };
                codec.encode_symbols_histogram(&syms)
            }
            AlphabetKind::Words { .. } => codec.encode_words_histogram(&input),
        }
        .map_err(|e| e.to_string())?;

        let mut rendered = hist.render(fmt);
        if fmt == HistogramFormat::Json && !rendered.ends_with('\n') {
            rendered.push('\n');
        }
        return write_output(output_path.as_deref(), rendered.as_bytes());
    }

    let (encoded, sym_count) = match (codec.alphabet(), codec.framing()) {
        (AlphabetKind::Bytes, Framing::EosDelimited) => (
            codec.encode_bytes_eos(&input).map_err(|e| e.to_string())?,
            input.len(),
        ),
        (AlphabetKind::Bytes, Framing::LengthDeclared) => (
            codec.encode_bytes(&input).map_err(|e| e.to_string())?,
            input.len(),
        ),
        (AlphabetKind::Utf8, Framing::EosDelimited) => {
            let s = String::from_utf8(input).map_err(|_| "input is not valid UTF-8")?;
            let cnt = s.chars().count();
            (codec.encode_str_eos(&s).map_err(|e| e.to_string())?, cnt)
        }
        (AlphabetKind::Utf8, Framing::LengthDeclared) => {
            let s = String::from_utf8(input).map_err(|_| "input is not valid UTF-8")?;
            let cnt = s.chars().count();
            (codec.encode_str(&s).map_err(|e| e.to_string())?, cnt)
        }
        (AlphabetKind::Tokens { vocab_size }, framing) => {
            let syms = if let Some(bp) = bpe_path.as_deref() {
                load_bpe_file(bp)?.encode_bytes(&input)
            } else if vocab_size == 128 {
                bytes_to_ascii_syms(&input)?
            } else {
                return Err("tokens codec requires --bpe <merges.txt>".into());
            };
            let cnt = syms.len();
            let enc = match framing {
                Framing::EosDelimited => codec.encode_symbols_eos(&syms),
                Framing::LengthDeclared => codec.encode_symbols(&syms),
            }
            .map_err(|e| e.to_string())?;
            (enc, cnt)
        }
        (AlphabetKind::Words { .. }, Framing::EosDelimited) => {
            codec.encode_words_eos(&input).map_err(|e| e.to_string())?
        }
        (AlphabetKind::Words { .. }, Framing::LengthDeclared) => {
            codec.encode_words(&input).map_err(|e| e.to_string())?
        }
    };

    let formatted = output_format.encode(&encoded);
    if self_extract {
        let len_opt = if codec.framing() == Framing::LengthDeclared {
            Some(sym_count)
        } else {
            None
        };
        let header = build_sfx_shebang(
            interpreter.as_deref(),
            use_env,
            codec_path_str,
            bpe_path.as_deref(),
            output_format,
            len_opt,
        );
        let mut out = Vec::with_capacity(header.len() + formatted.len());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&formatted);
        write_output(output_path.as_deref(), &out)?;
        if let Some(p) = output_path.as_deref() {
            mark_executable(p)?;
        }
        return Ok(());
    }
    write_output(output_path.as_deref(), &formatted)
}

fn cmd_decode(args: &[String]) -> Result<(), String> {
    let mut codec_path: Option<String> = None;
    let mut bpe_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut input_format = OutputFormat::Binary;
    let mut length: Option<usize> = None;
    let mut skip_shebang = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec" | "-c" => {
                i += 1;
                codec_path = Some(args.get(i).ok_or("missing --codec")?.clone());
            }
            "--bpe" => {
                i += 1;
                bpe_path = Some(args.get(i).ok_or("missing --bpe")?.clone());
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing -o")?.clone());
            }
            "-f" | "--format" => {
                i += 1;
                let fmt_str = args
                    .get(i)
                    .ok_or("missing value for --format (expected binary, hex, or sorted-base64)")?;
                input_format = parse_output_format(fmt_str)?;
            }
            arg if arg.starts_with("--format=") => {
                input_format = parse_output_format(&arg["--format=".len()..])?;
            }
            "--length" | "-n" => {
                i += 1;
                length = Some(
                    args.get(i)
                        .ok_or("missing --length")?
                        .parse()
                        .map_err(|_| "invalid --length")?,
                );
            }
            "--skip-shebang" => skip_shebang = true,
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            p => input_path = Some(p.to_string()),
        }
        i += 1;
    }

    let codec_path_str = codec_path.as_deref().ok_or("missing --codec")?;
    let raw_input = read_input(input_path.as_deref())?;
    let payload = strip_shebang_line(&raw_input, skip_shebang);
    let decoded = decode_payload_bytes(
        codec_path_str,
        bpe_path.as_deref(),
        input_format,
        length,
        payload,
    )?;
    write_output(output_path.as_deref(), &decoded)
}

fn cmd_transcode(args: &[String]) -> Result<(), String> {
    let mut from: Option<String> = None;
    let mut to: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut output_format = OutputFormat::Binary;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--from" => {
                i += 1;
                from = Some(args.get(i).ok_or("missing --from")?.clone());
            }
            "--to" => {
                i += 1;
                to = Some(args.get(i).ok_or("missing --to")?.clone());
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing -o")?.clone());
            }
            "-f" | "--format" => {
                i += 1;
                let fmt_str = args
                    .get(i)
                    .ok_or("missing value for --format (expected binary, hex, or sorted-base64)")?;
                output_format = parse_output_format(fmt_str)?;
            }
            arg if arg.starts_with("--format=") => {
                output_format = parse_output_format(&arg["--format=".len()..])?;
            }
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            p => input_path = Some(p.to_string()),
        }
        i += 1;
    }

    let from = from.ok_or("missing --from")?;
    let to = to.ok_or("missing --to")?;
    let input = read_input(input_path.as_deref())?;

    let (out, _count) = match (from.as_str(), to.as_str()) {
        ("bytes", "varint") => Transcoder::new(ByteCode, VarIntCode).transcode_all(&input),
        ("varint", "bytes") => Transcoder::new(VarIntCode, ByteCode).transcode_all(&input),
        ("utf8", "varint") => Transcoder::new(Utf8Code, VarIntCode).transcode_all(&input),
        ("varint", "utf8") => Transcoder::new(VarIntCode, Utf8Code).transcode_all(&input),
        ("bytes", "bytes") => Transcoder::new(ByteCode, ByteCode).transcode_all(&input),
        ("utf8", "utf8") => Transcoder::new(Utf8Code, Utf8Code).transcode_all(&input),
        _ => return Err(format!("unsupported transcode pair '{}' -> '{}'", from, to)),
    }
    .map_err(|e| e.to_string())?;

    let formatted = output_format.encode(&out);
    write_output(output_path.as_deref(), &formatted)
}

fn cmd_analyze(args: &[String]) -> Result<(), String> {
    let mut codec_path: Option<String> = None;
    let mut bpe_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut json = false;
    let mut show_surprisal = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec" | "-c" => {
                i += 1;
                codec_path = Some(args.get(i).ok_or("missing --codec")?.clone());
            }
            "--bpe" => {
                i += 1;
                bpe_path = Some(args.get(i).ok_or("missing --bpe")?.clone());
            }
            "--json" => json = true,
            "--surprisal" => show_surprisal = true,
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            p => input_path = Some(p.to_string()),
        }
        i += 1;
    }

    let input = read_input(input_path.as_deref())?;
    let Some(cpath) = codec_path else {
        let stats = analyze_bytes(&input, 2);
        if json {
            println!(
                "{{\"symbols\":{},\"unique\":{},\"h0\":{:.6},\"h1\":{:.6},\"h2\":{:.6}}}",
                stats.symbol_count,
                stats.unique_symbols,
                stats.conditional_entropies[0],
                stats.conditional_entropies[1],
                stats.conditional_entropies[2]
            );
        } else {
            println!("Symbols: {}", stats.symbol_count);
            println!("Unique:  {}", stats.unique_symbols);
            for (k, h) in stats.conditional_entropies.iter().enumerate() {
                println!("H_{}:     {:.4} bits/sym", k, h);
            }
        }
        return Ok(());
    };

    let codec = load_codec_file(&cpath)?;
    let (metrics, syms) = match codec.alphabet() {
        AlphabetKind::Bytes => {
            let m = evaluate_codec_bytes(&codec, &input).map_err(|e| e.to_string())?;
            let syms: Vec<u32> = input.iter().map(|&b| b as u32).collect();
            (m, syms)
        }
        AlphabetKind::Utf8 => {
            let s = std::str::from_utf8(&input).map_err(|_| "input is not valid UTF-8")?;
            let syms: Vec<u32> = s.chars().map(|c| c as u32).collect();
            let m = evaluate_codec_symbols(&codec, &syms, s.len()).map_err(|e| e.to_string())?;
            (m, syms)
        }
        AlphabetKind::Tokens { vocab_size } => {
            let raw_bytes = input.len();
            let syms = if let Some(bp) = bpe_path.as_deref() {
                load_bpe_file(bp)?.encode_bytes(&input)
            } else if vocab_size == 128 {
                bytes_to_ascii_syms(&input)?
            } else {
                return Err("tokens codec requires --bpe <merges.txt>".into());
            };
            let m = evaluate_codec_symbols(&codec, &syms, raw_bytes).map_err(|e| e.to_string())?;
            (m, syms)
        }
        AlphabetKind::Words { .. } => {
            let m = evaluate_codec_words(&codec, &input).map_err(|e| e.to_string())?;
            (m, Vec::new())
        }
    };

    if json {
        println!(
            "{{\"symbols\":{},\"total_bits\":{},\"bits_per_symbol\":{:.6},\"empirical_h0\":{:.6},\"empirical_h_order\":{:.6},\"redundancy_bits\":{:.6},\"compression_ratio\":{:.6}}}",
            metrics.symbol_count,
            metrics.total_bits,
            metrics.bits_per_symbol,
            metrics.empirical_h0,
            metrics.empirical_h_order,
            metrics.redundancy_bits,
            metrics.compression_ratio
        );
    } else {
        println!("Symbols:           {}", metrics.symbol_count);
        println!(
            "Total bits:        {} ({} bytes)",
            metrics.total_bits,
            metrics.total_bits.div_ceil(8)
        );
        println!("Bits / symbol:     {:.4}", metrics.bits_per_symbol);
        println!("Empirical H_0:     {:.4} bits/sym", metrics.empirical_h0);
        println!(
            "Empirical H_{}:     {:.4} bits/sym",
            codec.order(),
            metrics.empirical_h_order
        );
        println!(
            "Redundancy:        {:+.4} bits/sym",
            metrics.redundancy_bits
        );
        println!("Compression ratio: {:.3}x", metrics.compression_ratio);
    }

    if show_surprisal {
        if matches!(codec.alphabet(), AlphabetKind::Words { .. }) {
            let trace = trace_word_surprisal(&codec, &input).map_err(|e| e.to_string())?;
            println!(
                "Surprisal trace: mean={:.3} bits/word, max={:.2} bits (showing top 10 highest-cost words)",
                trace.mean_bits, trace.max_surprisal_bits
            );
            let mut ranked = trace.entries;
            ranked.sort_by(|a, b| {
                b.surprisal_bits
                    .total_cmp(&a.surprisal_bits)
                    .then_with(|| a.index.cmp(&b.index))
            });
            for e in ranked.into_iter().take(10) {
                let text = String::from_utf8_lossy(&e.word);
                let tag = if e.dict_id.is_some() { "dict" } else { "OOV " };
                println!(
                    "  idx={:<6} [{}] word={:?} state={:<4} bits={:.3}",
                    e.index, tag, text, e.state, e.surprisal_bits
                );
            }
            return Ok(());
        }
        let trace = trace_surprisal(&codec, &syms).map_err(|e| e.to_string())?;
        println!(
            "Surprisal trace: mean={:.3} bits, max={:.2} bits (showing top 10 highest-cost positions)",
            trace.mean_bits, trace.max_surprisal_bits
        );
        let mut ranked = trace.entries;
        ranked.sort_by(|a, b| {
            b.surprisal_bits
                .total_cmp(&a.surprisal_bits)
                .then_with(|| a.index.cmp(&b.index))
        });
        for e in ranked.into_iter().take(10) {
            if codec.strategy().is_arithmetic() || codec.strategy().is_neural() {
                println!(
                    "  idx={:<6} sym={:<6} state={:<4} bits={:.3}",
                    e.index, e.symbol, e.state, e.surprisal_bits
                );
            } else {
                println!(
                    "  idx={:<6} sym={:<6} state={:<4} bits={}",
                    e.index, e.symbol, e.state, e.code_bits
                );
            }
        }
    }
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or("usage: ecdc inspect <model.ecdc|bundle.ecic>")?;
    let raw = fs::read(path).map_err(|e| format!("failed to read '{}': {}", path, e))?;
    if raw.starts_with(ECIC_MAGIC) {
        let ic = InterleavedCodec::from_bytes(&raw).map_err(|e| e.to_string())?;
        let cfg = ic.config();
        println!("File:             {} ({} bytes on disk)", path, raw.len());
        println!("Format:           ECIC (Cyclic Interleaved Codec)");
        println!("Codecs (K):       {}", ic.num_codecs());
        println!("Alphabet:         {:?}", ic.alphabet());
        println!("Framing:          {:?}", cfg.framing);
        println!("Context policy:   {:?}", cfg.context_policy);
        println!("Length Golomb k:  {}", cfg.length_golomb_k);
        println!(
            "Encoder mode:     {}",
            match cfg.lookahead_window {
                Some(w) => format!("Streaming hysteresis (window={})", w),
                None => "Offline Viterbi DP".to_string(),
            }
        );
        println!("Sort-preserving:  {}", ic.is_sort_preserving());
        for (idx, c) in ic.codecs().iter().enumerate() {
            println!(
                "  Codec [{}]:      {:?}, order={}, states={}, mem={} bytes",
                idx,
                c.strategy(),
                c.order(),
                c.num_states(),
                c.memory_footprint_bytes()
            );
        }
        return Ok(());
    }
    if raw.starts_with(ECMC_MAGIC) {
        let mc = ThermoMixedCodec::from_bytes(&raw).map_err(|e| e.to_string())?;
        let cfg = mc.config();
        println!("File:             {} ({} bytes on disk)", path, raw.len());
        println!("Format:           ECMC (Thermodynamic Mixture Codec)");
        println!("Codecs (K):       {}", mc.num_codecs());
        println!("Alphabet:         {:?}", mc.alphabet());
        println!("Framing:          {:?}", cfg.framing);
        println!(
            "Coder:            {:?} (resolved: {:?})",
            cfg.coder,
            mc.resolved_strategy()
        );
        println!("Temperature (T):  {:.4}", cfg.temperature);
        println!("Decay (gamma):    {:.4}", cfg.decay);
        println!("CDF bits:         {}", cfg.cdf_bits);
        println!("Sort-preserving:  {}", mc.is_sort_preserving());
        for (idx, c) in mc.codecs().iter().enumerate() {
            println!(
                "  Codec [{}]:      {:?}, order={}, states={}, mem={} bytes",
                idx,
                c.strategy(),
                c.order(),
                c.num_states(),
                c.memory_footprint_bytes()
            );
        }
        return Ok(());
    }
    let codec = CompiledCodec::from_bytes(&raw).map_err(|e| e.to_string())?;

    println!("File:             {} ({} bytes on disk)", path, raw.len());
    println!("Alphabet:         {:?}", codec.alphabet());
    println!("Markov order:     {}", codec.order());
    println!("Strategy:         {:?}", codec.strategy());
    if codec.strategy() == CodeStrategy::FuzzyHuffman {
        println!("Fuzzy seed:       0x{:016x}", codec.fuzzy_seed());
    }
    println!("Sort-preserving:  {}", codec.is_sort_preserving());
    println!("Framing:          {:?}", codec.framing());
    if let Some(lz) = codec.lz77() {
        println!(
            "LZ77 window:      {} symbols (min_match={}, max_match={}, max_chain={}, lazy={})",
            lz.window_size, lz.min_match, lz.max_match, lz.max_chain, lz.lazy_match
        );
    }
    if let Some(dict) = codec.word_dict() {
        println!("Word dictionary:  {} frequent words", dict.vocab_size());
    }
    if let Some(nn) = codec.neural_model() {
        let cfg = nn.config();
        println!(
            "Neural arch:      {} MLP layer(s), {} attention layer(s) ({} heads), ctx={}, emb={}, hid={}, act={}",
            cfg.num_layers,
            cfg.attention_layers,
            cfg.num_heads,
            cfg.context_len,
            cfg.embed_dim,
            cfg.hidden_dim,
            cfg.activation.as_str()
        );
        println!(
            "Neural training:  {} params, epochs={}, batch={}, lr={}, wd={}, final_loss={:.4} bits/sym",
            nn.param_count(),
            cfg.epochs,
            cfg.batch_size,
            cfg.learning_rate,
            cfg.weight_decay,
            nn.final_train_loss_bits()
        );
        println!(
            "CDF precision:    {} bits (total={})",
            codec.cdf_bits(),
            1u32 << codec.cdf_bits()
        );
    } else {
        println!("States:           {}", codec.num_states());
        if codec.strategy().is_arithmetic() {
            println!(
                "CDF precision:    {} bits (total={})",
                codec.cdf_bits(),
                1u32 << codec.cdf_bits()
            );
        } else {
            println!("Max code length:  {} bits", codec.max_code_len());
        }
    }
    println!("Runtime memory:   {} bytes", codec.memory_footprint_bytes());
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut codec_path: Option<String> = None;
    let mut bpe_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut iters = 20usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec" | "-c" => {
                i += 1;
                codec_path = Some(args.get(i).ok_or("missing --codec")?.clone());
            }
            "--bpe" => {
                i += 1;
                bpe_path = Some(args.get(i).ok_or("missing --bpe")?.clone());
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or("missing --iters")?
                    .parse()
                    .map_err(|_| "invalid --iters")?;
            }
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            p => input_path = Some(p.to_string()),
        }
        i += 1;
    }

    let codec = load_codec_file(codec_path.as_deref().ok_or("missing --codec")?)?;
    let input = read_input(input_path.as_deref())?;
    let total_mb = (input.len() * iters) as f64 / (1024.0 * 1024.0);

    match codec.alphabet() {
        AlphabetKind::Bytes => {
            let mut enc_buf = vec![0u8; input.len() * 3 + 64];
            let mut dec_buf = vec![0u8; input.len()];

            let t0 = Instant::now();
            let mut enc_len = 0;
            for _ in 0..iters {
                enc_len = codec
                    .encode_bytes_into(&input, &mut enc_buf)
                    .map_err(|e| e.to_string())?;
            }
            let enc_dt = t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            for _ in 0..iters {
                codec
                    .decode_bytes_into_exact(&enc_buf[..enc_len], &mut dec_buf)
                    .map_err(|e| e.to_string())?;
            }
            let dec_dt = t1.elapsed().as_secs_f64();

            assert_eq!(dec_buf, input);
            println!(
                "Input: {} bytes -> Encoded: {} bytes ({:.2}x)",
                input.len(),
                enc_len,
                input.len() as f64 / enc_len.max(1) as f64
            );
            println!("Encode: {:.2} MB/s ({} iters)", total_mb / enc_dt, iters);
            println!("Decode: {:.2} MB/s ({} iters)", total_mb / dec_dt, iters);
        }
        AlphabetKind::Utf8 => {
            let text = String::from_utf8(input.clone()).map_err(|_| "input is not valid UTF-8")?;
            let syms: Vec<u32> = text.chars().map(|c| c as u32).collect();
            let t0 = Instant::now();
            let mut enc = Vec::new();
            for _ in 0..iters {
                enc = codec.encode_symbols(&syms).map_err(|e| e.to_string())?;
            }
            let enc_dt = t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            let mut dec = Vec::new();
            for _ in 0..iters {
                dec = codec
                    .decode_symbols_exact(&enc, syms.len())
                    .map_err(|e| e.to_string())?;
            }
            let dec_dt = t1.elapsed().as_secs_f64();
            assert_eq!(dec, syms);
            println!(
                "Input: {} bytes -> Encoded: {} bytes ({:.2}x)",
                input.len(),
                enc.len(),
                input.len() as f64 / enc.len().max(1) as f64
            );
            println!("Encode: {:.2} MB/s ({} iters)", total_mb / enc_dt, iters);
            println!("Decode: {:.2} MB/s ({} iters)", total_mb / dec_dt, iters);
        }
        AlphabetKind::Tokens { vocab_size } => {
            let syms = if let Some(bp) = bpe_path.as_deref() {
                load_bpe_file(bp)?.encode_bytes(&input)
            } else if vocab_size == 128 {
                bytes_to_ascii_syms(&input)?
            } else {
                return Err("tokens codec requires --bpe <merges.txt>".into());
            };
            let t0 = Instant::now();
            let mut enc = Vec::new();
            for _ in 0..iters {
                enc = codec.encode_symbols(&syms).map_err(|e| e.to_string())?;
            }
            let enc_dt = t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            let mut dec = Vec::new();
            for _ in 0..iters {
                dec = codec
                    .decode_symbols_exact(&enc, syms.len())
                    .map_err(|e| e.to_string())?;
            }
            let dec_dt = t1.elapsed().as_secs_f64();
            assert_eq!(dec, syms);
            println!(
                "Input: {} bytes -> Encoded: {} bytes ({:.2}x)",
                input.len(),
                enc.len(),
                input.len() as f64 / enc.len().max(1) as f64
            );
            println!("Encode: {:.2} MB/s ({} iters)", total_mb / enc_dt, iters);
            println!("Decode: {:.2} MB/s ({} iters)", total_mb / dec_dt, iters);
        }
        AlphabetKind::Words { .. } => {
            let t0 = Instant::now();
            let mut enc = Vec::new();
            let mut word_count = 0usize;
            for _ in 0..iters {
                let (e, n) = codec.encode_words(&input).map_err(|e| e.to_string())?;
                enc = e;
                word_count = n;
            }
            let enc_dt = t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            let mut dec = Vec::new();
            for _ in 0..iters {
                dec = codec
                    .decode_words_exact(&enc, word_count)
                    .map_err(|e| e.to_string())?;
            }
            let dec_dt = t1.elapsed().as_secs_f64();
            assert_eq!(dec, input);
            println!(
                "Input: {} bytes ({} words) -> Encoded: {} bytes ({:.2}x)",
                input.len(),
                word_count,
                enc.len(),
                input.len() as f64 / enc.len().max(1) as f64
            );
            println!("Encode: {:.2} MB/s ({} iters)", total_mb / enc_dt, iters);
            println!("Decode: {:.2} MB/s ({} iters)", total_mb / dec_dt, iters);
        }
    }
    Ok(())
}

fn cmd_generate(args: &[String]) -> Result<(), String> {
    let mut codec_path: Option<String> = None;
    let mut bpe_path: Option<String> = None;
    let mut random_in: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut symbols: usize = 256;
    let mut seed: Option<u64> = None;
    let mut stop_on_eos = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec" | "-c" => {
                i += 1;
                codec_path = Some(args.get(i).ok_or("missing --codec")?.clone());
            }
            "--bpe" => {
                i += 1;
                bpe_path = Some(args.get(i).ok_or("missing --bpe")?.clone());
            }
            "--symbols" | "-n" => {
                i += 1;
                symbols = args
                    .get(i)
                    .ok_or("missing --symbols")?
                    .parse()
                    .map_err(|_| "invalid --symbols")?;
            }
            "--seed" => {
                i += 1;
                seed = Some(
                    args.get(i)
                        .ok_or("missing --seed")?
                        .parse()
                        .map_err(|_| "invalid --seed")?,
                );
            }
            "--random-in" => {
                i += 1;
                random_in = Some(args.get(i).ok_or("missing --random-in")?.clone());
            }
            "--stop-on-eos" => stop_on_eos = true,
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing -o")?.clone());
            }
            flag => return Err(format!("unknown flag '{}'", flag)),
        }
        i += 1;
    }

    let codec = load_codec_file(codec_path.as_deref().ok_or("missing --codec")?)?;
    let used_seed = seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x5EED_CAFE_BABE_1234)
    });

    let gen = if let Some(ref rand_path) = random_in {
        let rand_bytes = fs::read(rand_path)
            .map_err(|e| format!("failed to read random input '{}': {}", rand_path, e))?;
        codec
            .generate_symbols_from_bytes(&rand_bytes, symbols, stop_on_eos)
            .map_err(|e| e.to_string())?
    } else {
        codec
            .generate_symbols(symbols, used_seed, stop_on_eos)
            .map_err(|e| e.to_string())?
    };

    let out_bytes: Vec<u8> = match codec.alphabet() {
        AlphabetKind::Bytes => gen.symbols.iter().map(|&s| s as u8).collect(),
        AlphabetKind::Utf8 => {
            let mut s = String::with_capacity(gen.symbols.len());
            for &cp in &gen.symbols {
                if let Some(ch) = char::from_u32(cp) {
                    s.push(ch);
                }
            }
            s.into_bytes()
        }
        AlphabetKind::Tokens { vocab_size } => {
            if let Some(bp) = bpe_path.as_deref() {
                load_bpe_file(bp)?
                    .decode_bytes(&gen.symbols)
                    .map_err(|e| e.to_string())?
            } else if vocab_size == 128 {
                ascii_syms_to_bytes(&gen.symbols)?
            } else {
                return Err("tokens codec requires --bpe <merges.txt>".into());
            }
        }
        AlphabetKind::Words { .. } => {
            let dict = codec
                .word_dict()
                .ok_or("words codec missing embedded dictionary")?;
            let mut out = Vec::with_capacity(gen.symbols.len() * 5);
            for &sym in &gen.symbols {
                if let Some(w) = dict.word_bytes(sym) {
                    out.extend_from_slice(w);
                }
            }
            out
        }
    };

    eprintln!(
        "Generated {} symbols ({} bytes) from {} random bits (seed={}, hit_eos={})",
        gen.symbols.len(),
        out_bytes.len(),
        gen.bits_consumed,
        used_seed,
        gen.hit_eos
    );
    write_output(output_path.as_deref(), &out_bytes)
}

fn cmd_ui(args: &[String]) -> Result<(), String> {
    let mut cfg = server::UiServerConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                i += 1;
                cfg.host = args.get(i).ok_or("missing --host")?.clone();
            }
            "--port" | "-p" => {
                i += 1;
                cfg.port = args
                    .get(i)
                    .ok_or("missing --port")?
                    .parse()
                    .map_err(|_| "invalid --port")?;
            }
            "--codec" | "-c" => {
                i += 1;
                cfg.preload_codec = Some(args.get(i).ok_or("missing --codec")?.clone());
            }
            "--dataset" | "-d" | "--dir" => {
                i += 1;
                cfg.dataset_dir = Some(std::path::PathBuf::from(
                    args.get(i).ok_or("missing --dataset")?,
                ));
            }
            "--source-dir" => {
                i += 1;
                cfg.source_dir = Some(std::path::PathBuf::from(
                    args.get(i).ok_or("missing --source-dir")?,
                ));
            }
            "--web-dir" => {
                i += 1;
                cfg.web_dir = Some(std::path::PathBuf::from(
                    args.get(i).ok_or("missing --web-dir")?,
                ));
            }
            arg if !arg.starts_with('-') && cfg.dataset_dir.is_none() => {
                cfg.dataset_dir = Some(std::path::PathBuf::from(arg));
            }
            flag => return Err(format!("unknown flag '{}'", flag)),
        }
        i += 1;
    }

    server::run_ui_server_with_config(cfg)
}

pub(crate) fn parse_context_policy(s: &str) -> Result<InterleaveContextPolicy, String> {
    match s.to_ascii_lowercase().as_str() {
        "lockstep" => Ok(InterleaveContextPolicy::Lockstep),
        "resume" | "resume-own" | "resume_own" => Ok(InterleaveContextPolicy::ResumeOwn),
        "reset" | "reset-per-segment" | "reset_per_segment" => {
            Ok(InterleaveContextPolicy::ResetPerSegment)
        }
        other => Err(format!(
            "unknown --context '{}'; expected lockstep, resume, or reset",
            other
        )),
    }
}

fn load_interleaved_codec(
    bundle_path: Option<&str>,
    codec_paths: &[String],
    framing: Framing,
    context_policy: InterleaveContextPolicy,
    golomb_k: u8,
    lookahead: Option<usize>,
    lz77: Option<Lz77Config>,
) -> Result<InterleavedCodec, String> {
    if let Some(path) = bundle_path {
        let raw = fs::read(path).map_err(|e| format!("failed to read '{}': {}", path, e))?;
        return InterleavedCodec::from_bytes(&raw).map_err(|e| e.to_string());
    }
    if codec_paths.len() < 2 {
        return Err(
            "provide either --codec <bundle.ecic> or --codecs <a.ecdc,b.ecdc,...> (at least 2)"
                .to_string(),
        );
    }
    let mut codecs = Vec::with_capacity(codec_paths.len());
    for p in codec_paths {
        codecs.push(load_codec_file(p)?);
    }
    let cfg = InterleavedConfig::default()
        .with_framing(framing)
        .with_context_policy(context_policy)
        .with_length_golomb_k(golomb_k)
        .with_lookahead_window(lookahead)
        .with_lz77(lz77);
    InterleavedCodec::new(codecs, cfg).map_err(|e| e.to_string())
}

fn cmd_interleave_build(args: &[String]) -> Result<(), String> {
    let mut codec_paths: Vec<String> = Vec::new();
    let mut output_path: Option<String> = None;
    let mut framing = Framing::EosDelimited;
    let mut context_policy = InterleaveContextPolicy::Lockstep;
    let mut golomb_k = entropy_codec::DEFAULT_LENGTH_GOLOMB_K;
    let mut lookahead: Option<usize> = None;
    let mut use_lz77 = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codecs" => {
                i += 1;
                let list = args.get(i).ok_or("missing value for --codecs")?;
                for part in list.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        codec_paths.push(trimmed.to_string());
                    }
                }
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing -o output path")?.clone());
            }
            "--context" => {
                i += 1;
                context_policy =
                    parse_context_policy(args.get(i).ok_or("missing value for --context")?)?;
            }
            "--golomb-k" => {
                i += 1;
                golomb_k = args
                    .get(i)
                    .ok_or("missing value for --golomb-k")?
                    .parse()
                    .map_err(|_| "invalid --golomb-k")?;
            }
            "--lookahead" => {
                i += 1;
                let w: usize = args
                    .get(i)
                    .ok_or("missing value for --lookahead")?
                    .parse()
                    .map_err(|_| "invalid --lookahead")?;
                lookahead = Some(w);
            }
            "--lz77" => use_lz77 = true,
            "--length-declared" => framing = Framing::LengthDeclared,
            flag => return Err(format!("unknown flag '{}'", flag)),
        }
        i += 1;
    }

    let out_path = output_path.ok_or("missing required -o <bundle.ecic>")?;
    let ic = load_interleaved_codec(
        None,
        &codec_paths,
        framing,
        context_policy,
        golomb_k,
        lookahead,
        if use_lz77 {
            Some(Lz77Config::default())
        } else {
            None
        },
    )?;
    let bytes = ic.to_bytes();
    fs::write(&out_path, &bytes).map_err(|e| format!("failed to write '{}': {}", out_path, e))?;
    eprintln!(
        "Built {} ({} bytes): K={} codecs, alphabet={:?}, context={:?}, framing={:?}",
        out_path,
        bytes.len(),
        ic.num_codecs(),
        ic.alphabet(),
        ic.config().context_policy,
        ic.config().framing
    );
    Ok(())
}

fn cmd_interleave_encode(args: &[String]) -> Result<(), String> {
    let mut bundle_path: Option<String> = None;
    let mut codec_paths: Vec<String> = Vec::new();
    let mut bpe_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut format = OutputFormat::Binary;
    let mut framing = Framing::EosDelimited;
    let mut context_policy = InterleaveContextPolicy::Lockstep;
    let mut golomb_k = entropy_codec::DEFAULT_LENGTH_GOLOMB_K;
    let mut lookahead: Option<usize> = None;
    let mut use_lz77 = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec" | "-c" => {
                i += 1;
                bundle_path = Some(args.get(i).ok_or("missing value for --codec")?.clone());
            }
            "--codecs" => {
                i += 1;
                let list = args.get(i).ok_or("missing value for --codecs")?;
                for part in list.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        codec_paths.push(trimmed.to_string());
                    }
                }
            }
            "--bpe" => {
                i += 1;
                bpe_path = Some(args.get(i).ok_or("missing value for --bpe")?.clone());
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing -o output path")?.clone());
            }
            "-f" | "--format" => {
                i += 1;
                format = parse_output_format(args.get(i).ok_or("missing --format")?)?;
            }
            "--context" => {
                i += 1;
                context_policy =
                    parse_context_policy(args.get(i).ok_or("missing value for --context")?)?;
            }
            "--golomb-k" => {
                i += 1;
                golomb_k = args
                    .get(i)
                    .ok_or("missing value for --golomb-k")?
                    .parse()
                    .map_err(|_| "invalid --golomb-k")?;
            }
            "--lookahead" => {
                i += 1;
                let w: usize = args
                    .get(i)
                    .ok_or("missing value for --lookahead")?
                    .parse()
                    .map_err(|_| "invalid --lookahead")?;
                lookahead = Some(w);
            }
            "--lz77" => use_lz77 = true,
            "--length-declared" => framing = Framing::LengthDeclared,
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            positional => {
                if input_path.is_none() {
                    input_path = Some(positional.to_string());
                } else {
                    return Err(format!("unexpected argument '{}'", positional));
                }
            }
        }
        i += 1;
    }

    let ic = load_interleaved_codec(
        bundle_path.as_deref(),
        &codec_paths,
        framing,
        context_policy,
        golomb_k,
        lookahead,
        if use_lz77 {
            Some(Lz77Config::default())
        } else {
            None
        },
    )?;
    let input = read_input(input_path.as_deref())?;
    let use_eos = ic.config().framing == Framing::EosDelimited;

    let encoded = match ic.alphabet() {
        AlphabetKind::Bytes => if use_eos {
            ic.encode_bytes_eos(&input)
        } else {
            ic.encode_bytes(&input)
        }
        .map_err(|e| e.to_string())?,
        AlphabetKind::Utf8 => {
            let text = std::str::from_utf8(&input).map_err(|_| "input is not valid UTF-8")?;
            if use_eos {
                ic.encode_str_eos(text)
            } else {
                ic.encode_str(text)
            }
            .map_err(|e| e.to_string())?
        }
        AlphabetKind::Tokens { .. } => {
            let bpe_file = bpe_path.ok_or("Tokens alphabet requires --bpe <merges.txt>")?;
            let bpe = load_bpe_file(&bpe_file)?;
            let syms = bpe.encode_bytes(&input);
            if use_eos {
                ic.encode_symbols_eos(&syms)
            } else {
                ic.encode_symbols(&syms)
            }
            .map_err(|e| e.to_string())?
        }
        AlphabetKind::Words { .. } => {
            let (bytes, _) = if use_eos {
                ic.encode_words_eos(&input)
            } else {
                ic.encode_words(&input)
            }
            .map_err(|e| e.to_string())?;
            bytes
        }
    };

    let wire = format.encode(&encoded);
    write_output(output_path.as_deref(), &wire)
}

fn cmd_interleave_decode(args: &[String]) -> Result<(), String> {
    let mut bundle_path: Option<String> = None;
    let mut codec_paths: Vec<String> = Vec::new();
    let mut bpe_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut format = OutputFormat::Binary;
    let mut expected_len: Option<usize> = None;
    let mut context_policy = InterleaveContextPolicy::Lockstep;
    let mut golomb_k = entropy_codec::DEFAULT_LENGTH_GOLOMB_K;
    let mut skip_shebang = false;
    let mut use_lz77 = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec" | "-c" => {
                i += 1;
                bundle_path = Some(args.get(i).ok_or("missing value for --codec")?.clone());
            }
            "--codecs" => {
                i += 1;
                let list = args.get(i).ok_or("missing value for --codecs")?;
                for part in list.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        codec_paths.push(trimmed.to_string());
                    }
                }
            }
            "--bpe" => {
                i += 1;
                bpe_path = Some(args.get(i).ok_or("missing value for --bpe")?.clone());
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing -o output path")?.clone());
            }
            "-f" | "--format" => {
                i += 1;
                format = parse_output_format(args.get(i).ok_or("missing --format")?)?;
            }
            "--length" | "-n" => {
                i += 1;
                expected_len = Some(
                    args.get(i)
                        .ok_or("missing value for --length")?
                        .parse()
                        .map_err(|_| "invalid --length")?,
                );
            }
            "--context" => {
                i += 1;
                context_policy =
                    parse_context_policy(args.get(i).ok_or("missing value for --context")?)?;
            }
            "--golomb-k" => {
                i += 1;
                golomb_k = args
                    .get(i)
                    .ok_or("missing value for --golomb-k")?
                    .parse()
                    .map_err(|_| "invalid --golomb-k")?;
            }
            "--skip-shebang" => skip_shebang = true,
            "--lz77" => use_lz77 = true,
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            positional => {
                if input_path.is_none() {
                    input_path = Some(positional.to_string());
                } else {
                    return Err(format!("unexpected argument '{}'", positional));
                }
            }
        }
        i += 1;
    }

    let framing = if expected_len.is_some() {
        Framing::LengthDeclared
    } else {
        Framing::EosDelimited
    };
    let ic = load_interleaved_codec(
        bundle_path.as_deref(),
        &codec_paths,
        framing,
        context_policy,
        golomb_k,
        None,
        if use_lz77 {
            Some(Lz77Config::default())
        } else {
            None
        },
    )?;
    let raw_in = read_input(input_path.as_deref())?;
    let stripped = strip_shebang_line(&raw_in, skip_shebang);
    let encoded = format.decode(stripped).map_err(|e| e.to_string())?;

    let decoded: Vec<u8> = match ic.alphabet() {
        AlphabetKind::Bytes => if let Some(n) = expected_len {
            ic.decode_bytes_exact(&encoded, n)
        } else {
            ic.decode_bytes_eos(&encoded)
        }
        .map_err(|e| e.to_string())?,
        AlphabetKind::Utf8 => {
            let s = if let Some(n) = expected_len {
                ic.decode_str_exact(&encoded, n)
            } else {
                ic.decode_str_eos(&encoded)
            }
            .map_err(|e| e.to_string())?;
            s.into_bytes()
        }
        AlphabetKind::Tokens { .. } => {
            let bpe_file = bpe_path.ok_or("Tokens alphabet requires --bpe <merges.txt>")?;
            let bpe = load_bpe_file(&bpe_file)?;
            let syms = if let Some(n) = expected_len {
                ic.decode_symbols_exact(&encoded, n)
            } else {
                ic.decode_symbols_eos(&encoded)
            }
            .map_err(|e| e.to_string())?;
            bpe.decode_bytes(&syms).map_err(|e| e.to_string())?
        }
        AlphabetKind::Words { .. } => if let Some(n) = expected_len {
            ic.decode_words_exact(&encoded, n)
        } else {
            ic.decode_words_eos(&encoded)
        }
        .map_err(|e| e.to_string())?,
    };

    write_output(output_path.as_deref(), &decoded)
}

fn cmd_interleave_trace(args: &[String]) -> Result<(), String> {
    let mut bundle_path: Option<String> = None;
    let mut codec_paths: Vec<String> = Vec::new();
    let mut bpe_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut json_out = false;
    let mut context_policy = InterleaveContextPolicy::Lockstep;
    let mut golomb_k = entropy_codec::DEFAULT_LENGTH_GOLOMB_K;
    let mut lookahead: Option<usize> = None;
    let mut use_lz77 = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec" | "-c" => {
                i += 1;
                bundle_path = Some(args.get(i).ok_or("missing value for --codec")?.clone());
            }
            "--codecs" => {
                i += 1;
                let list = args.get(i).ok_or("missing value for --codecs")?;
                for part in list.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        codec_paths.push(trimmed.to_string());
                    }
                }
            }
            "--bpe" => {
                i += 1;
                bpe_path = Some(args.get(i).ok_or("missing value for --bpe")?.clone());
            }
            "--json" => json_out = true,
            "--context" => {
                i += 1;
                context_policy =
                    parse_context_policy(args.get(i).ok_or("missing value for --context")?)?;
            }
            "--golomb-k" => {
                i += 1;
                golomb_k = args
                    .get(i)
                    .ok_or("missing value for --golomb-k")?
                    .parse()
                    .map_err(|_| "invalid --golomb-k")?;
            }
            "--lookahead" => {
                i += 1;
                let w: usize = args
                    .get(i)
                    .ok_or("missing value for --lookahead")?
                    .parse()
                    .map_err(|_| "invalid --lookahead")?;
                lookahead = Some(w);
            }
            "--lz77" => use_lz77 = true,
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            positional => {
                if input_path.is_none() {
                    input_path = Some(positional.to_string());
                } else {
                    return Err(format!("unexpected argument '{}'", positional));
                }
            }
        }
        i += 1;
    }

    let ic = load_interleaved_codec(
        bundle_path.as_deref(),
        &codec_paths,
        Framing::EosDelimited,
        context_policy,
        golomb_k,
        lookahead,
        if use_lz77 {
            Some(Lz77Config::default())
        } else {
            None
        },
    )?;
    let input = read_input(input_path.as_deref())?;

    let trace = match ic.alphabet() {
        AlphabetKind::Bytes => ic.trace_bytes(&input).map_err(|e| e.to_string())?,
        AlphabetKind::Utf8 => {
            let text = std::str::from_utf8(&input).map_err(|_| "input is not valid UTF-8")?;
            ic.trace_str(text).map_err(|e| e.to_string())?
        }
        AlphabetKind::Tokens { .. } => {
            let bpe_file = bpe_path.ok_or("Tokens alphabet requires --bpe <merges.txt>")?;
            let bpe = load_bpe_file(&bpe_file)?;
            let syms = bpe.encode_bytes(&input);
            ic.trace_symbols(&syms).map_err(|e| e.to_string())?
        }
        AlphabetKind::Words { .. } => ic.trace_words(&input).map_err(|e| e.to_string())?,
    };

    if json_out {
        println!("{{");
        println!("  \"total_symbols\": {},", trace.total_symbols);
        println!("  \"encoded_bytes\": {},", trace.encoded_bytes);
        println!("  \"switches\": {},", trace.switches);
        println!(
            "  \"codec_symbol_counts\": {:?},",
            trace.codec_symbol_counts
        );
        let single_strs: Vec<String> = trace
            .single_codec_bits
            .iter()
            .map(|b| format!("{:.2}", b))
            .collect();
        println!("  \"single_codec_bits\": [{}],", single_strs.join(", "));
        println!("  \"segments\": [");
        for (idx, seg) in trace.segments.iter().enumerate() {
            let comma = if idx + 1 < trace.segments.len() {
                ","
            } else {
                ""
            };
            println!(
                "    {{\"codec\": {}, \"start\": {}, \"len\": {}, \"payload_bits\": {:.2}, \"overhead_bits\": {}}}{}",
                seg.codec_index, seg.symbol_start, seg.symbol_len, seg.payload_bits, seg.overhead_bits, comma
            );
        }
        println!("  ]");
        println!("}}");
    } else {
        println!(
            "Interleaved trace: {} symbols -> {} bytes ({} segments, {} switches)",
            trace.total_symbols,
            trace.encoded_bytes,
            trace.segments.len(),
            trace.switches
        );
        for (ci, (&cnt, &bits)) in trace
            .codec_symbol_counts
            .iter()
            .zip(trace.single_codec_bits.iter())
            .enumerate()
        {
            let pct = if trace.total_symbols > 0 {
                100.0 * (cnt as f64) / (trace.total_symbols as f64)
            } else {
                0.0
            };
            println!(
                "  Codec [{}]: {} symbols ({:.1}%) | standalone baseline: {:.1} bits ({:.0} bytes)",
                ci,
                cnt,
                pct,
                bits,
                (bits / 8.0).ceil()
            );
        }
        println!("Segments:");
        for seg in &trace.segments {
            println!(
                "  C{} [{}..{}] len={} payload={:.1}b overhead={}b",
                seg.codec_index,
                seg.symbol_start,
                seg.symbol_start + seg.symbol_len,
                seg.symbol_len,
                seg.payload_bits,
                seg.overhead_bits
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Thermodynamic Predictive Model Mixing CLI commands
// ---------------------------------------------------------------------------

fn parse_mixture_coder(s: &str) -> Result<MixtureCoder, String> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(MixtureCoder::Auto),
        "range" => Ok(MixtureCoder::Range),
        "arith" | "arithmetic" => Ok(MixtureCoder::Arithmetic),
        other => Err(format!(
            "unknown --coder '{}'; expected auto, range, or arithmetic",
            other
        )),
    }
}

fn load_mixed_codec(
    bundle_path: Option<&str>,
    codec_paths: &[String],
    framing: Framing,
    coder: MixtureCoder,
    temperature: f64,
    decay: f64,
) -> Result<ThermoMixedCodec, String> {
    if let Some(path) = bundle_path {
        let raw = fs::read(path).map_err(|e| format!("failed to read '{}': {}", path, e))?;
        return ThermoMixedCodec::from_bytes(&raw).map_err(|e| e.to_string());
    }
    if codec_paths.len() < 2 {
        return Err(
            "provide either --codec <bundle.ecmc> or --codecs <a.ecdc,b.ecdc,...> (at least 2)"
                .to_string(),
        );
    }
    let mut codecs = Vec::with_capacity(codec_paths.len());
    for p in codec_paths {
        codecs.push(load_codec_file(p)?);
    }
    let cfg = ThermoMixConfig::default()
        .with_framing(framing)
        .with_coder(coder)
        .with_temperature(temperature)
        .with_decay(decay);
    ThermoMixedCodec::new(codecs, cfg).map_err(|e| e.to_string())
}

fn cmd_mix_build(args: &[String]) -> Result<(), String> {
    let mut codec_paths: Vec<String> = Vec::new();
    let mut output_path: Option<String> = None;
    let mut framing = Framing::EosDelimited;
    let mut coder = MixtureCoder::Auto;
    let mut temperature = DEFAULT_TEMPERATURE;
    let mut decay = DEFAULT_DECAY;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codecs" => {
                i += 1;
                let list = args.get(i).ok_or("missing value for --codecs")?;
                for part in list.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        codec_paths.push(trimmed.to_string());
                    }
                }
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing -o output path")?.clone());
            }
            "--coder" => {
                i += 1;
                coder = parse_mixture_coder(args.get(i).ok_or("missing value for --coder")?)?;
            }
            "--temperature" | "-T" => {
                i += 1;
                temperature = args
                    .get(i)
                    .ok_or("missing value for --temperature")?
                    .parse()
                    .map_err(|_| "invalid --temperature")?;
            }
            "--decay" => {
                i += 1;
                decay = args
                    .get(i)
                    .ok_or("missing value for --decay")?
                    .parse()
                    .map_err(|_| "invalid --decay")?;
            }
            "--length-declared" => framing = Framing::LengthDeclared,
            flag => return Err(format!("unknown flag '{}'", flag)),
        }
        i += 1;
    }

    let out_path = output_path.ok_or("missing required -o <bundle.ecmc>")?;
    let mc = load_mixed_codec(None, &codec_paths, framing, coder, temperature, decay)?;
    let bytes = mc.to_bytes();
    fs::write(&out_path, &bytes).map_err(|e| format!("failed to write '{}': {}", out_path, e))?;
    eprintln!(
        "Built {} ({} bytes): K={} codecs, alphabet={:?}, coder={:?}, T={:.3}, decay={:.3}, framing={:?}",
        out_path,
        bytes.len(),
        mc.num_codecs(),
        mc.alphabet(),
        mc.resolved_strategy(),
        mc.config().temperature,
        mc.config().decay,
        mc.config().framing
    );
    Ok(())
}

fn cmd_mix_encode(args: &[String]) -> Result<(), String> {
    let mut bundle_path: Option<String> = None;
    let mut codec_paths: Vec<String> = Vec::new();
    let mut bpe_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut format = OutputFormat::Binary;
    let mut framing = Framing::EosDelimited;
    let mut coder = MixtureCoder::Auto;
    let mut temperature = DEFAULT_TEMPERATURE;
    let mut decay = DEFAULT_DECAY;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec" | "-c" => {
                i += 1;
                bundle_path = Some(args.get(i).ok_or("missing value for --codec")?.clone());
            }
            "--codecs" => {
                i += 1;
                let list = args.get(i).ok_or("missing value for --codecs")?;
                for part in list.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        codec_paths.push(trimmed.to_string());
                    }
                }
            }
            "--bpe" => {
                i += 1;
                bpe_path = Some(args.get(i).ok_or("missing value for --bpe")?.clone());
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing -o output path")?.clone());
            }
            "--format" | "-f" => {
                i += 1;
                format = parse_output_format(args.get(i).ok_or("missing value for --format")?)?;
            }
            "--coder" => {
                i += 1;
                coder = parse_mixture_coder(args.get(i).ok_or("missing value for --coder")?)?;
            }
            "--temperature" | "-T" => {
                i += 1;
                temperature = args
                    .get(i)
                    .ok_or("missing value for --temperature")?
                    .parse()
                    .map_err(|_| "invalid --temperature")?;
            }
            "--decay" => {
                i += 1;
                decay = args
                    .get(i)
                    .ok_or("missing value for --decay")?
                    .parse()
                    .map_err(|_| "invalid --decay")?;
            }
            "--length-declared" => framing = Framing::LengthDeclared,
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            positional => {
                if input_path.is_none() {
                    input_path = Some(positional.to_string());
                } else {
                    return Err(format!("unexpected argument '{}'", positional));
                }
            }
        }
        i += 1;
    }

    let mc = load_mixed_codec(
        bundle_path.as_deref(),
        &codec_paths,
        framing,
        coder,
        temperature,
        decay,
    )?;
    let input = read_input(input_path.as_deref())?;
    let use_eos = mc.config().framing == Framing::EosDelimited;

    let encoded = match mc.alphabet() {
        AlphabetKind::Bytes => if use_eos {
            mc.encode_bytes_eos(&input)
        } else {
            mc.encode_bytes(&input)
        }
        .map_err(|e| e.to_string())?,
        AlphabetKind::Utf8 => {
            let text = std::str::from_utf8(&input).map_err(|_| "input is not valid UTF-8")?;
            if use_eos {
                mc.encode_str_eos(text)
            } else {
                mc.encode_str(text)
            }
            .map_err(|e| e.to_string())?
        }
        AlphabetKind::Tokens { .. } => {
            let bpe_file = bpe_path.ok_or("Tokens alphabet requires --bpe <merges.txt>")?;
            let bpe = load_bpe_file(&bpe_file)?;
            let syms = bpe.encode_bytes(&input);
            if use_eos {
                mc.encode_symbols_eos(&syms)
            } else {
                mc.encode_symbols(&syms)
            }
            .map_err(|e| e.to_string())?
        }
        AlphabetKind::Words { .. } => if use_eos {
            mc.encode_words_eos(&input)
        } else {
            mc.encode_words(&input)
        }
        .map_err(|e| e.to_string())?,
    };

    let wire = format.encode(&encoded);
    write_output(output_path.as_deref(), &wire)
}

fn cmd_mix_decode(args: &[String]) -> Result<(), String> {
    let mut bundle_path: Option<String> = None;
    let mut codec_paths: Vec<String> = Vec::new();
    let mut bpe_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut format = OutputFormat::Binary;
    let mut expected_len: Option<usize> = None;
    let mut coder = MixtureCoder::Auto;
    let mut temperature = DEFAULT_TEMPERATURE;
    let mut decay = DEFAULT_DECAY;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec" | "-c" => {
                i += 1;
                bundle_path = Some(args.get(i).ok_or("missing value for --codec")?.clone());
            }
            "--codecs" => {
                i += 1;
                let list = args.get(i).ok_or("missing value for --codecs")?;
                for part in list.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        codec_paths.push(trimmed.to_string());
                    }
                }
            }
            "--bpe" => {
                i += 1;
                bpe_path = Some(args.get(i).ok_or("missing value for --bpe")?.clone());
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing -o output path")?.clone());
            }
            "--format" | "-f" => {
                i += 1;
                format = parse_output_format(args.get(i).ok_or("missing value for --format")?)?;
            }
            "--length" | "-n" => {
                i += 1;
                let n: usize = args
                    .get(i)
                    .ok_or("missing value for --length")?
                    .parse()
                    .map_err(|_| "invalid --length")?;
                expected_len = Some(n);
            }
            "--coder" => {
                i += 1;
                coder = parse_mixture_coder(args.get(i).ok_or("missing value for --coder")?)?;
            }
            "--temperature" | "-T" => {
                i += 1;
                temperature = args
                    .get(i)
                    .ok_or("missing value for --temperature")?
                    .parse()
                    .map_err(|_| "invalid --temperature")?;
            }
            "--decay" => {
                i += 1;
                decay = args
                    .get(i)
                    .ok_or("missing value for --decay")?
                    .parse()
                    .map_err(|_| "invalid --decay")?;
            }
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            positional => {
                if input_path.is_none() {
                    input_path = Some(positional.to_string());
                } else {
                    return Err(format!("unexpected argument '{}'", positional));
                }
            }
        }
        i += 1;
    }

    let framing = if expected_len.is_some() {
        Framing::LengthDeclared
    } else {
        Framing::EosDelimited
    };
    let mc = load_mixed_codec(
        bundle_path.as_deref(),
        &codec_paths,
        framing,
        coder,
        temperature,
        decay,
    )?;
    let raw_in = read_input(input_path.as_deref())?;
    let encoded = format.decode(&raw_in).map_err(|e| e.to_string())?;

    let decoded: Vec<u8> = match mc.alphabet() {
        AlphabetKind::Bytes => if let Some(n) = expected_len {
            mc.decode_bytes_exact(&encoded, n)
        } else {
            mc.decode_bytes_eos(&encoded)
        }
        .map_err(|e| e.to_string())?,
        AlphabetKind::Utf8 => {
            let s = if let Some(n) = expected_len {
                mc.decode_str_exact(&encoded, n)
            } else {
                mc.decode_str_eos(&encoded)
            }
            .map_err(|e| e.to_string())?;
            s.into_bytes()
        }
        AlphabetKind::Tokens { .. } => {
            let bpe_file = bpe_path.ok_or("Tokens alphabet requires --bpe <merges.txt>")?;
            let bpe = load_bpe_file(&bpe_file)?;
            let syms = if let Some(n) = expected_len {
                mc.decode_symbols_exact(&encoded, n)
            } else {
                mc.decode_symbols_eos(&encoded)
            }
            .map_err(|e| e.to_string())?;
            bpe.decode_bytes(&syms).map_err(|e| e.to_string())?
        }
        AlphabetKind::Words { .. } => if let Some(n) = expected_len {
            mc.decode_words_exact(&encoded, n)
        } else {
            mc.decode_words_eos(&encoded)
        }
        .map_err(|e| e.to_string())?,
    };

    write_output(output_path.as_deref(), &decoded)
}

fn cmd_mix_trace(args: &[String]) -> Result<(), String> {
    let mut bundle_path: Option<String> = None;
    let mut codec_paths: Vec<String> = Vec::new();
    let mut bpe_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut json_out = false;
    let mut coder = MixtureCoder::Auto;
    let mut temperature = DEFAULT_TEMPERATURE;
    let mut decay = DEFAULT_DECAY;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--codec" | "-c" => {
                i += 1;
                bundle_path = Some(args.get(i).ok_or("missing value for --codec")?.clone());
            }
            "--codecs" => {
                i += 1;
                let list = args.get(i).ok_or("missing value for --codecs")?;
                for part in list.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        codec_paths.push(trimmed.to_string());
                    }
                }
            }
            "--bpe" => {
                i += 1;
                bpe_path = Some(args.get(i).ok_or("missing value for --bpe")?.clone());
            }
            "--json" => json_out = true,
            "--coder" => {
                i += 1;
                coder = parse_mixture_coder(args.get(i).ok_or("missing value for --coder")?)?;
            }
            "--temperature" | "-T" => {
                i += 1;
                temperature = args
                    .get(i)
                    .ok_or("missing value for --temperature")?
                    .parse()
                    .map_err(|_| "invalid --temperature")?;
            }
            "--decay" => {
                i += 1;
                decay = args
                    .get(i)
                    .ok_or("missing value for --decay")?
                    .parse()
                    .map_err(|_| "invalid --decay")?;
            }
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{}'", flag)),
            positional => {
                if input_path.is_none() {
                    input_path = Some(positional.to_string());
                } else {
                    return Err(format!("unexpected argument '{}'", positional));
                }
            }
        }
        i += 1;
    }

    let mc = load_mixed_codec(
        bundle_path.as_deref(),
        &codec_paths,
        Framing::EosDelimited,
        coder,
        temperature,
        decay,
    )?;
    let input = read_input(input_path.as_deref())?;

    let trace = match mc.alphabet() {
        AlphabetKind::Bytes => mc.trace_bytes(&input).map_err(|e| e.to_string())?,
        AlphabetKind::Utf8 => {
            let text = std::str::from_utf8(&input).map_err(|_| "input is not valid UTF-8")?;
            mc.trace_str(text).map_err(|e| e.to_string())?
        }
        AlphabetKind::Tokens { .. } => {
            let bpe_file = bpe_path.ok_or("Tokens alphabet requires --bpe <merges.txt>")?;
            let bpe = load_bpe_file(&bpe_file)?;
            let syms = bpe.encode_bytes(&input);
            mc.trace_symbols(&syms).map_err(|e| e.to_string())?
        }
        AlphabetKind::Words { .. } => mc.trace_words(&input).map_err(|e| e.to_string())?,
    };

    if json_out {
        let single_strs: Vec<String> = trace
            .single_codec_bits
            .iter()
            .map(|b| format!("{:.2}", b))
            .collect();
        let mean_w_strs: Vec<String> = trace
            .mean_weights
            .iter()
            .map(|w| format!("{:.6}", w))
            .collect();
        let final_w_strs: Vec<String> = trace
            .final_weights
            .iter()
            .map(|w| format!("{:.6}", w))
            .collect();
        println!("{{");
        println!("  \"total_symbols\": {},", trace.total_symbols);
        println!("  \"encoded_bytes\": {},", trace.encoded_bytes);
        println!("  \"mixed_bits\": {:.2},", trace.mixed_bits);
        println!("  \"single_codec_bits\": [{}],", single_strs.join(", "));
        println!("  \"mean_weights\": [{}],", mean_w_strs.join(", "));
        println!("  \"final_weights\": [{}],", final_w_strs.join(", "));
        println!(
            "  \"mean_weight_entropy\": {:.6},",
            trace.mean_weight_entropy
        );
        println!("  \"temperature\": {:.4},", trace.temperature);
        println!("  \"decay\": {:.4}", trace.decay);
        println!("}}");
    } else {
        let best_single_bits = trace
            .single_codec_bits
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let mixed_actual_bits = (trace.encoded_bytes * 8) as f64;
        let saved_bits = best_single_bits - mixed_actual_bits;
        let ratio = if trace.encoded_bytes > 0 {
            (input.len() as f64) / (trace.encoded_bytes as f64)
        } else {
            0.0
        };
        println!(
            "Thermodynamic Mixture Trace (K={}, T={:.3}, decay={:.3}):",
            mc.num_codecs(),
            trace.temperature,
            trace.decay
        );
        println!("  Input bytes:         {}", input.len());
        println!("  Total symbols:       {}", trace.total_symbols);
        println!(
            "  Encoded bytes:       {} ({:.2}x ratio)",
            trace.encoded_bytes, ratio
        );
        println!("  Mixed surprisal:     {:.2} bits", trace.mixed_bits);
        println!(
            "  Mean weight entropy: {:.4} bits",
            trace.mean_weight_entropy
        );
        println!(
            "  Best single codec:   {:.1} bits ({:+.1} bits saved by mixing)",
            best_single_bits, saved_bits
        );
        for ci in 0..mc.num_codecs() {
            println!(
                "  Codec [{}]:          mean_weight={:5.1}%  final_weight={:5.1}%  standalone={:.1} bits",
                ci,
                trace.mean_weights[ci] * 100.0,
                trace.final_weights[ci] * 100.0,
                trace.single_codec_bits[ci]
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod sfx_tests {
    use super::*;

    #[test]
    fn shebang_arg_splitting_and_quoting() {
        let line =
            "decode --skip-shebang --codec \"/tmp/my dir/model.ecdc\" --format sorted-base64";
        let args = split_shebang_args(line).unwrap();
        assert_eq!(
            args,
            vec![
                "decode",
                "--skip-shebang",
                "--codec",
                "/tmp/my dir/model.ecdc",
                "--format",
                "sorted-base64"
            ]
        );

        let quoted = quote_shebang_arg("/tmp/my dir/model.ecdc");
        assert_eq!(quoted, "\"/tmp/my dir/model.ecdc\"");
        assert_eq!(quote_shebang_arg("/tmp/model.ecdc"), "/tmp/model.ecdc");
    }

    #[test]
    fn strip_shebang_respects_ecdc_and_force() {
        let sfx = b"#!/usr/bin/env -S ecdc decode --codec /tmp/m.ecdc\nPAYLOAD";
        assert_eq!(strip_shebang_line(sfx, false), b"PAYLOAD");
        assert_eq!(strip_shebang_line(sfx, true), b"PAYLOAD");

        let other = b"#!/bin/sh\nPAYLOAD";
        assert_eq!(strip_shebang_line(other, false), other.as_slice());
        assert_eq!(strip_shebang_line(other, true), b"PAYLOAD");

        let raw = b"\x23\x22not a shebang";
        assert_eq!(strip_shebang_line(raw, true), raw.as_slice());
    }
}
