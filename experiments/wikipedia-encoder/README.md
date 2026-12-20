# Wikipedia Per-Article Optimal Encoder — Experiment #1

- **Generated**: 2026-12-06T18:41:01.328387+00:00
- **Source dump**: `/home/andrew/code/enwiki-latest-pages-articles-multistream.xml.bz2.part`
- **Training corpus**: 149 articles (6.02 MiB)
- **Held-out test set**: 300 articles (8,783,717 bytes across 6 size buckets), **100% lossless round-trip verified**.

## Reproducing

```bash
python3 experiments/wikipedia-encoder/extract_articles.py \
  --dump /home/andrew/code/enwiki-latest-pages-articles-multistream.xml.bz2.part
python3 experiments/wikipedia-encoder/run_experiment.py
```

## Overall Results

| Method                                          | Encoded Bytes |     Ratio | Bits / Byte |
| ----------------------------------------------- | ------------: | --------: | ----------: |
| **Optimal Per-Article `ecdc` Bank (12 codecs)** | **2,801,286** | **3.14×** |   **2.551** |
| Best Single `ecdc` (`markov-o2-range-lz77`)     |     2,808,596 |     3.13× |       2.558 |
| Per-Article `Deflate-L6` (`zlib`)               |     3,127,281 |     2.81× |       2.848 |
| Per-Article `Bzip2-L9`                          |     2,766,350 |     3.18× |       2.520 |

## Per-Size-Bucket Results

| Size Bucket                  | Articles | Raw Bytes | Optimal `ecdc` | Deflate-L6 | Bzip2-L9 | Top Winning Codec         |
| ---------------------------- | -------: | --------: | -------------: | ---------: | -------: | ------------------------- |
| < 256 B (Redirects / Micro)  |       50 |     4,468 |      **4.00×** |      1.01× |    0.76× | `cluster-redirects-range` |
| 256 B – 1 KiB (Stubs)        |       50 |    31,998 |      **2.58×** |      1.77× |    1.55× | `markov-o2-huff-lz77`     |
| 1 – 4 KiB (Short Articles)   |       50 |   129,767 |      **2.75×** |      2.09× |    1.97× | `markov-o2-range-lz77`    |
| 4 – 16 KiB (Standard)        |       50 |   498,881 |      **2.84×** |      2.33× |    2.36× | `markov-o2-range-lz77`    |
| 16 – 64 KiB (Long)           |       50 | 1,903,013 |      **3.04×** |      2.70× |    2.93× | `markov-o2-range-lz77`    |
| > 64 KiB (Featured / Tables) |       50 | 6,215,590 |      **3.21×** |      2.93× |    3.43× | `markov-o2-range-lz77`    |

## Codec Bank Utilization

| Codec                       | Group   | Wins | Win % | Solo Ratio | `.ecdc` Size |
| --------------------------- | ------- | ---: | ----: | ---------: | -----------: |
| `markov-o2-range-lz77`      | lz77    |  168 | 56.0% |      3.13× |    1299.8 KB |
| `cluster-redirects-range`   | cluster |   54 | 18.0% |      1.61× |    1242.2 KB |
| `markov-o2-huff-lz77`       | lz77    |   47 | 15.7% |      3.11× |    1170.8 KB |
| `markov-o2-range-lz77-64k`  | lz77    |   21 |  7.0% |      3.12× |    1299.8 KB |
| `cluster-prose-large-lz77`  | cluster |    9 |  3.0% |      3.11× |    1307.8 KB |
| `markov-o2-huff`            | pure    |    1 |  0.3% |      2.24× |    1169.8 KB |
| `markov-o2-range`           | pure    |    0 |  0.0% |      2.28× |    1298.3 KB |
| `markov-o2-gw`              | sort    |    0 |  0.0% |      2.00× |    1169.8 KB |
| `markov-o2-huff-lz77-fast`  | lz77    |    0 |  0.0% |      3.02× |    1170.8 KB |
| `words-o1-huff-lz77`        | lz77    |    0 |  0.0% |      1.83× |    1306.9 KB |
| `utf8-o1-huff-lz77`         | lz77    |    0 |  0.0% |      2.89× |    1793.2 KB |
| `cluster-tables-range-lz77` | cluster |    0 |  0.0% |      3.11× |    1295.8 KB |

See [`report.html`](report.html) for interactive charts and [`results.json`](results.json) for full raw data.
