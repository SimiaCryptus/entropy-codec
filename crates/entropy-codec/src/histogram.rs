use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

/// Output serialization format for a `BitLengthHistogram`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistogramFormat {
    Json,
    Txt,
    Svg,
}

impl HistogramFormat {
    /// Parses a format string (`"json"`, `"txt"`, `"svg"`, case-insensitive).
    pub fn parse(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("json") {
            Some(Self::Json)
        } else if s.eq_ignore_ascii_case("txt") || s.eq_ignore_ascii_case("text") {
            Some(Self::Txt)
        } else if s.eq_ignore_ascii_case("svg") {
            Some(Self::Svg)
        } else {
            None
        }
    }

    /// Canonical file extension for this format.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Txt => "txt",
            Self::Svg => "svg",
        }
    }

    /// MIME content type for HTTP responses.
    pub fn content_type(self) -> &'static str {
        match self {
            Self::Json => "application/json; charset=utf-8",
            Self::Txt => "text/plain; charset=utf-8",
            Self::Svg => "image/svg+xml; charset=utf-8",
        }
    }
}

/// Distribution of codeword bit lengths (or fractional surprisal bits for arithmetic/range codecs)
/// produced while encoding a sequence of tokens.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BitLengthHistogram {
    bins: BTreeMap<u8, usize>,
    total_tokens: usize,
    total_bits: usize,
    exact_total_microbits: u64,
}

impl BitLengthHistogram {
    /// Creates an empty bit-length histogram.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a single encoded token with integer bit length `bit_len`.
    #[inline]
    pub fn record(&mut self, bit_len: u8) {
        *self.bins.entry(bit_len).or_insert(0) += 1;
        self.total_tokens += 1;
        self.exact_total_microbits += (bit_len as u64) * 1_000_000;
        self.total_bits = ((self.exact_total_microbits + 500_000) / 1_000_000) as usize;
    }

    /// Records a single encoded token with fractional bit cost (e.g., `-log2(P)` for arithmetic/range coding).
    ///
    /// Preserves exact fractional totals for `exact_total_bits()` and `mean_bits()` while bucketing
    /// the token into the nearest integer bit bin (bin `0` represents `< 0.5` bits).
    #[inline]
    pub fn record_fractional(&mut self, bits: f64) {
        let clamped = if bits.is_finite() && bits >= 0.0 {
            bits
        } else {
            0.0
        };
        let bin = ((clamped + 0.5) as usize).min(255) as u8;
        *self.bins.entry(bin).or_insert(0) += 1;
        self.total_tokens += 1;
        self.exact_total_microbits += (clamped * 1_000_000.0 + 0.5) as u64;
        self.total_bits = ((self.exact_total_microbits + 500_000) / 1_000_000) as usize;
    }

    /// Total number of encoded tokens recorded.
    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    /// Total encoded bits across all recorded tokens (rounded to nearest integer for fractional coders).
    #[inline]
    pub fn total_bits(&self) -> usize {
        self.total_bits
    }

    /// Exact total encoded bits across all recorded tokens (preserves fractional arithmetic surprisal).
    #[inline]
    pub fn exact_total_bits(&self) -> f64 {
        (self.exact_total_microbits as f64) / 1_000_000.0
    }

    /// Minimum observed token bit length bin, or `0` if empty.
    #[inline]
    pub fn min_bits(&self) -> u8 {
        self.bins.keys().next().copied().unwrap_or(0)
    }

    /// Maximum observed token bit length bin, or `0` if empty.
    #[inline]
    pub fn max_bits(&self) -> u8 {
        self.bins.keys().next_back().copied().unwrap_or(0)
    }

    /// Mean bits per token (exact fractional average), or `0.0` if empty.
    #[inline]
    pub fn mean_bits(&self) -> f64 {
        if self.total_tokens == 0 {
            0.0
        } else {
            self.exact_total_bits() / (self.total_tokens as f64)
        }
    }

    /// Map of `bit_length -> token_count` for all non-zero bins.
    #[inline]
    pub fn bins(&self) -> &BTreeMap<u8, usize> {
        &self.bins
    }

    /// Returns `(bit_length, count)` pairs for display (contiguous `min..=max` when span <= 64).
    fn display_bins(&self) -> Vec<(u8, usize)> {
        if self.bins.is_empty() {
            return Vec::new();
        }
        let lo = self.min_bits();
        let hi = self.max_bits();
        if hi - lo <= 64 {
            let mut out = Vec::with_capacity((hi - lo) as usize + 1);
            for b in lo..=hi {
                let c = self.bins.get(&b).copied().unwrap_or(0);
                out.push((b, c));
            }
            out
        } else {
            self.bins.iter().map(|(&b, &c)| (b, c)).collect()
        }
    }

    /// Renders this histogram in the requested `HistogramFormat`.
    pub fn render(&self, format: HistogramFormat) -> String {
        match format {
            HistogramFormat::Json => self.to_json(),
            HistogramFormat::Txt => self.to_txt(),
            HistogramFormat::Svg => self.to_svg(),
        }
    }

    /// Renders this histogram as a JSON object string.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(128 + self.bins.len() * 44);
        let _ = write!(
            out,
            "{{\"total_tokens\":{},\"total_bits\":{},\"min_bits\":{},\"max_bits\":{},\"mean_bits\":{:.6},\"bins\":[",
            self.total_tokens,
            self.total_bits,
            self.min_bits(),
            self.max_bits(),
            self.mean_bits()
        );
        for (idx, (&bits, &count)) in self.bins.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let pct = if self.total_tokens > 0 {
                (count as f64) * 100.0 / (self.total_tokens as f64)
            } else {
                0.0
            };
            let _ = write!(
                out,
                "{{\"bits\":{},\"count\":{},\"percent\":{:.4}}}",
                bits, count, pct
            );
        }
        out.push_str("]}");
        out
    }

    /// Renders this histogram as an ASCII bar chart text report.
    pub fn to_txt(&self) -> String {
        let mut out = String::new();
        if self.total_tokens == 0 {
            out.push_str("Bit-Length Histogram (0 tokens)\n(empty)\n");
            return out;
        }
        let _ = writeln!(
            out,
            "Bit-Length Histogram ({} tokens, {} bits, mean {:.2} bits/token, range {}..={} bits)",
            self.total_tokens,
            self.total_bits,
            self.mean_bits(),
            self.min_bits(),
            self.max_bits()
        );
        let display = self.display_bins();
        let max_count = display.iter().map(|&(_, c)| c).max().unwrap_or(1).max(1);
        const BAR_WIDTH: usize = 40;

        for (bits, count) in display {
            let bar_len = if count == 0 {
                0
            } else {
                ((count * BAR_WIDTH + max_count / 2) / max_count).max(1)
            };
            let pct = (count as f64) * 100.0 / (self.total_tokens as f64);
            let _ = write!(out, "{:>3} bits | ", bits);
            for _ in 0..bar_len {
                out.push('#');
            }
            for _ in bar_len..BAR_WIDTH {
                out.push(' ');
            }
            let _ = writeln!(out, " | {:>8} ({:>5.1}%)", count, pct);
        }
        out
    }

    /// Renders this histogram as a self-contained SVG bar chart.
    pub fn to_svg(&self) -> String {
        const WIDTH: usize = 640;
        const HEIGHT: usize = 320;
        const MARGIN_LEFT: usize = 64;
        const MARGIN_RIGHT: usize = 24;
        const MARGIN_TOP: usize = 56;
        const MARGIN_BOTTOM: usize = 52;
        const PLOT_W: usize = WIDTH - MARGIN_LEFT - MARGIN_RIGHT;
        const PLOT_H: usize = HEIGHT - MARGIN_TOP - MARGIN_BOTTOM;

        let mut out = String::with_capacity(2048);
        let _ = writeln!(
            out,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {WIDTH} {HEIGHT}\" width=\"{WIDTH}\" height=\"{HEIGHT}\" role=\"img\" aria-label=\"Encoded token bit-length histogram\">"
        );
        out.push_str(
            "  <defs>\n\
             \x20   <linearGradient id=\"ecdcBarGrad\" x1=\"0\" y1=\"0\" x2=\"0\" y2=\"1\">\n\
             \x20     <stop offset=\"0%\" stop-color=\"#38bdf8\"/>\n\
             \x20     <stop offset=\"100%\" stop-color=\"#818cf8\"/>\n\
             \x20   </linearGradient>\n\
             \x20 </defs>\n\
             \x20 <rect width=\"100%\" height=\"100%\" rx=\"10\" fill=\"#0b0f17\"/>\n",
        );

        if self.total_tokens == 0 {
            out.push_str(
                "  <text x=\"320\" y=\"32\" text-anchor=\"middle\" fill=\"#e6edf7\" font-family=\"system-ui,-apple-system,sans-serif\" font-size=\"14\" font-weight=\"600\">Encoded Token Bit-Length Distribution</text>\n\
                 \x20 <text x=\"320\" y=\"168\" text-anchor=\"middle\" fill=\"#8b9bb4\" font-family=\"ui-monospace,monospace\" font-size=\"13\">No encoded tokens</text>\n\
                 </svg>\n",
            );
            return out;
        }

        let _ = writeln!(
            out,
            "  <text x=\"{MARGIN_LEFT}\" y=\"26\" fill=\"#e6edf7\" font-family=\"system-ui,-apple-system,sans-serif\" font-size=\"14\" font-weight=\"600\">Encoded Token Bit-Length Distribution</text>"
        );
        let _ = writeln!(
            out,
            "  <text x=\"{MARGIN_LEFT}\" y=\"43\" fill=\"#8b9bb4\" font-family=\"ui-monospace,monospace\" font-size=\"11\">{} tokens · {} bits · mean {:.2} bits/tok · range {}..={} bits</text>",
            self.total_tokens,
            self.total_bits,
            self.mean_bits(),
            self.min_bits(),
            self.max_bits()
        );

        let display = self.display_bins();
        let max_count = display.iter().map(|&(_, c)| c).max().unwrap_or(1).max(1);
        let n = display.len();

        // Horizontal gridlines and y-axis ticks (4 intervals)
        for step in 0..=4 {
            let y = MARGIN_TOP + PLOT_H - (PLOT_H * step) / 4;
            let tick_val = (max_count * step + 2) / 4;
            let _ = writeln!(
                out,
                "  <line x1=\"{MARGIN_LEFT}\" y1=\"{y}\" x2=\"{}\" y2=\"{y}\" stroke=\"#1e2a3f\" stroke-width=\"1\"/>",
                MARGIN_LEFT + PLOT_W
            );
            let _ = writeln!(
                out,
                "  <text x=\"{}\" y=\"{}\" text-anchor=\"end\" fill=\"#8b9bb4\" font-family=\"ui-monospace,monospace\" font-size=\"10\">{}</text>",
                MARGIN_LEFT - 8,
                y + 3,
                tick_val
            );
        }

        // Axes
        let x_axis_y = MARGIN_TOP + PLOT_H;
        let _ = writeln!(
            out,
            "  <line x1=\"{MARGIN_LEFT}\" y1=\"{MARGIN_TOP}\" x2=\"{MARGIN_LEFT}\" y2=\"{x_axis_y}\" stroke=\"#334155\" stroke-width=\"1.2\"/>"
        );
        let _ = writeln!(
            out,
            "  <line x1=\"{MARGIN_LEFT}\" y1=\"{x_axis_y}\" x2=\"{}\" y2=\"{x_axis_y}\" stroke=\"#334155\" stroke-width=\"1.2\"/>",
            MARGIN_LEFT + PLOT_W
        );

        // Bars
        let slot_w = (PLOT_W as f64) / (n as f64);
        let raw_bar_w = (slot_w * 0.72).clamp(2.0, 48.0);
        let show_value_labels = n <= 20;
        let label_stride = if n <= 20 {
            1
        } else if n <= 40 {
            2
        } else {
            4
        };

        for (i, &(bits, count)) in display.iter().enumerate() {
            let cx = (MARGIN_LEFT as f64) + ((i as f64) + 0.5) * slot_w;
            let bar_x = cx - raw_bar_w * 0.5;
            let bar_h = if count == 0 {
                0.0
            } else {
                ((count as f64) / (max_count as f64) * (PLOT_H as f64)).max(2.0)
            };
            let bar_y = (x_axis_y as f64) - bar_h;
            let pct = (count as f64) * 100.0 / (self.total_tokens as f64);

            if count > 0 {
                let _ = writeln!(
                    out,
                    "  <rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" rx=\"3\" fill=\"url(#ecdcBarGrad)\"><title>{} bits: {} tokens ({:.1}%)</title></rect>",
                    bar_x, bar_y, raw_bar_w, bar_h, bits, count, pct
                );
                if show_value_labels {
                    let _ = writeln!(
                        out,
                        "  <text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" fill=\"#cbd5e1\" font-family=\"ui-monospace,monospace\" font-size=\"10\">{}</text>",
                        cx,
                        (bar_y - 4.0).max((MARGIN_TOP as f64) + 10.0),
                        count
                    );
                }
            }

            if i % label_stride == 0 || i + 1 == n {
                let _ = writeln!(
                    out,
                    "  <text x=\"{:.2}\" y=\"{}\" text-anchor=\"middle\" fill=\"#8b9bb4\" font-family=\"ui-monospace,monospace\" font-size=\"10\">{}</text>",
                    cx,
                    x_axis_y + 16,
                    bits
                );
            }
        }

        // Axis titles
        let _ = writeln!(
            out,
            "  <text x=\"{}\" y=\"{}\" text-anchor=\"middle\" fill=\"#8b9bb4\" font-family=\"system-ui,-apple-system,sans-serif\" font-size=\"11\">Encoded Token Bit Length (bits)</text>",
            MARGIN_LEFT + PLOT_W / 2,
            HEIGHT - 12
        );
        let _ = writeln!(
            out,
            "  <text x=\"16\" y=\"{}\" text-anchor=\"middle\" fill=\"#8b9bb4\" font-family=\"system-ui,-apple-system,sans-serif\" font-size=\"11\" transform=\"rotate(-90 16 {})\">Token Count</text>",
            MARGIN_TOP + PLOT_H / 2,
            MARGIN_TOP + PLOT_H / 2
        );

        out.push_str("</svg>\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_histogram_renders_all_formats() {
        let h = BitLengthHistogram::new();
        assert_eq!(h.total_tokens(), 0);
        assert_eq!(h.total_bits(), 0);
        assert_eq!(h.min_bits(), 0);
        assert_eq!(h.max_bits(), 0);
        assert_eq!(h.mean_bits(), 0.0);

        let j = h.render(HistogramFormat::Json);
        assert!(j.contains("\"total_tokens\":0"));
        assert!(j.contains("\"bins\":[]"));

        let t = h.render(HistogramFormat::Txt);
        assert!(t.contains("(empty)"));

        let s = h.render(HistogramFormat::Svg);
        assert!(s.starts_with("<svg "));
        assert!(s.contains("No encoded tokens"));
        assert!(s.trim_end().ends_with("</svg>"));
    }

    #[test]
    fn histogram_counts_and_formats() {
        let mut h = BitLengthHistogram::new();
        h.record(2);
        h.record(2);
        h.record(5);
        assert_eq!(h.total_tokens(), 3);
        assert_eq!(h.total_bits(), 9);
        assert_eq!(h.min_bits(), 2);
        assert_eq!(h.max_bits(), 5);
        assert!((h.mean_bits() - 3.0).abs() < 1e-9);

        let j = h.to_json();
        assert!(j.contains("\"total_tokens\":3"));
        assert!(j.contains("\"total_bits\":9"));
        assert!(j.contains("{\"bits\":2,\"count\":2,\"percent\":66.6667}"));
        assert!(j.contains("{\"bits\":5,\"count\":1,\"percent\":33.3333}"));

        let t = h.to_txt();
        assert!(t.contains("2 bits |"));
        assert!(t.contains("3 bits |"));
        assert!(t.contains("5 bits |"));

        let s = h.to_svg();
        assert!(s.contains("<svg "));
        assert!(s.contains("2 bits: 2 tokens"));
        assert!(s.contains("5 bits: 1 tokens"));
    }

    #[test]
    fn format_parse_case_insensitive() {
        assert_eq!(HistogramFormat::parse("json"), Some(HistogramFormat::Json));
        assert_eq!(HistogramFormat::parse("JSON"), Some(HistogramFormat::Json));
        assert_eq!(HistogramFormat::parse("txt"), Some(HistogramFormat::Txt));
        assert_eq!(HistogramFormat::parse("text"), Some(HistogramFormat::Txt));
        assert_eq!(HistogramFormat::parse("SVG"), Some(HistogramFormat::Svg));
        assert_eq!(HistogramFormat::parse("png"), None);
    }
}
