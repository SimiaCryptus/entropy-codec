#ifndef ENTROPY_CODEC_H
#define ENTROPY_CODEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EcdcCodec EcdcCodec;

typedef enum EcdcStatus {
    ECDC_OK = 0,
    ECDC_NULL_POINTER = -1,
    ECDC_BUFFER_TOO_SMALL = -2,
    ECDC_UNEXPECTED_EOF = -3,
    ECDC_INVALID_CODEWORD = -4,
    ECDC_INVALID_SYMBOL = -5,
    ECDC_INVALID_CONFIG = -6,
    ECDC_INVALID_FORMAT = -7,
    ECDC_FRAMING_MISMATCH = -8,
    ECDC_EMPTY_MODEL = -9
} EcdcStatus;

typedef enum EcdcStrategy {
    ECDC_STRATEGY_CANONICAL_HUFFMAN = 0,
    ECDC_STRATEGY_GILBERT_MOORE = 1,
    ECDC_STRATEGY_GARSIA_WACHS = 2,
    ECDC_STRATEGY_ARITHMETIC = 3,
    ECDC_STRATEGY_RANGE = 4,
    ECDC_STRATEGY_FUZZY_HUFFMAN = 6
} EcdcStrategy;

typedef enum EcdcFraming {
    ECDC_FRAMING_LENGTH_DECLARED = 0,
    ECDC_FRAMING_EOS_DELIMITED = 1
} EcdcFraming;

typedef enum EcdcHistogramFormat {
    ECDC_HISTOGRAM_JSON = 0,
    ECDC_HISTOGRAM_TXT = 1,
    ECDC_HISTOGRAM_SVG = 2
} EcdcHistogramFormat;

typedef struct EcdcLz77Config {
    uint32_t window_size;
    uint16_t min_match;
    uint16_t max_match;
    uint16_t max_chain;
    uint8_t lazy_match;
} EcdcLz77Config;

typedef struct EcdcMetrics {
    size_t symbol_count;
    size_t total_bits;
    double bits_per_symbol;
    double empirical_h0;
    double empirical_h_order;
    double redundancy_bits;
    double compression_ratio;
} EcdcMetrics;

EcdcStatus ecdc_train_bytes(
    const uint8_t *corpus_ptr,
    size_t corpus_len,
    uint32_t order,
    uint32_t max_states,
    EcdcStrategy strategy,
    EcdcFraming framing,
    EcdcCodec **out_codec
);

EcdcStatus ecdc_train_bytes_lz77(
    const uint8_t *corpus_ptr,
    size_t corpus_len,
    uint32_t order,
    uint32_t max_states,
    EcdcStrategy strategy,
    EcdcFraming framing,
    const EcdcLz77Config *lz77_cfg,
    EcdcCodec **out_codec
);

EcdcStatus ecdc_codec_load(
    const uint8_t *data_ptr,
    size_t data_len,
    EcdcCodec **out_codec
);

EcdcStatus ecdc_codec_save(
    const EcdcCodec *codec,
    uint8_t *out_ptr,
    size_t out_cap,
    size_t *out_len
);

void ecdc_codec_free(EcdcCodec *codec);

EcdcStatus ecdc_encode(
    const EcdcCodec *codec,
    const uint8_t *in_ptr,
    size_t in_len,
    uint8_t *out_ptr,
    size_t out_cap,
    size_t *out_len
);

EcdcStatus ecdc_decode_exact(
    const EcdcCodec *codec,
    const uint8_t *in_ptr,
    size_t in_len,
    uint8_t *out_ptr,
    size_t expected_len
);

EcdcStatus ecdc_encode_eos(
    const EcdcCodec *codec,
    const uint8_t *in_ptr,
    size_t in_len,
    uint8_t *out_ptr,
    size_t out_cap,
    size_t *out_len
);

EcdcStatus ecdc_decode_eos(
    const EcdcCodec *codec,
    const uint8_t *in_ptr,
    size_t in_len,
    uint8_t *out_ptr,
    size_t out_cap,
    size_t *out_len
);

EcdcStatus ecdc_analyze_bytes(
    const EcdcCodec *codec,
    const uint8_t *data_ptr,
    size_t data_len,
    EcdcMetrics *out_metrics
);

EcdcStatus ecdc_encode_histogram(
    const EcdcCodec *codec,
    const uint8_t *in_ptr,
    size_t in_len,
    EcdcHistogramFormat format,
    uint8_t *out_ptr,
    size_t out_cap,
    size_t *out_len
);

#ifdef __cplusplus
}
#endif

#endif /* ENTROPY_CODEC_H */
