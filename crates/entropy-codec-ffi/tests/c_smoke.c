#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "entropy_codec.h"

int main(void) {
    const char *corpus =
        "the quick brown fox jumps over the lazy dog. "
        "the quick brown fox jumps over the lazy dog. "
        "entropy coding with markov models and sort preserving prefix codes.";

    EcdcCodec *codec = NULL;
    EcdcStatus st = ecdc_train_bytes(
        (const uint8_t *)corpus,
        strlen(corpus),
        1,
        128,
        ECDC_STRATEGY_GARSIA_WACHS,
        ECDC_FRAMING_LENGTH_DECLARED,
        &codec
    );
    assert(st == ECDC_OK && codec != NULL);

    /* Serialize & reload round-trip */
    size_t saved_len = 0;
    st = ecdc_codec_save(codec, NULL, 0, &saved_len);
    assert(st == ECDC_BUFFER_TOO_SMALL && saved_len > 28);

    uint8_t saved_buf[65536];
    assert(saved_len <= sizeof(saved_buf));
    st = ecdc_codec_save(codec, saved_buf, sizeof(saved_buf), &saved_len);
    assert(st == ECDC_OK);

    EcdcCodec *reloaded = NULL;
    st = ecdc_codec_load(saved_buf, saved_len, &reloaded);
    assert(st == ECDC_OK && reloaded != NULL);

    /* Length-declared encode & decode */
    const char *msg = "the quick brown fox";
    size_t msg_len = strlen(msg);
    uint8_t enc[256];
    size_t enc_len = 0;
    st = ecdc_encode(reloaded, (const uint8_t *)msg, msg_len, enc, sizeof(enc), &enc_len);
    assert(st == ECDC_OK && enc_len > 0 && enc_len < msg_len);

    uint8_t dec[256];
    st = ecdc_decode_exact(reloaded, enc, enc_len, dec, msg_len);
    assert(st == ECDC_OK);
    assert(memcmp(dec, msg, msg_len) == 0);

    /* Analysis */
    EcdcMetrics metrics;
    st = ecdc_analyze_bytes(reloaded, (const uint8_t *)corpus, strlen(corpus), &metrics);
    assert(st == ECDC_OK);
    assert(metrics.compression_ratio > 1.0);

    /* Bit-length histogram output in JSON, TXT, and SVG formats */
    const EcdcHistogramFormat fmts[3] = {
        ECDC_HISTOGRAM_JSON,
        ECDC_HISTOGRAM_TXT,
        ECDC_HISTOGRAM_SVG
    };
    const char *expected_sub[3] = {
        "\"total_tokens\":",
        "Bit-Length Histogram",
        "<svg "
    };
    uint8_t hist_buf[16384];
    for (int i = 0; i < 3; i++) {
        size_t hist_len = 0;
        st = ecdc_encode_histogram(reloaded, (const uint8_t *)msg, msg_len, fmts[i], NULL, 0, &hist_len);
        assert(st == ECDC_BUFFER_TOO_SMALL && hist_len > 0 && hist_len + 1 < sizeof(hist_buf));
        st = ecdc_encode_histogram(reloaded, (const uint8_t *)msg, msg_len, fmts[i], hist_buf, sizeof(hist_buf), &hist_len);
        assert(st == ECDC_OK);
        hist_buf[hist_len] = '\0';
        assert(strstr((const char *)hist_buf, expected_sub[i]) != NULL);
    }

    ecdc_codec_free(reloaded);
    ecdc_codec_free(codec);
    printf("C FFI smoke test passed! (encoded %zu -> %zu bytes, ratio %.2fx)\n",
           msg_len, enc_len, metrics.compression_ratio);
    return 0;
}
