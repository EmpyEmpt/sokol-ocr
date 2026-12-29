#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Private synchronous ABI for src/coreml.rs. Every buffer is caller-owned.
// Error strings are UTF-8 and NUL-terminated (capacity must be nonzero).
bool sokol_coreml_environment(char *root, size_t root_size, char *os_build, size_t build_size,
                              char *error, size_t error_size);
bool sokol_coreml_compile(const char *source, const char *destination, char *error, size_t error_size);
void *sokol_coreml_open(const char *path, int32_t compute, const uint8_t *alphabet,
                        size_t alphabet_size, size_t height, size_t classes, char *error, size_t error_size);
void sokol_coreml_close(void *handle);

size_t sokol_coreml_lanes(void *handle);
uint64_t sokol_coreml_row_widths(void *handle);
void sokol_coreml_widen(const uint16_t *src, size_t n, float *dst);
bool sokol_coreml_half(void *handle);
bool sokol_coreml_peaks(const uint16_t *src, size_t count, size_t classes, float *peaks);
size_t sokol_coreml_token(const uint16_t *src, size_t classes, float top, float *confidence);

// The packed script path requests one CTC winner and posterior per step.
// The ordinary paths request the full tensor in either FP16 or FP32.
typedef struct {
    uint32_t index;
    float confidence;
} SokolToken;
bool sokol_coreml_predict_typed(void *handle, const float *image, size_t length, size_t batch, size_t height,
                          size_t width, void *output, bool half, bool tokens, size_t steps, size_t classes,
                          char *error, size_t error_size);

bool sokol_coreml_predict(void *handle, const float *image, size_t batch, size_t height,
                          size_t width, float *logits, size_t steps, size_t classes,
                          char *error, size_t error_size);
