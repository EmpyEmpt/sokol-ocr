#ifndef SOKOL_C_H
#define SOKOL_C_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SokolEngine SokolEngine;

#define SOKOL_BACKEND_AUTO          0u
#define SOKOL_BACKEND_CPU           1u
#define SOKOL_BACKEND_METAL         2u
#define SOKOL_BACKEND_COREML        3u
#define SOKOL_BACKEND_COREML_CPU    4u
#define SOKOL_BACKEND_COREML_GPU    5u
#define SOKOL_BACKEND_COREML_NEURAL 6u

#define SOKOL_FLAG_LINE        1u  /* Input is one horizontal text line. */
#define SOKOL_FLAG_LITERAL     2u  /* Preserve mixed-script model spelling. */
#define SOKOL_FLAG_INCREMENTAL 4u  /* Retain the last frame for reuse. */
#define SOKOL_FLAG_ANGLES      8u  /* Tilted, vertical and stepped labels. */

/*
 * All calls are synchronous. Use a worker queue. Operations on one engine
 * are serialized internally. Use one engine per ordered incremental stream.
 * The caller must wait for all operations to finish before destroying it.
 *
 * Every error parameter is optional. If supplied, it must point to a writable
 * char * slot. The call writes NULL on success or an owned UTF-8 message on
 * failure. Free any previous string before reusing a slot. Every returned
 * string is NUL-terminated, independent of the engine and owned by the caller.
 * Release each string exactly once with sokol_v1_free().
 */

/* Load the embedded model. Returns NULL on failure. */
SokolEngine *sokol_v1_create(uint32_t backend, char **error);

/* Enable additional Core ML readers from a local pack directory on macOS 13+.
 * Pass Auto or a Core ML backend and a nonempty, NUL-terminated UTF-8 path.
 * The path is borrowed for this call. Keep the directory available while
 * the engine lives. Readers load on demand and a read may report a missing
 * or incompatible model. Returns NULL on creation failure. */
#if defined(__APPLE__) && defined(__clang__)
__attribute__((availability(macos, introduced=13.0)))
#endif
SokolEngine *sokol_v1_create_with_packs(uint32_t backend, const char *directory,
                                       char **error);

/* Start background preparation for Auto. Explicit backends load at creation.
 * Returns 0 on success or -1 on failure. */
int32_t sokol_v1_warm_up(SokolEngine *engine, char **error);

/* Release cached pixels and text while keeping the model loaded. Call when
 * changing sources or crop origins. Returns 0 on success or -1 on failure. */
int32_t sokol_v1_reset(SokolEngine *engine, char **error);

/*
 * Borrow a top-down RGBA8 buffer for the duration of this call. Provide
 * length readable, initialized bytes in a single allocation. Keep them
 * immutable during the call. Stride is measured in bytes and must be at
 * least 4 * width. The last row needs no trailing padding. Dimensions must
 * be 1..65535 with at most 64 * 1024 * 1024 pixels. Set flags to zero for
 * a full read, or combine SOKOL_FLAG_* with bitwise OR. A full read clears
 * previous incremental state. Changing line or literal mode starts a new
 * incremental sequence. ANGLES is incompatible with LINE and INCREMENTAL.
 * The engine never retains the caller's pointer.
 *
 * Returns NULL on failure. Selected fields from a successful JSON response
 * are shown below.
 *   {"width":24,"height":16,"backend":"cpu","lines":[{
 *     "text":"OK","confidence":0.97,"weakest":0.96,
 *     "rect":{"x":2,"y":1,"width":20,"height":14},"words":[{"text":"OK",
 *       "confidence":0.97,"rect":{"x":2,"y":1,"width":20,"height":14}}]}]}
 * Empty recognition is a successful result with "lines":[].
 * All rectangles are in image pixels from the top left, with exclusive
 * right and bottom edges. Word boxes are projected estimates. Scores are
 * relative model confidence. Backend identifies the last recognition pass,
 * including when the preceding result was reused without running inference.
 * The top-level "angles" boolean records whether angle search was enabled.
 * Both the page and each line include language (ISO 639-1, "und" or "mul"),
 * script (ISO 15924), language_confidence (relative strength from 0 to 1)
 * and language_ambiguous (boolean).
 * Incremental reads also return a top-level "update" object with boolean
 * unchanged and full, and integer changed_pixels, read_pixels, regions and
 * reused_lines fields.
 */
char *sokol_v1_recognize(SokolEngine *engine, const uint8_t *rgba,
                         size_t length, uint32_t width, uint32_t height,
                         size_t stride, uint32_t flags, char **error);

/* Both release functions accept NULL. Never modify a string before release. */
void sokol_v1_free(char *string);
void sokol_v1_destroy(SokolEngine *engine);

#ifdef __cplusplus
}
#endif

#endif
