/* DiT driver — SPEC part 3: text refinement, the 50-block forward, the
 * 6-step Euler denoise with PDD output heads, and weight residency
 * (resident or SSD-streamed, SPEC §2.7/§3.14). */
#ifndef H3I_MODEL_DIT_H
#define H3I_MODEL_DIT_H

#include "gpu/gpu.h"
#include "model/layout.h"
#include "weights/source.h"

#include <stddef.h>
#include <stdint.h>

/* Same cancellation contract as h3i_progress (app/progress.h): the
 * callback returns nonzero to cancel, checked at phase and block/step
 * boundaries. */
typedef int (*h3i_dit_progress)(const char *phase, int completed, int total,
                                void *opaque);

typedef struct h3i_dit h3i_dit;

/* Prepare the DiT for one canvas/layout: modulation tables (both weight
 * forms, SPEC §3.7), row maps, 3-axis RoPE tables, PDD heads (§3.11), the
 * resident small weights, and the big-matrix streamer (50 layers x 4).
 *
 * Weight mode (SPEC §2.7 "DiT mode", §3.14): H3I_WEIGHTS=resident|stream
 * forces; otherwise the 200 big matrices are streamed when they exceed
 * half of the device's recommended working set. H3I_QKV_LAYOUT=grouped|
 * chunked overrides the format detection of SPEC §3.9.
 *
 * The source, layout and schedule must outlive the returned object. */
h3i_dit *h3i_dit_load(h3i_gpu *gpu, const h3i_source *source,
                      const h3i_layout *layout, const h3i_schedule *schedule,
                      h3i_dit_progress progress, void *progress_opaque,
                      char *error, size_t error_size);
void h3i_dit_free(h3i_dit *dit);

/* One request (SPEC §3.8-3.12): refine text once, then six Euler steps.
 *
 * text_bf16: [layout->text_rows][5120] BF16 — the text-encoder output.
 * image_rows: [(reference_rows + target_rows)][96] F32 patchified rows,
 *   references first; the Euler steps update the target rows in place and
 *   never touch the reference rows. The caller unpatchifies the target
 *   rows into the normalized latent for the VAE decoder. */
int h3i_dit_denoise(h3i_dit *dit, const uint16_t *text_bf16,
                    float *image_rows, char *error, size_t error_size);

/* 1 when the big matrices stream from SSD (SPEC §2.7/§3.14). */
int h3i_dit_streamed(const h3i_dit *dit);

#endif /* H3I_MODEL_DIT_H */