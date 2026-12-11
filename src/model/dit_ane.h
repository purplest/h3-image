/* Neural Engine DiT path (SPEC §5.5-§5.8): per-block schedule with FP16
 * handoffs, overflow-driven divisors and the profile line. */
#ifndef H3I_MODEL_DIT_ANE_H
#define H3I_MODEL_DIT_ANE_H

#include "model/dit.h"
#include "model/dit_internal.h"

typedef struct h3i_ane_ctx h3i_ane_ctx;

/* Create the context for `seq` rows: runner over ane_rows(seq), zeroed
 * FP16 activation buffers, the FP16 weight sets and the per-block
 * exponents (SPEC §5.5). NULL on failure with `error` filled. */
h3i_ane_ctx *h3i_ane_ctx_create(h3i_dit *d, uint32_t seq, char *error,
                                size_t error_size);
void h3i_ane_ctx_free(h3i_ane_ctx *ctx);

/* Run block `b` (0-based) of step `s` per the §5.6 schedule: the four
 * matmuls go to the Neural Engine in FP16 with power-of-two divisors,
 * everything else stays on the GPU. `mtab` is the block's modulation
 * table, `row_map` the per-row time map; `submit_every` is the block
 * submit cadence (SPEC §2.7). Returns 0 on failure. */
int h3i_ane_block(h3i_ane_ctx *ctx, h3i_dit *d, unsigned b, unsigned s,
                  uint32_t seq, const h3i_gpu_tensor *mtab,
                  const h3i_gpu_tensor *row_map, unsigned submit_every,
                  char *error, size_t error_size);

/* §5.8 profile line on stderr. */
void h3i_ane_profile(const h3i_ane_ctx *ctx);

#endif /* H3I_MODEL_DIT_ANE_H */