/* h3-image — hand-written Core ML .mlpackage writer for the four Neural
 * Engine matmul programs (SPEC §5.2-5.3). */
#ifndef H3I_ANE_SPEC_H
#define H3I_ANE_SPEC_H

#include <stddef.h>
#include <stdint.h>

#define H3I_ANE_MODEL_FORMAT "v1"
#define H3I_ANE_ROW_ALIGN 64u
#define H3I_ANE_CHUNK 1792u

/* model: 0 qkv, 1 out, 2 mlpin, 3 down. Writes <dir>/model.mlpackage. */
int h3i_ane_spec_write(int model, uint32_t rows, const char *dir,
                       char *error, size_t error_size);

#endif /* H3I_ANE_SPEC_H */