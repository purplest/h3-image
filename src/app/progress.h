/* Progress reporting (SPEC §6.1.5): one callback; the CLI rewrites a
 * single line in place and terminates it with a newline when a phase
 * completes (done == total), except for "denoise block". */
#ifndef H3I_APP_PROGRESS_H
#define H3I_APP_PROGRESS_H

typedef void (*h3i_progress)(const char *phase, int completed, int total,
                             void *opaque);

#endif /* H3I_APP_PROGRESS_H */