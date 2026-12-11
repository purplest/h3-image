/* Progress reporting (SPEC §6.1.5): one callback; the CLI rewrites a
 * single line in place and terminates it with a newline when a phase
 * completes (done == total), except for "denoise block".
 *
 * The callback returns nonzero to CANCEL the run: the engine checks the
 * return value at phase and denoise block/step boundaries and fails the
 * generation with a "cancelled" error. The text-encoder phase cannot be
 * interrupted mid-call (its own callback type returns void); a cancel
 * request there takes effect at the next checkpoint. */
#ifndef H3I_APP_PROGRESS_H
#define H3I_APP_PROGRESS_H

typedef int (*h3i_progress)(const char *phase, int completed, int total,
                            void *opaque);

#endif /* H3I_APP_PROGRESS_H */