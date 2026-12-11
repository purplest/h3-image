/* psnr A.png B.png — PSNR in dB between two same-size PNGs (SPEC A13 and
 * ad-hoc comparisons). Exits 1 on mismatched sizes or unreadable files. */
#include "io/image.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: psnr A.png B.png\n");
        return 2;
    }
    char err[256] = {0};
    h3i_image a, b;
    memset(&a, 0, sizeof a);
    memset(&b, 0, sizeof b);
    if (!h3i_image_read(argv[1], &a, err, sizeof err)) {
        fprintf(stderr, "read %s: %s\n", argv[1], err);
        return 1;
    }
    if (!h3i_image_read(argv[2], &b, err, sizeof err)) {
        fprintf(stderr, "read %s: %s\n", argv[2], err);
        return 1;
    }
    if (a.width != b.width || a.height != b.height) {
        fprintf(stderr, "size mismatch %dx%d vs %dx%d\n", a.width, a.height,
                b.width, b.height);
        return 1;
    }
    if (a.width <= 0 || a.height <= 0) {
        fprintf(stderr, "degenerate image %dx%d\n", a.width, a.height);
        return 1;
    }
    size_t n = (size_t)a.width * a.height * 3;
    double se = 0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a.rgb[i] - (double)b.rgb[i];
        se += d * d;
    }
    double mse = se / (double)n;
    printf("%.2f\n", mse == 0.0 ? INFINITY : 10.0 * log10(255.0 * 255.0 / mse));
    return 0;
}