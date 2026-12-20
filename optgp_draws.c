// SPDX-License-Identifier: LGPL-2.0-or-later OR GPL-2.0-or-later
/* Keep COBRApy's integer and uniform calls interleaved. The caller holds
 * the lock of NumPy's legacy MT19937 generator throughout this function. */
#include <numpy/random/distributions.h>

void draw_pairs(bitgen_t *rng, int count, int size, int32_t *rows, double *u) {
    for (int i = 0; i < count; ++i) {
        rows[i] = (int32_t)random_interval(rng, (uint64_t)(size - 1));
        u[i] = random_standard_uniform(rng);
    }
}
