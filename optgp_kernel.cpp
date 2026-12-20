// SPDX-License-Identifier: LGPL-2.0-or-later OR GPL-2.0-or-later
// Adapted from COBRApy 0.32.1 by the OptGP contributors, 2026-12-20. See NOTICE.md.
// Fast path for COBRApy 0.32.1 OptGP with finite variable bounds.
// Keep each operation in double precision, without reassociation or FMA.
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdint>
#ifdef __AVX2__
#include <immintrin.h>
#endif

// Returns the number of accepted steps. A rejected step leaves both state
// vectors unchanged and is repeated in Python using COBRApy's own fallback.
extern "C" int advance(int n, int steps, int64_t count, double tol, double btol,
                       const double* __restrict__ bank,
                       const double* __restrict__ lo, const double* __restrict__ hi,
                       const double* __restrict__ low_in, const double* __restrict__ high_in,
                       const int32_t* __restrict__ rows, const double* __restrict__ u,
                       double* __restrict__ x, double* __restrict__ c, double* __restrict__ trial) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    for (int i = 0; i < steps; ++i, ++count) {
        const double* w = bank + int64_t(rows[i])*n;
        double l = -inf, r = inf, maxdir = 0.;
        int j = 0;
#ifdef __AVX2__
        __m256d vl = _mm256_set1_pd(-inf), vr = _mm256_set1_pd(inf);
        __m256d largest = _mm256_setzero_pd();
        const __m256d zero = _mm256_setzero_pd();
        for (; j+4<=n; j+=4) {
            __m256d d = _mm256_sub_pd(_mm256_loadu_pd(w+j), _mm256_loadu_pd(c+j));
            __m256d ad = _mm256_andnot_pd(_mm256_set1_pd(-0.), d);
            largest = _mm256_max_pd(largest, ad);
            __m256d mask = _mm256_cmp_pd(ad, _mm256_set1_pd(tol), _CMP_GT_OQ);
            d = _mm256_blendv_pd(_mm256_set1_pd(1.), d, mask);
            __m256d xx = _mm256_loadu_pd(x+j);
            for (const double* bound : {low_in, high_in}) {
                __m256d a = _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(bound+j),xx),d);
                __m256d positive = _mm256_cmp_pd(a, zero, _CMP_GT_OQ);
                vr = _mm256_min_pd(vr, _mm256_blendv_pd(vr,a,_mm256_and_pd(positive,mask)));
                vl = _mm256_max_pd(vl, _mm256_blendv_pd(vl,a,_mm256_andnot_pd(positive,mask)));
            }
        }
        double v[4], b[4], h[4];
        _mm256_storeu_pd(v,largest);
        _mm256_storeu_pd(b,vl);
        _mm256_storeu_pd(h,vr);
        for (int k=0;k<4;++k) {
            l = std::max(l,b[k]);
            r = std::min(r,h[k]);
            maxdir = std::max(maxdir,v[k]);
        }
#endif
        for (; j<n; ++j) {
            const double d = w[j]-c[j];
            maxdir = std::max(maxdir,std::abs(d));
            if (std::abs(d) <= tol) continue;
            for (const double* bound : {low_in,high_in}) {
                double a = (bound[j]-x[j])/d;
                if (a>0.) r = std::min(r,a);
                else l = std::max(l,a);
            }
        }
        if (l==-inf) l = 0.;
        if (r==inf) r = 0.;
        if (maxdir*std::max(-l,r)<btol) return i;
        double a = l + (r-l)*u[i];
        int bad = 0;
        for (int k=0;k<n;++k) {
            const double p = x[k] + a*(w[k]-c[k]);
            trial[k] = p;
            bad |= (p-lo[k]<-btol) | (hi[k]-p<-btol) | !std::isfinite(p);
        }
        if (bad) return i;
        for (int k=0;k<n;++k) {
            x[k] = trial[k];
            c[k] = (count*c[k])/(count+1) + trial[k]/(count+1);
        }
    }
    return steps;
}
