/* CPU block ILU and triangular solves, ABI 1. No runtime libraries required.
 * All indices are int64; all values are IEEE float64, stored row-major.
 * Deliberately no fast-math, reduced precision, or change of sparsity pattern.
 */
#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

typedef long long index_t;
#define MAX_K 7
#if defined(__GNUC__)
#define INLINE static inline __attribute__((always_inline))
#else
#define INLINE static inline
#endif

API int aero2d_cpu_abi(void) { return 1; }

static double magnitude(double x) { return x < 0.0 ? -x : x; }

/* Partial-pivoted LU and k right-hand sides for the inverse diagonal block. */
INLINE int invert(const double *a, double *out, int k) {
    double lu[MAX_K * MAX_K], rhs[MAX_K];
    int piv[MAX_K];
    for (int i = 0; i < k * k; ++i) lu[i] = a[i];
    for (int j = 0; j < k; ++j) {
        int p = j;
        for (int i = j + 1; i < k; ++i)
            if (magnitude(lu[i*k+j]) > magnitude(lu[p*k+j])) p = i;
        double v = lu[p*k+j];
        /* Match NumPy: singular finite pivots raise; NaNs propagate so the
           steady solver can reject the step and reduce CFL as before. */
        if (v == 0.0) return 1;
        piv[j] = p;
        if (p != j) for (int c = 0; c < k; ++c) {
            double t = lu[j*k+c]; lu[j*k+c] = lu[p*k+c]; lu[p*k+c] = t;
        }
        for (int i = j + 1; i < k; ++i) {
            lu[i*k+j] /= lu[j*k+j];
            for (int c = j + 1; c < k; ++c) lu[i*k+c] -= lu[i*k+j] * lu[j*k+c];
        }
    }
    for (int col = 0; col < k; ++col) {
        for (int i = 0; i < k; ++i) rhs[i] = i == col ? 1.0 : 0.0;
        for (int j = 0; j < k; ++j) if (piv[j] != j) {
            double t = rhs[j]; rhs[j] = rhs[piv[j]]; rhs[piv[j]] = t;
        }
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < i; ++j) rhs[i] -= lu[i*k+j] * rhs[j];
        for (int i = k - 1; i >= 0; --i) {
            for (int j = i + 1; j < k; ++j) rhs[i] -= lu[i*k+j] * rhs[j];
            rhs[i] /= lu[i*k+i];
        }
        for (int i = 0; i < k; ++i) out[i*k+col] = rhs[i];
    }
    return 0;
}

INLINE void product(const double *a, const double *b, double *out, int k) {
    for (int i = 0; i < k; ++i) for (int j = 0; j < k; ++j) {
        double v = 0.0;
        for (int t = 0; t < k; ++t) v += a[i*k+t] * b[t*k+j];
        out[i*k+j] = v;
    }
}

INLINE index_t factor_impl(index_t n, int k, index_t nnz,
        const index_t *rowptr, const index_t *columns, const index_t *diagonal,
        index_t nsrc, const index_t *source_pos, const double *source,
        double *blocks, double *inverse) {
    if (k < 1 || k > MAX_K || n < 1) return -1;
    const index_t kk = k * k;
    for (index_t p = 0; p < nnz * kk; ++p) blocks[p] = 0.0;
    for (index_t e = 0; e < nsrc; ++e)
        for (index_t q = 0; q < kk; ++q) blocks[source_pos[e]*kk+q] = source[e*kk+q];
    for (index_t i = 0; i < n; ++i) {
        for (index_t e = rowptr[i]; e < diagonal[i]; ++e) {
            index_t c = columns[e];
            double tmp[MAX_K * MAX_K];
            product(blocks+e*kk, inverse+c*kk, tmp, k);
            for (index_t q = 0; q < kk; ++q) blocks[e*kk+q] = tmp[q];
            /* Merge sorted column lists; no fill outside the existing pattern. */
            index_t p = e + 1;
            for (index_t u = diagonal[c] + 1; u < rowptr[c+1]; ++u) {
                index_t target = columns[u];
                while (p < rowptr[i+1] && columns[p] < target) ++p;
                if (p == rowptr[i+1]) break;
                if (columns[p] == target) {
                    product(blocks+e*kk, blocks+u*kk, tmp, k);
                    for (index_t q = 0; q < kk; ++q) blocks[p*kk+q] -= tmp[q];
                }
            }
        }
        if (invert(blocks+diagonal[i]*kk, inverse+i*kk, k)) return i + 1;
    }
    return 0;
}

API index_t aero2d_ilu_factor(index_t n, int k, index_t nnz,
        const index_t *rowptr, const index_t *columns, const index_t *diagonal,
        index_t nsrc, const index_t *source_pos, const double *source,
        double *blocks, double *inverse) {
    /* Compile fixed small block sizes; avoid a variable-size inner matrix loop. */
#define FACTOR(K) factor_impl(n, K, nnz, rowptr, columns, diagonal, nsrc, source_pos, source, blocks, inverse)
    switch (k) {
        case 5: return FACTOR(5);
        case 6: return FACTOR(6);
        case 7: return FACTOR(7);
        default: return FACTOR(k);
    }
#undef FACTOR
}

/* Block-major traversal preserves the original b-order inside each dot
 * and the original e-order in each component total. Current-row writes
 * occur only after all lower/upper contributions have been computed. */
INLINE void solve_impl(index_t n, int k,
        const index_t *rowptr, const index_t *columns, const index_t *diagonal,
        const index_t *permutation, const double *blocks, const double *inverse,
        const double *rhs, double *workspace, double *out) {
    const index_t kk = k*k;
    for (index_t i = 0; i < n; ++i) {
        double totals[MAX_K] = {0.0};
        for (index_t e = rowptr[i]; e < diagonal[i]; ++e) {
            const double *block = blocks+e*kk;
            const double *previous = workspace+columns[e]*k;
            for (int a = 0; a < k; ++a) {
                double v = 0.0;
                for (int b = 0; b < k; ++b) v += block[a*k+b] * previous[b];
                totals[a] += v;
            }
        }
        for (int a = 0; a < k; ++a)
            workspace[i*k+a] = rhs[permutation[i]*k+a] - totals[a];
    }
    for (index_t i = n; i-- > 0;) {
        double totals[MAX_K] = {0.0}, tmp[MAX_K];
        for (index_t e = diagonal[i]+1; e < rowptr[i+1]; ++e) {
            const double *block = blocks+e*kk;
            const double *previous = workspace+columns[e]*k;
            for (int a = 0; a < k; ++a) {
                double v = 0.0;
                for (int b = 0; b < k; ++b) v += block[a*k+b] * previous[b];
                totals[a] += v;
            }
        }
        for (int a = 0; a < k; ++a) tmp[a] = workspace[i*k+a] - totals[a];
        for (int a = 0; a < k; ++a) {
            double v = 0.0;
            for (int b = 0; b < k; ++b) v += inverse[i*kk+a*k+b] * tmp[b];
            workspace[i*k+a] = v;
            out[permutation[i]*k+a] = v;
        }
    }
}
API void aero2d_ilu_solve(index_t n, int k,
        const index_t *rowptr, const index_t *columns, const index_t *diagonal,
        const index_t *permutation, const double *blocks, const double *inverse,
        const double *rhs, double *workspace, double *out) {
#define SOLVE(K) solve_impl(n, K, rowptr, columns, diagonal, permutation, blocks, inverse, rhs, workspace, out)
    switch (k) {
        case 5: SOLVE(5); break;
        case 6: SOLVE(6); break;
        case 7: SOLVE(7); break;
        default: SOLVE(k); break;
    }
#undef SOLVE
}
