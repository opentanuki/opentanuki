/* Local v1 coefficient exports. This file is compiled into the downloaded
 * library, not the CPython wrapper. The generated gates are the straight-line
 * assignments from the upstream direct quaternion circuit C000010. */
#include "opentanuki/coefficients.h"
#include "fastcd/finite.h"
#include <complex.h>
#include <gmp.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

OT_API int ot_abi_version(void) { return OT_ABI_VERSION; }
typedef struct { int64_t num, den; } rational;
_Static_assert(LONG_MAX == INT64_MAX && sizeof(rational) == 16, "requires a 64-bit Linux target");
_Static_assert(sizeof(double complex) == 16, "expected interleaved complex doubles");

#define FIXED_INIT(name, T) \
static int name(const unsigned char *data, size_t len, void **ctx, size_t *bytes) { \
    (void)data; (void)ctx; *bytes = sizeof(T); return len ? OT_INVALID : OT_OK; \
}
FIXED_INIT(integer_init, int64_t)
FIXED_INIT(complex_init, double complex)
FIXED_INIT(rational_init, rational)

static int complex_rows(const void *ctx, const void *const *inputs, void *dest, size_t n) {
    (void)ctx;
    typedef double complex V;
    const V *x = inputs[0], *y = inputs[1];
    V *out = dest;
    for (size_t i = 0; i < n; ++i, x += 4, y += 4, out += 4) {
#include "direct/circuit.inc"
    }
    return OT_OK;
}

/* Unbounded intermediate fractions avoid rejecting a representable answer
 * just because a denominator or an unreduced product exceeds 64 bits. */
static int exact_rows(const void *a, const void *b, void *dst, size_t n, int integers) {
    mpq_t x[4], y[4], out[4], v[OT_GATE_COUNT];
    int status = OT_OK;
    for (size_t i = 0; i < 4; ++i) {
        mpq_init(x[i]); mpq_init(y[i]); mpq_init(out[i]);
    }
    for (size_t i = 0; i < OT_GATE_COUNT; ++i) mpq_init(v[i]);
    for (size_t row = 0; row < n; ++row) {
        for (size_t j = 0; j < 4; ++j) {
            size_t k = 4*row+j;
            if (integers) {
                mpq_set_si(x[j], ((const int64_t *)a)[k], 1);
                mpq_set_si(y[j], ((const int64_t *)b)[k], 1);
            } else {
                rational u = ((const rational *)a)[k], w = ((const rational *)b)[k];
                if (!u.den || !w.den) { status = OT_DENOMINATOR; goto done; }
                mpz_set_si(mpq_numref(x[j]), u.num); mpz_set_si(mpq_denref(x[j]), u.den);
                mpz_set_si(mpq_numref(y[j]), w.num); mpz_set_si(mpq_denref(y[j]), w.den);
                mpq_canonicalize(x[j]); mpq_canonicalize(y[j]);
            }
        }
#define ADD mpq_add
#define SUB mpq_sub
#define MUL mpq_mul
#include "gates.inc"
#undef ADD
#undef SUB
#undef MUL
        for (size_t j = 0; j < 4; ++j) {
            if (!mpz_fits_slong_p(mpq_numref(out[j])) || !mpz_fits_slong_p(mpq_denref(out[j]))) {
                status = OT_OVERFLOW;
                goto done;
            }
            int64_t num = mpz_get_si(mpq_numref(out[j]));
            if (integers) ((int64_t *)dst)[4*row+j] = num;
            else ((rational *)dst)[4*row+j] = (rational){num, mpz_get_si(mpq_denref(out[j]))};
        }
    }
done:
    for (size_t i = 0; i < OT_GATE_COUNT; ++i) mpq_clear(v[i]);
    for (size_t i = 0; i < 4; ++i) {
        mpq_clear(x[i]); mpq_clear(y[i]); mpq_clear(out[i]);
    }
    return status;
}

static int rational_rows(const void *ctx, const void *const *inputs, void *dest, size_t n) {
    (void)ctx;
    return exact_rows(inputs[0], inputs[1], dest, n, 0);
}

static int integer_rows(const void *ctx, const void *const *inputs, void *dest, size_t n) {
    (void)ctx;
    const int64_t *x = inputs[0], *y = inputs[1];
    int64_t *z = dest;
    for (size_t row = 0; row < n; ++row, x += 4, y += 4, z += 4) {
        __int128 v[OT_GATE_COUNT], out[4];
#define ADD(r,a,b) if (__builtin_add_overflow(a,b,&(r))) goto wide
#define SUB(r,a,b) if (__builtin_sub_overflow(a,b,&(r))) goto wide
#define MUL(r,a,b) (r) = (__int128)(a)*(b)
#include "gates.inc"
#undef ADD
#undef SUB
#undef MUL
        for (size_t j = 0; j < 4; ++j) {
            if (out[j] < INT64_MIN || out[j] > INT64_MAX) return OT_OVERFLOW;
            z[j] = (int64_t)out[j];
        }
        continue;
wide:   {
            int status = exact_rows(x, y, z, 1, 1);
            if (status) return status;
        }
    }
    return OT_OK;
}

#define DEG FASTCD_FF_MAX_DEGREE
typedef struct {
    uint32_t p, d, poly[DEG+1];
    FastCDField field;
} polynomial;

static int polynomial_init(const unsigned char *data, size_t len, void **ctx,
                           size_t *bytes, int field) {
    if (len % 4 || len < 12 || len > (DEG+2)*4) return OT_BAD_FIELD;
    polynomial *f = calloc(1, sizeof *f);
    if (!f) return OT_MEMORY;
    f->d = (uint32_t)(len/4-2);
    memcpy(&f->p, data, 4);
    memcpy(f->poly, data+4, len-4);
    if (f->p < 2 || f->poly[f->d] != 1) goto invalid;
    for (size_t i = 0; i < f->d; ++i) if (f->poly[i] >= f->p) goto invalid;
    if (field && fastcd_ff_field_init(&f->field, f->p, f->d, f->poly) != FASTCD_FF_SUCCESS)
        goto invalid;
    *bytes = f->d * sizeof(uint32_t);
    *ctx = f;
    return OT_OK;
invalid:
    free(f);
    return OT_BAD_FIELD;
}
static int gf_init(const unsigned char *p, size_t n, void **c, size_t *s) {
    return polynomial_init(p, n, c, s, 1);
}
static int mod_init(const unsigned char *p, size_t n, void **c, size_t *s) {
    return polynomial_init(p, n, c, s, 0);
}

/* Composite moduli and reducible polynomials define quotient rings. They do
 * not use the field-only primality and irreducibility assumptions. */
static inline void mod_add(uint32_t *z, const uint32_t *a, const uint32_t *b, const polynomial *f) {
    for (size_t j = 0; j < f->d; ++j) {
        uint64_t t = (uint64_t)a[j]+b[j];
        z[j] = (uint32_t)(t >= f->p ? t-f->p : t);
    }
}
static inline void mod_sub(uint32_t *z, const uint32_t *a, const uint32_t *b, const polynomial *f) {
    for (size_t j = 0; j < f->d; ++j) z[j] = a[j]-b[j]+(a[j] < b[j] ? f->p : 0);
}
static void mod_mul(uint32_t *z, const uint32_t *a, const uint32_t *b, const polynomial *f) {
    uint32_t t[2*DEG-1] = {0};
    const size_t d = f->d;
    const uint32_t p = f->p;
    for (size_t i = 0; i < d; ++i)
        for (size_t j = 0; j < d; ++j)
            t[i+j] = ((uint64_t)a[i]*b[j]+t[i+j]) % p;
    for (size_t k = 2*d-1; k-- > d;)
        for (size_t j = 0; j < d; ++j) {
            uint32_t u = (uint64_t)t[k]*f->poly[j] % p;
            uint32_t *v = &t[k-d+j];
            *v = *v - u + (*v < u ? p : 0);
        }
    memcpy(z, t, 4*d);
}

#define NAME gf_rows
#define ADD(r,a,b) fastcd_ff_field_add(r,a,b,&f->field)
#define SUB(r,a,b) fastcd_ff_field_sub(r,a,b,&f->field)
#define MUL(r,a,b) fastcd_ff_field_mul(r,a,b,&f->field)
#include "polynomial.inc"
#define NAME mod_rows
#define ADD(r,a,b) mod_add(r,a,b,f)
#define SUB(r,a,b) mod_sub(r,a,b,f)
#define MUL(r,a,b) mod_mul(r,a,b,f)
#include "polynomial.inc"

#include "tables.inc"
#include "exports.inc"
