/* Finite tables use zero-based indices. All data are copied into the
 * kernel's own context and checked once before any batch can run. */
typedef struct {
    size_t n;
    uint32_t *add, *mul, *neg;
    uint32_t values[];
} tables;

enum structure { RING, GROUP, LOOP };

static int valid_table(const uint32_t *t, size_t n, int latin, int commutative, int associative,
                       uint32_t *inverse) {
    for (size_t i = 0; i < n; ++i) {
        if (latin && (t[i] != i || t[i*n] != i)) return 0;
        if (latin) memset(inverse+n, 0, 2*n*sizeof(uint32_t));
        for (size_t j = 0; j < n; ++j) {
            uint32_t v = t[i*n+j], w = t[j*n+i];
            if (commutative && v != w) return 0;
            if (latin) {
                if (inverse[n+v]++ || inverse[2*n+w]++) return 0;
                if (!v) inverse[i] = (uint32_t)j;
            }
            if (associative)
                for (size_t k = 0; k < n; ++k)
                    if (t[v*n+k] != t[i*n+t[j*n+k]]) return 0;
        }
    }
    return 1;
}

static int table_init(const unsigned char *p, size_t len, void **ctx, size_t *bytes, enum structure kind) {
    if (len < 4) return OT_BAD_TABLE;
    uint32_t order;
    memcpy(&order, p, 4);
    size_t n = order, count = kind == RING ? 2 : 1;
    if (!n || n > ((len-4)/4/count)/n || len-4 != 4*count*n*n ||
        n > (SIZE_MAX-sizeof(tables)-len)/12) return OT_BAD_TABLE;
    tables *f = malloc(sizeof *f + len-4 + 12*n);
    if (!f) return OT_MEMORY;
    memcpy(f->values, p+4, len-4);
    f->n = n;
    f->mul = f->values + (count-1)*n*n;
    f->add = f->values;
    f->neg = f->mul + n*n;
    for (size_t i = 0; i < count*n*n; ++i) if (f->values[i] >= n) goto invalid;
    if (!valid_table(f->mul, n, kind != RING, kind == RING, kind != LOOP, f->neg)) goto invalid;
    if (kind == RING) {
        if (!valid_table(f->add, n, 1, 1, 1, f->neg)) goto invalid;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
                for (size_t k = 0; k < n; ++k)
                    if (f->mul[i*n+f->add[j*n+k]] !=
                        f->add[f->mul[i*n+j]*n+f->mul[i*n+k]]) goto invalid;
    }
    *ctx = f;
    *bytes = sizeof(uint32_t);
    return OT_OK;
invalid:
    free(f);
    return OT_BAD_TABLE;
}

#define TABLE_INIT(name, kind) \
static int name(const unsigned char *p, size_t len, void **ctx, size_t *bytes) { \
    return table_init(p, len, ctx, bytes, kind); \
}
TABLE_INIT(ring_init, RING)
TABLE_INIT(group_init, GROUP)
TABLE_INIT(loop_init, LOOP)

static int product_rows(const void *context, const void *const *inputs, void *dest, size_t n) {
    const tables *f = context;
    const uint32_t *a = inputs[0], *b = inputs[1];
    uint32_t *out = dest;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] >= f->n || b[i] >= f->n) return OT_RANGE;
        out[i] = f->mul[a[i]*f->n+b[i]];
    }
    return OT_OK;
}

static int ring_rows(const void *context, const void *const *inputs, void *dest, size_t n) {
    const tables *f = context;
    const uint32_t *x = inputs[0], *y = inputs[1];
    uint32_t *out = dest;
    for (size_t i = 0; i < n; ++i, x += 4, y += 4, out += 4) {
        for (size_t j = 0; j < 4; ++j) if (x[j] >= f->n || y[j] >= f->n) return OT_RANGE;
        uint32_t v[OT_GATE_COUNT];
#define ADD(r,a,b) (r) = f->add[(a)*f->n+(b)]
#define SUB(r,a,b) (r) = f->add[(a)*f->n+f->neg[b]]
#define MUL(r,a,b) (r) = f->mul[(a)*f->n+(b)]
#include "gates.inc"
#undef ADD
#undef SUB
#undef MUL
    }
    return OT_OK;
}
