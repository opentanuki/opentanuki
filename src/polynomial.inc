static int NAME(const void *context, const void *const *inputs, void *dest, size_t n) {
    const polynomial *f = context;
    const size_t d = f->d;
    const uint32_t *a = inputs[0], *b = inputs[1];
    uint32_t *z = dest;
    for (size_t i = 0; i < n; ++i, a += 4*d, b += 4*d, z += 4*d) {
        for (size_t j = 0; j < 4*d; ++j)
            if (a[j] >= f->p || b[j] >= f->p) return OT_RANGE;
        const uint32_t *x[] = {a, a+d, a+2*d, a+3*d}, *y[] = {b, b+d, b+2*d, b+3*d};
        uint32_t *out[] = {z, z+d, z+2*d, z+3*d};
        uint32_t v[OT_GATE_COUNT][DEG];
#include "gates.inc"
    }
    return OT_OK;
}
#undef NAME
#undef ADD
#undef SUB
#undef MUL
