#ifndef OT_COEFFICIENTS_H
#define OT_COEFFICIENTS_H
#include "opentanuki/kernel.h"
#include <stdint.h>

/* Optional, separately signed v1 data exports alongside the ABI 3 entry
 * points. Contexts are initialized once and shared read-only across calls. */
#define OT_COEFF_MAGIC UINT64_C(0x4f54434f45464601)
enum ot_result {
    OT_RANGE = 3, OT_DENOMINATOR, OT_OVERFLOW, OT_BAD_FIELD, OT_BAD_TABLE, OT_MEMORY
};
typedef struct {
    uint64_t magic;
    const char *dtype, *algorithm;
    ot_implementation_info info;
    int (*create)(const unsigned char *, size_t, void **, size_t *);
    void (*destroy)(void *);
    int (*evaluate)(const void *, const void *const *, void *, size_t);
} ot_coeff_v1;
#endif
