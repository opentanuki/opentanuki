#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <structmember.h>
#include <numpy/arrayobject.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <unistd.h>
#include "opentanuki/coefficients.h"

typedef struct {
    PyObject_HEAD
    int fd;
    void *handle;
    const ot_implementation_info *info;
    size_t index;
    int backend, type;
    ot_rows rows;
    PyArray_Descr *dtype;
    const ot_coeff_v1 *ops;
    void *context;
    int elementwise;
    PyObject *algorithm, *artifact, *update, *selection, *reason;
    const char *implementation, *circuit, *map, *kernel, *backend_name;
} Kernel;

static const char *const backend_names[] = {"auto", "scalar", "sse2", "avx2", "avx512", "neon"};

static void release(Kernel *k) {
    if (k->context) k->ops->destroy(k->context);
    Py_XDECREF(k->dtype);
    if (k->handle) dlclose(k->handle);
    if (k->fd >= 0) close(k->fd);
    Py_XDECREF(k->algorithm);
    Py_XDECREF(k->artifact);
    Py_XDECREF(k->update);
    Py_XDECREF(k->selection);
    Py_XDECREF(k->reason);
    Py_TYPE(k)->tp_free((PyObject *)k);
}

static void domain_error(int code) {
    switch (code) {
    case OT_MEMORY: PyErr_NoMemory(); break;
    case OT_DENOMINATOR: PyErr_SetString(PyExc_ZeroDivisionError, "Zero rational denominator"); break;
    case OT_OVERFLOW: PyErr_SetString(PyExc_OverflowError, "Reduced result exceeds signed int64"); break;
    case OT_RANGE: PyErr_SetString(PyExc_ValueError, "Noncanonical residue or element index"); break;
    case OT_BAD_FIELD: PyErr_SetString(PyExc_ValueError, "Invalid modulus, prime or irreducible polynomial"); break;
    case OT_BAD_TABLE: PyErr_SetString(PyExc_ValueError, "Invalid algebra table or identity"); break;
    default: PyErr_Format(PyExc_RuntimeError, "Native kernel returned status %d", code);
    }
}

static int compatible(Kernel *k, PyArrayObject *a) {
    PyArray_Descr *actual = PyArray_DESCR(a);
    if (actual == k->dtype) return 1;
    if (!PyArray_ISNOTSWAPPED(a) || !PyArray_EquivTypes(actual, k->dtype) ||
        PyDataType_ALIGNMENT(actual) != PyDataType_ALIGNMENT(k->dtype)) return 0;
    /* NumPy type equality normally ignores metadata, including the modulus. */
    PyObject *left = PyDataType_METADATA(actual), *right = PyDataType_METADATA(k->dtype);
    if (left == right) return 1;
    return left && right && PyObject_RichCompareBool(left, right, Py_EQ) == 1;
}

static PyArrayObject *array_arg(PyObject *obj, Kernel *k, size_t width, PyArrayObject *first) {
    /* Subclasses such as masked arrays carry semantics that the kernel ignores. */
    if (PyArray_Check(obj) && !PyArray_CheckExact(obj)) {
        PyErr_Format(PyExc_TypeError, "Expected a numpy.ndarray, not the subclass %.200s. Kernels "
                     "ignore masks and other subclass semantics", Py_TYPE(obj)->tp_name);
        return NULL;
    }
    if (!PyArray_CheckExact(obj) || !compatible(k, (PyArrayObject *)obj)) {
        PyErr_SetString(PyExc_TypeError, "Expected a NumPy array of the bound native dtype");
        return NULL;
    }
    PyArrayObject *a = (PyArrayObject *)obj;
    int n = PyArray_NDIM(a);
    if (!PyArray_ISCARRAY_RO(a)) {
        PyErr_SetString(PyExc_ValueError, "Expected aligned C-contiguous coefficients");
        return NULL;
    }
    if (!k->elementwise && (!n || PyArray_DIM(a, n-1) != (npy_intp)width)) {
        PyErr_Format(PyExc_ValueError, "Expected %zu coefficients on the last axis", width);
        return NULL;
    }
    int batch_dims = k->elementwise ? n : n-1;
    if (first && (n != PyArray_NDIM(first) || (batch_dims &&
        memcmp(PyArray_DIMS(a), PyArray_DIMS(first), batch_dims*sizeof(npy_intp))))) {
        PyErr_SetString(PyExc_ValueError, "Batch shapes must agree");
        return NULL;
    }
    return a;
}

static int overlaps(PyArrayObject *x, PyArrayObject *y) {
    uintptr_t a = (uintptr_t)PyArray_DATA(x), b = (uintptr_t)PyArray_DATA(y);
    size_t nx = PyArray_NBYTES(x), ny = PyArray_NBYTES(y);
    return nx && ny && (a <= b ? b-a < nx : a-b < ny);
}

static inline int run_rows(Kernel *k, const void *const *inputs, void *dest, size_t count) {
    if (k->ops) return k->ops->evaluate(k->context, inputs, dest, count);
    return k->rows(inputs, dest, count, k->backend);
}

static PyObject *evaluate(Kernel *k, PyObject *args, PyObject *kw) {
    const ot_implementation_info *info = k->info;
    PyObject *out = kw ? PyDict_GetItemString(kw, "out") : NULL;
    if (PyTuple_GET_SIZE(args) != (Py_ssize_t)info->arity ||
        (kw && PyDict_Size(kw) != (out != NULL))) {
        PyErr_Format(PyExc_TypeError, "Expected %zu positional arrays and optional out=", info->arity);
        return NULL;
    }
    const void *inputs[OT_MAX_ARITY];
    PyArrayObject *first = NULL, *result;
    for (size_t i = 0; i < info->arity; ++i) {
        PyArrayObject *a = array_arg(PyTuple_GET_ITEM(args, i), k,
                                     info->input_dimensions[i], first);
        if (!a) return NULL;
        if (!i) first = a;
        inputs[i] = PyArray_DATA(a);
    }
    if (out && out != Py_None) {
        result = array_arg(out, k, info->output_dimension, first);
        if (!result) return NULL;
        if (!PyArray_ISWRITEABLE(result)) {
            PyErr_SetString(PyExc_ValueError, "out must be writable");
            return NULL;
        }
        for (size_t i = 0; i < info->arity; ++i) {
            if (overlaps(result, (PyArrayObject *)PyTuple_GET_ITEM(args, i))) {
                PyErr_SetString(PyExc_ValueError, "out must be disjoint from the inputs");
                return NULL;
            }
        }
        Py_INCREF(result);
    } else {
        int n = PyArray_NDIM(first);
        npy_intp shape[NPY_MAXDIMS];
        if (n) memcpy(shape, PyArray_DIMS(first), n*sizeof(*shape));
        if (!k->elementwise) shape[n-1] = (npy_intp)info->output_dimension;
        Py_INCREF(k->dtype);
        result = (PyArrayObject *)PyArray_SimpleNewFromDescr(n, shape, k->dtype);
        if (!result) return NULL;
    }
    size_t count = PyArray_SIZE(first) / info->input_dimensions[0];
    void *dest = PyArray_DATA(result);
    int status;
    if (count >= 256) {
        Py_BEGIN_ALLOW_THREADS
        status = run_rows(k, inputs, dest, count);
        Py_END_ALLOW_THREADS
    } else {
        status = run_rows(k, inputs, dest, count);
    }
    if (status != OT_OK) {
        Py_DECREF(result);
        domain_error(status);
        return NULL;
    }
    return (PyObject *)result;
}

/* Every binding runs one fixed kernel, whatever the batch size. */
static PyObject *kernel_for(Kernel *k, PyObject *batch) {
    PyLong_AsSize_t(batch);
    if (PyErr_Occurred()) return NULL;
    return PyUnicode_FromString(k->kernel);
}

static PyObject *repr(Kernel *k) {
    return PyUnicode_FromFormat("<opentanuki.Kernel %s %s (%s) %S>", k->map, k->kernel,
                                k->backend_name, (PyObject *)k->dtype);
}

static PyObject *get_dtype(Kernel *k, void *unused) {
    return Py_NewRef(k->dtype);
}

static PyMemberDef members[] = {
    {"implementation", T_STRING, offsetof(Kernel, implementation), READONLY, NULL},
    {"kernel", T_STRING, offsetof(Kernel, kernel), READONLY, "ID of the kernel that every call runs."},
    {"backend", T_STRING, offsetof(Kernel, backend_name), READONLY, NULL},
    {"reason", T_OBJECT_EX, offsetof(Kernel, reason), READONLY, "Why this kernel was chosen."},
    {"circuit", T_STRING, offsetof(Kernel, circuit), READONLY, NULL},
    {"map", T_STRING, offsetof(Kernel, map), READONLY, NULL},
    {"algorithm", T_OBJECT_EX, offsetof(Kernel, algorithm), READONLY, NULL},
    {"artifact", T_OBJECT_EX, offsetof(Kernel, artifact), READONLY, NULL},
    {"selection", T_OBJECT_EX, offsetof(Kernel, selection), READONLY, NULL},
    {"update", T_OBJECT_EX, offsetof(Kernel, update), READONLY, NULL},
    {NULL}
};
static PyGetSetDef properties[] = {
    {"dtype", (getter)get_dtype, NULL, NULL, NULL}, {NULL}
};
static PyMethodDef methods[] = {
    {"kernel_for", (PyCFunction)kernel_for, METH_O, "Return the kernel ID for a row count (always kernel)."},
    {NULL}
};
static PyTypeObject KernelType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "opentanuki.Kernel",
    .tp_basicsize = sizeof(Kernel),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .tp_call = (ternaryfunc)evaluate,
    .tp_repr = (reprfunc)repr,
    .tp_dealloc = (destructor)release,
    .tp_methods = methods, .tp_members = members, .tp_getset = properties
};

static int matching(const char *a, const char *b) {
    return a && b && !strcmp(a, b);
}

/* Legacy real exports carry typed function symbols, but the generic row
   entry handles all arities. Coefficient exports name immutable descriptors
   whose context and dtype are fixed at bind time. A binding names one
   backend explicitly. Native auto dispatch could substitute another kernel,
   so it is refused. */
static PyObject *bind_library(PyObject *module, PyObject *args) {
    PyObject *file, *dims, *ids, *selection, *reason;
    const char *map, *id, *algorithm, *circuit, *symbol, *sha, *update;
    Py_ssize_t width;
    int bytes, backend, fma;
    PyArray_Descr *dtype = NULL;
    const char *kind = NULL, *params = NULL;
    Py_ssize_t len = 0;
    if (!PyArg_ParseTuple(args, "OssssO!niiO!sssOUp|O!sy#", &file, &map, &id, &algorithm, &circuit,
                          &PyTuple_Type, &dims, &width, &bytes, &backend, &PyTuple_Type, &ids,
                          &symbol, &sha, &update, &selection, &reason, &fma, &PyArrayDescr_Type,
                          &dtype, &kind, &params, &len)) return NULL;
    if (dtype && (!kind || !params || PyDataType_REFCHK(dtype) || !PyDataType_ISLEGACY(dtype) ||
                  PyDataType_ELSIZE(dtype) != bytes || PyDataType_ALIGNMENT(dtype) < 4 ||
                  backend != OT_SCALAR || strncmp(symbol, "ot_coeff_v1_", 12)))
        return PyErr_Format(PyExc_TypeError, "Invalid coefficient binding");
    if (width <= 0 || (!dtype && bytes != 4 && bytes != 8) || backend < OT_SCALAR || backend > OT_NEON ||
        PyTuple_GET_SIZE(ids) != OT_NEON + 1)
        return PyErr_Format(PyExc_ValueError, "Invalid binding parameters");

    int fd = PyObject_AsFileDescriptor(file);
    if (fd < 0) return NULL;
    Kernel *k = (Kernel *)KernelType.tp_alloc(&KernelType, 0);
    if (!k) return NULL;
    /* Retain a unique loader pathname for the lifetime of the verified file. */
    k->fd = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    if (k->fd < 0) {
        PyErr_SetFromErrno(PyExc_OSError);
        goto fail;
    }
    char path[64];
    snprintf(path, sizeof path, "/proc/self/fd/%d", k->fd);
    k->handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!k->handle) {
        PyErr_SetString(PyExc_OSError, dlerror());
        goto fail;
    }
    int (*abi)(void) = dlsym(k->handle, "ot_abi_version");
    if (!abi || abi() != OT_ABI_VERSION) goto mismatch;
    if (dtype) {
        const ot_coeff_v1 *ops = dlsym(k->handle, symbol);
        if (!ops || ops->magic != OT_COEFF_MAGIC || !matching(ops->dtype, kind) ||
            !matching(ops->algorithm, algorithm) || !ops->create || !ops->destroy || !ops->evaluate ||
            !matching(ops->info.id, id)) goto mismatch;
        if ((!strcmp(kind, "int64") || !strcmp(kind, "complex128") || !strcmp(kind, "rational64"))
            && PyDataType_ALIGNMENT(dtype) < 8) goto mismatch;
        k->ops = ops;
        k->info = &ops->info;
        size_t itemsize = 0;
        int status;
        Py_BEGIN_ALLOW_THREADS
        status = ops->create((const unsigned char *)params, (size_t)len, &k->context, &itemsize);
        Py_END_ALLOW_THREADS
        if (status != OT_OK) { domain_error(status); goto fail; }
        if (itemsize != (size_t)bytes) goto mismatch;
        k->dtype = (PyArray_Descr *)Py_NewRef(dtype);
        k->elementwise = !strcmp(kind, "group32") || !strcmp(kind, "loop32");
    } else {
        size_t (*count)(void) = dlsym(k->handle, "ot_implementation_count");
        const ot_implementation_info *(*at)(size_t) = dlsym(k->handle, "ot_implementation_at");
        int (*available)(size_t, int) = dlsym(k->handle, "ot_implementation_available");
        if (!count || !at || !available || !dlsym(k->handle, symbol)) goto mismatch;
        size_t total = count();
        for (size_t i = 0; i < total; ++i) {
            const ot_implementation_info *row = at(i);
            if (row && matching(row->id, id)) {
                k->index = i;
                k->info = row;
                break;
            }
        }
        if (!k->info) goto mismatch;
        if (!available(k->index, backend)) {
            PyErr_SetString(PyExc_RuntimeError, "Backend unavailable on this CPU");
            goto fail;
        }
        k->type = bytes == 4 ? NPY_FLOAT : NPY_DOUBLE;
        k->dtype = PyArray_DescrFromType(k->type);
        if (!k->dtype) goto fail;
        k->rows = bytes == 4 ? k->info->f32 : k->info->f64;
        if (!k->rows) goto mismatch;
    }
    const ot_implementation_info *info = k->info;
    if (!info || !matching(info->map, map) || !matching(info->circuit, circuit) ||
        info->arity < 1 || info->arity > OT_MAX_ARITY || !info->input_dimensions ||
        info->arity != (size_t)PyTuple_GET_SIZE(dims) || info->output_dimension != (size_t)width)
        goto mismatch;
    for (size_t i = 0; i < info->arity; ++i) {
        Py_ssize_t w = PyLong_AsSsize_t(PyTuple_GET_ITEM(dims, i));
        if (w <= 0 || (size_t)w != info->input_dimensions[i]) goto mismatch;
    }
    PyObject *expected = PyTuple_GET_ITEM(ids, backend);
    if (!PyUnicode_Check(expected) || !matching(info->kernels[backend], PyUnicode_AsUTF8(expected)))
        goto mismatch;
    /* Fused multiply-add changes rounding, so it must match the catalogue. */
    if (!info->fused_multiply_add[backend] != !fma) {
        PyErr_SetString(PyExc_ValueError, "Native fused multiply-add flag differs from the catalogue");
        goto fail;
    }
    k->backend = backend;
    k->kernel = info->kernels[backend];
    k->backend_name = backend_names[backend];
    k->implementation = info->id;
    k->circuit = info->circuit;
    k->map = info->map;
    k->algorithm = PyUnicode_FromString(algorithm);
    k->artifact = PyUnicode_FromString(sha);
    k->update = PyUnicode_FromString(update);
    k->selection = Py_NewRef(selection);
    k->reason = Py_NewRef(reason);
    if (!k->algorithm || !k->artifact || !k->update) goto fail;
    return (PyObject *)k;
mismatch:
    PyErr_SetString(PyExc_ValueError, "Native registry does not match the requested export");
fail:
    Py_DECREF(k);
    return NULL;
}

static PyMethodDef functions[] = {
    {"bind", bind_library, METH_VARARGS, "Bind a verified native library."}, {NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, .m_name = "_core", .m_size = -1, .m_methods = functions
};
PyMODINIT_FUNC PyInit__core(void) {
    import_array();
    if (PyType_Ready(&KernelType) < 0) return NULL;
    PyObject *m = PyModule_Create(&module);
    if (m && PyModule_AddObjectRef(m, "Kernel", (PyObject *)&KernelType) < 0) Py_CLEAR(m);
    return m;
}
