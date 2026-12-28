#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <structmember.h>
#include <numpy/arrayobject.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <unistd.h>
#include "opentanuki/kernel.h"

typedef struct {
    PyObject_HEAD
    int fd;
    void *handle;
    const ot_implementation_info *info;
    size_t index;
    int backend, type;
    ot_rows rows;
    int (*select)(size_t, size_t, size_t);
    PyObject *algorithm, *artifact, *update, *selection;
    const char *implementation, *circuit, *map;
} Kernel;

static void release(Kernel *k) {
    if (k->handle) dlclose(k->handle);
    if (k->fd >= 0) close(k->fd);
    Py_XDECREF(k->algorithm);
    Py_XDECREF(k->artifact);
    Py_XDECREF(k->update);
    Py_XDECREF(k->selection);
    Py_TYPE(k)->tp_free((PyObject *)k);
}

static PyArrayObject *array_arg(PyObject *obj, int type, size_t width, PyArrayObject *first) {
    if (!PyArray_Check(obj) || PyArray_TYPE((PyArrayObject *)obj) != type ||
        !PyArray_ISNOTSWAPPED((PyArrayObject *)obj)) {
        PyErr_SetString(PyExc_TypeError, "Expected a NumPy array of the bound native dtype");
        return NULL;
    }
    PyArrayObject *a = (PyArrayObject *)obj;
    int n = PyArray_NDIM(a);
    if (!PyArray_ISCARRAY_RO(a)) {
        PyErr_SetString(PyExc_ValueError, "Expected aligned C-contiguous coefficients");
        return NULL;
    }
    if (!n || PyArray_DIM(a, n-1) != (npy_intp)width) {
        PyErr_Format(PyExc_ValueError, "Expected %zu coefficients on the last axis", width);
        return NULL;
    }
    if (first && (n != PyArray_NDIM(first) ||
        memcmp(PyArray_DIMS(a), PyArray_DIMS(first), (n-1)*sizeof(npy_intp)))) {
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
        PyArrayObject *a = array_arg(PyTuple_GET_ITEM(args, i), k->type,
                                     info->input_dimensions[i], first);
        if (!a) return NULL;
        if (!i) first = a;
        inputs[i] = PyArray_DATA(a);
    }
    if (out && out != Py_None) {
        result = array_arg(out, k->type, info->output_dimension, first);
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
        memcpy(shape, PyArray_DIMS(first), n*sizeof(*shape));
        shape[n-1] = (npy_intp)info->output_dimension;
        result = (PyArrayObject *)PyArray_SimpleNew(n, shape, k->type);
        if (!result) return NULL;
    }
    size_t count = PyArray_SIZE(first) / info->input_dimensions[0];
    void *dest = PyArray_DATA(result);
    int status;
    if (count >= 256) {
        Py_BEGIN_ALLOW_THREADS
        status = k->rows(inputs, dest, count, k->backend);
        Py_END_ALLOW_THREADS
    } else {
        status = k->rows(inputs, dest, count, k->backend);
    }
    if (status != OT_OK) {
        Py_DECREF(result);
        return PyErr_Format(PyExc_RuntimeError, "Native kernel returned status %d", status);
    }
    return (PyObject *)result;
}

static PyObject *kernel_for(Kernel *k, PyObject *batch) {
    size_t count = PyLong_AsSize_t(batch);
    if (PyErr_Occurred()) return NULL;
    int b = k->backend;
    if (b == OT_AUTO) b = k->select(k->index, count, k->type == NPY_FLOAT ? 4 : 8);
    if (b < OT_SCALAR || b > OT_NEON || !k->info->kernels[b])
        return PyErr_Format(PyExc_RuntimeError, "No eligible native kernel");
    return PyUnicode_FromString(k->info->kernels[b]);
}

static PyObject *get_dtype(Kernel *k, void *unused) {
    return (PyObject *)PyArray_DescrFromType(k->type);
}

static PyMemberDef members[] = {
    {"implementation", T_STRING, offsetof(Kernel, implementation), READONLY, NULL},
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
    {"kernel_for", (PyCFunction)kernel_for, METH_O, "Return the kernel ID for a row count."},
    {NULL}
};
static PyTypeObject KernelType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "opentanuki.Kernel",
    .tp_basicsize = sizeof(Kernel),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .tp_call = (ternaryfunc)evaluate,
    .tp_dealloc = (destructor)release,
    .tp_methods = methods, .tp_members = members, .tp_getset = properties
};

static int matching(const char *a, const char *b) {
    return a && b && !strcmp(a, b);
}

/* The generic ABI row pointer handles all arities. The named, typed symbol
   in the signed export has a different signature and must never be cast. */
static PyObject *bind_library(PyObject *module, PyObject *args) {
    PyObject *file, *dims, *ids, *selection;
    const char *map, *id, *algorithm, *circuit, *symbol, *sha, *update;
    Py_ssize_t width;
    int bytes, backend;
    if (!PyArg_ParseTuple(args, "OssssO!niiO!sssO", &file, &map, &id, &algorithm, &circuit,
                          &PyTuple_Type, &dims, &width, &bytes, &backend, &PyTuple_Type, &ids,
                          &symbol, &sha, &update, &selection)) return NULL;
    if (width <= 0 || (bytes != 4 && bytes != 8) || backend < 0 || backend > OT_NEON ||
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
    size_t (*count)(void) = dlsym(k->handle, "ot_implementation_count");
    const ot_implementation_info *(*at)(size_t) = dlsym(k->handle, "ot_implementation_at");
    int (*available)(size_t, int) = dlsym(k->handle, "ot_implementation_available");
    k->select = dlsym(k->handle, "ot_implementation_select");
    if (!abi || abi() != OT_ABI_VERSION || !count || !at || !available || !k->select ||
        !dlsym(k->handle, symbol)) goto mismatch;
    size_t total = count();
    for (size_t i = 0; i < total; ++i) {
        const ot_implementation_info *row = at(i);
        if (row && matching(row->id, id)) {
            k->index = i;
            k->info = row;
            break;
        }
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
    for (int b = OT_SCALAR; b <= OT_NEON; ++b) {
        if (backend && backend != b) continue;
        PyObject *expected = PyTuple_GET_ITEM(ids, b);
        if (!backend && b != OT_SCALAR && !info->kernels[b] && expected == Py_None) continue;
        if (!PyUnicode_Check(expected) || !matching(info->kernels[b], PyUnicode_AsUTF8(expected)))
            goto mismatch;
    }
    if (!available(k->index, backend)) {
        PyErr_SetString(PyExc_RuntimeError, "Backend unavailable on this CPU");
        goto fail;
    }
    k->type = bytes == 4 ? NPY_FLOAT : NPY_DOUBLE;
    k->rows = bytes == 4 ? info->f32 : info->f64;
    if (!k->rows) goto mismatch;
    k->backend = backend;
    k->implementation = info->id;
    k->circuit = info->circuit;
    k->map = info->map;
    k->algorithm = PyUnicode_FromString(algorithm);
    k->artifact = PyUnicode_FromString(sha);
    k->update = PyUnicode_FromString(update);
    k->selection = Py_NewRef(selection);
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
