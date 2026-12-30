"""Build the client extension. Implementations are fetched at runtime.

Native libraries are published for Linux with glibc only, so the client
builds only there. Wheels need a manylinux (glibc) platform tag.
"""
import platform
import sys

import numpy
from setuptools import Extension, setup

if not sys.platform.startswith("linux") or platform.libc_ver()[0] != "glibc":
    sys.exit("opentanuki supports Linux with glibc only. Its signed kernels are built for that platform.")

setup(ext_modules=[Extension(
    "opentanuki._core",
    sources=["python/src/opentanuki/_core.c"],
    include_dirs=[numpy.get_include(), "include"],
    libraries=["dl"],
    extra_compile_args=["-std=c17", "-O3", "-Wall", "-fno-fast-math", "-ffp-contract=off"],
)])
