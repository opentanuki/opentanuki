"""Build the client extension. Implementations are fetched at runtime."""
import sys
import numpy
from setuptools import Extension, setup

setup(ext_modules=[Extension(
    "opentanuki._core",
    sources=["python/src/opentanuki/_core.c"],
    include_dirs=[numpy.get_include(), "include"],
    libraries=["dl"] if sys.platform.startswith("linux") else [],
    extra_compile_args=["-std=c17", "-O3", "-Wall", "-fno-fast-math", "-ffp-contract=off"],
)])
