from os import environ

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup


modules = [
    "persistable.auxiliary",
    "persistable.persistence_diagram_h0",
    "persistable.signed_betti_numbers",
    "persistable.subsampling",
    "persistable.borrowed.dense_mst",
    "persistable.borrowed.dist_metrics",
    "persistable.borrowed.prim_mst",
    "persistable.borrowed._hdbscan_boruvka",
]
trace = environ.get("PERSISTABLE_CYTHON_TRACE") == "1"

setup(
    ext_modules=cythonize(
        [
            Extension(
                module,
                [module.replace(".", "/") + ".pyx"],
                include_dirs=[numpy.get_include()],
                define_macros=[("CYTHON_TRACE_NOGIL", "1")] if trace else [],
            )
            for module in modules
        ],
        compiler_directives={"language_level": 3, "linetrace": trace},
        force=trace,
    ),
)
