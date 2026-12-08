"""
enhance_cuda.py

ctypes binding to the GPU Coder-generated CUDA library for enhance_bmode
(MATLAB Codes/enhance_bmode.m: uint8 quantisation followed by
imbilatfilt(I, 0.1, 2), the bilateral filter selected in
Phase3_Enhancement.m). Both Holoscan pipelines use this module; Pipeline 2
(HoloscanPlaneWave/) loads the same library as Pipeline 1.

Calls enhance_bmode_c, a plain-C wrapper (enhance_bmode_c_wrapper.cpp)
around the generated function, whose signature in enhance_bmode.h is:

    void enhance_bmode(const double cpu_bmode_data[], const int bmode_size[2],
                       float cpu_out_data[], int out_size[2]);

The filter runs in single precision (see enhance_bmode.m for why); the
output is returned to Python as float64. Both dimensions were declared variable-size in enhance_run_codegen.m with
upper bounds 3000 x 510. Arrays are passed in column-major (MATLAB) order.

The library at ENHANCE_CUDA_LIB_PATH (or Holoscan/enhance_bmode.so) must be
a Linux shared object built in WSL2 from the generated source plus the
wrapper (README Setup). If it is missing, callers fall back to the cupy
kernel or numpy in enhancement_op.py.
"""
import ctypes
import os
import numpy as np

MAX_ROWS, MAX_COLS = 3000, 510

_LIB_PATH = os.environ.get(
    "ENHANCE_CUDA_LIB_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "enhance_bmode.so")
)

_lib = None
if os.path.isfile(_LIB_PATH):
    _lib = ctypes.CDLL(_LIB_PATH)
    _lib.enhance_bmode_c.argtypes = [
        ctypes.POINTER(ctypes.c_double),  # cpu_bmode_data (flat, column-major)
        ctypes.POINTER(ctypes.c_int),     # bmode_size[2] = {rows, cols}
        ctypes.POINTER(ctypes.c_float),   # cpu_out_data (single, output, preallocated)
        ctypes.POINTER(ctypes.c_int),     # out_size[2] (output, filled by the function)
    ]
    _lib.enhance_bmode_c.restype = None


def cuda_available():
    return _lib is not None


def lib_path():
    return _LIB_PATH


def enhance_bmode_cuda(bmode: np.ndarray) -> np.ndarray:
    """B-mode in [0, 1] -> bilateral-filtered image in [0, 1], computed in
    single precision by the GPU Coder-generated library, returned as float64."""
    if _lib is None:
        raise RuntimeError("enhance_bmode CUDA library not loaded")
    rows, cols = bmode.shape
    if rows > MAX_ROWS or cols > MAX_COLS:
        raise ValueError(f"enhance_bmode was generated for at most "
                         f"{MAX_ROWS} x {MAX_COLS}, got {rows} x {cols}")

    a = np.asfortranarray(bmode, dtype=np.float64)
    in_size = (ctypes.c_int * 2)(rows, cols)
    out_size = (ctypes.c_int * 2)(0, 0)
    out = np.empty((rows, cols), dtype=np.float32, order='F')

    _lib.enhance_bmode_c(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), in_size,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out_size)

    return np.ascontiguousarray(out[:out_size[0], :out_size[1]], dtype=np.float64)
