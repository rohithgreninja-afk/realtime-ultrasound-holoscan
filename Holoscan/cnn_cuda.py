"""
cnn_cuda.py

ctypes binding to the GPU Coder-generated CUDA library for cnn_predict
(MATLAB Codes/cnn_predict.m: the trained MobileNetV2, generated with
TargetLibrary 'none', so plain CUDA kernels with no cuDNN or TensorRT).

Calls cnn_predict_c, a plain-C wrapper (cnn_predict_c_wrapper.cpp) around the
generated function, whose signature in cnn_predict.h is:

    void cnn_predict(const float cpu_img[150528], float cpu_scores[3]);

The input is the 224 x 224 x 3 tile from EnhancementOp as single, values 0 to
255, in column-major (MATLAB) order; the network's input layer applies the
normalisation. The output is the softmax scores in class order benign,
malignant, normal, the same as the ONNX model's.

The generated code reads the network weights at run time from the
largeDnnConstants_*.bin files GPU Coder writes next to the source. They must be
in the folder given by CNN_CUDA_DATA_PATH (default: the folder that holds the
library), which is passed to the generated code as CODER_DATA_PATH.

Library: CNN_CUDA_LIB_PATH, or cnn_predict.so in this folder.
"""
import ctypes
import os
import numpy as np

_LIB_PATH = os.environ.get(
    "CNN_CUDA_LIB_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "cnn_predict.so")
)
_DATA_PATH = os.environ.get("CNN_CUDA_DATA_PATH", os.path.dirname(os.path.abspath(_LIB_PATH)))

_lib = None
if os.path.isfile(_LIB_PATH):
    os.environ["CODER_DATA_PATH"] = _DATA_PATH
    _lib = ctypes.CDLL(_LIB_PATH)
    _lib.cnn_predict_c.argtypes = [
        ctypes.POINTER(ctypes.c_float),   # cpu_img[150528], column-major 224 x 224 x 3
        ctypes.POINTER(ctypes.c_float),   # cpu_scores[3], output
    ]
    _lib.cnn_predict_c.restype = None


def cuda_available():
    return _lib is not None


def lib_path():
    return _LIB_PATH


def cnn_predict_cuda(tile: np.ndarray) -> np.ndarray:
    """224 x 224 x 3 tile (uint8 or float, 0 to 255) -> softmax scores
    [benign, malignant, normal] as float32, from the GPU Coder library."""
    if _lib is None:
        raise RuntimeError("cnn_predict CUDA library not loaded")
    if tile.shape != (224, 224, 3):
        raise ValueError(f"expected a 224 x 224 x 3 tile, got {tile.shape}")
    img = np.asfortranarray(tile, dtype=np.float32)
    scores = np.zeros(3, dtype=np.float32)
    _lib.cnn_predict_c(img.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                       scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return scores
