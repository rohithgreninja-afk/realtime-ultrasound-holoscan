"""
enhancement_op.py (Plane Wave pipeline)

Unlike the OASBUD pipeline's EnhancementOp, this one is not preparing a
224x224 RGB tile for a classifier -- there is no classifier here, since
this dataset carries no diagnostic labels (see README Dataset Strategy).
This operator's job is turning the raw beamformed sum into a viewable
B-mode image: envelope detection, log compression, and the bilateral
speckle filter selected in Phase3_Enhancement.m (DegreeOfSmoothing 0.1,
SpatialSigma 2, same implementation as Holoscan/enhancement_op.py).

The filter uses the same GPU Coder library as Pipeline 1
(enhance_bmode.so, generated from MATLAB Codes/enhance_bmode.m and loaded
through Holoscan/enhance_cuda.py; ENHANCE_CUDA_LIB_PATH overrides the
location). The library was generated with variable-size inputs up to
3000 x 510, which covers this pipeline's 400 x 300 image. cupy and numpy
remain as fallbacks; the active backend is printed at import.
"""
import os
import sys
import numpy as np
import holoscan
from scipy.signal import hilbert

# Reuse Pipeline 1's binding (appended, so this folder's own operator
# modules keep precedence over the same-named ones in Holoscan/).
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Holoscan'))
from enhance_cuda import (cuda_available as _gpucoder_available,
                          enhance_bmode_cuda, lib_path as _gpucoder_lib_path)

try:
    import cupy as cp
    _bilateral_kernel = cp.RawKernel(r'''
    extern "C" __global__
    void bilateral(const float* a, float* out, int h, int w, int r,
                   float inv2ss, float inv2dos) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= w || y >= h) return;
        float c = a[y * w + x], num = 0.0f, den = 0.0f;
        for (int dy = -r; dy <= r; dy++) {
            int yy = min(max(y + dy, 0), h - 1);
            for (int dx = -r; dx <= r; dx++) {
                int xx = min(max(x + dx, 0), w - 1);
                float q = a[yy * w + xx], d = q - c;
                float wgt = __expf(-(dy * dy + dx * dx) * inv2ss - d * d * inv2dos);
                num += wgt * q;
                den += wgt;
            }
        }
        out[y * w + x] = num / den;
    }''', 'bilateral')
except ImportError:
    cp = None

# Backend order: GPU Coder-generated CUDA (MATLAB Codes/enhance_bmode.m,
# loaded through enhance_cuda.py), then the cupy kernel, then numpy.
if _gpucoder_available():
    BACKEND = 'CUDA (GPU Coder)'
elif cp is not None:
    BACKEND = 'cupy (fallback)'
else:
    BACKEND = 'numpy (fallback)'
print(f"EnhancementOp backend: {BACKEND}"
      + (f" [{_gpucoder_lib_path()}]" if _gpucoder_available() else
         f" (enhance_bmode.so not found at {_gpucoder_lib_path()})"))


def bilateral_filter(img, degree_of_smoothing=0.1, spatial_sigma=2.0):
    """imbilatfilt equivalent for a 2-D float image in [0, 1].

    The GPU Coder library implements imbilatfilt(I, 0.1, 2) on the
    uint8-quantised input, so it is used only for the default parameters;
    callers in this pipeline always pass a uint8 image divided by 255."""
    if _gpucoder_available() and degree_of_smoothing == 0.1 and spatial_sigma == 2.0:
        return enhance_bmode_cuda(np.asarray(img, dtype=np.float64))
    r = int(np.ceil(2 * spatial_sigma))
    inv2ss, inv2dos = 1.0 / (2 * spatial_sigma ** 2), 1.0 / (2 * degree_of_smoothing)
    if cp is not None:
        a = cp.ascontiguousarray(cp.asarray(img, dtype=cp.float32))
        out = cp.empty_like(a)
        h, w = a.shape
        _bilateral_kernel(((w + 15) // 16, (h + 15) // 16), (16, 16),
                          (a, out, np.int32(h), np.int32(w), np.int32(r),
                           np.float32(inv2ss), np.float32(inv2dos)))
        return out.get().astype(np.float64)
    a = np.asarray(img, dtype=np.float64)
    p = np.pad(a, r, mode='edge')
    num = np.zeros_like(a)
    den = np.zeros_like(a)
    h, w = a.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            q = p[r + dy:r + dy + h, r + dx:r + dx + w]
            wgt = np.exp(-(dy * dy + dx * dx) * inv2ss - (q - a) ** 2 * inv2dos)
            num += wgt * q
            den += wgt
    return num / den


DYNAMIC_RANGE_DB = 60


def prepare_bmode(bmode):
    """Beamformed sum -> envelope, 60 dB log compression, uint8, bilateral filter."""
    envelope = np.abs(hilbert(bmode, axis=0))
    env_norm = envelope / (envelope.max() + 1e-12)
    db = np.clip(20 * np.log10(env_norm + 1e-6), -DYNAMIC_RANGE_DB, 0)
    img_uint8 = ((db + DYNAMIC_RANGE_DB) / DYNAMIC_RANGE_DB * 255).astype(np.uint8)
    img_filt = bilateral_filter(img_uint8 / 255.0)
    return np.clip(np.rint(img_filt * 255.0), 0, 255).astype(np.uint8)


class EnhancementOp(holoscan.core.Operator):

    def setup(self, spec):
        spec.input("bmode")
        spec.input("meta")
        spec.output("enhanced")
        spec.output("meta")

    def compute(self, op_input, op_output, context):
        bmode = op_input.receive("bmode")
        meta = op_input.receive("meta")
        enhanced = prepare_bmode(bmode)
        op_output.emit(enhanced, "enhanced")
        op_output.emit(meta, "meta")

