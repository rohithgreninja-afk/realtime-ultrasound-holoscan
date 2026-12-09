"""
cnn_cuda_verify.py

Standalone correctness check for the GPU Coder CNN library: compares
cnn_predict_cuda() (cnn_predict.so, generated from MATLAB Codes/cnn_predict.m)
with the deployed ONNX model on the same tiles. ONNX Runtime and MATLAB were
already shown to agree on the bundled tiles (results/logs/onnx_parity.txt).

The tiles are built exactly as Pipeline 1 builds them: A-line reconstruction
of every record in OASBUD_PATH (or the bundled 10-patient sample), then
EnhancementOp's prepare_tile. Reports the largest score difference, the
number of records whose 3-class and pipeline (benign/malignant) decisions
differ, and the mean time per call of each backend.

Pass criterion: no decision changes and a largest score difference below
5e-3. Both backends compute in float32 with different operation order; the
committed ONNX Runtime vs MATLAB comparison differs by up to 2.7e-3 on the
same tiles (results/logs/onnx_parity.txt).
"""
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import scipy.io as sio
import onnxruntime as ort
from scipy.signal import hilbert
from cnn_cuda import cnn_predict_cuda, cuda_available, lib_path
from enhancement_op import prepare_tile
from inference_op import binary_prediction, InferenceOp

SAMPLE = os.environ.get("OASBUD_PATH", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "data", "sample", "OASBUD_sample.mat"))


def aline(rf):
    env = np.abs(hilbert(rf.astype(np.float64), axis=0))
    return np.power(env / (env.max() + 1e-12), 0.3)


def main():
    if not cuda_available():
        sys.exit(f"cnn_predict CUDA library not loaded from {lib_path()}. Set CNN_CUDA_LIB_PATH.")
    print(f"Library: {lib_path()}")
    print(f"ONNX   : {InferenceOp.ONNX_PATH}")
    sess = ort.InferenceSession(InferenceOp.ONNX_PATH, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    data = sio.loadmat(SAMPLE, squeeze_me=True, struct_as_record=False)["data"]
    tiles = [(str(d.id), prepare_tile(aline(d.rf1))) for d in data]

    max_diff, n3, n2, t_cuda, t_onnx = 0.0, 0, 0, [], []
    for pid, tile in tiles:
        batch = np.expand_dims(np.transpose(tile.astype(np.float32), (2, 0, 1)), 0)
        p_onnx = sess.run(None, {name: batch})[0][0]
        p_cuda = cnn_predict_cuda(tile)
        d = float(np.abs(p_onnx - p_cuda).max())
        max_diff = max(max_diff, d)
        n3 += int(np.argmax(p_onnx) != np.argmax(p_cuda))
        n2 += int(binary_prediction(p_onnx) != binary_prediction(p_cuda))
        print(f"{pid:8s} ONNX {np.round(p_onnx, 4)}  GPU Coder {np.round(p_cuda, 4)}  max diff {d:.2e}")

    for _ in range(3):
        cnn_predict_cuda(tiles[0][1])
    for _, tile in tiles * 5:
        batch = np.expand_dims(np.transpose(tile.astype(np.float32), (2, 0, 1)), 0)
        t0 = time.perf_counter(); sess.run(None, {name: batch}); t_onnx.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); cnn_predict_cuda(tile); t_cuda.append(time.perf_counter() - t0)

    print(f"\nLargest score difference across {len(tiles)} tiles: {max_diff:.2e}")
    print(f"3-class decisions that differ: {n3} of {len(tiles)}; pipeline (benign/malignant) decisions that differ: {n2} of {len(tiles)}")
    print(f"Mean time per call: GPU Coder {1e3 * np.mean(t_cuda):.2f} ms, ONNX Runtime ({sess.get_providers()[0]}) {1e3 * np.mean(t_onnx):.2f} ms")
    if n2 == 0 and max_diff < 5e-3:
        print("PASS: GPU Coder CNN matches the ONNX model.")
    else:
        print("CHECK: GPU Coder CNN differs from the ONNX model beyond 5e-3 or changes a decision.")


if __name__ == "__main__":
    main()
