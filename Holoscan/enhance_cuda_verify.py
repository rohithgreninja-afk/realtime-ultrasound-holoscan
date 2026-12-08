"""
enhance_cuda_verify.py

Standalone correctness check for the GPU Coder enhancement library: compares
enhance_bmode_cuda() (enhance_bmode.so, generated from
MATLAB Codes/enhance_bmode.m) against MATLAB imbilatfilt on the same inputs.

The MATLAB reference comes from MATLAB Codes/enhance_make_reference.m, which
writes RESULTS_DIR/enhance_reference.mat: the A-line B-mode of every record
in OASBUD_PATH (or the bundled sample) plus one 400 x 300 image, the
Pipeline 2 B-mode size. Run that script first.

Two comparisons per image: against enhance_bmode run in MATLAB (single
precision, the function the library was generated from; this is the
pass/fail check) and against double-precision imbilatfilt (reported, to
show the cost of single precision). Also reports how many uint8 pixels
differ from the double reference after the pipeline's final rounding.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import scipy.io as sio
from enhance_cuda import enhance_bmode_cuda, cuda_available, lib_path


def main():
    if not cuda_available():
        print(f"enhance_bmode CUDA library not loaded from {lib_path()}. Set "
              "ENHANCE_CUDA_LIB_PATH, or place enhance_bmode.so in this folder.")
        sys.exit(1)
    results_dir = os.environ.get("RESULTS_DIR")
    if not results_dir:
        sys.exit("RESULTS_DIR not set (it must hold enhance_reference.mat).")
    ref_file = os.path.join(results_dir, "enhance_reference.mat")
    if not os.path.isfile(ref_file):
        sys.exit(f"{ref_file} not found. Run MATLAB Codes/enhance_make_reference.m first.")

    print(f"Library  : {lib_path()}")
    print(f"Reference: {ref_file} (MATLAB imbilatfilt, DegreeOfSmoothing 0.1, SpatialSigma 2)")
    ref = sio.loadmat(ref_file)
    inputs, outputs, names = ref["inputs"][0], ref["outputs"][0], ref["names"][0]
    outputs_double = ref["outputs_double"][0]

    max_diffs, max_dbl, px_total, px_changed = [], [], 0, 0
    for i in range(len(inputs)):
        x = np.asarray(inputs[i], dtype=np.float64)
        expected = np.asarray(outputs[i], dtype=np.float64)
        got = enhance_bmode_cuda(x)
        if got.shape != expected.shape:
            print(f"{i+1:2d} {str(names[i][0]):18s}: SHAPE MISMATCH {got.shape} vs {expected.shape}")
            max_diffs.append(float("inf"))
            continue
        d = np.abs(got - expected)
        dbl = np.asarray(outputs_double[i], dtype=np.float64)
        d_dbl = np.abs(got - dbl).max()
        max_dbl.append(d_dbl)
        u8_got = np.clip(np.rint(got * 255), 0, 255).astype(np.uint8)
        u8_exp = np.clip(np.rint(dbl * 255), 0, 255).astype(np.uint8)
        changed = int(np.count_nonzero(u8_got != u8_exp))
        px_total += u8_got.size
        px_changed += changed
        max_diffs.append(d.max())
        print(f"{i+1:2d} {str(names[i][0]):18s}: shape {x.shape}, max abs diff = {d.max():.2e} "
              f"(vs double imbilatfilt {d_dbl:.2e}), uint8 pixels changed = {changed}")

    overall = max(max_diffs)
    print(f"\nOverall max abs diff across {len(inputs)} image(s): {overall:.2e} "
          f"(MATLAB enhance_bmode, single)")
    print(f"Max abs diff vs double-precision imbilatfilt: {max(max_dbl):.2e}")
    print(f"uint8 pixels changed vs double imbilatfilt: {px_changed} of {px_total}")
    if overall < 1e-5:
        print("PASS: GPU Coder enhancement matches MATLAB within single-precision tolerance.")
    else:
        print("FAIL: GPU Coder enhancement diverges from MATLAB imbilatfilt.")
        sys.exit(1)


if __name__ == "__main__":
    main()
