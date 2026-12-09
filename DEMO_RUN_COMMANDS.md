# Demo Run Commands

For the MATLAB side on the bundled sample data, run `run_sample_demo` from the repository root in MATLAB R2024b; it needs no setup and runs six steps, including the Medical Image Labeler ground-truth export.

Step-by-step commands to run both pipelines from a clean WSL2 environment. Both pipelines use already-built GPU Coder CUDA libraries (see the README Setup section to build them); these commands run the pipelines, they do not rebuild the libraries.

## 1. Clone the repository

```bash
cd ~
git clone https://github.com/rohithgreninja-afk/realtime-ultrasound-holoscan.git
cd realtime-ultrasound-holoscan
```

## 2. Activate the Holoscan environment

```bash
source ~/holoscan-env-310/bin/activate && ulimit -s 32768
pip install h5py   # Pipeline 2 only
```

Your prompt should now start with `(holoscan-env-310)`.

## 3. Point both pipelines at their CUDA libraries and an output folder

```bash
export ALINE_CUDA_LIB_PATH=/path/to/aline_reconstruct.so
export ENHANCE_CUDA_LIB_PATH=/path/to/enhance_bmode.so
export CNN_CUDA_LIB_PATH=/path/to/cnn_predict.so
export DAS_PLANEWAVE_CUDA_LIB_PATH=/path/to/das_beamform_planewave.so
export RESULTS_DIR=~/realtime-ultrasound-holoscan/results
```

If a library is missing, that pipeline falls back to a CPU implementation and still runs, without acceleration.

## 4. Run Pipeline 1 (OASBUD, live classification)

```bash
cd ~/realtime-ultrasound-holoscan/Holoscan
export OASBUD_PATH=/path/to/OASBUD.mat
python3 medical_imaging_pipeline.py 60
python3 Phase6_Pipeline_Benchmark.py
```

Both commands use only the 60 OASBUD hold-out patients. Confirm `CUDA (GPU Coder)` appears in the startup output for the beamforming, enhancement and inference backends (`EnhancementOp backend: CUDA (GPU Coder)`, `InferenceOp backend: CUDA (GPU Coder)`), not `scipy (fallback)`, `cupy (fallback)` or `ONNX Runtime`, before recording.

## 5. Run Pipeline 2 (plane wave, real-time acceleration demonstration)

```bash
cd ~/realtime-ultrasound-holoscan/HoloscanPlaneWave
export PLANEWAVE_DATA_PATH=/path/to/CIRS040GSE/CIRS040GSE
python3 medical_imaging_pipeline.py 20
python3 PlaneWave_Pipeline_Benchmark.py
```

Without the full download, `PLANEWAVE_DATA_PATH=../data/sample/planewave` runs one bundled frame. Same check: confirm `CUDA (GPU Coder)` in the startup messages for beamforming and enhancement, not `numpy (fallback)` or `cupy (fallback)`. Pipeline 2 loads the same `enhance_bmode.so` as Pipeline 1.

## Expected headline numbers

These are the values in the committed logs under `results/logs/`. Timings vary with the machine and its load; accuracy does not.

**Pipeline 1 benchmark** (`Phase6_Pipeline_Benchmark.py`, 60 hold-out patients, `results/logs/pipeline1_benchmark_holdout.txt`): beamforming 13.42 ms, enhancement (GPU Coder) 11.51 ms, CNN inference (GPU Coder) 5.25 ms, total 30.24 ms, 33.1 fps mean throughput, pipeline accuracy (hold-out patients only) 55.0% (33/60).

**MATLAB CNN evaluation** (`Phase6_CNN_Evaluation.m`, separate from the pipeline, `results/cnn_eval.md`): 81.76% accuracy on the 636-image hold-out test set, malignant AUC-ROC 0.9105.

**Pipeline 2 benchmark** (`PlaneWave_Pipeline_Benchmark.py`, 20 frames, `results/logs/pipeline2_benchmark.txt`): beamforming 10.72 ms (1.6% of the frame), enhancement (GPU Coder) 8.47 ms, data load 628.45 ms, total 672.66 ms, 1.5 fps mean throughput. Data loading varies between runs (419.17 ms in the earlier committed run). No classification output; see README Dataset Strategy.

## Output locations

- Pipeline 1 results: `$RESULTS_DIR/pipeline_results.npy`
- Pipeline 1 benchmark: `$RESULTS_DIR/pipeline1_benchmark/`
- Pipeline 2 reconstructed frames: `$RESULTS_DIR/pipeline2_frames/*.png`
- Pipeline 2 benchmark frames and chart: `$RESULTS_DIR/pipeline2_benchmark/`

## Optional: F-k migration comparison (MATLAB, not part of either live pipeline)

```matlab
setenv('PLANEWAVE_DATA_PATH', '/path/to/CIRS040GSE/CIRS040GSE');
setenv('RESULTS_DIR', '/path/to/results');
cd '/path/to/realtime-ultrasound-holoscan/MATLAB Codes'
FK_Migration_Test              % broadside only, vs DAS
FK_Migration_MultiAngle_Test   % 1 angle vs 75 angles, prints CNR improvement: 63.4%
                               % (needs the full 75-angle download; with the bundled
                               %  3-angle sample, data/sample/planewave, it prints 9.1%)
```
