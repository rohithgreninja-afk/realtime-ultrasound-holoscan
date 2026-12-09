# Run logs

Console output of the runs that produced the numbers in the top-level README, one file per command. Local path prefixes are replaced by `<repo>`, `<data>` and `~`; nothing else is edited. The command for each log is listed in the README's Reproduce section.

The Pipeline 1 benchmark logs, `pipeline1_app_sample.txt`, `pipeline2_benchmark.txt`, `pipeline2_app_sample.txt`, `enhance_cuda_verify.txt` and `cnn_cuda_verify.txt` were regenerated in December 2026 after the enhancement and CNN stages moved to GPU Coder-generated CUDA; each starts with the active backends. `pipeline1_benchmark_holdout_onnx.txt` is the same hold-out run with ONNX Runtime inference. `rerun_2026-10-28/` holds the earlier re-run with the cupy enhancement kernel.
