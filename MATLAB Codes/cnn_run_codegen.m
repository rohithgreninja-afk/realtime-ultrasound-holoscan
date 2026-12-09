% cnn_run_codegen.m
% GPU Coder code generation for cnn_predict (MobileNetV2 classifier).
% Needs the GPU Coder Interface for Deep Learning Libraries support package.
% TargetLibrary 'none' generates plain CUDA kernels for every layer, so the
% WSL2 .so needs no cuDNN or TensorRT.

% -- Environment Setup (runs every time) ---------------------------------
setenv('ProgramFiles(x86)', 'C:\Program Files (x86)');
setenv('CUDA_PATH', 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6');
setenv('PATH', [getenv('PATH') ';C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin']);
mex -setup:'C:\Program Files\MATLAB\R2024b\bin\win64\mexopts\msvcpp2022.xml' C++
fprintf('Environment configured: VS2022 + CUDA 12.6\n');
% -------------------------------------------------------------------------

scriptDir = fileparts(mfilename('fullpath'));
cd(scriptDir);

cfg = coder.gpuConfig('lib');
cfg.TargetLang = 'C++';
cfg.GpuConfig.SelectCudaDevice = 0;
cfg.GpuConfig.MallocMode = 'discrete';
cfg.GenerateReport = true;
cfg.GenCodeOnly = true;   % CUDA source only; the WSL2 .so is built from it (README Setup)
cfg.DeepLearningConfig = coder.DeepLearningConfig('TargetLibrary', 'none');

fprintf('\nRunning GPU Coder on cnn_predict (MobileNetV2, TargetLibrary none)...\n');
codegen('cnn_predict', '-config', cfg, '-args', {ones(224, 224, 3, 'single')}, '-report');
fprintf('CUDA code generation complete.\n');

genDir = fullfile(scriptDir, 'codegen', 'lib', 'cnn_predict');
f = dir(genDir); f = f(~[f.isdir]);
fprintf('Generated %d files in %s (%.1f MB)\n', numel(f), genDir, sum([f.bytes]) / 1e6);
