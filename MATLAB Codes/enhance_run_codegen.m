% enhance_run_codegen.m
% GPU Coder code generation for enhance_bmode (uint8 quantisation +
% imbilatfilt, DegreeOfSmoothing 0.1, SpatialSigma 2), the enhancement
% stage used by both Holoscan pipelines.

% -- Environment Setup (runs every time) ---------------------------------
setenv('ProgramFiles(x86)', 'C:\Program Files (x86)');
setenv('CUDA_PATH', 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6');
setenv('PATH', [getenv('PATH') ';C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin']);
mex -setup:'C:\Program Files\MATLAB\R2024b\bin\win64\mexopts\msvcpp2022.xml' C++
fprintf('Environment configured: VS2022 + CUDA 12.6\n');
% -------------------------------------------------------------------------

scriptDir = fileparts(mfilename('fullpath'));
cd(scriptDir);

% Both dimensions are variable-size. Pipeline 1 passes the OASBUD A-line
% B-mode (1040-2864 rows x 510 columns); Pipeline 2 passes the 400 x 300
% plane-wave B-mode. One library serves both.
MAX_ROWS = 3000;
MAX_COLS = 510;

arg_bmode = coder.typeof(double(0), [MAX_ROWS, MAX_COLS], [1 1]);

cfg = coder.gpuConfig('lib');
cfg.GpuConfig.SelectCudaDevice = 0;   % RTX 4070 is device 0
cfg.GpuConfig.MallocMode       = 'discrete';
cfg.GenerateReport             = true;
cfg.GenCodeOnly                = true;   % CUDA source only; the WSL2 .so is built from it (README Setup)

fprintf('\nRunning GPU Coder on enhance_bmode...\n');
codegen('enhance_bmode', '-config', cfg, '-args', {arg_bmode}, '-report');
fprintf('CUDA code generation complete.\n');

genDir = fullfile(scriptDir, 'codegen', 'lib', 'enhance_bmode');
fprintf('\nGenerated files:\n');
files = dir(genDir);
for i = 1:length(files)
    if ~files(i).isdir
        fprintf('  %-45s  %.1f KB\n', files(i).name, files(i).bytes/1024);
    end
end
cuFiles = dir(fullfile(genDir, '*.cu'));
nKernels = 0;
for i = 1:numel(cuFiles)
    txt = fileread(fullfile(genDir, cuFiles(i).name));
    nKernels = nKernels + numel(strfind(txt, '__global__'));
end
fprintf('\n__global__ kernels in generated .cu files: %d\n', nKernels);
