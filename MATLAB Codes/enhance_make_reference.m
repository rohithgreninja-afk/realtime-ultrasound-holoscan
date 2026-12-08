% enhance_make_reference.m
% Writes the MATLAB imbilatfilt reference that Holoscan/enhance_cuda_verify.py
% compares the GPU Coder enhance_bmode library against.
%
% For each OASBUD record (OASBUD_PATH, or the bundled 10-patient sample) the
% input is the A-line B-mode from aline_reconstruct(rf1, 0.3), the same image
% Pipeline 1 feeds its EnhancementOp. A 400 x 300 image (the Pipeline 2
% B-mode size) is added to cover the second pipeline's input shape.
% Two references are stored per image: outputs, from running the GPU Coder
% entry point enhance_bmode in MATLAB (single precision, the same function
% the CUDA library was generated from), and outputs_double,
% imbilatfilt(double(uint8(round(I*255)))/255, 0.1, 2) in double precision.
%
% Output: RESULTS_DIR/enhance_reference.mat (not committed; regenerate it).

scriptDir = fileparts(mfilename('fullpath'));
repoRoot  = fileparts(scriptDir);
addpath(scriptDir);

resultsDir = getenv('RESULTS_DIR');
if isempty(resultsDir)
    error('RESULTS_DIR environment variable not set. Set it with setenv(''RESULTS_DIR'', ''/path/to/results'').');
end
if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end

oasbudPath = getenv('OASBUD_PATH');
if isempty(oasbudPath)
    oasbudPath = fullfile(repoRoot, 'data', 'sample', 'OASBUD_sample.mat');
    fprintf('OASBUD_PATH not set, using bundled sample: %s\n', oasbudPath);
end
S = load(oasbudPath);
data = S.data;
nRec = numel(data);

inputs  = cell(1, nRec + 1);
outputs = cell(1, nRec + 1);
outputs_double = cell(1, nRec + 1);
names   = cell(1, nRec + 1);
for k = 1:nRec
    bmode = aline_reconstruct(double(data(k).rf1), 0.3);
    inputs{k}  = bmode;
    outputs{k} = double(enhance_bmode(bmode));
    outputs_double{k} = imbilatfilt(double(uint8(round(bmode * 255))) / 255, 0.1, 2);
    names{k}   = char(data(k).id);
end
rng(0);
inputs{end}  = rand(400, 300);
outputs{end} = double(enhance_bmode(inputs{end}));
outputs_double{end} = imbilatfilt(double(uint8(round(inputs{end} * 255))) / 255, 0.1, 2);
names{end}   = 'synthetic_400x300';

% Single-precision entry point against double-precision imbilatfilt.
d = cellfun(@(a, b) max(abs(a(:) - b(:))), outputs, outputs_double);
fprintf('enhance_bmode (single) vs imbilatfilt (double): max abs diff %.2e\n', max(d));

outFile = fullfile(resultsDir, 'enhance_reference.mat');
save(outFile, 'inputs', 'outputs', 'outputs_double', 'names', '-v7');
fprintf('Wrote %d reference images to %s\n', numel(inputs), outFile);
