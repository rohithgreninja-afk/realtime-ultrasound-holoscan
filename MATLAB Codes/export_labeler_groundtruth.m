function gTruth = export_labeler_groundtruth()
% export_labeler_groundtruth.m
% Packages the OASBUD lesion outlines as ground truth for the Medical Image
% Labeler app (Medical Imaging Toolbox), as a starting point for ROI editing
% and for segmentation work.
%
% For every record in OASBUD_PATH (or the bundled 10-patient sample) it writes
%   RESULTS_DIR/labeler/images/<id>.png   A-line B-mode of view 1, built exactly
%                                         as the pipeline does (Hilbert envelope,
%                                         gamma 0.3, uint8)
%   RESULTS_DIR/labeler/labels/<id>.mat   variable "labels", uint8, 1 = lesion,
%                                         from the OASBUD roi1 outline
% and a groundTruthMedical object, RESULTS_DIR/labeler/oasbud_groundtruth.mat
% (variable gTruth), with one label definition, "Lesion" (PixelLabelID 1).
%
% Open it with:  load(fullfile(getenv('RESULTS_DIR'),'labeler','oasbud_groundtruth.mat'));
%                medicalImageLabeler(gTruth)
% The labels come from the OASBUD dataset annotations, not from new manual
% labelling.

scriptDir = fileparts(mfilename('fullpath'));
repoRoot  = fileparts(scriptDir);
resultsDir = getenv('RESULTS_DIR');
if isempty(resultsDir)
    error('RESULTS_DIR environment variable not set. Set it with setenv(''RESULTS_DIR'', ''/path/to/results'').');
end
oasbudPath = getenv('OASBUD_PATH');
if isempty(oasbudPath)
    oasbudPath = fullfile(repoRoot, 'data', 'sample', 'OASBUD_sample.mat');
    fprintf('OASBUD_PATH not set, using bundled sample: %s\n', oasbudPath);
end
outDir = fullfile(resultsDir, 'labeler');
imgDir = fullfile(outDir, 'images'); lblDir = fullfile(outDir, 'labels');
if ~exist(imgDir, 'dir'), mkdir(imgDir); end
if ~exist(lblDir, 'dir'), mkdir(lblDir); end

d = load(oasbudPath);
n = numel(d.data);
imgFiles = strings(n, 1); lblFiles = strings(n, 1);
for k = 1:n
    rec = d.data(k);
    id  = char(string(rec.id));
    % Same A-line reconstruction as aline_reconstruct.m and the pipeline.
    env   = abs(hilbert(double(rec.rf1)));
    bmode = uint8((env / (max(env(:)) + 1e-12)) .^ 0.3 * 255);
    labels = uint8(rec.roi1);   %#ok<NASGU> saved below
    imgFiles(k) = fullfile(imgDir, [id '.png']);
    lblFiles(k) = fullfile(lblDir, [id '.mat']);
    imwrite(bmode, imgFiles(k));
    save(lblFiles(k), 'labels');
end

labelDefs = table("Lesion", uint8(1), [1 0 0], ...
    'VariableNames', {'Name', 'PixelLabelID', 'LabelColor'});
dataSource = medical.labeler.loading.ImageSource(imgFiles);
gTruth = groundTruthMedical(dataSource, labelDefs, lblFiles);
save(fullfile(outDir, 'oasbud_groundtruth.mat'), 'gTruth');
fprintf('groundTruthMedical with %d images and label definition "Lesion" written to %s\n', ...
    numel(gTruth.LabelData), fullfile(outDir, 'oasbud_groundtruth.mat'));
end
