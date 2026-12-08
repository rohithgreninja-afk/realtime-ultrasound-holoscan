function run_sample_demo()
% run_sample_demo.m  --  one-click reproduction of the bundled-sample results.
%
% Run from MATLAB R2024b at the repository root:
%     run_sample_demo
%
% Needs no downloads. If RESULTS_DIR is not set it writes to results_local/
% in the repository (git-ignored); if PLANEWAVE_DATA_PATH is not set it uses
% the bundled data/sample/planewave frame. OASBUD_PATH and the CNN dataset
% variables are left as they are; with none set, every step uses the bundled
% 10-patient OASBUD sample.
%
% Steps, in order:
%   1. Phase6_CNN_Evaluation               (Section 9 only on the sample)
%   2. Phase3_Enhancement()                (filter comparison and selection)
%   3. Phase7_PhasedArrayToolbox_RealData  (toolbox beamformers on real data)
%   4. FK_Migration_MultiAngle_Test        (1 angle vs all angles in the file)
%   5. Simulink/run_enhancement_subsystem  (functional Simulink model)
%   6. export_labeler_groundtruth          (OASBUD lesion outlines as
%                                           Medical Image Labeler ground truth)
% Each script's own console output is shown after it finishes, followed by a
% table of the key values against the values expected on the bundled sample.

repoRoot = fileparts(mfilename('fullpath'));
codeDir  = fullfile(repoRoot, 'MATLAB Codes');
simDir   = fullfile(repoRoot, 'Simulink');
startDir = pwd;
cleanupObj = onCleanup(@() cd(startDir));

if isempty(getenv('RESULTS_DIR'))
    setenv('RESULTS_DIR', fullfile(repoRoot, 'results_local'));
end
if isempty(getenv('PLANEWAVE_DATA_PATH'))
    setenv('PLANEWAVE_DATA_PATH', fullfile(repoRoot, 'data', 'sample', 'planewave'));
end
if ~exist(getenv('RESULTS_DIR'), 'dir'), mkdir(getenv('RESULTS_DIR')); end
addpath(codeDir, simDir);

fprintf('RESULTS_DIR         = %s\n', getenv('RESULTS_DIR'));
fprintf('PLANEWAVE_DATA_PATH = %s\n', getenv('PLANEWAVE_DATA_PATH'));
if isempty(getenv('OASBUD_PATH'))
    fprintf('OASBUD_PATH         = (not set, bundled data/sample/OASBUD_sample.mat)\n\n');
else
    fprintf('OASBUD_PATH         = %s\n\n', getenv('OASBUD_PATH'));
end

% name, folder, command, pattern for the key output line, expected value
steps = {
  'Phase6_CNN_Evaluation',              codeDir, 'Phase6_CNN_Evaluation', ...
      'OASBUD hold-out accuracy: [^\n]*',  'OASBUD hold-out accuracy: 60.0% (6/10)'
  'Phase3_Enhancement',                 codeDir, 'Phase3_Enhancement();', ...
      'Selected filter: [^\n]*',           'Selected filter: Bilateral'
  'Phase7_PhasedArrayToolbox_RealData', codeDir, 'Phase7_PhasedArrayToolbox_RealData', ...
      '[^\n]*toolbox_tdb_vs_das[^\n]*',    'saves figures/Phase5/toolbox_tdb_vs_das.png'
  'FK_Migration_MultiAngle_Test',       codeDir, 'FK_Migration_MultiAngle_Test', ...
      'CNR improvement: [^\n]*',           'CNR improvement: 9.1% (3-angle sample; 63.4% needs all 75 angles)'
  'run_enhancement_subsystem',          simDir,  'run_enhancement_subsystem', ...
      'Simulink output: [^\n]*',           'Simulink output: 1824 x 510, range 10.51 to 247.38'
  'export_labeler_groundtruth',         codeDir, 'export_labeler_groundtruth();', ...
      'groundTruthMedical with [^\n]*',    'groundTruthMedical with 10 images and label definition "Lesion" ...'
};

nSteps = size(steps, 1);
got = repmat({'(not found)'}, nSteps, 1);
ok  = false(nSteps, 1);
tAll = tic;
for k = 1:nSteps
    fprintf('==== [%d/%d] %s ====\n', k, nSteps, steps{k, 1});
    tStep = tic;
    try
        out = runStep(steps{k, 2}, steps{k, 3});
        fprintf('%s', out);
        m = regexp(out, steps{k, 4}, 'match');
        if ~isempty(m), got{k} = strtrim(m{end}); end
        ok(k) = true;
    catch err
        fprintf(2, 'FAILED: %s\n', getReport(err, 'extended', 'hyperlinks', 'off'));
        got{k} = ['ERROR: ' err.message];
    end
    fprintf('---- %s finished in %.1f s\n\n', steps{k, 1}, toc(tStep));
end

fprintf('==================== Sample-data summary ====================\n');
for k = 1:nSteps
    status = 'ok'; if ~ok(k), status = 'FAILED'; end
    fprintf('%-36s %s\n', steps{k, 1}, status);
    fprintf('    got      : %s\n', got{k});
    fprintf('    expected : %s\n', steps{k, 5});
end
fprintf('Outputs written to %s\n', getenv('RESULTS_DIR'));
fprintf('Total time %.1f s\n', toc(tAll));
end

function out = runStep(folder, command)
% Runs one script in its own workspace, so its clearvars cannot remove the
% demo's variables, and captures its console output (its clc cannot clear
% earlier steps' output).
cd(folder);
out = evalc(command);
close all;
end
