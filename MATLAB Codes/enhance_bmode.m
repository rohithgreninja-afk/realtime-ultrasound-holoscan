function out = enhance_bmode(bmode) %#codegen
% enhance_bmode.m
% GPU Coder entry point for the enhancement stage of both Holoscan pipelines.
%
% Input:  bmode, a 2-D double image in [0, 1] (Pipeline 1: the A-line
%         power-law B-mode; Pipeline 2: the 60 dB log-compressed B-mode).
% Output: the same image quantised to uint8 levels and filtered with the
%         bilateral filter selected in Phase3_Enhancement.m
%         (DegreeOfSmoothing 0.1, SpatialSigma 2, default 9x9 neighbourhood,
%         replicate padding), returned as single in [0, 1].
%
% The uint8 quantisation matches the Holoscan pipelines, Section 9 of
% Phase6_CNN_Evaluation.m and the OASBUD-PNG training images, so all paths
% filter the same 256-level image. Code generation: enhance_run_codegen.m.
%
% The filter runs in single precision. The RTX 4070 Laptop GPU executes
% double-precision arithmetic at a small fraction of its single-precision
% rate, and the generated double version took about 23 ms per 1824 x 510
% frame against about 5.5 ms for single. The single result differs from
% double imbilatfilt by under 1e-6 (enhance_make_reference.m prints the
% difference), the same precision as the earlier float32 cupy kernel.

img = single(uint8(round(bmode * 255))) / 255;
out = imbilatfilt(img, 0.1, 2);
end
