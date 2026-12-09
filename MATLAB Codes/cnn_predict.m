function scores = cnn_predict(img) %#codegen
% cnn_predict.m
% GPU Coder entry point for the trained MobileNetV2 classifier
% (trainedMobileNetV2_mega.mat, variable trainedNet).
%
% Input:  img, 224 x 224 x 3 single, values 0 to 255 (the tile produced by
%         EnhancementOp; the network's input layer applies its own z-score
%         normalisation, as in the ONNX export).
% Output: 1 x 3 single softmax scores in class order benign, malignant, normal.
%
% Code generation: cnn_run_codegen.m (TargetLibrary 'none', plain CUDA, no
% cuDNN or TensorRT needed).

persistent net
if isempty(net)
    net = coder.loadDeepLearningNetwork('trainedMobileNetV2_mega.mat', 'trainedNet');
end
out = predict(net, dlarray(img, 'SSCB'));
scores = reshape(extractdata(out), 1, []);
end
