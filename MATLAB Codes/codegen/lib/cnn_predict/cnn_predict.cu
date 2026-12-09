//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: cnn_predict.cu
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 09-Dec-2026 12:37:42
//

// Include Files
#include "cnn_predict.h"
#include "callPredict.h"
#include "cnn_predict_data.h"
#include "cnn_predict_initialize.h"
#include "cnn_predict_rtwutil.h"
#include "MWCudaMemoryFunctions.hpp"

// Function Definitions
//
// cnn_predict.m
//  GPU Coder entry point for the trained MobileNetV2 classifier
//  (trainedMobileNetV2_mega.mat, variable trainedNet).
//
//  Input:  img, 224 x 224 x 3 single, values 0 to 255 (the tile produced by
//          EnhancementOp; the network's input layer applies its own z-score
//          normalisation, as in the ONNX export).
//  Output: 1 x 3 single softmax scores in class order benign, malignant,
//  normal.
//
//  Code generation: cnn_run_codegen.m (TargetLibrary 'none', plain CUDA, no
//  cuDNN or TensorRT needed).
//
// Arguments    : const float cpu_img[150528]
//                float cpu_scores[3]
// Return Type  : void
//
void cnn_predict(const float cpu_img[150528], float cpu_scores[3])
{
  float(*gpu_img)[150528];
  float(*gpu_scores)[3];
  if (!isInitialized_cnn_predict) {
    cnn_predict_initialize();
  }
  checkCudaError(mwCudaMalloc(&gpu_scores, 12ULL), __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&gpu_img, 602112ULL), __FILE__, __LINE__);
  checkCudaError(
      cudaMemcpy(*gpu_img, cpu_img, 602112ULL, cudaMemcpyHostToDevice),
      __FILE__, __LINE__);
  coder::internal::ctarget::predict(*gpu_img, *gpu_scores);
  checkCudaError(
      cudaMemcpy(cpu_scores, *gpu_scores, 12ULL, cudaMemcpyDeviceToHost),
      __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*gpu_img), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*gpu_scores), __FILE__, __LINE__);
}

//
// File trailer for cnn_predict.cu
//
// [EOF]
//
