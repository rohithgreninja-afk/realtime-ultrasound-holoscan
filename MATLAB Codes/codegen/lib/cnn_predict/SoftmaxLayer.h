//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: SoftmaxLayer.h
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 09-Dec-2026 12:37:42
//

#ifndef SOFTMAXLAYER_H
#define SOFTMAXLAYER_H

// Include Files
#include "rtwtypes.h"
#include <cstddef>
#include <cstdlib>

// Function Declarations
namespace coder {
namespace internal {
namespace layer {
void SoftmaxLayer_predict(const float X1_Data[3], float Z1_Data[3]);

}
} // namespace internal
} // namespace coder

#endif
//
// File trailer for SoftmaxLayer.h
//
// [EOF]
//
