//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: enhance_bmode_rtwutil.h
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 08-Dec-2026 21:46:10
//

#ifndef ENHANCE_BMODE_RTWUTIL_H
#define ENHANCE_BMODE_RTWUTIL_H

// Include Files
#include "rtwtypes.h"
#include <cstddef>
#include <cstdlib>

// Function Declarations
extern void checkCudaError(cudaError_t errorCode, const char *file, int b_line);

extern void gpuThrowError(unsigned int errorCode, const char *errorName,
                          const char *errorString, const char *file,
                          int b_line);

#endif
//
// File trailer for enhance_bmode_rtwutil.h
//
// [EOF]
//
