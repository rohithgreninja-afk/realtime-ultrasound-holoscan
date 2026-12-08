//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: enhance_bmode.h
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 08-Dec-2026 21:46:10
//

#ifndef ENHANCE_BMODE_H
#define ENHANCE_BMODE_H

// Include Files
#include "rtwtypes.h"
#include <cstddef>
#include <cstdlib>

// Function Declarations
extern void enhance_bmode(const double cpu_bmode_data[],
                          const int bmode_size[2], float cpu_out_data[],
                          int out_size[2]);

#endif
//
// File trailer for enhance_bmode.h
//
// [EOF]
//
