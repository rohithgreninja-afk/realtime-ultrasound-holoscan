//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: conv2dCudaDirectOptimizedColMajor.h
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 09-Dec-2026 12:37:42
//

#ifndef CONV2DCUDADIRECTOPTIMIZEDCOLMAJOR_H
#define CONV2DCUDADIRECTOPTIMIZEDCOLMAJOR_H

// Include Files
#include "rtwtypes.h"
#include <cstddef>
#include <cstdlib>

// Function Declarations
namespace coder {
namespace internal {
namespace layer {
namespace convUtils {
void b_conv2dCudaDirectOptimizedColMajor(const float X[1204224],
                                         float Z[301056]);

void c_conv2dCudaDirectOptimizedColMajor(const float X[451584],
                                         float Z[451584]);

void conv2dCudaDirectOptimizedColMajor(const float X[401408], float Z[401408]);

void d_conv2dCudaDirectOptimizedColMajor(const float X[451584],
                                         float Z[112896]);

void e_conv2dCudaDirectOptimizedColMajor(const float X[150528],
                                         float Z[150528]);

void f_conv2dCudaDirectOptimizedColMajor(const float X[150528],
                                         float Z[150528]);

void g_conv2dCudaDirectOptimizedColMajor(const float X[150528], float Z[37632]);

void h_conv2dCudaDirectOptimizedColMajor(const float X[75264], float Z[75264]);

void i_conv2dCudaDirectOptimizedColMajor(const float X[75264], float Z[75264]);

void j_conv2dCudaDirectOptimizedColMajor(const float X[75264], float Z[75264]);

void k_conv2dCudaDirectOptimizedColMajor(const float X[75264], float Z[75264]);

void l_conv2dCudaDirectOptimizedColMajor(const float X[112896],
                                         float Z[112896]);

void m_conv2dCudaDirectOptimizedColMajor(const float X[112896],
                                         float Z[112896]);

void n_conv2dCudaDirectOptimizedColMajor(const float X[112896], float Z[28224]);

void o_conv2dCudaDirectOptimizedColMajor(const float X[47040], float Z[47040]);

void p_conv2dCudaDirectOptimizedColMajor(const float X[47040], float Z[47040]);

void q_conv2dCudaDirectOptimizedColMajor(const float X[47040], float Z[47040]);

} // namespace convUtils
} // namespace layer
} // namespace internal
} // namespace coder

#endif
//
// File trailer for conv2dCudaDirectOptimizedColMajor.h
//
// [EOF]
//
