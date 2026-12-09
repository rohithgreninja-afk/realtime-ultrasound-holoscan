//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: conv2dCudaImplicitGemmColMajor.h
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 09-Dec-2026 12:37:42
//

#ifndef CONV2DCUDAIMPLICITGEMMCOLMAJOR_H
#define CONV2DCUDAIMPLICITGEMMCOLMAJOR_H

// Include Files
#include "rtwtypes.h"
#include <cstddef>
#include <cstdlib>

// Function Declarations
namespace coder {
namespace internal {
namespace layer {
namespace convUtils {
void ab_conv2dCudaImplicitGemmColMajor(const float X[112896], float Z[18816]);

void b_conv2dCudaImplicitGemmColMajor(const float X[401408], float Z[200704]);

void bb_conv2dCudaImplicitGemmColMajor(const float X[18816], float Z[112896]);

void c_conv2dCudaImplicitGemmColMajor(const float X[200704], float Z[1204224]);

void cb_conv2dCudaImplicitGemmColMajor(const float X[28224], float Z[7840]);

void conv2dCudaImplicitGemmColMajor(const float X[150528], float Z[401408]);

void d_conv2dCudaImplicitGemmColMajor(const float X[301056], float Z[75264]);

void db_conv2dCudaImplicitGemmColMajor(const float X[7840], float Z[47040]);

void e_conv2dCudaImplicitGemmColMajor(const float X[75264], float Z[451584]);

void eb_conv2dCudaImplicitGemmColMajor(const float X[47040], float Z[7840]);

void f_conv2dCudaImplicitGemmColMajor(const float X[451584], float Z[75264]);

void fb_conv2dCudaImplicitGemmColMajor(const float X[7840], float Z[47040]);

void g_conv2dCudaImplicitGemmColMajor(const float X[75264], float Z[451584]);

void gb_conv2dCudaImplicitGemmColMajor(const float X[47040], float Z[7840]);

void h_conv2dCudaImplicitGemmColMajor(const float X[112896], float Z[25088]);

void hb_conv2dCudaImplicitGemmColMajor(const float X[7840], float Z[47040]);

void i_conv2dCudaImplicitGemmColMajor(const float X[25088], float Z[150528]);

void ib_conv2dCudaImplicitGemmColMajor(const float X[47040], float Z[15680]);

void j_conv2dCudaImplicitGemmColMajor(const float X[150528], float Z[25088]);

void jb_conv2dCudaImplicitGemmColMajor(const float X[15680], float Z[62720]);

void k_conv2dCudaImplicitGemmColMajor(const float X[25088], float Z[150528]);

void l_conv2dCudaImplicitGemmColMajor(const float X[150528], float Z[25088]);

void m_conv2dCudaImplicitGemmColMajor(const float X[25088], float Z[150528]);

void n_conv2dCudaImplicitGemmColMajor(const float X[37632], float Z[12544]);

void o_conv2dCudaImplicitGemmColMajor(const float X[12544], float Z[75264]);

void p_conv2dCudaImplicitGemmColMajor(const float X[75264], float Z[12544]);

void q_conv2dCudaImplicitGemmColMajor(const float X[12544], float Z[75264]);

void r_conv2dCudaImplicitGemmColMajor(const float X[75264], float Z[12544]);

void s_conv2dCudaImplicitGemmColMajor(const float X[12544], float Z[75264]);

void t_conv2dCudaImplicitGemmColMajor(const float X[75264], float Z[12544]);

void u_conv2dCudaImplicitGemmColMajor(const float X[12544], float Z[75264]);

void v_conv2dCudaImplicitGemmColMajor(const float X[75264], float Z[18816]);

void w_conv2dCudaImplicitGemmColMajor(const float X[18816], float Z[112896]);

void x_conv2dCudaImplicitGemmColMajor(const float X[112896], float Z[18816]);

void y_conv2dCudaImplicitGemmColMajor(const float X[18816], float Z[112896]);

} // namespace convUtils
} // namespace layer
} // namespace internal
} // namespace coder

#endif
//
// File trailer for conv2dCudaImplicitGemmColMajor.h
//
// [EOF]
//
