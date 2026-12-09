//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: cnn_predict_initialize.cu
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 09-Dec-2026 12:37:42
//

// Include Files
#include "cnn_predict_initialize.h"
#include "cnn_predict_data.h"
#include "cnn_predict_rtwutil.h"
#include "MWCUBLASUtils.hpp"
#include "MWCudaMemoryFunctions.hpp"
#include "MWMemoryManager.hpp"

// Function Definitions
//
// Arguments    : void
// Return Type  : void
//
void cnn_predict_initialize()
{
  cudaGetLastError();
  mwMemoryManagerInit(256U, 0U, 8U, 2048U);
  cudaSetDevice(0);
  cublasEnsureInitialization(CUBLAS_POINTER_MODE_HOST);
  checkCudaError(mwCudaMalloc(&global_gpu_bias, sizeof(float[32])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&global_gpu_weights, sizeof(float[864])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&b_global_gpu_bias, sizeof(float[32])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&b_global_gpu_weights, sizeof(float[288])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&c_global_gpu_bias, sizeof(float[16])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&c_global_gpu_weights, sizeof(float[512])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&d_global_gpu_bias, sizeof(float[96])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&d_global_gpu_weights, sizeof(float[1536])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&e_global_gpu_bias, sizeof(float[96])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&e_global_gpu_weights, sizeof(float[864])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&f_global_gpu_bias, sizeof(float[24])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&f_global_gpu_weights, sizeof(float[2304])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&g_global_gpu_bias, sizeof(float[144])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&g_global_gpu_weights, sizeof(float[3456])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&h_global_gpu_bias, sizeof(float[144])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&h_global_gpu_weights, sizeof(float[1296])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&i_global_gpu_bias, sizeof(float[24])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&i_global_gpu_weights, sizeof(float[3456])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&j_global_gpu_bias, sizeof(float[144])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&j_global_gpu_weights, sizeof(float[3456])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&k_global_gpu_bias, sizeof(float[144])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&k_global_gpu_weights, sizeof(float[1296])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&l_global_gpu_bias, sizeof(float[32])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&l_global_gpu_weights, sizeof(float[4608])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&m_global_gpu_bias, sizeof(float[192])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&m_global_gpu_weights, sizeof(float[6144])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&n_global_gpu_bias, sizeof(float[192])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&n_global_gpu_weights, sizeof(float[1728])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&o_global_gpu_bias, sizeof(float[32])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&o_global_gpu_weights, sizeof(float[6144])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&p_global_gpu_bias, sizeof(float[192])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&p_global_gpu_weights, sizeof(float[6144])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&q_global_gpu_bias, sizeof(float[192])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&q_global_gpu_weights, sizeof(float[1728])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&r_global_gpu_bias, sizeof(float[32])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&r_global_gpu_weights, sizeof(float[6144])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&s_global_gpu_bias, sizeof(float[192])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&s_global_gpu_weights, sizeof(float[6144])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&t_global_gpu_bias, sizeof(float[192])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&t_global_gpu_weights, sizeof(float[1728])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&u_global_gpu_bias, sizeof(float[64])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&u_global_gpu_weights, sizeof(float[12288])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&v_global_gpu_bias, sizeof(float[384])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&v_global_gpu_weights, sizeof(float[24576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&w_global_gpu_bias, sizeof(float[384])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&w_global_gpu_weights, sizeof(float[3456])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&x_global_gpu_bias, sizeof(float[64])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&x_global_gpu_weights, sizeof(float[24576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&y_global_gpu_bias, sizeof(float[384])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&y_global_gpu_weights, sizeof(float[24576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&ab_global_gpu_bias, sizeof(float[384])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&ab_global_gpu_weights, sizeof(float[3456])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&bb_global_gpu_bias, sizeof(float[64])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&bb_global_gpu_weights, sizeof(float[24576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&cb_global_gpu_bias, sizeof(float[384])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&cb_global_gpu_weights, sizeof(float[24576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&db_global_gpu_bias, sizeof(float[384])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&db_global_gpu_weights, sizeof(float[3456])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&eb_global_gpu_bias, sizeof(float[64])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&eb_global_gpu_weights, sizeof(float[24576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&fb_global_gpu_bias, sizeof(float[384])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&fb_global_gpu_weights, sizeof(float[24576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&gb_global_gpu_bias, sizeof(float[384])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&gb_global_gpu_weights, sizeof(float[3456])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&hb_global_gpu_bias, sizeof(float[96])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&hb_global_gpu_weights, sizeof(float[36864])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&ib_global_gpu_bias, sizeof(float[576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&ib_global_gpu_weights, sizeof(float[55296])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&jb_global_gpu_bias, sizeof(float[576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&jb_global_gpu_weights, sizeof(float[5184])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&kb_global_gpu_bias, sizeof(float[96])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&kb_global_gpu_weights, sizeof(float[55296])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&lb_global_gpu_bias, sizeof(float[576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&lb_global_gpu_weights, sizeof(float[55296])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&mb_global_gpu_bias, sizeof(float[576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&mb_global_gpu_weights, sizeof(float[5184])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&nb_global_gpu_bias, sizeof(float[96])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&nb_global_gpu_weights, sizeof(float[55296])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&ob_global_gpu_bias, sizeof(float[576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&ob_global_gpu_weights, sizeof(float[55296])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&pb_global_gpu_bias, sizeof(float[576])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&pb_global_gpu_weights, sizeof(float[5184])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&qb_global_gpu_bias, sizeof(float[160])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&qb_global_gpu_weights, sizeof(float[92160])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&global_gpu_fv1, sizeof(float[3840])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&rb_global_gpu_bias, sizeof(float[960])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&global_gpu_fv, sizeof(float[153600])), __FILE__,
                 __LINE__);
  checkCudaError(mwCudaMalloc(&sb_global_gpu_bias, sizeof(float[960])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&rb_global_gpu_weights, sizeof(float[8640])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&tb_global_gpu_bias, sizeof(float[160])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&b_global_gpu_fv, sizeof(float[153600])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&ub_global_gpu_bias, sizeof(float[960])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&c_global_gpu_fv, sizeof(float[153600])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&vb_global_gpu_bias, sizeof(float[960])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&sb_global_gpu_weights, sizeof(float[8640])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&wb_global_gpu_bias, sizeof(float[160])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&d_global_gpu_fv, sizeof(float[153600])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&xb_global_gpu_bias, sizeof(float[960])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&e_global_gpu_fv, sizeof(float[153600])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&yb_global_gpu_bias, sizeof(float[960])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&tb_global_gpu_weights, sizeof(float[8640])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&ac_global_gpu_bias, sizeof(float[320])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&f_global_gpu_fv, sizeof(float[307200])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&bc_global_gpu_bias, sizeof(float[1280])),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&g_global_gpu_fv, sizeof(float[409600])),
                 __FILE__, __LINE__);
  conv2dCudaImplicitGemmColMajor_constsCopied = false;
  conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  b_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  c_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  b_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  d_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  e_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  c_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  f_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  g_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  d_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  h_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  i_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  e_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  j_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  k_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  f_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  l_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  m_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  g_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  n_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  o_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  h_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  p_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  q_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  i_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  r_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  s_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  j_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  t_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  u_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  k_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  v_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  w_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  l_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  x_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  y_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  m_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  ab_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  bb_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  n_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  cb_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  predict_constsCopied = false;
  db_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  o_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  eb_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  fb_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  p_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  gb_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  hb_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  q_conv2dCudaDirectOptimizedColMajor_constsCopied = false;
  ib_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  jb_conv2dCudaImplicitGemmColMajor_constsCopied = false;
  isInitialized_cnn_predict = true;
}

//
// File trailer for cnn_predict_initialize.cu
//
// [EOF]
//
