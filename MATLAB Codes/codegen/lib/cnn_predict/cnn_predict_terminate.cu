//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: cnn_predict_terminate.cu
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 09-Dec-2026 12:37:42
//

// Include Files
#include "cnn_predict_terminate.h"
#include "cnn_predict_data.h"
#include "cnn_predict_rtwutil.h"
#include "MWCUBLASUtils.hpp"
#include "MWCudaMemoryFunctions.hpp"
#include "MWMemoryManager.hpp"
#include <stdio.h>
#include <stdlib.h>

// Function Declarations
static void b_checkCudaError(cudaError_t errorCode, const char *file,
                             int b_line);

static void b_gpuThrowError(unsigned int errorCode, const char *errorName,
                            const char *errorString, const char *file,
                            int b_line);

// Function Definitions
//
// Arguments    : cudaError_t errorCode
//                const char *file
//                int b_line
// Return Type  : void
//
static void b_checkCudaError(cudaError_t errorCode, const char *file,
                             int b_line)
{
  if (errorCode != cudaSuccess) {
    b_gpuThrowError(errorCode, cudaGetErrorName(errorCode),
                    cudaGetErrorString(errorCode), file, b_line);
  }
}

//
// Arguments    : unsigned int errorCode
//                const char *errorName
//                const char *errorString
//                const char *file
//                int b_line
// Return Type  : void
//
static void b_gpuThrowError(unsigned int errorCode, const char *errorName,
                            const char *errorString, const char *file,
                            int b_line)
{
  fprintf(stderr,
          "CUDA error [%d,%s] : %s\nFile: \"%s\"\nLine: %d\nTerminating "
          "execution...",
          errorCode, errorName, errorString, file, b_line);
  exit(1);
}

//
// Arguments    : void
// Return Type  : void
//
void cnn_predict_terminate()
{
  b_checkCudaError(cudaGetLastError(), __FILE__, __LINE__);
  cublasEnsureDestruction();
  checkCudaError(mwMemoryManagerTerminate(), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*b_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*b_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*c_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*c_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*d_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*d_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*e_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*e_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*f_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*f_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*g_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*g_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*h_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*h_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*i_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*i_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*j_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*j_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*k_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*k_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*l_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*l_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*m_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*m_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*n_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*n_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*o_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*o_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*p_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*p_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*q_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*q_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*r_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*r_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*s_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*s_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*t_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*t_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*u_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*u_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*v_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*v_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*w_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*w_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*x_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*x_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*y_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*y_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*ab_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*ab_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*bb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*bb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*cb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*cb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*db_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*db_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*eb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*eb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*fb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*fb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*gb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*gb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*hb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*hb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*ib_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*ib_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*jb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*jb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*kb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*kb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*lb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*lb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*mb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*mb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*nb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*nb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*ob_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*ob_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*pb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*pb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*qb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*qb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*global_gpu_fv1), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*rb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*global_gpu_fv), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*sb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*rb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*tb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*b_global_gpu_fv), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*ub_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*c_global_gpu_fv), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*vb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*sb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*wb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*d_global_gpu_fv), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*xb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*e_global_gpu_fv), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*yb_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*tb_global_gpu_weights), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*ac_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*f_global_gpu_fv), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*bc_global_gpu_bias), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*g_global_gpu_fv), __FILE__, __LINE__);
  isInitialized_cnn_predict = false;
}

//
// File trailer for cnn_predict_terminate.cu
//
// [EOF]
//
