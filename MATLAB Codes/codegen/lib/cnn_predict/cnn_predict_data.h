//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: cnn_predict_data.h
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 09-Dec-2026 12:37:42
//

#ifndef CNN_PREDICT_DATA_H
#define CNN_PREDICT_DATA_H

// Include Files
#include "rtwtypes.h"
#include <cstddef>
#include <cstdlib>

// Variable Declarations
extern float (*global_gpu_bias)[32];
extern float (*global_gpu_weights)[864];
extern boolean_T conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*b_global_gpu_bias)[32];
extern float (*b_global_gpu_weights)[288];
extern boolean_T conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*c_global_gpu_bias)[16];
extern float (*c_global_gpu_weights)[512];
extern boolean_T b_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*d_global_gpu_bias)[96];
extern float (*d_global_gpu_weights)[1536];
extern boolean_T c_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*e_global_gpu_bias)[96];
extern float (*e_global_gpu_weights)[864];
extern boolean_T b_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*f_global_gpu_bias)[24];
extern float (*f_global_gpu_weights)[2304];
extern boolean_T d_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*g_global_gpu_bias)[144];
extern float (*g_global_gpu_weights)[3456];
extern boolean_T e_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*h_global_gpu_bias)[144];
extern float (*h_global_gpu_weights)[1296];
extern boolean_T c_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*i_global_gpu_bias)[24];
extern float (*i_global_gpu_weights)[3456];
extern boolean_T f_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*j_global_gpu_bias)[144];
extern float (*j_global_gpu_weights)[3456];
extern boolean_T g_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*k_global_gpu_bias)[144];
extern float (*k_global_gpu_weights)[1296];
extern boolean_T d_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*l_global_gpu_bias)[32];
extern float (*l_global_gpu_weights)[4608];
extern boolean_T h_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*m_global_gpu_bias)[192];
extern float (*m_global_gpu_weights)[6144];
extern boolean_T i_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*n_global_gpu_bias)[192];
extern float (*n_global_gpu_weights)[1728];
extern boolean_T e_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*o_global_gpu_bias)[32];
extern float (*o_global_gpu_weights)[6144];
extern boolean_T j_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*p_global_gpu_bias)[192];
extern float (*p_global_gpu_weights)[6144];
extern boolean_T k_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*q_global_gpu_bias)[192];
extern float (*q_global_gpu_weights)[1728];
extern boolean_T f_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*r_global_gpu_bias)[32];
extern float (*r_global_gpu_weights)[6144];
extern boolean_T l_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*s_global_gpu_bias)[192];
extern float (*s_global_gpu_weights)[6144];
extern boolean_T m_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*t_global_gpu_bias)[192];
extern float (*t_global_gpu_weights)[1728];
extern boolean_T g_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*u_global_gpu_bias)[64];
extern float (*u_global_gpu_weights)[12288];
extern boolean_T n_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*v_global_gpu_bias)[384];
extern float (*v_global_gpu_weights)[24576];
extern boolean_T o_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*w_global_gpu_bias)[384];
extern float (*w_global_gpu_weights)[3456];
extern boolean_T h_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*x_global_gpu_bias)[64];
extern float (*x_global_gpu_weights)[24576];
extern boolean_T p_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*y_global_gpu_bias)[384];
extern float (*y_global_gpu_weights)[24576];
extern boolean_T q_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*ab_global_gpu_bias)[384];
extern float (*ab_global_gpu_weights)[3456];
extern boolean_T i_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*bb_global_gpu_bias)[64];
extern float (*bb_global_gpu_weights)[24576];
extern boolean_T r_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*cb_global_gpu_bias)[384];
extern float (*cb_global_gpu_weights)[24576];
extern boolean_T s_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*db_global_gpu_bias)[384];
extern float (*db_global_gpu_weights)[3456];
extern boolean_T j_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*eb_global_gpu_bias)[64];
extern float (*eb_global_gpu_weights)[24576];
extern boolean_T t_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*fb_global_gpu_bias)[384];
extern float (*fb_global_gpu_weights)[24576];
extern boolean_T u_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*gb_global_gpu_bias)[384];
extern float (*gb_global_gpu_weights)[3456];
extern boolean_T k_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*hb_global_gpu_bias)[96];
extern float (*hb_global_gpu_weights)[36864];
extern boolean_T v_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*ib_global_gpu_bias)[576];
extern float (*ib_global_gpu_weights)[55296];
extern boolean_T w_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*jb_global_gpu_bias)[576];
extern float (*jb_global_gpu_weights)[5184];
extern boolean_T l_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*kb_global_gpu_bias)[96];
extern float (*kb_global_gpu_weights)[55296];
extern boolean_T x_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*lb_global_gpu_bias)[576];
extern float (*lb_global_gpu_weights)[55296];
extern boolean_T y_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*mb_global_gpu_bias)[576];
extern float (*mb_global_gpu_weights)[5184];
extern boolean_T m_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*nb_global_gpu_bias)[96];
extern float (*nb_global_gpu_weights)[55296];
extern boolean_T ab_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*ob_global_gpu_bias)[576];
extern float (*ob_global_gpu_weights)[55296];
extern boolean_T bb_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*pb_global_gpu_bias)[576];
extern float (*pb_global_gpu_weights)[5184];
extern boolean_T n_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*qb_global_gpu_bias)[160];
extern float (*qb_global_gpu_weights)[92160];
extern boolean_T cb_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*global_gpu_fv1)[3840];
extern boolean_T predict_constsCopied;
extern float (*rb_global_gpu_bias)[960];
extern float (*global_gpu_fv)[153600];
extern boolean_T db_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*sb_global_gpu_bias)[960];
extern float (*rb_global_gpu_weights)[8640];
extern boolean_T o_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*tb_global_gpu_bias)[160];
extern float (*b_global_gpu_fv)[153600];
extern boolean_T eb_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*ub_global_gpu_bias)[960];
extern float (*c_global_gpu_fv)[153600];
extern boolean_T fb_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*vb_global_gpu_bias)[960];
extern float (*sb_global_gpu_weights)[8640];
extern boolean_T p_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*wb_global_gpu_bias)[160];
extern float (*d_global_gpu_fv)[153600];
extern boolean_T gb_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*xb_global_gpu_bias)[960];
extern float (*e_global_gpu_fv)[153600];
extern boolean_T hb_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*yb_global_gpu_bias)[960];
extern float (*tb_global_gpu_weights)[8640];
extern boolean_T q_conv2dCudaDirectOptimizedColMajor_constsCopied;
extern float (*ac_global_gpu_bias)[320];
extern float (*f_global_gpu_fv)[307200];
extern boolean_T ib_conv2dCudaImplicitGemmColMajor_constsCopied;
extern float (*bc_global_gpu_bias)[1280];
extern float (*g_global_gpu_fv)[409600];
extern boolean_T jb_conv2dCudaImplicitGemmColMajor_constsCopied;
extern boolean_T isInitialized_cnn_predict;

#endif
//
// File trailer for cnn_predict_data.h
//
// [EOF]
//
