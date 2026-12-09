//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: cnn_predict_data.cu
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 09-Dec-2026 12:37:42
//

// Include Files
#include "cnn_predict_data.h"

// Variable Definitions
float (*global_gpu_bias)[32];

float (*global_gpu_weights)[864];

boolean_T conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*b_global_gpu_bias)[32];

float (*b_global_gpu_weights)[288];

boolean_T conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*c_global_gpu_bias)[16];

float (*c_global_gpu_weights)[512];

boolean_T b_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*d_global_gpu_bias)[96];

float (*d_global_gpu_weights)[1536];

boolean_T c_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*e_global_gpu_bias)[96];

float (*e_global_gpu_weights)[864];

boolean_T b_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*f_global_gpu_bias)[24];

float (*f_global_gpu_weights)[2304];

boolean_T d_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*g_global_gpu_bias)[144];

float (*g_global_gpu_weights)[3456];

boolean_T e_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*h_global_gpu_bias)[144];

float (*h_global_gpu_weights)[1296];

boolean_T c_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*i_global_gpu_bias)[24];

float (*i_global_gpu_weights)[3456];

boolean_T f_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*j_global_gpu_bias)[144];

float (*j_global_gpu_weights)[3456];

boolean_T g_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*k_global_gpu_bias)[144];

float (*k_global_gpu_weights)[1296];

boolean_T d_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*l_global_gpu_bias)[32];

float (*l_global_gpu_weights)[4608];

boolean_T h_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*m_global_gpu_bias)[192];

float (*m_global_gpu_weights)[6144];

boolean_T i_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*n_global_gpu_bias)[192];

float (*n_global_gpu_weights)[1728];

boolean_T e_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*o_global_gpu_bias)[32];

float (*o_global_gpu_weights)[6144];

boolean_T j_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*p_global_gpu_bias)[192];

float (*p_global_gpu_weights)[6144];

boolean_T k_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*q_global_gpu_bias)[192];

float (*q_global_gpu_weights)[1728];

boolean_T f_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*r_global_gpu_bias)[32];

float (*r_global_gpu_weights)[6144];

boolean_T l_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*s_global_gpu_bias)[192];

float (*s_global_gpu_weights)[6144];

boolean_T m_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*t_global_gpu_bias)[192];

float (*t_global_gpu_weights)[1728];

boolean_T g_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*u_global_gpu_bias)[64];

float (*u_global_gpu_weights)[12288];

boolean_T n_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*v_global_gpu_bias)[384];

float (*v_global_gpu_weights)[24576];

boolean_T o_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*w_global_gpu_bias)[384];

float (*w_global_gpu_weights)[3456];

boolean_T h_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*x_global_gpu_bias)[64];

float (*x_global_gpu_weights)[24576];

boolean_T p_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*y_global_gpu_bias)[384];

float (*y_global_gpu_weights)[24576];

boolean_T q_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*ab_global_gpu_bias)[384];

float (*ab_global_gpu_weights)[3456];

boolean_T i_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*bb_global_gpu_bias)[64];

float (*bb_global_gpu_weights)[24576];

boolean_T r_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*cb_global_gpu_bias)[384];

float (*cb_global_gpu_weights)[24576];

boolean_T s_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*db_global_gpu_bias)[384];

float (*db_global_gpu_weights)[3456];

boolean_T j_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*eb_global_gpu_bias)[64];

float (*eb_global_gpu_weights)[24576];

boolean_T t_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*fb_global_gpu_bias)[384];

float (*fb_global_gpu_weights)[24576];

boolean_T u_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*gb_global_gpu_bias)[384];

float (*gb_global_gpu_weights)[3456];

boolean_T k_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*hb_global_gpu_bias)[96];

float (*hb_global_gpu_weights)[36864];

boolean_T v_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*ib_global_gpu_bias)[576];

float (*ib_global_gpu_weights)[55296];

boolean_T w_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*jb_global_gpu_bias)[576];

float (*jb_global_gpu_weights)[5184];

boolean_T l_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*kb_global_gpu_bias)[96];

float (*kb_global_gpu_weights)[55296];

boolean_T x_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*lb_global_gpu_bias)[576];

float (*lb_global_gpu_weights)[55296];

boolean_T y_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*mb_global_gpu_bias)[576];

float (*mb_global_gpu_weights)[5184];

boolean_T m_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*nb_global_gpu_bias)[96];

float (*nb_global_gpu_weights)[55296];

boolean_T ab_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*ob_global_gpu_bias)[576];

float (*ob_global_gpu_weights)[55296];

boolean_T bb_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*pb_global_gpu_bias)[576];

float (*pb_global_gpu_weights)[5184];

boolean_T n_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*qb_global_gpu_bias)[160];

float (*qb_global_gpu_weights)[92160];

boolean_T cb_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*global_gpu_fv1)[3840];

boolean_T predict_constsCopied{false};

float (*rb_global_gpu_bias)[960];

float (*global_gpu_fv)[153600];

boolean_T db_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*sb_global_gpu_bias)[960];

float (*rb_global_gpu_weights)[8640];

boolean_T o_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*tb_global_gpu_bias)[160];

float (*b_global_gpu_fv)[153600];

boolean_T eb_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*ub_global_gpu_bias)[960];

float (*c_global_gpu_fv)[153600];

boolean_T fb_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*vb_global_gpu_bias)[960];

float (*sb_global_gpu_weights)[8640];

boolean_T p_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*wb_global_gpu_bias)[160];

float (*d_global_gpu_fv)[153600];

boolean_T gb_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*xb_global_gpu_bias)[960];

float (*e_global_gpu_fv)[153600];

boolean_T hb_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*yb_global_gpu_bias)[960];

float (*tb_global_gpu_weights)[8640];

boolean_T q_conv2dCudaDirectOptimizedColMajor_constsCopied{false};

float (*ac_global_gpu_bias)[320];

float (*f_global_gpu_fv)[307200];

boolean_T ib_conv2dCudaImplicitGemmColMajor_constsCopied{false};

float (*bc_global_gpu_bias)[1280];

float (*g_global_gpu_fv)[409600];

boolean_T jb_conv2dCudaImplicitGemmColMajor_constsCopied{false};

boolean_T isInitialized_cnn_predict{false};

//
// File trailer for cnn_predict_data.cu
//
// [EOF]
//
