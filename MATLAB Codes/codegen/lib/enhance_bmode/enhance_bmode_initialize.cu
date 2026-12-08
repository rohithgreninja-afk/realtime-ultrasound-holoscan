//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: enhance_bmode_initialize.cu
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 08-Dec-2026 21:46:10
//

// Include Files
#include "enhance_bmode_initialize.h"
#include "enhance_bmode_data.h"
#include "enhance_bmode_rtwutil.h"
#include "MWCudaMemoryFunctions.hpp"
#include "MWMemoryManager.hpp"

// Function Definitions
//
// Arguments    : void
// Return Type  : void
//
void enhance_bmode_initialize()
{
  cudaGetLastError();
  mwMemoryManagerInit(256U, 0U, 8U, 2048U);
  cudaSetDevice(0);
  checkCudaError(mwCudaMalloc(&global_gpu_spatialWeights, sizeof(double[81])),
                 __FILE__, __LINE__);
  enhance_bmode_constsCopied = false;
  isInitialized_enhance_bmode = true;
}

//
// File trailer for enhance_bmode_initialize.cu
//
// [EOF]
//
