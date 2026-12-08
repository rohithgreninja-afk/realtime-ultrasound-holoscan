//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: enhance_bmode_terminate.cu
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 08-Dec-2026 21:46:10
//

// Include Files
#include "enhance_bmode_terminate.h"
#include "enhance_bmode_data.h"
#include "enhance_bmode_rtwutil.h"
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
void enhance_bmode_terminate()
{
  b_checkCudaError(cudaGetLastError(), __FILE__, __LINE__);
  checkCudaError(mwMemoryManagerTerminate(), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*global_gpu_spatialWeights), __FILE__, __LINE__);
  isInitialized_enhance_bmode = false;
}

//
// File trailer for enhance_bmode_terminate.cu
//
// [EOF]
//
