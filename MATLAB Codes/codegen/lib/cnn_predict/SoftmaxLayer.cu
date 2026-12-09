//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: SoftmaxLayer.cu
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 09-Dec-2026 12:37:42
//

// Include Files
#include "SoftmaxLayer.h"
#include "cnn_predict_rtwutil.h"
#include "MWCudaDimUtility.hpp"
#include "MWCudaMemoryFunctions.hpp"

// Function Declarations
static __global__ void ReduceFirstDimBaseCaseKernel(
    float *output, unsigned int curDim1, unsigned int postReduceDimSize,
    unsigned int level, float input_dim0, float input_dim1, float input_dim2);

static __global__ void ReduceFirstDimBaseCaseKernel(
    const float input[3], float *output, unsigned int curDim1,
    unsigned int postReduceDimSize, unsigned int level);

static __global__ void SoftmaxLayer_predict_kernel49(const float *maxVal,
                                                     float Z1_Data[3],
                                                     float X1_Data_dim0,
                                                     float X1_Data_dim1,
                                                     float X1_Data_dim2);

static __global__ void SoftmaxLayer_predict_kernel50(const float *maxVal,
                                                     float Z1_Data[3]);

// Function Definitions
//
// Arguments    : dim3 gridArg
//                dim3 blockArg
//                float *output
//                unsigned int curDim1
//                unsigned int postReduceDimSize
//                unsigned int level
//                float input_dim0
//                float input_dim1
//                float input_dim2
// Return Type  : void
//
static __global__ __launch_bounds__(128, 1) void ReduceFirstDimBaseCaseKernel(
    float *output, unsigned int curDim1, unsigned int postReduceDimSize,
    unsigned int level, float input_dim0, float input_dim1, float input_dim2)
{
  __shared__ float shared[512];
  __shared__ float input_shared[3];
  float threadReduce_0;
  unsigned int actualElementsPerBlock;
  unsigned int b_colIdx;
  unsigned int colIdx;
  unsigned int columnsPerBlock;
  unsigned int linearIdxBase;
  if (mwGetThreadIndexWithinBlock() == 0U) {
    input_shared[0] = input_dim0;
    input_shared[1] = input_dim1;
    input_shared[2] = input_dim2;
  }
  __syncthreads();
  if (curDim1 == 0U) {
    columnsPerBlock = MAX_uint32_T;
  } else {
    columnsPerBlock = 512U / curDim1;
  }
  actualElementsPerBlock = columnsPerBlock * curDim1;
  linearIdxBase = mwGetBlockIndex() * actualElementsPerBlock +
                  mwGetThreadIndexWithinBlock();
  if ((linearIdxBase < curDim1 * postReduceDimSize) &&
      (mwGetThreadIndexWithinBlock() < actualElementsPerBlock)) {
    colIdx = mwGetThreadIndexWithinBlock();
    if (curDim1 == 0U) {
      b_colIdx = MAX_uint32_T;
    } else {
      b_colIdx = colIdx / curDim1;
    }
    if (level == 1U) {
      shared[colIdx % curDim1 * columnsPerBlock + b_colIdx] =
          input_shared[linearIdxBase];
    }
  }
  if ((linearIdxBase + 128U < curDim1 * postReduceDimSize) &&
      (mwGetThreadIndexWithinBlock() + 128U < actualElementsPerBlock)) {
    colIdx = mwGetThreadIndexWithinBlock() + 128U;
    if (curDim1 == 0U) {
      b_colIdx = MAX_uint32_T;
    } else {
      b_colIdx = colIdx / curDim1;
    }
    if (level == 1U) {
      shared[colIdx % curDim1 * columnsPerBlock + b_colIdx] =
          input_shared[linearIdxBase + 128U];
    }
  }
  if ((linearIdxBase + 256U < curDim1 * postReduceDimSize) &&
      (mwGetThreadIndexWithinBlock() + 256U < actualElementsPerBlock)) {
    colIdx = mwGetThreadIndexWithinBlock() + 256U;
    if (curDim1 == 0U) {
      b_colIdx = MAX_uint32_T;
    } else {
      b_colIdx = colIdx / curDim1;
    }
    if (level == 1U) {
      shared[colIdx % curDim1 * columnsPerBlock + b_colIdx] =
          input_shared[linearIdxBase + 256U];
    }
  }
  if ((linearIdxBase + 384U < curDim1 * postReduceDimSize) &&
      (mwGetThreadIndexWithinBlock() + 384U < actualElementsPerBlock)) {
    colIdx = mwGetThreadIndexWithinBlock() + 384U;
    if (curDim1 == 0U) {
      b_colIdx = MAX_uint32_T;
    } else {
      b_colIdx = colIdx / curDim1;
    }
    if (level == 1U) {
      shared[colIdx % curDim1 * columnsPerBlock + b_colIdx] =
          input_shared[linearIdxBase + 384U];
    }
  }
  __syncthreads();
  actualElementsPerBlock = mwGetThreadIndexWithinBlock();
  while ((actualElementsPerBlock < columnsPerBlock) &&
         (mwGetBlockIndex() * columnsPerBlock + actualElementsPerBlock <
          postReduceDimSize)) {
    for (linearIdxBase = 0U; linearIdxBase < curDim1; linearIdxBase++) {
      float v_0;
      v_0 = shared[actualElementsPerBlock + linearIdxBase * columnsPerBlock];
      if (linearIdxBase == 0U) {
        threadReduce_0 = v_0;
      } else {
        threadReduce_0 = fmaxf(threadReduce_0, v_0);
      }
    }
    output[mwGetBlockIndex() * columnsPerBlock + actualElementsPerBlock] =
        threadReduce_0;
    actualElementsPerBlock += 128U;
  }
}

//
// Arguments    : dim3 gridArg
//                dim3 blockArg
//                const float input[3]
//                float *output
//                unsigned int curDim1
//                unsigned int postReduceDimSize
//                unsigned int level
// Return Type  : void
//
static __global__ __launch_bounds__(128, 1) void ReduceFirstDimBaseCaseKernel(
    const float input[3], float *output, unsigned int curDim1,
    unsigned int postReduceDimSize, unsigned int level)
{
  __shared__ float shared[512];
  float threadReduce_0;
  unsigned int actualElementsPerBlock;
  unsigned int b_colIdx;
  unsigned int colIdx;
  unsigned int columnsPerBlock;
  unsigned int linearIdxBase;
  if (curDim1 == 0U) {
    columnsPerBlock = MAX_uint32_T;
  } else {
    columnsPerBlock = 512U / curDim1;
  }
  actualElementsPerBlock = columnsPerBlock * curDim1;
  linearIdxBase = mwGetBlockIndex() * actualElementsPerBlock +
                  mwGetThreadIndexWithinBlock();
  if ((linearIdxBase < curDim1 * postReduceDimSize) &&
      (mwGetThreadIndexWithinBlock() < actualElementsPerBlock)) {
    colIdx = mwGetThreadIndexWithinBlock();
    if (curDim1 == 0U) {
      b_colIdx = MAX_uint32_T;
    } else {
      b_colIdx = colIdx / curDim1;
    }
    if (level == 1U) {
      shared[colIdx % curDim1 * columnsPerBlock + b_colIdx] =
          input[linearIdxBase];
    }
  }
  if ((linearIdxBase + 128U < curDim1 * postReduceDimSize) &&
      (mwGetThreadIndexWithinBlock() + 128U < actualElementsPerBlock)) {
    colIdx = mwGetThreadIndexWithinBlock() + 128U;
    if (curDim1 == 0U) {
      b_colIdx = MAX_uint32_T;
    } else {
      b_colIdx = colIdx / curDim1;
    }
    if (level == 1U) {
      shared[colIdx % curDim1 * columnsPerBlock + b_colIdx] =
          input[linearIdxBase + 128U];
    }
  }
  if ((linearIdxBase + 256U < curDim1 * postReduceDimSize) &&
      (mwGetThreadIndexWithinBlock() + 256U < actualElementsPerBlock)) {
    colIdx = mwGetThreadIndexWithinBlock() + 256U;
    if (curDim1 == 0U) {
      b_colIdx = MAX_uint32_T;
    } else {
      b_colIdx = colIdx / curDim1;
    }
    if (level == 1U) {
      shared[colIdx % curDim1 * columnsPerBlock + b_colIdx] =
          input[linearIdxBase + 256U];
    }
  }
  if ((linearIdxBase + 384U < curDim1 * postReduceDimSize) &&
      (mwGetThreadIndexWithinBlock() + 384U < actualElementsPerBlock)) {
    colIdx = mwGetThreadIndexWithinBlock() + 384U;
    if (curDim1 == 0U) {
      b_colIdx = MAX_uint32_T;
    } else {
      b_colIdx = colIdx / curDim1;
    }
    if (level == 1U) {
      shared[colIdx % curDim1 * columnsPerBlock + b_colIdx] =
          input[linearIdxBase + 384U];
    }
  }
  __syncthreads();
  actualElementsPerBlock = mwGetThreadIndexWithinBlock();
  while ((actualElementsPerBlock < columnsPerBlock) &&
         (mwGetBlockIndex() * columnsPerBlock + actualElementsPerBlock <
          postReduceDimSize)) {
    for (linearIdxBase = 0U; linearIdxBase < curDim1; linearIdxBase++) {
      float v_0;
      v_0 = shared[actualElementsPerBlock + linearIdxBase * columnsPerBlock];
      if (linearIdxBase == 0U) {
        threadReduce_0 = v_0;
      } else {
        threadReduce_0 += v_0;
      }
    }
    output[mwGetBlockIndex() * columnsPerBlock + actualElementsPerBlock] =
        threadReduce_0;
    actualElementsPerBlock += 128U;
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const float *maxVal
//                float Z1_Data[3]
//                float X1_Data_dim0
//                float X1_Data_dim1
//                float X1_Data_dim2
// Return Type  : void
//
static __global__ __launch_bounds__(32, 1) void SoftmaxLayer_predict_kernel49(
    const float *maxVal, float Z1_Data[3], float X1_Data_dim0,
    float X1_Data_dim1, float X1_Data_dim2)
{
  __shared__ float X1_Data_shared[3];
  int k;
  if (mwGetThreadIndexWithinBlock() == 0U) {
    X1_Data_shared[0] = X1_Data_dim0;
    X1_Data_shared[1] = X1_Data_dim1;
    X1_Data_shared[2] = X1_Data_dim2;
  }
  __syncthreads();
  k = static_cast<int>(mwGetGlobalThreadIndex());
  if (k < 3) {
    Z1_Data[k] = expf(X1_Data_shared[k] - *maxVal);
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const float *maxVal
//                float Z1_Data[3]
// Return Type  : void
//
static __global__ __launch_bounds__(32, 1) void SoftmaxLayer_predict_kernel50(
    const float *maxVal, float Z1_Data[3])
{
  int k;
  k = static_cast<int>(mwGetGlobalThreadIndex());
  if (k < 3) {
    Z1_Data[k] /= *maxVal;
  }
}

//
// Arguments    : const float X1_Data[3]
//                float Z1_Data[3]
// Return Type  : void
//
namespace coder {
namespace internal {
namespace layer {
void SoftmaxLayer_predict(const float X1_Data[3], float Z1_Data[3])
{
  float *gpu_maxVal;
  checkCudaError(mwCudaMalloc(&gpu_maxVal, 4ULL), __FILE__, __LINE__);
  ReduceFirstDimBaseCaseKernel<<<dim3(1U, 1U, 1U), dim3(128U, 1U, 1U)>>>(
      gpu_maxVal, 3U, 1U, 1U, X1_Data[0], X1_Data[1], X1_Data[2]);
  SoftmaxLayer_predict_kernel49<<<dim3(1U, 1U, 1U), dim3(32U, 1U, 1U)>>>(
      gpu_maxVal, Z1_Data, X1_Data[0], X1_Data[1], X1_Data[2]);
  ReduceFirstDimBaseCaseKernel<<<dim3(1U, 1U, 1U), dim3(128U, 1U, 1U)>>>(
      Z1_Data, gpu_maxVal, 3U, 1U, 1U);
  SoftmaxLayer_predict_kernel50<<<dim3(1U, 1U, 1U), dim3(32U, 1U, 1U)>>>(
      gpu_maxVal, Z1_Data);
  checkCudaError(mwCudaFree(gpu_maxVal), __FILE__, __LINE__);
}

} // namespace layer
} // namespace internal
} // namespace coder

//
// File trailer for SoftmaxLayer.cu
//
// [EOF]
//
