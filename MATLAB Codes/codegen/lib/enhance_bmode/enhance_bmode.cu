//
// Academic License - for use in teaching, academic research, and meeting
// course requirements at degree granting institutions only.  Not for
// government, commercial, or other organizational use.
// File: enhance_bmode.cu
//
// GPU Coder version                    : 24.2
// CUDA/C/C++ source code generated on  : 08-Dec-2026 21:46:10
//

// Include Files
#include "enhance_bmode.h"
#include "enhance_bmode_data.h"
#include "enhance_bmode_initialize.h"
#include "enhance_bmode_rtwutil.h"
#include "MWCudaDimUtility.hpp"
#include "MWCudaMemoryFunctions.hpp"
#include "MWLaunchParametersUtilities.hpp"
#include <stdio.h>
#include <stdlib.h>

// Function Declarations
static unsigned long long computeNumIters(int ub);

static unsigned long long computeNumIters(int ub, int b_ub);

static __global__ void enhance_bmode_kernel1(const double bmode_data[],
                                             const int bmode_size,
                                             double y_data[1530000]);

static __global__ void enhance_bmode_kernel10(const short idxDir_data[3008],
                                              const int b,
                                              short idxA_data[6016]);

static __global__ void enhance_bmode_kernel11(short idxDir_data[3008]);

static __global__ void enhance_bmode_kernel12(const short y_data[3000],
                                              const int b,
                                              short idxDir_data[3008]);

static __global__ void enhance_bmode_kernel13(const short sizeB_dim1,
                                              const unsigned short y_size_dim1,
                                              short idxDir_data[3008]);

static __global__ void enhance_bmode_kernel14(const short idxDir_data[3008],
                                              const int idxA_size_dim0,
                                              const int b,
                                              short idxA_data[6016]);

static __global__ void
enhance_bmode_kernel15(const float img_data[1530000], const int idxA_size_dim0,
                       const int img_size_dim0, const short idxA_data[6016],
                       const int A_size_dim0, const int A_size, const int b,
                       float A_data[1558144]);

static __global__ void enhance_bmode_kernel16(const int b, short y_data[3000]);

static __global__ void enhance_bmode_kernel17(const int b, short y_data[3000]);

static __global__ void enhance_bmode_kernel2(const int b,
                                             double y_data[1530000]);

static __global__ void enhance_bmode_kernel3(const double y_data[1530000],
                                             const int b,
                                             float img_data[1530000]);

static __global__ void enhance_bmode_kernel4(const int dv, float out_data[]);

static __global__ void enhance_bmode_kernel5(const int b,
                                             float A_data[1558144]);

static __global__ void
enhance_bmode_kernel6(const double spatialWeights[81], const int out_size_dim0,
                      const float A_data[1558144], const int A_size_dim0,
                      const int out_size, const int b, float out_data[]);

static __global__ void enhance_bmode_kernel7(short idxDir_data[3008]);

static __global__ void enhance_bmode_kernel8(const short y_data[3000],
                                             const int b,
                                             short idxDir_data[3008]);

static __global__ void enhance_bmode_kernel9(const short sizeB_dim0,
                                             const unsigned short y_size_dim1,
                                             short idxDir_data[3008]);

static void gpuThrowError(const char *file, int b_line);

// Function Definitions
//
// Arguments    : int ub
// Return Type  : unsigned long long
//
static unsigned long long computeNumIters(int ub)
{
  unsigned long long numIters;
  numIters = 0ULL;
  if (ub >= 0) {
    numIters = static_cast<unsigned long long>(ub + 1);
  }
  return numIters;
}

//
// Arguments    : int ub
//                int b_ub
// Return Type  : unsigned long long
//
static unsigned long long computeNumIters(int ub, int b_ub)
{
  unsigned long long n;
  unsigned long long numIters;
  boolean_T overflow;
  overflow = false;
  n = 0ULL;
  if (ub >= 0) {
    n = static_cast<unsigned long long>(ub + 1);
  }
  numIters = n;
  n = 0ULL;
  if (b_ub >= 0) {
    n = static_cast<unsigned long long>(b_ub + 1);
    overflow = (numIters > MAX_uint64_T / n);
  }
  numIters *= n;
  if (overflow) {
    gpuThrowError(__FILE__, __LINE__);
  }
  return numIters;
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const double bmode_data[]
//                const int bmode_size
//                double y_data[1530000]
// Return Type  : void
//
static __global__ __launch_bounds__(1024, 1) void enhance_bmode_kernel1(
    const double bmode_data[], const int bmode_size, double y_data[1530000])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = static_cast<unsigned long long>(bmode_size);
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    int i;
    i = static_cast<int>(idx);
    y_data[i] = bmode_data[i] * 255.0;
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const short idxDir_data[3008]
//                const int b
//                short idxA_data[6016]
// Return Type  : void
//
static __global__ __launch_bounds__(1024, 1) void enhance_bmode_kernel10(
    const short idxDir_data[3008], const int b, short idxA_data[6016])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = static_cast<unsigned long long>(b);
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    int i;
    i = static_cast<int>(idx);
    idxA_data[i] = idxDir_data[i];
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                short idxDir_data[3008]
// Return Type  : void
//
static __global__
    __launch_bounds__(32,
                      1) void enhance_bmode_kernel11(short idxDir_data[3008])
{
  int i;
  i = static_cast<int>(mwGetGlobalThreadIndex());
  if (i < 4) {
    idxDir_data[i] = static_cast<short>(1);
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const short y_data[3000]
//                const int b
//                short idxDir_data[3008]
// Return Type  : void
//
static __global__ __launch_bounds__(1024, 1) void enhance_bmode_kernel12(
    const short y_data[3000], const int b, short idxDir_data[3008])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = static_cast<unsigned long long>(b);
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    int i;
    i = static_cast<int>(idx);
    idxDir_data[i + 4] = y_data[i];
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const short sizeB_dim1
//                const unsigned short y_size_dim1
//                short idxDir_data[3008]
// Return Type  : void
//
static __global__ __launch_bounds__(32, 1) void enhance_bmode_kernel13(
    const short sizeB_dim1, const unsigned short y_size_dim1,
    short idxDir_data[3008])
{
  int i;
  i = static_cast<int>(mwGetGlobalThreadIndex());
  if (i < 4) {
    idxDir_data[(i + static_cast<int>(y_size_dim1)) + 4] = sizeB_dim1;
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const short idxDir_data[3008]
//                const int idxA_size_dim0
//                const int b
//                short idxA_data[6016]
// Return Type  : void
//
static __global__ __launch_bounds__(1024, 1) void enhance_bmode_kernel14(
    const short idxDir_data[3008], const int idxA_size_dim0, const int b,
    short idxA_data[6016])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = static_cast<unsigned long long>(b);
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    int i;
    i = static_cast<int>(idx);
    idxA_data[i + idxA_size_dim0] = idxDir_data[i];
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const float img_data[1530000]
//                const int idxA_size_dim0
//                const int img_size_dim0
//                const short idxA_data[6016]
//                const int A_size_dim0
//                const int A_size
//                const int b
//                float A_data[1558144]
// Return Type  : void
//
static __global__ __launch_bounds__(1024, 1) void enhance_bmode_kernel15(
    const float img_data[1530000], const int idxA_size_dim0,
    const int img_size_dim0, const short idxA_data[6016], const int A_size_dim0,
    const int A_size, const int b, float A_data[1558144])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = (static_cast<unsigned long long>(b) + 1ULL) *
                (static_cast<unsigned long long>(A_size) + 1ULL) -
            1ULL;
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    int i;
    int k;
    i = static_cast<int>(idx %
                         (static_cast<unsigned long long>(A_size) + 1ULL));
    k = static_cast<int>((idx - static_cast<unsigned long long>(i)) /
                         (static_cast<unsigned long long>(A_size) + 1ULL));
    A_data[i + A_size_dim0 * k] =
        img_data[(static_cast<int>(idxA_data[i]) +
                  img_size_dim0 *
                      (static_cast<int>(idxA_data[k + idxA_size_dim0]) - 1)) -
                 1];
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const int b
//                short y_data[3000]
// Return Type  : void
//
static __global__
    __launch_bounds__(1024, 1) void enhance_bmode_kernel16(const int b,
                                                           short y_data[3000])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = static_cast<unsigned long long>(b);
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    int i;
    i = static_cast<int>(idx);
    y_data[i] = static_cast<short>(i + 1);
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const int b
//                short y_data[3000]
// Return Type  : void
//
static __global__
    __launch_bounds__(1024, 1) void enhance_bmode_kernel17(const int b,
                                                           short y_data[3000])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = static_cast<unsigned long long>(b);
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    int i;
    i = static_cast<int>(idx);
    y_data[i] = static_cast<short>(i + 1);
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const int b
//                double y_data[1530000]
// Return Type  : void
//
static __global__ __launch_bounds__(1024, 1) void enhance_bmode_kernel2(
    const int b, double y_data[1530000])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = static_cast<unsigned long long>(b);
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    int k;
    k = static_cast<int>(idx);
    y_data[k] = round(y_data[k]);
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const double y_data[1530000]
//                const int b
//                float img_data[1530000]
// Return Type  : void
//
static __global__ __launch_bounds__(1024, 1) void enhance_bmode_kernel3(
    const double y_data[1530000], const int b, float img_data[1530000])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = static_cast<unsigned long long>(b);
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    double d;
    int i;
    unsigned char u;
    i = static_cast<int>(idx);
    d = round(y_data[i]);
    if (d < 256.0) {
      if (d >= 0.0) {
        u = static_cast<unsigned char>(d);
      } else {
        u = static_cast<unsigned char>(0U);
      }
    } else if (d >= 256.0) {
      u = MAX_uint8_T;
    } else {
      u = static_cast<unsigned char>(0U);
    }
    img_data[i] = static_cast<float>(u) / 255.0F;
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const int dv
//                float out_data[]
// Return Type  : void
//
static __global__
    __launch_bounds__(1024, 1) void enhance_bmode_kernel4(const int dv,
                                                          float out_data[])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = static_cast<unsigned long long>(dv);
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    int i;
    i = static_cast<int>(idx);
    out_data[i] = 0.0F;
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const int b
//                float A_data[1558144]
// Return Type  : void
//
static __global__
    __launch_bounds__(1024, 1) void enhance_bmode_kernel5(const int b,
                                                          float A_data[1558144])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = static_cast<unsigned long long>(b);
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    int i;
    i = static_cast<int>(idx);
    A_data[i] = 0.0F;
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const double spatialWeights[81]
//                const int out_size_dim0
//                const float A_data[1558144]
//                const int A_size_dim0
//                const int out_size
//                const int b
//                float out_data[]
// Return Type  : void
//
static __global__ __launch_bounds__(1024, 1) void enhance_bmode_kernel6(
    const double spatialWeights[81], const int out_size_dim0,
    const float A_data[1558144], const int A_size_dim0, const int out_size,
    const int b, float out_data[])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = (static_cast<unsigned long long>(b) + 1ULL) *
                (static_cast<unsigned long long>(out_size) + 1ULL) -
            1ULL;
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    float ACenterPixel;
    float sum_weightedPixels;
    float sum_weights;
    int i;
    int k;
    k = static_cast<int>(idx %
                         (static_cast<unsigned long long>(out_size) + 1ULL));
    i = static_cast<int>((idx - static_cast<unsigned long long>(k)) /
                         (static_cast<unsigned long long>(out_size) + 1ULL));
    ACenterPixel = A_data[(k + A_size_dim0 * (i + 4)) + 4];
    sum_weights = 0.0F;
    sum_weightedPixels = 0.0F;
    for (int iy{0}; iy < 9; iy++) {
      for (int ix{0}; ix < 9; ix++) {
        float weights;
        weights = A_data[(k + iy) + A_size_dim0 * (i + ix)] - ACenterPixel;
        weights = static_cast<float>(spatialWeights[iy + 9 * ix]) *
                  expf(-(weights * weights) / 0.2F);
        sum_weights += weights;
        sum_weightedPixels +=
            weights * A_data[(k + iy) + A_size_dim0 * (i + ix)];
      }
    }
    out_data[k + out_size_dim0 * i] =
        sum_weightedPixels / (sum_weights + 2.22044605E-16F);
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                short idxDir_data[3008]
// Return Type  : void
//
static __global__
    __launch_bounds__(32, 1) void enhance_bmode_kernel7(short idxDir_data[3008])
{
  int i;
  i = static_cast<int>(mwGetGlobalThreadIndex());
  if (i < 4) {
    idxDir_data[i] = static_cast<short>(1);
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const short y_data[3000]
//                const int b
//                short idxDir_data[3008]
// Return Type  : void
//
static __global__ __launch_bounds__(1024, 1) void enhance_bmode_kernel8(
    const short y_data[3000], const int b, short idxDir_data[3008])
{
  unsigned long long gStride;
  unsigned long long gThreadId;
  unsigned long long loopEnd;
  gThreadId = mwGetGlobalThreadIndex();
  gStride = mwGetTotalThreadsLaunched();
  loopEnd = static_cast<unsigned long long>(b);
  for (unsigned long long idx{gThreadId}; idx <= loopEnd; idx += gStride) {
    int i;
    i = static_cast<int>(idx);
    idxDir_data[i + 4] = y_data[i];
  }
}

//
// Arguments    : dim3 blockArg
//                dim3 gridArg
//                const short sizeB_dim0
//                const unsigned short y_size_dim1
//                short idxDir_data[3008]
// Return Type  : void
//
static __global__ __launch_bounds__(32, 1) void enhance_bmode_kernel9(
    const short sizeB_dim0, const unsigned short y_size_dim1,
    short idxDir_data[3008])
{
  int i;
  i = static_cast<int>(mwGetGlobalThreadIndex());
  if (i < 4) {
    idxDir_data[(i + static_cast<int>(y_size_dim1)) + 4] = sizeB_dim0;
  }
}

//
// Arguments    : const char *file
//                int b_line
// Return Type  : void
//
static void gpuThrowError(const char *file, int b_line)
{
  fprintf(stderr, "%s\nFile: \"%s\"\nLine: %d\nTerminating execution...",
          "Unable to launch kernel. Loop nest contains too many iterations.",
          file, b_line);
  exit(1);
}

//
// enhance_bmode.m
//  GPU Coder entry point for the enhancement stage of both Holoscan pipelines.
//
//  Input:  bmode, a 2-D double image in [0, 1] (Pipeline 1: the A-line
//          power-law B-mode; Pipeline 2: the 60 dB log-compressed B-mode).
//  Output: the same image quantised to uint8 levels and filtered with the
//          bilateral filter selected in Phase3_Enhancement.m
//          (DegreeOfSmoothing 0.1, SpatialSigma 2, default 9x9 neighbourhood,
//          replicate padding), returned as single in [0, 1].
//
//  The uint8 quantisation matches the Holoscan pipelines, Section 9 of
//  Phase6_CNN_Evaluation.m and the OASBUD-PNG training images, so all paths
//  filter the same 256-level image. Code generation: enhance_run_codegen.m.
//
//  The filter runs in single precision. The RTX 4070 Laptop GPU executes
//  double-precision arithmetic at a small fraction of its single-precision
//  rate, and the generated double version took about 23 ms per 1824 x 510
//  frame against about 5.5 ms for single. The single result differs from
//  double imbilatfilt by under 1e-6 (enhance_make_reference.m prints the
//  difference), the same precision as the earlier float32 cupy kernel.
//
// Arguments    : const double cpu_bmode_data[]
//                const int bmode_size[2]
//                float cpu_out_data[]
//                int out_size[2]
// Return Type  : void
//
void enhance_bmode(const double cpu_bmode_data[], const int bmode_size[2],
                   float cpu_out_data[], int out_size[2])
{
  static const double cpu_spatialWeights[81]{
      0.00076344732860875219, 0.0018314149348447164, 0.0034215335484046381,
      0.0049783019377568983,  0.005641155139668814,  0.0049783019377568983,
      0.0034215335484046381,  0.0018314149348447164, 0.00076344732860875219,
      0.0018314149348447164,  0.0043933360402013521, 0.0082078322967474634,
      0.011942325524393553,   0.013532427693987031,  0.011942325524393553,
      0.0082078322967474634,  0.0043933360402013521, 0.0018314149348447164,
      0.0034215335484046381,  0.0082078322967474634, 0.015334249507680083,
      0.0223112013832879,     0.025281903333535121,  0.0223112013832879,
      0.015334249507680083,   0.0082078322967474634, 0.0034215335484046381,
      0.0049783019377568983,  0.011942325524393553,  0.0223112013832879,
      0.032462606462501632,   0.036784952295500883,  0.032462606462501632,
      0.0223112013832879,     0.011942325524393553,  0.0049783019377568983,
      0.005641155139668814,   0.013532427693987031,  0.025281903333535121,
      0.036784952295500883,   0.041682811789783829,  0.036784952295500883,
      0.025281903333535121,   0.013532427693987031,  0.005641155139668814,
      0.0049783019377568983,  0.011942325524393553,  0.0223112013832879,
      0.032462606462501632,   0.036784952295500883,  0.032462606462501632,
      0.0223112013832879,     0.011942325524393553,  0.0049783019377568983,
      0.0034215335484046381,  0.0082078322967474634, 0.015334249507680083,
      0.0223112013832879,     0.025281903333535121,  0.0223112013832879,
      0.015334249507680083,   0.0082078322967474634, 0.0034215335484046381,
      0.0018314149348447164,  0.0043933360402013521, 0.0082078322967474634,
      0.011942325524393553,   0.013532427693987031,  0.011942325524393553,
      0.0082078322967474634,  0.0043933360402013521, 0.0018314149348447164,
      0.00076344732860875219, 0.0018314149348447164, 0.0034215335484046381,
      0.0049783019377568983,  0.005641155139668814,  0.0049783019377568983,
      0.0034215335484046381,  0.0018314149348447164, 0.00076344732860875219};
  dim3 block;
  dim3 grid;
  double(*gpu_y_data)[1530000];
  double *gpu_bmode_data;
  unsigned long long numIters;
  float(*gpu_A_data)[1558144];
  float(*gpu_img_data)[1530000];
  float *gpu_out_data;
  int nx;
  short(*gpu_idxA_data)[6016];
  short(*gpu_idxDir_data)[3008];
  short(*b_gpu_y_data)[3000];
  short A_size[2];
  unsigned short b_y_size[2];
  unsigned short y_size[2];
  boolean_T validLaunchParams;
  if (!isInitialized_enhance_bmode) {
    enhance_bmode_initialize();
  }
  if (!enhance_bmode_constsCopied) {
    enhance_bmode_constsCopied = true;
    checkCudaError(cudaMemcpy(*global_gpu_spatialWeights, cpu_spatialWeights,
                              sizeof(double[81]), cudaMemcpyHostToDevice),
                   __FILE__, __LINE__);
  }
  checkCudaError(mwCudaMalloc(&gpu_idxA_data, 12032ULL), __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&gpu_idxDir_data, 6016ULL), __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&b_gpu_y_data, 6000ULL), __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&gpu_A_data, 6232576ULL), __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&gpu_img_data, 6120000ULL), __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&gpu_y_data, 12240000ULL), __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&gpu_out_data, 1530000U * sizeof(float)),
                 __FILE__, __LINE__);
  checkCudaError(mwCudaMalloc(&gpu_bmode_data, 1530000U * sizeof(double)),
                 __FILE__, __LINE__);
  nx = bmode_size[0] * bmode_size[1] - 1;
  mwGetLaunchParameters1D(computeNumIters(nx), &grid, &block, 2147483647U);
  checkCudaError(
      cudaMemcpy(gpu_bmode_data, cpu_bmode_data,
                 static_cast<unsigned int>(bmode_size[0] * bmode_size[1]) *
                     sizeof(double),
                 cudaMemcpyHostToDevice),
      __FILE__, __LINE__);
  validLaunchParams = mwValidateLaunchParameters(grid, block);
  if (validLaunchParams) {
    enhance_bmode_kernel1<<<grid, block>>>(gpu_bmode_data, nx, *gpu_y_data);
  }
  mwGetLaunchParameters1D(computeNumIters(bmode_size[0] * bmode_size[1] - 1),
                          &grid, &block, 2147483647U);
  validLaunchParams = mwValidateLaunchParameters(grid, block);
  if (validLaunchParams) {
    enhance_bmode_kernel2<<<grid, block>>>(bmode_size[0] * bmode_size[1] - 1,
                                           *gpu_y_data);
  }
  nx = bmode_size[0] * bmode_size[1] - 1;
  mwGetLaunchParameters1D(computeNumIters(nx), &grid, &block, 2147483647U);
  validLaunchParams = mwValidateLaunchParameters(grid, block);
  if (validLaunchParams) {
    enhance_bmode_kernel3<<<grid, block>>>(*gpu_y_data, nx, *gpu_img_data);
  }
  out_size[0] = static_cast<short>(bmode_size[0]);
  out_size[1] = static_cast<short>(bmode_size[1]);
  nx =
      static_cast<short>(bmode_size[0]) * static_cast<short>(bmode_size[1]) - 1;
  mwGetLaunchParameters1D(computeNumIters(nx), &grid, &block, 2147483647U);
  validLaunchParams = mwValidateLaunchParameters(grid, block);
  if (validLaunchParams) {
    enhance_bmode_kernel4<<<grid, block>>>(nx, gpu_out_data);
  }
  if ((bmode_size[0] == 0) || (bmode_size[1] == 0)) {
    A_size[0] = static_cast<short>(bmode_size[0] + 8);
    nx = static_cast<short>(bmode_size[0] + 8) *
             static_cast<short>(bmode_size[1] + 8) -
         1;
    mwGetLaunchParameters1D(computeNumIters(nx), &grid, &block, 2147483647U);
    validLaunchParams = mwValidateLaunchParameters(grid, block);
    if (validLaunchParams) {
      enhance_bmode_kernel5<<<grid, block>>>(nx, *gpu_A_data);
    }
  } else {
    nx = static_cast<short>(bmode_size[0]) + 8;
    if (static_cast<short>(bmode_size[0]) < static_cast<short>(bmode_size[1])) {
      nx = static_cast<short>(bmode_size[1]) + 8;
    }
    if (static_cast<short>(bmode_size[0]) < 1) {
      y_size[1] = 0U;
    } else {
      y_size[1] = static_cast<unsigned short>(bmode_size[0]);
      mwGetLaunchParameters1D(
          computeNumIters(static_cast<short>(bmode_size[0]) - 1), &grid, &block,
          2147483647U);
      validLaunchParams = mwValidateLaunchParameters(grid, block);
      if (validLaunchParams) {
        enhance_bmode_kernel17<<<grid, block>>>(
            static_cast<short>(bmode_size[0]) - 1, *b_gpu_y_data);
      }
    }
    enhance_bmode_kernel7<<<dim3(1U, 1U, 1U), dim3(32U, 1U, 1U)>>>(
        *gpu_idxDir_data);
    mwGetLaunchParameters1D(computeNumIters(y_size[1] - 1), &grid, &block,
                            2147483647U);
    validLaunchParams = mwValidateLaunchParameters(grid, block);
    if (validLaunchParams) {
      enhance_bmode_kernel8<<<grid, block>>>(*b_gpu_y_data, y_size[1] - 1,
                                             *gpu_idxDir_data);
    }
    enhance_bmode_kernel9<<<dim3(1U, 1U, 1U), dim3(32U, 1U, 1U)>>>(
        static_cast<short>(bmode_size[0]), y_size[1], *gpu_idxDir_data);
    mwGetLaunchParameters1D(computeNumIters(y_size[1] + 7), &grid, &block,
                            2147483647U);
    validLaunchParams = mwValidateLaunchParameters(grid, block);
    if (validLaunchParams) {
      enhance_bmode_kernel10<<<grid, block>>>(*gpu_idxDir_data, y_size[1] + 7,
                                              *gpu_idxA_data);
    }
    if (static_cast<short>(bmode_size[1]) < 1) {
      b_y_size[1] = 0U;
    } else {
      b_y_size[1] = static_cast<unsigned short>(bmode_size[1]);
      mwGetLaunchParameters1D(
          computeNumIters(static_cast<short>(bmode_size[1]) - 1), &grid, &block,
          2147483647U);
      validLaunchParams = mwValidateLaunchParameters(grid, block);
      if (validLaunchParams) {
        enhance_bmode_kernel16<<<grid, block>>>(
            static_cast<short>(bmode_size[1]) - 1, *b_gpu_y_data);
      }
    }
    enhance_bmode_kernel11<<<dim3(1U, 1U, 1U), dim3(32U, 1U, 1U)>>>(
        *gpu_idxDir_data);
    mwGetLaunchParameters1D(computeNumIters(b_y_size[1] - 1), &grid, &block,
                            2147483647U);
    validLaunchParams = mwValidateLaunchParameters(grid, block);
    if (validLaunchParams) {
      enhance_bmode_kernel12<<<grid, block>>>(*b_gpu_y_data, b_y_size[1] - 1,
                                              *gpu_idxDir_data);
    }
    enhance_bmode_kernel13<<<dim3(1U, 1U, 1U), dim3(32U, 1U, 1U)>>>(
        static_cast<short>(bmode_size[1]), b_y_size[1], *gpu_idxDir_data);
    mwGetLaunchParameters1D(computeNumIters(b_y_size[1] + 7), &grid, &block,
                            2147483647U);
    validLaunchParams = mwValidateLaunchParameters(grid, block);
    if (validLaunchParams) {
      enhance_bmode_kernel14<<<grid, block>>>(*gpu_idxDir_data, nx,
                                              b_y_size[1] + 7, *gpu_idxA_data);
    }
    A_size[0] = static_cast<short>(bmode_size[0] + 8);
    numIters = computeNumIters(static_cast<short>(bmode_size[1] + 8) - 1,
                               static_cast<short>(bmode_size[0] + 8) - 1);
    mwGetLaunchParameters1D(numIters, &grid, &block, 2147483647U);
    validLaunchParams = mwValidateLaunchParameters(grid, block);
    if (validLaunchParams) {
      enhance_bmode_kernel15<<<grid, block>>>(
          *gpu_img_data, nx, bmode_size[0], *gpu_idxA_data,
          static_cast<int>(static_cast<short>(bmode_size[0] + 8)),
          static_cast<short>(bmode_size[0] + 8) - 1,
          static_cast<short>(bmode_size[1] + 8) - 1, *gpu_A_data);
    }
  }
  numIters = computeNumIters(static_cast<short>(bmode_size[1]) - 1,
                             static_cast<short>(bmode_size[0]) - 1);
  mwGetLaunchParameters1D(numIters, &grid, &block, 2147483647U);
  validLaunchParams = mwValidateLaunchParameters(grid, block);
  if (validLaunchParams) {
    enhance_bmode_kernel6<<<grid, block>>>(
        *global_gpu_spatialWeights,
        static_cast<int>(static_cast<short>(bmode_size[0])), *gpu_A_data,
        static_cast<int>(A_size[0]), static_cast<short>(bmode_size[0]) - 1,
        static_cast<short>(bmode_size[1]) - 1, gpu_out_data);
  }
  checkCudaError(
      cudaMemcpy(cpu_out_data, gpu_out_data,
                 static_cast<unsigned int>(static_cast<short>(bmode_size[0]) *
                                           static_cast<short>(bmode_size[1])) *
                     sizeof(float),
                 cudaMemcpyDeviceToHost),
      __FILE__, __LINE__);
  checkCudaError(mwCudaFree(gpu_bmode_data), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(gpu_out_data), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*gpu_y_data), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*gpu_img_data), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*gpu_A_data), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*b_gpu_y_data), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*gpu_idxDir_data), __FILE__, __LINE__);
  checkCudaError(mwCudaFree(*gpu_idxA_data), __FILE__, __LINE__);
}

//
// File trailer for enhance_bmode.cu
//
// [EOF]
//
