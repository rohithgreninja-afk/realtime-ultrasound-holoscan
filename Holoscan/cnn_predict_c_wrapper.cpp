// cnn_predict_c_wrapper.cpp
//
// GPU Coder generates cnn_predict as a C++ function, so its exported symbol
// name is mangled and ctypes cannot find it by its plain name. This wrapper
// re-exposes it under extern "C" linkage, as the other wrappers in this
// folder do.
//
// Build: place this file alongside the generated .cu/.h/.cpp/.bin files from
// MATLAB Codes/codegen/lib/cnn_predict/ and include it in the nvcc compile
// command that produces cnn_predict.so (README Setup).

#include "cnn_predict.h"

extern "C" {
void cnn_predict_c(const float cpu_img[150528], float cpu_scores[3]) {
    cnn_predict(cpu_img, cpu_scores);
}
}
