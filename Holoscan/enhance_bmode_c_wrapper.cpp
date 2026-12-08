// enhance_bmode_c_wrapper.cpp
//
// GPU Coder generates enhance_bmode as a C++ function, so its exported
// symbol name is mangled and ctypes cannot find it by its plain name. This
// wrapper re-exposes it under extern "C" linkage, the same way
// aline_reconstruct_c_wrapper.cpp does for the A-line kernel.
//
// Build: place this file alongside the generated .cu/.h/.cpp files from
// MATLAB Codes/codegen/lib/enhance_bmode/ and include it in the nvcc
// compile command that produces enhance_bmode.so (README Setup).

#include "enhance_bmode.h"

extern "C" {
void enhance_bmode_c(const double cpu_bmode_data[], const int bmode_size[2],
                     float cpu_out_data[], int out_size[2]) {
    enhance_bmode(cpu_bmode_data, bmode_size, cpu_out_data, out_size);
}
}
