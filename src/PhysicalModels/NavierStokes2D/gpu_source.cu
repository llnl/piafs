// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2018, Lawrence Livermore National Security, LLC

/*! @file gpu_source.cu
    @brief GPU kernels for NavierStokes2D source term computation
*/

#include <gpu.h>

#ifdef GPU_CUDA
  #define GPU_KERNEL __global__
#elif defined(GPU_HIP)
  #define GPU_KERNEL __global__
#else
  #define GPU_KERNEL
#endif

GPU_KERNEL void gpu_ns2d_source_zero_kernel(double *source, int nvars, int npoints)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < npoints) {
    for (int v = 0; v < nvars; v++) {
      source[idx*nvars + v] = 0.0;
    }
  }
}

