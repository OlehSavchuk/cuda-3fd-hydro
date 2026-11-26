#pragma once

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>

// ============================================================================
// CUDA / Host-Fallback Compatibility Layer
// ============================================================================
// Compiles natively with nvcc (NVIDIA GPU) and also cleanly with clang++/g++
// on CPU-only machines (e.g., macOS) for unit testing and verification.

#ifdef __CUDACC__
  #include <cuda_runtime.h>
  #define HD __host__ __device__
  #define DEV __device__
  #define GLOBAL __global__
  #define CUDA_CHECK(call) do {                                                \
      cudaError_t err = (call);                                                \
      if (err != cudaSuccess) {                                                \
          fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                  __FILE__, __LINE__, cudaGetErrorString(err));                \
          std::exit(EXIT_FAILURE);                                             \
      }                                                                        \
  } while (0)
#else
  #define HD
  #define DEV
  #define GLOBAL
  #define CUDA_CHECK(call) do { (void)(call); } while (0)
#endif

namespace hydro3fd {

// Default floating-point precision: double for high-gamma (RHIC/LHC) accuracy
using Real = double;

// Physical constants in nuclear units (GeV, fm, c = 1)
constexpr Real HBAR_C      = 0.1973269804;   // GeV * fm
constexpr Real M_NUCLEON   = 0.9389187;      // GeV (average nucleon mass)
constexpr Real M_PION      = 0.138039;       // GeV (average pion mass)
constexpr Real N0_SAT      = 0.16;           // fm^-3 (nuclear saturation density)
constexpr Real MB_TO_FM2   = 0.1;            // 1 mb = 0.1 fm^2

// Numerical floors & limits
constexpr Real EPS_VAC     = 1.0e-9;         // GeV/fm^3 vacuum energy floor
constexpr Real N_VAC       = 1.0e-10;        // fm^-3 vacuum baryon floor
constexpr Real V_MAX       = 0.9999995;      // Max velocity (gamma_max ~ 1000, overridden if needed)
constexpr Real V_MAX_SQ    = 1.0 - 1.0e-10;  // Max v^2 (gamma_max ~ 1e5 for LHC)

HD inline Real clamp_val(Real x, Real lo, Real hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

HD inline Real sqr(Real x) { return x * x; }

} // namespace hydro3fd
