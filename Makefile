# Direct Makefile for NVIDIA CUDA (nvcc) or CPU fallback (clang++/g++)

NVCC      ?= nvcc
CXX       ?= clang++
CUDA_ARCH ?= sm_80

NVCC_FLAGS := -std=c++17 -O3 -arch=$(CUDA_ARCH) -Iinclude
CXX_FLAGS  := -std=c++17 -O3 -Iinclude

SRCS      := src/kernels.cu src/solver.cu src/main.cu
TEST_SRCS := src/kernels.cu src/solver.cu tests/test_physics.cu

.PHONY: cuda cpu test-cuda test-cpu clean

cuda:
	$(NVCC) $(NVCC_FLAGS) $(SRCS) -o hydro3fd

test-cuda:
	$(NVCC) $(NVCC_FLAGS) $(TEST_SRCS) -o test_physics
	./test_physics

cpu:
	$(CXX) $(CXX_FLAGS) -x c++ $(SRCS) -o hydro3fd

test-cpu:
	$(CXX) $(CXX_FLAGS) -x c++ $(TEST_SRCS) -o test_physics
	./test_physics

clean:
	rm -f hydro3fd test_physics
	rm -rf build output
