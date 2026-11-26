cmake_minimum_required(VERSION 3.18)
project(cuda_3fd_hydro LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CheckLanguage)
check_language(CUDA)

option(USE_CUDA "Build with NVIDIA CUDA (auto-detected)" ON)

if(CMAKE_CUDA_COMPILER AND USE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 89 90)
    endif()
    message(STATUS "Building CUDA GPU backend with ${CMAKE_CUDA_COMPILER}")

    add_library(hydro3fd_core STATIC src/kernels.cu src/solver.cu)
    target_include_directories(hydro3fd_core PUBLIC include)
    target_compile_options(hydro3fd_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)

    add_executable(hydro3fd src/main.cu)
    target_link_libraries(hydro3fd PRIVATE hydro3fd_core)

    add_executable(test_physics tests/test_physics.cu)
    target_link_libraries(test_physics PRIVATE hydro3fd_core)
else()
    message(STATUS "nvcc not found or USE_CUDA=OFF: building CPU-fallback backend (same .cu sources)")
    set_source_files_properties(src/kernels.cu src/solver.cu src/main.cu tests/test_physics.cu
                                PROPERTIES LANGUAGE CXX)

    add_library(hydro3fd_core STATIC src/kernels.cu src/solver.cu)
    target_include_directories(hydro3fd_core PUBLIC include)
    target_compile_options(hydro3fd_core PRIVATE -O3 -x c++)

    add_executable(hydro3fd src/main.cu)
    target_compile_options(hydro3fd PRIVATE -O3 -x c++)
    target_link_libraries(hydro3fd PRIVATE hydro3fd_core)

    add_executable(test_physics tests/test_physics.cu)
    target_compile_options(test_physics PRIVATE -O3 -x c++)
    target_link_libraries(test_physics PRIVATE hydro3fd_core)
endif()

enable_testing()
add_test(NAME physics_tests COMMAND test_physics)
