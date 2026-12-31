# Build a second copy of the core with a private run-time A/B switch. Both
# paths share one executable, compiler flags, data and public API.
add_library(portable_ab STATIC
    ../../src/tinympc/admm.cpp
    ../../src/tinympc/tiny_api.cpp
    ../../src/tinympc/rho_benchmark.cpp)
target_include_directories(portable_ab PUBLIC ../../src ../../examples)
target_compile_definitions(portable_ab PUBLIC TINYMPC_QUIET TINYMPC_AB_TEST)
add_executable(portable_bench bench.cpp)
target_link_libraries(portable_bench PRIVATE portable_ab)
add_executable(portable_checks checks.cpp)
target_link_libraries(portable_checks PRIVATE portable_ab)
if(BUILD_TESTING)
    add_test(NAME portable_checks COMMAND portable_checks)
endif()
option(TINYMPC_SCALAR_CHECK "Disable Eigen and compiler vectorization in both benchmark paths" OFF)
tinympc_prediction_config(portable_ab PUBLIC)

if(TINYMPC_SCALAR_CHECK)
    target_compile_definitions(portable_ab PUBLIC EIGEN_DONT_VECTORIZE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        if(MSVC)
            target_compile_options(portable_ab PUBLIC /clang:-fno-vectorize /clang:-fno-slp-vectorize)
        else()
            target_compile_options(portable_ab PUBLIC -fno-vectorize -fno-slp-vectorize)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(portable_ab PUBLIC -fno-tree-vectorize -fno-tree-slp-vectorize)
    elseif(MSVC)
        target_compile_options(portable_ab PUBLIC /Qvec-)
    endif()
endif()

# Make private include dependencies explicit even with localized /showIncludes.
set_property(SOURCE bench.cpp checks.cpp ../../src/tinympc/admm.cpp APPEND PROPERTY
    OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../../src/tinympc/portable_solver.hpp")

option(TINYMPC_MEMORY_PROBE "Also build the standalone heap counter" OFF)
if(TINYMPC_MEMORY_PROBE)
    # Only this target sees instrumented versions of Core and Memory.h in
    # its build tree. The source checkout of Eigen is never modified.
    set(eigen_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../include/Eigen/Eigen")
    set(probe_dir "${CMAKE_CURRENT_BINARY_DIR}/heap_includes")
    file(MAKE_DIRECTORY "${probe_dir}/Eigen/src/Core/util")
    configure_file("${eigen_dir}/Core" "${probe_dir}/Eigen/Core" COPYONLY)
    file(READ "${eigen_dir}/src/Core/util/Memory.h" memory_text)
    string(REPLACE " malloc(" " ::heap_probe::allocate(" memory_text "${memory_text}")
    string(REPLACE " realloc(" " ::heap_probe::resize(" memory_text "${memory_text}")
    string(REPLACE " free(" " ::heap_probe::release(" memory_text "${memory_text}")
    file(WRITE "${probe_dir}/Eigen/src/Core/util/Memory.h"
         "#include \"heap_probe.hpp\"\n#define TINY_HEAP_PROBE_ACTIVE 1\n${memory_text}")
    add_executable(portable_memory memory.cpp
        ../../src/tinympc/admm.cpp ../../src/tinympc/tiny_api.cpp ../../src/tinympc/rho_benchmark.cpp)
    target_include_directories(portable_memory BEFORE PRIVATE
        "${probe_dir}" "${eigen_dir}" "${eigen_dir}/src/Core/util" . ../../src ../../examples)
    target_compile_definitions(portable_memory PRIVATE TINYMPC_QUIET TINYMPC_AB_TEST)
    tinympc_prediction_config(portable_memory PRIVATE)
    set_property(SOURCE memory.cpp APPEND PROPERTY
        OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../../src/tinympc/portable_solver.hpp")
endif()
