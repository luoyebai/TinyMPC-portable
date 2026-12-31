cmake_minimum_required(VERSION 3.15)
project(tinympc VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(include/Eigen)


set(USING_CODEGEN OFF) # Turn this on when building Python wrapper

if(USING_CODEGEN)


# Create codegen directories
set( EMBEDDED_BUILD_ROOT_DIR "${CMAKE_BINARY_DIR}/codegen_src" )
set( EMBEDDED_BUILD_TINYMPC_DIR "${EMBEDDED_BUILD_ROOT_DIR}/tinympc" )
set( EMBEDDED_BUILD_INCLUDE_DIR "${EMBEDDED_BUILD_ROOT_DIR}/include" )
file( MAKE_DIRECTORY ${EMBEDDED_BUILD_ROOT_DIR} )
file( MAKE_DIRECTORY ${EMBEDDED_BUILD_TINYMPC_DIR} )
file( MAKE_DIRECTORY ${EMBEDDED_BUILD_INCLUDE_DIR} )

# Create target for copying files
add_custom_target(copy_codegen_files ALL
                COMMENT "Copying source files needed for code generation" )

# Copy Eigen from include/* to codegen_src/include/
add_custom_target(copy_codegen_include_files)
add_custom_command(TARGET copy_codegen_include_files PRE_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_directory
                    "${CMAKE_CURRENT_SOURCE_DIR}/include/*"
                    ${EMBEDDED_BUILD_INCLUDE_DIR})
add_dependencies(copy_codegen_files copy_codegen_include_files)

# Set codegen install directory
set(TINY_CODEGEN_INSTALL_DIR "${CMAKE_INSTALL_DATAROOTDIR}/tinympc/codegen_files" CACHE PATH "Location of codegen install")
install(DIRECTORY
        "${EMBEDDED_BUILD_ROOT_DIR}/"
        DESTINATION "${TINY_CODEGEN_INSTALL_DIR}" COMPONENT codegen)

endif(USING_CODEGEN)

# The installed public headers and TinySolver layout are unchanged.
option(TINYMPC_CLASSIC_ONLY "Keep upstream ADMM only, without predictor storage" OFF)
option(TINYMPC_SINGLE_THREADED "Use one shared predictor instead of thread-local storage" OFF)
option(TINYMPC_QUIET "Suppress the per-convergence console message" OFF)
option(TINYMPC_FUSED_SWEEP "Use the fused Riccati kernels in explicit verification" ON)
set(TINYMPC_MAX_ACTIVE 32 CACHE STRING "Maximum number of active rows in the predictor")
if(NOT TINYMPC_MAX_ACTIVE MATCHES "^(0|[1-9][0-9]*)$")
    message(FATAL_ERROR "TINYMPC_MAX_ACTIVE must be a nonnegative integer")
endif()
function(tinympc_prediction_config target visibility)
    target_compile_definitions(${target} ${visibility} TINYMPC_MAX_ACTIVE=${TINYMPC_MAX_ACTIVE})
    if(TINYMPC_SINGLE_THREADED)
        target_compile_definitions(${target} ${visibility} TINYMPC_SINGLE_THREADED)
    endif()
    if(NOT TINYMPC_FUSED_SWEEP)
        target_compile_definitions(${target} ${visibility} TINYMPC_ORIGINAL_SWEEP)
    endif()
endfunction()

# Add tinympcstatic library
add_subdirectory(src/tinympc)
tinympc_prediction_config(tinympcstatic PRIVATE)
if(TINYMPC_CLASSIC_ONLY)
    target_compile_definitions(tinympcstatic PRIVATE TINYMPC_CLASSIC_ONLY)
endif()
if(TINYMPC_QUIET)
    target_compile_definitions(tinympcstatic PRIVATE TINYMPC_QUIET)
endif()

# Add example executables
add_subdirectory(examples)

# The code generation test executes a host binary during the build.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND NOT CMAKE_CROSSCOMPILING)
    include(CTest)
    if(BUILD_TESTING)
        add_subdirectory(tests)
    endif()
endif()

option(TINYMPC_BUILD_PORTABLE_BENCH "Compare portable predictions against upstream sweeps" OFF)
if(TINYMPC_BUILD_PORTABLE_BENCH)
    add_subdirectory(benchmarks/portable)
endif()
