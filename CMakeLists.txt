cmake_minimum_required(VERSION 3.16)
project(OptimizeWithClassifier VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(OWC_BUILD_TESTS "Build unit tests" ON)
option(OWC_BUILD_EXAMPLES "Build examples" ON)
option(OWC_ENABLE_COVERAGE "Build with gcov (--coverage) for test coverage" OFF)

if(OWC_ENABLE_COVERAGE)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "OWC_ENABLE_COVERAGE requires GCC or Clang")
  endif()
  add_compile_options(--coverage -O0 -g)
  add_link_options(--coverage)
endif()

add_library(owc
  src/owc/dimension.cpp
  src/owc/solution.cpp
  src/owc/objective.cpp
  src/owc/parameter.cpp
  src/owc/rng.cpp
  src/owc/classifier/axis_aligned.cpp
  src/owc/racos/racos_common.cpp
  src/owc/racos/candidate_sampler.cpp
  src/owc/racos/replace_strategy.cpp
  src/owc/racos/racos_optimizer.cpp
  src/owc/racos/sracos_optimizer.cpp
  src/owc/opt.cpp
)

add_library(owc::owc ALIAS owc)

target_include_directories(owc
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_options(owc PRIVATE -Wall -Wextra -Wpedantic)

if(OWC_BUILD_TESTS)
  enable_testing()
  include(FetchContent)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  add_executable(owc_tests
    tests/test_dimension.cpp
    tests/test_solution.cpp
    tests/test_axis_aligned.cpp
    tests/test_replace_strategy.cpp
    tests/test_racos_common.cpp
    tests/test_optimizers.cpp
    tests/test_coverage_gaps.cpp
  )
  target_link_libraries(owc_tests PRIVATE owc GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(owc_tests)
endif()

if(OWC_BUILD_EXAMPLES)
  add_executable(sphere_demo examples/sphere_demo.cpp)
  target_link_libraries(sphere_demo PRIVATE owc)

  add_executable(mixed_demo examples/mixed_demo.cpp)
  target_link_libraries(mixed_demo PRIVATE owc)

  add_executable(compare_bench examples/compare_bench.cpp)
  target_include_directories(compare_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/examples)
  target_link_libraries(compare_bench PRIVATE owc)
endif()
