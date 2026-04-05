cmake_minimum_required(VERSION 3.18)
project(probit_zeroshot LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(Armadillo REQUIRED)

pybind11_add_module(_core
    src/cpp/bindings.cpp
    src/cpp/probit.cpp
)

target_compile_features(_core PRIVATE cxx_std_17)
target_include_directories(_core PRIVATE src/cpp)

if(TARGET armadillo)
    target_link_libraries(_core PRIVATE armadillo)
else()
    target_include_directories(_core PRIVATE ${ARMADILLO_INCLUDE_DIRS})
    target_link_libraries(_core PRIVATE ${ARMADILLO_LIBRARIES})
endif()

install(TARGETS _core DESTINATION probit_zeroshot)
