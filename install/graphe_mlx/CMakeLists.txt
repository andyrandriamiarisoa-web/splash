cmake_minimum_required(VERSION 3.19)
project(splash_origines LANGUAGES CXX)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -c
    "from pathlib import Path; from importlib.util import find_spec; print(Path(find_spec('mlx.core').origin).parent)"
    OUTPUT_VARIABLE MLX_PREFIXE OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)

# Lier la même bibliothèque que le Python hôte utilise pour ses tableaux.
find_library(MLX_BIBLIOTHEQUE mlx PATHS "${MLX_PREFIXE}/lib" NO_DEFAULT_PATH REQUIRED)
nanobind_add_module(_splash_origines NB_DOMAIN mlx origines.cpp)
target_compile_features(_splash_origines PRIVATE cxx_std_20)
target_include_directories(_splash_origines PRIVATE "${MLX_PREFIXE}/include")
target_link_libraries(_splash_origines PRIVATE "${MLX_BIBLIOTHEQUE}")
