#!/usr/bin/env bash
# Build variants (each in build-<name>/):   tools/build.sh native | x86-avx2 | x86-baseline | arm64 | arm64-dotprod
set -euo pipefail
cd "$(dirname "$0")/.."
v=${1:-native}
common="-DCMAKE_BUILD_TYPE=Release -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF"
case $v in
  native)       args="-DGGML_NATIVE=ON" ;;
  x86-avx2)     args="-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON" ;;      # any Haswell/Zen1+ CPU
  x86-baseline) args="-DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF" ;;  # SSE4.2-less x86-64: slow, runs anywhere
  arm64)        args="-DCMAKE_TOOLCHAIN_FILE=$PWD/cmake/aarch64-linux-gnu.cmake -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8-a" ;;   # Pi 3/4 (Cortex-A53/A72): NEON only
  arm64-dotprod) args="-DCMAKE_TOOLCHAIN_FILE=$PWD/cmake/aarch64-linux-gnu.cmake -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16" ;;  # phones / Pi 5 / Apple-class cores
  *) echo "unknown variant $v"; exit 2 ;;
esac
cmake -S . -B "build-$v" $common $args
cmake --build "build-$v" -j"$(nproc)" --target dtts_cli dtts_c test_lm test_dec test_e2e test_fastmath
