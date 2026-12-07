#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
OUT_DIR="$REPO_ROOT/gemma4/bin"
OUT_SO="$OUT_DIR/libgemma4_native.so"

mkdir -p "$BUILD_DIR" "$OUT_DIR"

CC="${CC:-gcc}"
COMMON_FLAGS="-O3 -ffast-math -fPIC -Wall -Wextra -Wno-unused-function -I$SCRIPT_DIR"

echo "[1/5] Compiling gemma4_engine.c (baseline x86-64)..."
$CC $COMMON_FLAGS -c "$SCRIPT_DIR/gemma4_engine.c" -o "$BUILD_DIR/gemma4_engine.o"

echo "[2/5] Compiling gemma4_pool.c (baseline x86-64)..."
$CC $COMMON_FLAGS -c "$SCRIPT_DIR/gemma4_pool.c" -o "$BUILD_DIR/gemma4_pool.o"

echo "[3/5] Compiling kernels_scalar.c (baseline x86-64)..."
$CC $COMMON_FLAGS -c "$SCRIPT_DIR/kernels_scalar.c" -o "$BUILD_DIR/kernels_scalar.o"

echo "[4/5] Compiling kernels_avx2.c (AVX2 + FMA + F16C)..."
$CC $COMMON_FLAGS -mavx2 -mfma -mf16c -c "$SCRIPT_DIR/kernels_avx2.c" -o "$BUILD_DIR/kernels_avx2.o"

echo "[5/5] Compiling kernels_avx512.c (AVX-512F/BW/VL/DQ + VNNI)..."
$CC $COMMON_FLAGS -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mf16c -mfma -c "$SCRIPT_DIR/kernels_avx512.c" -o "$BUILD_DIR/kernels_avx512.o"

echo "[LINK] Linking $OUT_SO..."
$CC -shared -o "$OUT_SO" \
    "$BUILD_DIR/gemma4_engine.o" \
    "$BUILD_DIR/gemma4_pool.o" \
    "$BUILD_DIR/kernels_scalar.o" \
    "$BUILD_DIR/kernels_avx2.o" \
    "$BUILD_DIR/kernels_avx512.o" \
    -lpthread -lm

echo "[VERIFY] Shared library dependencies:"
ldd "$OUT_SO" || true
echo "[gemma4-native] SUCCESS: Built $OUT_SO"
