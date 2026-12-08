#!/bin/bash
set -e
cd "$(dirname "$0")"

source ../../.venv/bin/activate
python test_cookie2.py all

CONFIGS=("default" "pixels"          "steps16"       "hidden64")
DFLAGS=( ""        "-DUSE_PIXELS=1"  "-DN_STEPS=16"  "-DN_HIDDEN=64")

for i in "${!CONFIGS[@]}"; do
    echo "--- File: cookie2.c, Config: ${CONFIGS[$i]} ---"
    gcc test_cookie2.c -O3 -ffast-math -lm ${DFLAGS[$i]} && ./a.out && rm a.out
done

for i in "${!CONFIGS[@]}"; do
    echo "--- File: cookie3.cu, Config: ${CONFIGS[$i]} ---"
    nvcc test_cookie3.cu -arch=native -use_fast_math ${DFLAGS[$i]} && ./a.out && rm a.out
done

for i in "${!CONFIGS[@]}"; do
    echo "--- File: cookie4.cu, Config: ${CONFIGS[$i]} ---"
    nvcc test_cookie4.cu -arch=native -use_fast_math ${DFLAGS[$i]} && ./a.out && rm a.out
done
