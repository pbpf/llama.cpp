#!/bin/bash
set -eu
ninja -C cpu-diag -j 4 cublas_library
g++ -O3 -std=c++20 -DBASALT_CUDA_CC=120 -DBASALT_MODEL_QWEN4EXP=1 -DNDEBUG -ffunction-sections -fdata-sections \
-I upstream/include -I upstream/src -I upstream/src/program/cli -I cpu-diag/generated -I /usr/local/cuda-13.0/include \
doctor-main.cpp upstream/src/program/cli/{doctor,doctor_run}.cpp upstream/src/program/gpu_select.cpp \
-L cpu-diag -lcublas_library -lplatform -L /usr/local/cuda-13.0/lib64 -Wl,-rpath,/usr/local/cuda-13.0/lib64 -lcudart_static -ldl -lpthread -lrt -Wl,--gc-sections -o doctor-machine
./doctor-machine > machine.json
