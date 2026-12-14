#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -B rank-screen.py
env -i HOME=/home/benchmark LANG=C.UTF-8 PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin g++ -std=c++17 -march=native -O3 sim-rank.cpp -o sim-rank
./sim-rank series.bin < rank.configs > series.rank &
p=$!
./sim-rank separate.bin < rank.configs > separate.rank
wait "$p"
python3 -B rank-screen.py series.rank separate.rank | tee rank-screen.txt
