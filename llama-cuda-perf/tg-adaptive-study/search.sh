#!/bin/bash
set -eu
python3 -B search.py
env -i PATH=/usr/bin:/bin LANG=C.UTF-8 g++ -std=c++17 -O3 -march=native sim-alt.cpp -o sim-alt
./sim-alt separate.bin < alt.configs > separate.alt &
p=$!
./sim-alt series.bin < alt.configs > series.alt
wait "$p"
python3 -B search.py separate.alt series.alt
