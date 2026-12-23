#!/usr/bin/env bash
# Aufruf: build.sh <Ordner des AgentionAI-Forks>
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); fork=$(cd "$1" && pwd)
cmake -S "$fork" -B "$fork/b" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF > /dev/null
cmake --build "$fork/b" -j "$(nproc)" --target ggml-base > /dev/null
gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC -I"$fork/ggml/include" -I"$fork/ggml/src" \
  "$here/tq_viterbi.c" "$here/tq_bench.c" -o "$here/libtqbench.so" -L"$fork/b/bin" -lggml-base -lm -Wl,-rpath,"$fork/b/bin"
