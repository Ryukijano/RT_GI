#!/usr/bin/env bash
# Builds liboptix_denoise.so next to this script. Fetches the OptiX headers at the pinned commit if missing.
set -euo pipefail
cd "$(dirname "$0")"

headers=../../external/optix-dev-9.0
commit=fff65c2a7c592f1ea5f1661ad7d2381cf965f9bd  # tag v9.0.0, ABI 105; v9.1.0 (ABI 118) is rejected by driver 580
cuda=${CUDA_HOME:-/usr/local/cuda}

if [ "$(git -C "$headers" rev-parse HEAD 2>/dev/null || true)" != "$commit" ]; then
  rm -rf "$headers"
  git -c advice.detachedHead=false clone -q --depth 1 --branch v9.0.0 https://github.com/NVIDIA/optix-dev "$headers"
  [ "$(git -C "$headers" rev-parse HEAD)" = "$commit" ] || { echo "optix-dev v9.0.0 is not commit $commit" >&2; exit 1; }
fi

# Hidden visibility keeps the OptiX function table private to this library.
g++ -std=c++17 -O2 -Wall -Wextra -fPIC -shared -fvisibility=hidden \
  -I"$headers/include" -I"$cuda/include" \
  optix_denoise_shim.cpp -o liboptix_denoise.so -lcuda -ldl
echo "built $PWD/liboptix_denoise.so"
