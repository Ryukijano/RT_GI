#!/usr/bin/env bash
# Builds libdlssrr_cuda.so next to this script. No sudo, nothing installed elsewhere.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sdk="${DLSS_SDK:-$here/../../external/DLSS}"
cuda="${CUDA_HOME:-/usr/local/cuda}"
arch="$(uname -m)"
g++ -std=c++17 -O3 -fPIC -shared -Wall -Wno-deprecated-declarations \
    -I"$sdk/include" -I"$cuda/include" \
    "$here/dlssrr_cuda.cpp" \
    "$sdk/lib/Linux_$arch/libnvsdk_ngx.a" \
    -Wl,--exclude-libs,ALL -Wl,-z,defs \
    -lcuda -ldl -lpthread \
    -o "$here/libdlssrr_cuda.so"
echo "built $here/libdlssrr_cuda.so"
