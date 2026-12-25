#!/usr/bin/env bash
# Creates .venv and fetches third-party sources at pinned commits into external/ (not vendored).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] || uv venv -q --python /usr/bin/python3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install -q slangpy==0.43.1 numpy==2.* pillow matplotlib
VIRTUAL_ENV=$PWD/.venv uv pip install -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
fetch() { # name url commit
  local d=external/$1
  if [ "$(git -C "$d" rev-parse HEAD 2>/dev/null || true)" != "$3" ]; then
    rm -rf "$d"; mkdir -p "$d"; git -C "$d" init -q
    git -C "$d" remote add origin "$2"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$d" fetch -q --depth 1 origin "$3"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$d" checkout -q FETCH_HEAD
  fi
  echo "$1 $(git -C "$d" rev-parse --short HEAD)"
}
fetch SHARC https://github.com/NVIDIA-RTX/SHARC.git 4e21b585c33c83d723ca9a1e11bbb1090d145793
fetch RTXNS https://github.com/NVIDIA-RTX/RTXNS.git cf17371cd6bf5bfa90f825f95549489ad4e3d141
fetch RTXGI https://github.com/NVIDIA-RTX/RTXGI.git 04372d7f91bb3a0444f9fd95d3f34381ea4e3b39
fetch DLSS https://github.com/NVIDIA/DLSS.git 9981c6350dc58c0ce21f024fd65e31e851c31689
