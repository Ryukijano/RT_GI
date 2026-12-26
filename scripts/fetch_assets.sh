#!/usr/bin/env bash
# Downloads the two rooms and the Spot model into external/assets/ at pinned commits. Needs git and git-lfs.
# Existing folders are left alone; delete one to fetch it again.
set -euo pipefail
cd "$(dirname "$0")/.."
git lfs version >/dev/null || { echo "git-lfs is required" >&2; exit 1; }
assets=$PWD/external/assets
mkdir -p "$assets"
tmp=$(mktemp -d "$assets/.fetch.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

fetch() { # name url commit folder-in-repository file-that-must-exist
  if [ -e "$assets/$1" ]; then echo "$1 already present"; return; fi
  local d=$tmp/$1
  git init -q "$d"
  git -C "$d" remote add origin "$2"
  git -C "$d" sparse-checkout set --no-cone "/$4/"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$d" fetch -q --depth 1 --filter=blob:none origin "$3"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$d" checkout -q FETCH_HEAD
  git -C "$d" lfs pull --include "$4/**" --exclude ""
  [ -s "$d/$4/$5" ] || { echo "$1: $5 is missing" >&2; exit 1; }
  if head -c 40 "$d/$4/$5" | grep -q "git-lfs"; then echo "$1: LFS content was not downloaded" >&2; exit 1; fi
  mv "$d/$4" "$assets/$1"
  echo "$1 ready"
}

rtxpt=https://github.com/NVIDIA-RTX/RTXPT-Assets.git
rtxpt_commit=a56be4ed65029d2733fd02f00f4027ffd541eda8
fetch living_room "$rtxpt" "$rtxpt_commit" Models/living_room living_room.gltf
fetch kitchen "$rtxpt" "$rtxpt_commit" Models/Kitchen kitchen.gltf
fetch spot https://github.com/google-deepmind/mujoco_menagerie.git 0b8773ab17a2472e819ac366cd9f73d4df352435 \
  boston_dynamics_spot assets/body_0.obj
