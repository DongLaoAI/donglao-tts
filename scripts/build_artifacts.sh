#!/usr/bin/env bash
# BUILD stage: produce the installable artifacts from the source tree.
#   OUT/donglaotts-<ver>-py3-none-any.whl                 the pip package
#   OUT/donglaotts-runtime-<variant>-linux-<arch>.tar.gz  C++ runtime (GGUF) for a pip install, unpack into ~/.cache/donglaotts/cpp
# Usage: scripts/build_artifacts.sh [OUT_DIR=artifacts]
#   Not dist/: that folder is for PyPI and `twine upload dist/*` must not see the runtime archive.
#   env RUNTIME_VARIANT (default x86-avx2: runs on any Haswell/Zen1+ CPU; `native` is tuned to THIS cpu and may crash
#   with "illegal instruction" elsewhere).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$(realpath -m "${1:-artifacts}"); mkdir -p "$OUT"
V=${RUNTIME_VARIANT:-x86-avx2}

python3 -m pip wheel . --no-deps -w "$OUT"
(cd cpp && tools/build.sh "$V")
stage=$(mktemp -d); mkdir -p "$stage/tools" "$stage/build-$V"
cp cpp/tools/dtts_py.py "$stage/tools/"; cp "cpp/build-$V/libdtts_c.so" "$stage/build-$V/"
tar -C "$stage" -czf "$OUT/donglaotts-runtime-$V-linux-$(uname -m).tar.gz" tools "build-$V"
rm -rf "$stage"; ls -la "$OUT"
