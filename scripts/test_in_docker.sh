#!/usr/bin/env bash
# build once -> test the SAME artifacts on several clean systems.   bash scripts/test_in_docker.sh [test-base ...]
#   stage 1: build wheel + C++ runtime in docker/Dockerfile.build (BUILD_BASE, default ubuntu:22.04) -> ./artifacts
#   stage 2: for each test base (default ubuntu:22.04 ubuntu:24.04 debian:12), a clean container installs the wheel and smoke-tests the server.
# Needs docker + network. Nothing on the host is modified except ./artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."
bases=("$@"); [ ${#bases[@]} = 0 ] && bases=(ubuntu:22.04 ubuntu:24.04 debian:12)
rm -rf artifacts && mkdir -p artifacts
docker build -f docker/Dockerfile.build --build-arg BASE="${BUILD_BASE:-ubuntu:22.04}" -t donglaotts-build .
docker run --rm -v "$PWD/artifacts:/out" donglaotts-build
rc=0
for b in "${bases[@]}"; do
  echo "######## test on $b"
  docker build -f docker/Dockerfile.cleantest --build-arg BASE="$b" -t "donglaotts-test:${b//[:\/]/-}" .
  docker run --rm -v "$PWD/artifacts:/dist:ro" "donglaotts-test:${b//[:\/]/-}" || { echo "FAILED on $b"; rc=1; }
done
exit $rc
