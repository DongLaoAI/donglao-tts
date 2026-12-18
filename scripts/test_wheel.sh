#!/usr/bin/env bash
# TEST stage, independent of the source tree: install the built wheel in a fresh venv and smoke-test the server.
#   scripts/test_wheel.sh DIST_DIR          DIST_DIR holds donglaotts-*.whl and (optionally) donglaotts-runtime-*.tar.gz
# Run it on any clean machine/container that has python3, python3-venv, curl. Env: TORCH_INDEX (default CPU wheels), PORT.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DIST=$(realpath "${1:?usage: test_wheel.sh DIST_DIR}")
PORT=${PORT:-8000}
WORK=$(mktemp -d); trap 'kill ${SERVER:-} 2>/dev/null || true' EXIT
export DONGLAOTTS_HOME="$WORK/home"; mkdir -p "$DONGLAOTTS_HOME"            # empty model cache, like a new machine
export PIP_EXTRA_INDEX_URL=${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}

python3 -m venv "$WORK/venv" && . "$WORK/venv/bin/activate" && pip install -q -U pip
wheel=$(ls "$DIST"/donglaotts-*.whl | head -1)
pip install "$wheel[serve]"
donglaotts --help >/dev/null && echo "  PASS  donglaotts --help"
python3 -c "import importlib.resources as r, donglaotts.serve as s; assert (r.files(s) / 'static' / 'index.html').is_file()" && echo "  PASS  static files packaged"

runtime=$(ls "$DIST"/donglaotts-runtime-*.tar.gz 2>/dev/null | head -1 || true)
if [ -n "$runtime" ]; then mkdir -p "$DONGLAOTTS_HOME/cpp" && tar -C "$DONGLAOTTS_HOME/cpp" -xzf "$runtime"; export EXPECT_GGUF=1
else echo "  (no runtime archive: GGUF is not expected)"; export EXPECT_GGUF=0; fi

mkdir -p "$WORK/cwd" && cd "$WORK/cwd"                                      # not the source folder
donglaotts serve --port "$PORT" > "$WORK/serve.log" 2>&1 & SERVER=$!
for _ in $(seq 120); do curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 2; done
if bash "$HERE/smoke_test_server.sh" "http://127.0.0.1:$PORT"; then echo "WHEEL TEST OK"; else tail -60 "$WORK/serve.log"; exit 1; fi
