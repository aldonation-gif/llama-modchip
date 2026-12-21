#!/usr/bin/env bash
# build-dsv4-engine.sh - Build unified llama-modchip v4.2.0 engine on Apple Silicon (0-GPU CPU-RAM MoE Cache + Qwen4-35B-A3B + SealKV + Metal + ARM64 NEON SDOT + RouteCrack 2.0 + Quantized Split-KV + HARP-Cache v2).
# Supports Qwen4-35B-A3B, Qwen3.8-Flash-Next, DeepSeek-V4-Flash, Nemotron-3.5-30B, and Inkling-2-Mini with a single source tree.
#
# Environment:
#   LLAMA_SRC  llama.cpp source tree (default: the in-repo llama.cpp/, llama.cpp b13564 + llama-modchip v4.2.0)
#   DEST       build root (default: workspace/llama.cpp-v3; binaries in DEST/build/bin)
#   JOBS       build parallelism (default: number of CPUs)
#   BUILD      0 = configure only
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
BASE=d106dbe71754139eb02cee17317ee915e8ffc0cd
LLAMA_SRC="${LLAMA_SRC:-$REPO/llama.cpp}"
DEST="${DEST:-$REPO/workspace/llama.cpp-v3}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc)}"

if [[ ! -f "$LLAMA_SRC/CMakeLists.txt" ]]; then
    echo "llama.cpp source tree missing at $LLAMA_SRC" >&2
    exit 1
fi
mkdir -p "$DEST"

export HF_UI_VERSION="${HF_UI_VERSION:-b13129}"
cmake -S "$LLAMA_SRC" -B "$DEST/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_NUMBER=13564 -DLLAMA_BUILD_COMMIT="${BASE:0:9}" \
    -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF

if [[ "${BUILD:-1}" == 0 ]]; then
    echo "[build-modchip-v3] configured $DEST/build (BUILD=0)" >&2
    exit 0
fi

cmake --build "$DEST/build" -j "$JOBS" --target llama-server llama-bench llama-cli llama-perplexity llama-quantize test-backend-ops test-quantize-fns test-llama-archs

echo "[build-modchip-v3] built $DEST/build/bin" >&2
