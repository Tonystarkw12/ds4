#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CUDA_HOME=${DS4_CUDA_HOME:-/usr/local/cuda-12.8}
MODEL=${DS4_MODEL:-"$ROOT/ds4flash.gguf"}

if [ ! -x "$ROOT/ds4" ]; then
    echo "ds4 binary missing; build with: make cuda-generic CUDA_HOME=$CUDA_HOME" >&2
    exit 1
fi
if [ ! -s "$MODEL" ]; then
    echo "model missing: $MODEL" >&2
    exit 1
fi

export LD_LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$ROOT/ds4" \
    --cuda \
    --gpu-vram auto \
    --gpu-devices 0,1,2,3 \
    --prefill-chunk 256 \
    -m "$MODEL" \
    "$@"
