# DeepSeek V4 Flash on 4× RTX 4090

This branch provides a verified launcher for running the DeepSeek V4 Flash Q2 imatrix model on a Linux host with four 48 GB NVIDIA RTX 4090 GPUs.

## Verified environment

- 4× NVIDIA GeForce RTX 4090, 48 GB each
- CUDA Toolkit 12.8
- DeepSeek V4 Flash Q2 imatrix GGUF
- Model size: 86,720,111,488 bytes (about 80.75 GiB)

## Download the model

The model downloader uses Hugging Face upstream by default:

```sh
./download_model.sh q2-imatrix
```

For users in China, the following resumable mirror command is usually faster:

```sh
mkdir -p gguf
aria2c -c -x 16 -s 16 -k 1M \
  --file-allocation=none \
  -d ./gguf \
  -o DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf \
  "https://hf-mirror.com/antirez/deepseek-v4-gguf/resolve/main/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf"

ln -sfn "$PWD/gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf" \
  ds4flash.gguf
```

`aria2c` supports resuming an interrupted download. The 16 connections match aria2's practical per-server limit; increasing the value to the host's 64 logical CPU count does not improve this single-file transfer.

## Build

Build explicitly with CUDA 12.8:

```sh
make cuda-generic CUDA_HOME=/usr/local/cuda-12.8
```

The default `/usr/local/cuda` symlink may point to CUDA 13.0. This branch adds the missing standard header needed to build `ds4_cuda.cu` with CUDA 12.8.

## Run

Interactive chat:

```sh
./run-ds4-flash.sh
```

One-shot prompt:

```sh
./run-ds4-flash.sh \
  -p "Explain NMR pulse sequence optimization." \
  --nothink \
  --temp 0 \
  -n 256
```

The launcher defaults to:

```text
CUDA:           /usr/local/cuda-12.8
Model:          ./ds4flash.gguf
GPU devices:    0,1,2,3
VRAM budgets:   auto
Prefill chunk:  256
```

Override CUDA or model paths when needed:

```sh
DS4_CUDA_HOME=/usr/local/cuda-12.8 \
DS4_MODEL=/path/to/model.gguf \
./run-ds4-flash.sh
```

All additional arguments are passed directly to `ds4`.

## Verified result

The smoke test produced:

```text
DS4 Flash is running.
ds4: prefill: 85.10 t/s, generation: 54.57 t/s
```

Observed placement:

```text
GPU0: layers 0-22 + embedding
GPU1: layers 23-42 + output head
GPU2: no transformer layers
GPU3: no transformer layers
```

The launcher lists all four GPUs, but normal layer placement currently fits this Q2 model on two 48 GB cards. The remaining cards stay available. This is intentional: specifying all four devices allows placement to use them when context, model, or memory pressure requires it.

## Known limitation: CUDA tensor parallelism

Do not add `--cuda-tensor-parallel` on this tested 4× RTX 4090 topology yet. Model loading succeeds, but prefill fails at layer 0 in the routed FFN path:

```text
ds4: gpu layer 0 ffn batch encode failed
ds4: multi-tier prefill failed: cuda prefill failed
```

The cards expose no functional CUDA peer access to each other, so cross-device transfers use pinned-host bounce. Repository cross-device bounce tests pass, but the Flash paired expert-prefill path still fails. Ordinary layer placement is the verified working mode.

## Troubleshooting

### CUDA 13 libraries are selected accidentally

Use the launcher, which prepends the CUDA 12.8 runtime library directory. To inspect dependencies manually:

```sh
LD_LIBRARY_PATH=/usr/local/cuda-12.8/targets/x86_64-linux/lib \
  ldd ./ds4 | grep -E 'cuda|cublas'
```

### Model is missing

Ensure the symlink resolves:

```sh
readlink -f ds4flash.gguf
```

### Out of memory on GPU 0

Do not run plain `./ds4` without multi-GPU options. Use:

```sh
./run-ds4-flash.sh
```

The plain default command selects one GPU and cannot hold this model.
