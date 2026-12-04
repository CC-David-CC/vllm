# 01 Model loading

Status complete for language-model loading on one RTX PRO 6000 Blackwell.
Both official checkpoints loaded and generated text with the fork's own
Python source and CUDA extensions on `llm-60`.

Both official checkpoints loaded on `llm-60` using the installed vLLM
`0.1.dev26393+gf247de72b` build. Both also loaded using the fork's Python
source at base `c1c04896c1aa7db80c5c6d6872fdcedfa1b3a7f2` with the installed
build's compiled CUDA libraries. The fork run supplied an external config
with the `qwen4_exp` model-type aliases and retained the official weights
and tokenizer files. Commit `119e5273f` recognizes the published names
directly. Both official directories subsequently loaded through the public
`LLM.generate` API with that commit and the same installed CUDA libraries.
The native build and its separate verification are recorded below.

| Source | Hugging Face revision | Indexed shards | Total bytes | GPU model allocation |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 | `849378c8db0d4537b7c6731738147378729d8920` | 33 | 113,675,734,287 | 65.42 GiB |
| Qwen4-35B-A3B-FP8 | `4d35041fcd017a5608bd83bb65388757919d029c` | 33 | 60,201,793,333 | 54.73 GiB |

The worker ran on an RTX PRO 6000 Blackwell with 97,887 MiB of device memory
and NVIDIA driver `620.70.06`. The installed vLLM package came from
`vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`.
The runtime used Torch 2.14.0 and FlashInfer 0.7.6.

- BF16 uses BF16 weights, automatic cache and indexer dtypes, and vLLM's PLE
  disk-offload configuration. The main model runs on the GPU. The PLE table
  remains in the original SSD shards, and vLLM stages the selected rows
  through host memory.
- FP8 uses the source E4M3 block-quantized expert weights, GPU PLE embeddings,
  and an E4M3 indexer. The installed build ran with NVFP4 attention KV and the
  fork Python run used BF16 attention KV. These profiles enable language input
  only and disable MTP.
- Both checkpoints have the same `tokenizer_config.json` SHA-256
  `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15`.
  Their `tiktoken.model` files differ. BF16 is
  `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`.
  FP8 is `8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd`.

The [recovery run](04-persistent-recovery.md) records the checkpoint
commands and evidence directories.

## Direct loading and text generation

The original parser rejected the official `qwen4_moe` type. The updated
parser resolves the published architecture, text config and vision config
to the Qwen4 implementation already in the fork. On `llm-60` the recorded
commands below read each official directory directly. They used the tokenizer
from that same directory and greedy decoding with a four-token budget.

```bash
cd /mnt/fast_cache/work/pcc-qwen4-integration/vllm-official-loader.SC2HCO
bash load-official.sh direct.py generate /mnt/fast_cache/models/Qwen4-35B-A3B
bash load-official.sh direct.py generate /mnt/fast_cache/models/Qwen4-35B-A3B-FP8
```

Both tokenizers encoded `The capital of France is` as
`[760, 6511, 314, 9338, 369]`. Both engines produced
`[11751, 13, 561, 6511]`, decoded as `" Paris. The capital"`. BF16 used
disk-backed PLE and allocated 65.42 GiB loading the model. FP8 used GPU PLE,
BF16 attention KV and an FP8 indexer and allocated 54.73 GiB. The source
directory contains `before.log`, `bf16.log`, `fp8.log` and the parser
regression result in `pytest.log`.

## Native build on llm-60

The tested revision was `119e5273fb29a2b216f74207170fd58168badd8f`,
source version `0.1.dev26866+g119e5273f`. Its CUDA sources and CMake inputs
match base `c1c04896c1aa7db80c5c6d6872fdcedfa1b3a7f2`. CMake built the
SM 12.0 extensions with CUDA 13.5.37, Torch 2.14.0+cu132, Ninja, and the
Debian libdw-dev and libelf-dev 0.194-4 headers. The worker recorded the
SHA-256 of every mapped vLLM shared object and verified each path was under
the native install. Both workers loaded the same five libraries. The main
extension SHA-256 was
`393d86c0bc95a3b081b9bb85059b12d0ab770914dfd31b33f146ba9a9b7654e3`.

```bash
cd /mnt/fast_cache/work/pcc-qwen4-integration
build=$PWD/vllm-fork-source.tZEG66
cd vllm-native-qualification.JERNnS
bash "$build/run-native-configure.sh" "$build" "$PWD"
bash "$build/run-native-retry.sh" "$build" "$PWD"
bash run-native-retry-trials.sh
```

The native public API generated the same four token IDs and text shown
above for both checkpoints. Both used BF16 attention KV on GPU. BF16 used
a BF16 indexer and disk-backed PLE with host staging. FP8 used an E4M3
indexer and GPU PLE. CPU weight offloading was disabled for both profiles.
The official shards and tokenizers remained on SSD at
`/mnt/fast_cache/models/Qwen4-35B-A3B{,-FP8}`.

| Checkpoint | Model load | Worker CUDA allocation after engine initialization |
| --- | ---: | ---: |
| BF16 | 65.42 GiB in 11.45 s | 71,834,899,456 bytes |
| FP8 | 54.73 GiB in 16.43 s | 60,536,836,096 bytes |

Full library digests, parameter bytes by dtype, prompt IDs and outputs are
in `bf16-load.log` and `fp8-load.log` in the trial directory. The build
and trial exit statuses were both zero. [Text inference](02-text-inference.md)
tracks agreement with independent Torch.
