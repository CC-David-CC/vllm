# 01 Model loading

Status pending. Both checkpoints loaded on the tested runtime combinations.

Both official checkpoints loaded on `llm-60` using the installed vLLM
`0.1.dev26393+gf247de72b` build. Both also loaded using the fork's Python
source at base `c1c04896c1aa7db80c5c6d6872fdcedfa1b3a7f2` with the installed
build's compiled CUDA libraries. The fork run supplied an external config
with the `qwen4_exp` model-type aliases and retained the official weights
and tokenizer files. Commit `119e5273f` recognizes the published names
directly. Both official directories subsequently loaded through the public
`LLM.generate` API with that commit and the same installed CUDA libraries.
A native build of the fork remains pending.

| Source | Hugging Face revision | Indexed shards | Total bytes | GPU model allocation |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 | `849378c8db0d4537b7c6731738147378729d8920` | 33 | 113,675,734,287 | 65.43 GiB |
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

The [recovery run](04-persistent-recovery.md) records the model-loading
commands and the evidence directories. The repository's Python source and
compiled CUDA dependency revisions must be pinned together for the check-in.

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
