# 09 Frozen BF16 adapter training and recovery

Training and optimizer restart passed on the official BF16 checkpoint on
`llm-60`. Adapter-bound vLLM inference, disk restart and continuation
are pending. The candidate is unpromoted.

## Training scope

PCC commit `82e94a1dc3e1437232c99261d743cd94738516ae` trains a
rank-eight output-head LoRA with alpha eight. vLLM tooling at
`0fa0fb82e0625358b1afdfde13f96d9799fe2523` reads the independent
Torch decoder's BF16 hidden states and full base logits on the GPU.
The input manifest binds all 33 official weight shards, the tokenizer,
the config, the data split and the feature file. The base weight digest
is `de5aadeecfc11a111d2d190e4eb9429f060604ff936c876386d928ef61a14038`.

Only the two adapter factors receive gradients. The PCC-managed CPU
trainer uses BF16 forward arithmetic and FP32 AdamW masters and moments,
one thread, seed 1729, learning rate 0.002 and no weight decay. It
performed two updates on two short invented workshop prompts. The two
held-out prompts use different token sequences. The results below are
target-token cross-entropy losses.

| Prompt | Before | After two updates |
| --- | ---: | ---: |
| Training prompt 1, target “ blue” | 4.73317 | 4.39954 |
| Training prompt 2, target “ blue” | 4.64430 | 4.18207 |
| Held-out workshop prompt, target “ blue” | 4.66545 | 4.31589 |
| Held-out opposite-of-up control, target “ down” | 1.75764 | 1.75774 |

A fresh process resumed from the first update. Its second update, both
held-out losses, PEFT configuration, BF16 adapter weights and serialized
FP32 optimizer tensors matched the uninterrupted run byte for byte. Changed
seed, reordered data, wrong manifest digest, corrupted moments and corrupted
adapter weights were refused. Retrying an identical request reused the
completed version. An isolated serving read verified the adapter files with
the optimizer file removed.

| Artifact | SHA-256 |
| --- | --- |
| Frozen feature manifest | `2aa8c0325a175615b1660a31490512376fe26ad50da0e1938ceb06e506ef3902` |
| Candidate adapter, 4,006,112 bytes | `d7df803c87fd9566c706449e82bff9bc9d4f230417be33d40e271a2d2f13f78e` |
| Optimizer state | `cd06e98bc25ef659bb788a7ff147de2a2ac2f275392a0e9dd82a0c95e54e134d` |
| Candidate version manifest | `022b2a689ceee30c7ac942e1d8c7dfd4210e337cc9e25be4784d6b6c0250ba76` |

In `/mnt/fast_cache/work/pcc-qwen4-integration/vllm-bf16-torch-lora.QItzyK`
the recorded commands are `bash features.sh`, `bash train-compare.sh features
real-jobs` and `CUDA_VISIBLE_DEVICES=-1 bash env.sh -m
tools.test_qwen4_pytorch_lora features real-jobs`. Repeated capture
requires a new output directory. The training and negative-control
receipts are `real-training.json` and `real-negative.json`.

After training, all 33 base shards were reread and SHA-256 checked
against the before-training manifest. Their combined size was
113,646,722,552 bytes. The configuration and tokenizer also matched.
A separate readback verified the complete factor, optimizer and PEFT
files in each of the three training outputs, the first-step parent of
the resumed run and the digest of each published candidate manifest.
The receipt gives the feature capture's source and the exact training
module hashes from the host.
[Frozen-weight, optimizer and candidate verification](https://github.com/CC-David-CC/Private_Context_COW/blob/qwen4-35b-a3b-integration/experimental/branching_context/evidence/runs/qwen4-vllm-frozen-bf16-head-lora-training-20261205.json)

## Serving gate

The BF16 text worker at `5cc4e178ec0ef7548bdaf9021c691239209c1859` loads
the selected PEFT files through vLLM's LoRA manager and includes their
digest in PCC's model contract. The test uses MTP off. The independent
limit on each held-out frontier is 0.05 maximum absolute error and
0.005 RMS across all 248,320 logits, with finite values and matching
top token. A fresh GPU worker must restore the interrupted snapshot
with zero prefix forwards and match the frontier, the five continuation
IDs and every full row. An adapter-free worker must refuse the snapshot
before a forward. The trainer's retry results do not exercise these
vLLM serving paths.
