# Reproducibility

vLLM does not guarantee the reproducibility of the results by default, for the sake of performance. To achieve
reproducible results:

- In offline mode, you can either set `VLLM_ENABLE_V1_MULTIPROCESSING=0` which makes scheduling deterministic,
  or enable [batch invariance](../features/batch_invariance.md) to make the outputs insensitive to scheduling.
- In online mode, you can only enable [batch invariance](../features/batch_invariance.md).

Example: [examples/rl/batch_invariance/reproducibility_offline.py](../../examples/rl/batch_invariance/reproducibility_offline.py)

!!! warning

    Setting `VLLM_ENABLE_V1_MULTIPROCESSING=0` will change the random state of user code 
    (i.e. the code that constructs [LLM][vllm.LLM] class).

!!! note

    Even with the above settings, vLLM only provides reproducibility
    when it runs on the same hardware and the same vLLM version.

## Setting the global seed

The `seed` parameter in vLLM is used to control the random states for various random number generators.

If a specific seed value is provided, the random states for `random`, `np.random`, and `torch.manual_seed` will be set accordingly.

### Default Behavior

In V1, the `seed` parameter defaults to `0` which sets the random state for each worker, so the results will remain consistent for each vLLM run even if `temperature > 0`.

It is impossible to un-specify a seed for V1 because different workers need to sample the same outputs
for workflows such as speculative decoding. For more information, see: <https://github.com/vllm-project/vllm/pull/17929>

!!! note

    The random state in user code (i.e. the code that constructs [LLM][vllm.LLM] class) is updated by vLLM 
    only if the workers are run in the same process as user code, i.e.: `VLLM_ENABLE_V1_MULTIPROCESSING=0`.

    By default, `VLLM_ENABLE_V1_MULTIPROCESSING=1` so you can use vLLM without having to worry about
    accidentally making deterministic subsequent operations that rely on random state.

## Comparing Qwen4 BF16 routed experts with PyTorch

For single-GPU numerical debugging, use
`--additional-config '{"qwen4_bf16_reference_experts":true}'` with
`--enforce-eager --moe-backend triton --max-num-seqs 1` and unquantized
BF16 Qwen4 weights. This mode uses vLLM's gate and routing decisions.
If an expert receives seven tokens, its two BF16 matrix multiplies use
exactly seven rows. Padding can make cuBLAS choose a different reduction
and change the rounding of a real row. The mode also rounds each expert's
weighted output to BF16 and adds contributions in ascending expert order.

The evaluator prepares CUDA graphs for the row counts allowed by
`--max-num-batched-tokens`. Choose a small token budget for short
diagnostics to limit startup time and memory. The option concerns routed
expert arithmetic. Attention, the shared expert and recurrent layers
still use their configured implementations.
