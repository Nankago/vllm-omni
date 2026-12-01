# π0.5 CUDA Graph weight-update regression

## In-place update on one H100

Graph baseline: [vllm-omni #8202 at cac807b](https://github.com/vllm-project/vllm-omni/pull/8202/commits/cac807b063b0d1c5e87f9d60bd570b9baed0e556).
One `Pi05Pipeline` in the deployed mixed-BF16 layout, batch 1, three camera views,
observation seed 0, four denoising steps, and a fresh CUDA noise generator seeded
with 26 on every call. During fixture setup the model captures its three regions.
The test keeps those graph handles alive throughout and saves each action chunk
on the CPU. Its control disables graphs while keeping the fused kernels enabled.

On an NVIDIA H100 80GB HBM3 (SM90), the test changed all 32 FP32 entries of
`action_out_proj.bias` to their original value plus 4, then restored them with
`copy_`. The parameter and its data pointer stayed identical. Each comparison
uses the entire 1 × 50 × 32 action chunk.

| Weights | Graph vs fused eager, relative L2 | Graph vs fused eager, max absolute | Embed / prefix / denoise replays |
| --- | ---: | ---: | --- |
| A | 0 | 0 | 1 / 1 / 4 |
| B | 0 | 0 | 1 / 1 / 4 |
| A restored | 0 | 0 | 1 / 1 / 4 |

Fused eager B vs initial A had relative L2 **13.702938** and maximum absolute
difference **6.4315199**. The BF16 parity bounds are 0.025 and 0.05,
respectively. Restored A was bitwise equal to initial A on each path. Replay
counts are per-call deltas of the model's counters incremented after each
successful region replay.

## Reproduction

Use Python 3.12.3, vLLM 0.34.0 (g62d4bc3c7), PyTorch 2.14.0+cu130,
Transformers 5.22.0, Triton 3.8.0 and pytest 9.1.1. The measured run used
CUDA runtime 13.0, nvcc 13.4.59 and NVIDIA driver 580.126.20. From the root
of this checkout, prepare a directory outside the repository on a machine
with the project and its test dependencies installed.

```bash
export PI05_PARITY_MODEL_PATH="$(mktemp -d)"
rev=22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0
hf download lerobot/pi05_base config.json model.safetensors \
  policy_preprocessor.json policy_postprocessor.json \
  --revision "$rev" --local-dir "$PI05_PARITY_MODEL_PATH"

curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o "$PI05_PARITY_MODEL_PATH/tokenizer.model"
echo '{"tokenizer_class":"GemmaTokenizer","add_bos_token":true,"add_eos_token":false}' \
  > "$PI05_PARITY_MODEL_PATH/tokenizer_config.json"
(cd "$PI05_PARITY_MODEL_PATH" && sha256sum -c <<'SHA'
0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f  model.safetensors
8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6  tokenizer.model
SHA
)

export CUDA_VISIBLE_DEVICES=0  # select one available H100
export HF_HUB_OFFLINE=1 PI05_CUDA_GRAPH_PARITY_DTYPES=bfloat16
python -m pytest -o addopts= -vs \
  tests/diffusion/models/pi05/test_pi05_cuda_graph_parity.py::test_cuda_graph_replays_updated_weights
```

The public Google Big Vision SentencePiece file has the same digest as
`google/paligemma-3b-pt-224`'s `tokenizer.model` at
`35e4f46485b4d07967e7e9935bc3786aad50687c`. For this observation the local
Transformers tokenizer produced the same IDs as native SentencePiece with BOS
and right padding. There are 134 live tokens out of 200. The SHA256 of the
padded little-endian int64 IDs is
`2cd68a49df9313ae16aca84fda9b79f0a64a4a98d430a684b298fba9578ae7c5`.
