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

## Pipeline loader on the same graph baseline

The in-place test passed in two independent H100 runs with the values above.
The final BF16 parity module also passed all 25 tests, including this regression
and the other cases sharing its fixture. A separate process used the real candidate `Pi05Pipeline.load_weights` in a separate
checkout. It passed the checkpoint key `action_out_proj.bias` and a CPU tensor
through an iterator on each update. The loader returned
`{"model.action_out_proj.bias"}` for B and for restored A. The test also read
back the live tensor after both calls. The object and address stayed fixed.

| Pipeline loader stage | Graph vs fused eager, relative L2 | Max absolute | Embed / prefix / denoise replays |
| --- | ---: | ---: | --- |
| A | 0 | 0 | 1 / 1 / 4 |
| B | 0 | 0 | 1 / 1 / 4 |
| A restored | 0 | 0 | 1 / 1 / 4 |

The eager B/A difference was again 13.702938 relative L2 and 6.4315199 maximum
absolute. Both restored chunks matched initial A bit for bit. All three original
CUDA Graph handles continued replaying across both loader calls.

The candidate came from [#11466 at e8e1ab7](https://github.com/vllm-project/vllm-omni/pull/11466/commits/e8e1ab73170aac693c724889405a9b6624d7d22b).
Its full diff failed `git apply --check` on the #8202 baseline, at
`pipeline_pi05.py:95` (constructor around tokenizer, model and graph setup),
`diffusion_worker.py:1165`, `async_omni.py:1817` and
`weight_transfer_api.py:106` (hunk positions in the candidate's base).
The single pipeline loader hunk applied cleanly. The source of both
`Pi05Pipeline.load_weights` and its delegated `Pi05ForActionPrediction.load_weights`
matched the candidate byte for byte. This exercise covers a streamed tensor at
the model loader entry point. The WTE server, transport and worker lifecycle
were outside the run.

Run the following from this branch, with the checkpoint and GPU environment
from the preceding section. The hunk coordinates refer to the pinned diff.

```bash
loader=e8e1ab73170aac693c724889405a9b6624d7d22b
pipe=vllm_omni/diffusion/models/pi/pi05/pipeline_pi05.py
git worktree add --detach ../pi05-loader-check HEAD
cd ../pi05-loader-check
git fetch --depth=3 https://github.com/aoshen02/vllm-omni.git "$loader"
git diff --no-ext-diff --diff-algorithm=myers -U3 "$loader~2" "$loader" -- "$pipe" |
  awk '/^@@ / { seen=1; keep=($2=="-180,10") } !seen || keep' > ../pi05-loader-only.patch
git apply --check ../pi05-loader-only.patch && git apply ../pi05-loader-only.patch
PI05_RELOAD_METHOD=load_weights python -m pytest -o addopts= -vs \
  tests/diffusion/models/pi05/test_pi05_cuda_graph_parity.py::test_cuda_graph_replays_updated_weights
```

The [generic graph proposal #11129 at 8089902](https://github.com/vllm-project/vllm-omni/pull/11129/commits/80899027e5035f0f8edf784d5c90ba6c39a0553e)
passes `model.actions_from_noise` to `build_denoise_graph_runner` under
`diffusion_use_graph`. It captures the prefix and whole denoise loop together
after the noise draw. It was inspected in source. All H100 replay counts here
belong to #8202's three-region implementation.
