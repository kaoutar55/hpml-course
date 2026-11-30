# Lecture 9: quantization and pruning

- `demo/HPML_2026_L9_Demo.ipynb`: the demo notebook, without outputs. It measures the ideas from the lecture on a real model: number formats and why FP8 and FP4 need a scale, the affine map with a scale and a zero point, per-tensor, per-channel and per-group scales, clipping, outlier channels in a real LLM, 4-bit weights with round-to-nearest, an AWQ-style scaling and GPTQ, 8-bit weights and activations with SmoothQuant, magnitude against Wanda pruning (unstructured and 2:4), and what a GPU actually runs faster: weight-only INT8 and INT4, FP8 and 2:4 sparsity at decode and prefill sizes, and a full 7B model.
- `demo/HPML_2026_L9_Demo_executed_H100.ipynb`: the same notebook run on one NVIDIA H100 80GB. All outputs saved, with notes that interpret the measured numbers.

**Run first.** Read the executed copy. Then run Sections 1 to 7 yourself on Colab and compare your numbers with the saved ones.

**Hardware.** Every cell that needs a particular GPU feature checks for it first and, if it is missing, tells you to read the saved H100 output instead.

| Material | Needs |
|---|---|
| Sections 1 to 7: formats, affine map, granularity, outliers, GPTQ, AWQ, SmoothQuant, pruning (quality) | one GPU (Colab's free T4 works) |
| Section 8: weight-only INT8 and INT4 kernels | partly on a T4; fully on L4, A100 or H100 |
| Section 8: FP8 matrix multiply | L4 or H100 (FP8 Tensor Cores) |
| Section 8: 2:4 sparse matrix multiply | A100, L4 or H100 |
| Section 8: the 7B model | 24 GB or more (L4, A100, H100) |
| FP4 (NVFP4, MXFP4) in hardware | Blackwell (B200); the notebook emulates it |

The T4 has no BF16, so on a T4 the notebook uses FP16. Timings belong to the GPU they were measured on: compare speedup ratios with the saved H100 run, not milliseconds. The models (Qwen2.5-0.5B and Qwen2.5-7B-Instruct) and WikiText-2 download from Hugging Face without a token.
