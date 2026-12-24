---
license: other
license_name: tencent-hy-license
license_link: LICENSE
language:
- en
- zh
base_model: tencent/Hy4.1-flash
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
tags:
- gguf
- quantization
- sakura
- moe
- hunyuan
- hy4.1-flash
- engram
- imatrix
- llama.cpp
---

<p align="center"><img src="assets/sakura-logo.svg" alt="Sakura" width="560" /></p>

# Sakura · Hy4.1-flash (GGUF)

[中文说明](README_zh.md)

[Tencent Hy4.1 flash](https://huggingface.co/tencent/Hy4.1-flash) (220B parameters, of which 64B are an n-gram table, about 12B active per token, mixture of experts) in five sizes from **Q2_K to Q6_K** for llama.cpp. Independent community release, not an official release of Tencent. Text only.

**The n-gram (Engram) table is stored once and shared by all sizes.** It stays on your SSD and does not need GPU memory. You always need two things: all parts of **one** size, plus `Sakura-Hy4.1-flash-NGRAM-IQ4_NL.gguf`.

## Which file for which hardware?

| Quant | Parts | Weights in GPU memory | With 32k context, about | Fits on, for example |
|---|---:|---:|---:|---|
| **Q2_K** | 2 | 56.8 GB | 62 GB | 2× RTX 5090 (tight), 3× RTX 3090 / 4090, 96 GB Mac |
| **Q3_K_M** | 2 | 74.3 GB | 80 GB | RTX PRO 6000 (96 GB), 4× RTX 3090 / 4090, Strix Halo or DGX Spark with 128 GB |
| **Q4_K_M** | 3 | 94.1 GB | 100 GB | 4× RTX 5090, DGX Spark or Strix Halo with 128 GB (tight), 192 GB Mac |
| **Q5_K_M** | 3 | 110.5 GB | 116 GB | 2× RTX PRO 6000, 2× H100 80 GB, 192 GB Mac |
| **Q6_K** | 3 | 127.9 GB | 134 GB | 2× RTX PRO 6000, 2× H100 80 GB, 192 GB Mac |

Add 35.6 GB of SSD space for the shared n-gram table.

**Not enough GPU memory?** This is a mixture of experts, so the experts can stay in system RAM: add `--n-cpu-moe 41` and lower the number until your GPU is full. GPU memory and RAM together should be larger than the weights. Q2_K then suits a 24 GB card with 64 GB of RAM.

The hardware column is calculated from the file sizes with a rough allowance for context and buffers. **We have not tested these machines.**

## Run it

Use llama.cpp **b13683 or newer** (the build used here). Download one size and the table:

```sh
hf download webmp3/Sakura-Hy4.1-flash-GGUF --include "*Q4_K_M*" "*NGRAM*" --local-dir hy41

llama-server \
  -m hy41/Sakura-Hy4.1-flash-Q4_K_M-00001-of-00003.gguf \
  --ple hy41/Sakura-Hy4.1-flash-NGRAM-IQ4_NL.gguf \
  --jinja -c 32768 --temp 0.9 --top-p 1.0
```

Load only the first part, llama.cpp finds the others in the same folder. **Without `--ple` the model does not load.** Then open http://127.0.0.1:8080 or use the OpenAI-compatible API at `http://127.0.0.1:8080/v1`.

Tencent recommends temperature 0.9 and top_p 1.0. Reasoning effort is `high` (default) or `no_think` for direct answers:

```json
{"chat_template_kwargs": {"reasoning_effort": "no_think"}}
```

LM Studio, Ollama and other apps bundle their own llama.cpp. They need a version with Hy4 flash support **and** a way to pass the separate table. We have not tested any of them.

## Benchmarks of the original model

Published by Tencent on the [original model card](https://huggingface.co/tencent/Hy4.1-flash). **They describe the unquantized model, not these files.** Quantized files score lower; by how much, we have not measured.

**Computer use (instruct model, higher is better)**

| Benchmark | Hy4.1 flash | Hy4 flash |
|---|---:|---:|
| OSWorld 2.1, task success | **74.9 %** | 68.1 % |

**Pretrained base model, few-shot (higher is better)**

| Area | Benchmark | Hy4.1 flash Base | Hy4 Base | Hy3 preview Base | DeepSeek-V4-flash-Base | DeepSeek-V4-Pro-Base |
|---|---|---:|---:|---:|---:|---:|
| Knowledge | MMLU | 88.7 | **91.6** | 87.5 | 89.7 | 91.1 |
| | MMLU-Pro | 71.1 | **73.9** | 65.8 | 68.6 | 73.4 |
| | SuperGPQA | 57.8 | **62.7** | 52.3 | 52.5 | 54.8 |
| | SimpleQA | 37.5 | **57.2** | 26.4 | 31.3 | 52.1 |
| Reasoning | HellaSwag (subset) | 85.2 | **87.1** | 85.7 | 85.1 | 86.8 |
| | ARC-Challenge | 95.0 | **97.3** | 96.0 | **97.3** | 97.0 |
| | KOR-Bench | 54.7 | **57.6** | 54.6 | 53.4 | 55.4 |
| Math | U-MATH | 69.8 | **71.6** | 60.9 | 57.4 | 64.8 |
| | OCW Courses | 64.0 | 66.7 | 62.6 | 63.3 | **68.2** |
| Code | MBPP-plus | 73.7 | 74.0 | 77.4 | 76.8 | **79.1** |
| Languages | Belebele (5 languages, incl. German) | 93.8 | 95.0 | 94.2 | 94.4 | **95.2** |
| | INCLUDE | 82.8 | **88.1** | 84.3 | 84.0 | 84.3 |

A selection of Tencent's table. These rows are for the **base model before instruction training**, so they do not tell you how the chat model performs. Tencent notes that the base model sometimes misses the expected answer format, which can distort scores.

## The model at a glance

| | |
|---|---|
| Parameters | 155.5B backbone + 63.5B n-gram table |
| Active per token | 11.3B (text) |
| Layers | 42 (1 dense, 41 mixture of experts) |
| Experts | 512 per layer, 16 active, plus 1 shared |
| Attention | sparse and sliding-window layers, 1:3 |
| Context | up to 1M tokens (original model) |

## What was tested

| File | Inference test |
|---|---|
| Q2_K + n-gram table | Loaded and run on a CPU, 4 of 4 short prompts right (English, German, counting, Python) |
| Q3_K_M, Q4_K_M, Q5_K_M, Q6_K | Not run, too large for the build machine. Made by the same code |

In an earlier check, Q2_K continued an open German sentence with a blank line to fill in instead of the answer. The final check used clearer prompts.

**Not measured:** KL divergence, benchmarks, tool calling, long context and speed.

## Limits

- Text only. There is no vision projector here, although the original model accepts images.
- The original's DFly2.1 draft layers for faster generation are not included.
- The importance matrix comes from the **predecessor** Hy4-flash, not from Hy4.1-flash.

## License

[Tencent Hy License](LICENSE), as the original model. **Changed files:** the weights were converted to GGUF and quantized by webmp3. The model belongs to Tencent.

<details>
<summary>Technical details: versions, hashes, how it was made</summary>

- Original model commit: `0db369642c550cab91645d0c4a6bc1739da2ac0c`, read with the official llama.cpp converter (BF16).
- Tensor types: chosen by the unmodified `llama-quantize` of llama.cpp b13683. The rows were converted with its ggml library, one tensor at a time. On a small test model this procedure was byte-identical to `llama-quantize` for all five sizes.
- Importance matrix: [Xylolabs/Hy4-flash-GGUF](https://huggingface.co/Xylolabs/Hy4-flash-GGUF). Thanks to Xylolabs for publishing it.
- N-gram table: IQ4_NL.
- Every file's SHA-256 was compared with the Hub after the upload.

| File | Bytes | SHA-256 |
|---|---:|---|
@@HASHES@@

</details>
