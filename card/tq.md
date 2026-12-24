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
- trellis-quantization
- strix-halo
---

<p align="center"><img src="assets/sakura-logo.svg" alt="Sakura" width="560" /></p>

# Sakura · Hy4.1-flash TQK7 (GGUF, experimental)

[Tencent Hy4.1 flash](https://huggingface.co/tencent/Hy4.1-flash) (155.5B backbone, about 11B active per token) as **one file of @@GB@@ GB** (@@GIB@@ GiB) for machines with about **40 GiB of GPU memory**. The experts are stored in trellis codes at 1.875 bits per weight. Text only. Independent community release, not an official release of Tencent.

> **This file does not load in upstream llama.cpp, LM Studio or Ollama.** It needs a small [patch for llama.cpp b13683](https://github.com/gtotaro86-ai/sakura-cloud-builds/tree/tq-runtime/tq-runtime) that adds the trellis type TQK7.

## Which hardware?

| GPU memory | Works? |
|---|---|
| 32 GB | No, the weights alone are larger |
| 40 GiB | Tight, see the memory row below |
| 48 GB (one card or 2× 24 GB) | Yes, with room for more context |
| AMD Strix Halo with 64 GB | Yes, with about 40 GiB given to the GPU. This is what the file was made for |

| Memory, from the loader | Weights | Context cache | Sum without compute buffers |
|---|---:|---:|---:|
| 32k context | @@GIB@@ GiB | @@KV32@@ GiB | @@SUM32@@ GiB |
| 64k context | @@GIB@@ GiB | @@KV64@@ GiB | @@SUM64@@ GiB |

Compute buffers on the GPU come on top, usually a few hundred MB up to about 2 GB. **We have not tested these machines** and have not measured speed. With more memory, the [standard files](https://huggingface.co/webmp3/Sakura-Hy4.1-flash-GGUF) from Q2_K (56.8 GB) up are the better choice.

## Run it

You also need the shared n-gram table (35.6 GB, stays on the SSD). It is stored once, in the [main repository](https://huggingface.co/webmp3/Sakura-Hy4.1-flash-GGUF).

```sh
hf download @@REPO@@ @@NAME@@ --local-dir hy41
hf download webmp3/Sakura-Hy4.1-flash-GGUF Sakura-Hy4.1-flash-NGRAM-IQ4_NL.gguf --local-dir hy41

llama-server \
  -m hy41/@@NAME@@ \
  --ple hy41/Sakura-Hy4.1-flash-NGRAM-IQ4_NL.gguf \
  -ngl 999 -fa on --jinja -c 32768 -np 1 --temp 0.9 --top-p 1.0
```

Build steps for the patched llama.cpp (CPU and Vulkan) are [here](https://github.com/gtotaro86-ai/sakura-cloud-builds/tree/tq-runtime/tq-runtime). The OpenAI-compatible API is at `http://127.0.0.1:8080/v1`. Reasoning effort is `high` (default) or `no_think`:

```json
{"chat_template_kwargs": {"reasoning_effort": "no_think"}}
```

## Benchmarks of the original model

@@BENCH@@## The model at a glance

@@GLANCE@@## How it was made

| Part | Format | Error (relative, squared) |
|---|---|---:|
| Experts, gate | TQK7, 1.875 bits | @@GATE@@ |
| Experts, up | TQK7, 1.875 bits | @@UP@@ |
| Experts, down | TQK7, 1.875 bits | @@DOWN@@ |
| Everything else | as in our Q5_K_M (Q5_K and Q6_K) | |

The experts are rotated with a normalized Hadamard transform in blocks of 128 and then trellis-coded. Format, codebook and kernels are the work of [AgentionAI](https://github.com/agentionai/llama.cpp) (MIT). **The encoder is our own, not AgentionAI's production encoder**, so quality can differ from their Gyro files. The other tensors use [Xylolabs' importance matrix](https://huggingface.co/Xylolabs/Hy4-flash-GGUF) of the predecessor Hy4-flash.

## What was tested

@@OK@@ of @@OF@@ short prompts (English, German, counting, Python) were answered correctly on a CPU before the upload. **Not measured:** KL divergence, benchmarks, tool calling, long context, and anything on a real GPU. At this size, expect clearly lower quality than Q4 and up.

## Limits

- Text only. There is no vision projector, although the original model accepts images.
- The original's DFly2.1 draft layers for faster generation are not included.

## License

[Tencent Hy License](LICENSE), as the original model. **Changed files:** the weights were converted to GGUF and quantized by webmp3. The model belongs to Tencent.

<sub>SHA-256 of `@@NAME@@`: `@@SHA@@`. Original model commit `0db369642c550cab91645d0c4a6bc1739da2ac0c`.</sub>
