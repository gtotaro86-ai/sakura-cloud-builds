---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
language:
- en
- zh
base_model: inclusionAI/Agent-Venus-125BA6B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
- gguf
- quantization
- sakura
- trellis-quantization
- strix-halo
- moe
- agent
- computer-use
---

<p align="center"><img src="assets/sakura-logo.svg" alt="Sakura" width="560" /></p>

# Sakura · Agent-Venus-125BA6B TQ (GGUF, experimental)

A 125B agent model for machines with about **38 GB of GPU memory**: [Agent-Venus-125BA6B](https://huggingface.co/inclusionAI/Agent-Venus-125BA6B) as **one file of @@GB@@ GB**. The experts are stored in trellis codes at about 2 bits per weight. Independent community release, not an official release of the original authors.

> **This file does not load in upstream llama.cpp.** It needs a runtime with AgentionAI's trellis types (TQ2_T, TQK7), such as [agentionai/llama.cpp](https://github.com/agentionai/llama.cpp).

## Which hardware?

| GPU memory | Works? |
|---|---|
| 32 GB | No, the weights alone are larger |
| 38 to 40 GB | Yes, about 35 GB at 64k context |
| 48 GB (one card or 2× 24 GB) | Yes, with room for more context |
| AMD Strix Halo with 64 GB | Yes, this is what the file was made for |

Calculated from the file size and published figures for similar files. **We have not measured memory or speed.** With more than 64 GB of GPU memory, the [standard files](https://huggingface.co/webmp3/Sakura-Agent-Venus-125BA6B-GGUF) are the better choice.

## Run it

You also need the shared n-gram table (28.8 GB, stays on the SSD) and, for images, the projector. Both are in the [main repository](https://huggingface.co/webmp3/Sakura-Agent-Venus-125BA6B-GGUF).

```sh
hf download @@REPO@@ @@NAME@@ --local-dir venus
hf download webmp3/Sakura-Agent-Venus-125BA6B-GGUF Sakura-Agent-Venus-125BA6B-NGRAM-IQ4_NL.gguf mmproj-Sakura-Agent-Venus-125BA6B-F16.gguf --local-dir venus

llama-server \
  -m venus/@@NAME@@ \
  --model-ple venus/Sakura-Agent-Venus-125BA6B-NGRAM-IQ4_NL.gguf \
  --mmproj venus/mmproj-Sakura-Agent-Venus-125BA6B-F16.gguf \
  -ngl 999 -fa on --jinja -c 65536 -ctk q8_0 -ctv q8_0 --temp 1.0 --top-p 0.95 --top-k 20
```

In this runtime the option is called `--model-ple`, not `--ple`. The OpenAI-compatible API is at `http://127.0.0.1:8080/v1`.

**An agent acts on your computer.** Start it with limited rights and check what it is allowed to do.

## Benchmarks of the original model

@@BENCH@@
## How it was made

| Part | Format | Error (relative, squared) |
|---|---|---:|
| Experts, gate | TQK7, 1.875 bits | @@GATE@@ |
| Experts, up | TQK7, 1.875 bits | @@UP@@ |
| Experts, down | TQ2_T, 2.125 bits | @@DOWN@@ |
| Everything else | Q6_K or better | |

The experts are rotated with a normalized Hadamard transform in blocks of 128 and then trellis-coded. Format and codebook are AgentionAI's (MIT). **The encoder is our own, not AgentionAI's production encoder**, so quality can differ from their Gyro files. The other tensors use [Unsloth's importance matrix](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) of the base model Qwen3.8-Flash-Next.

## What was tested

Two short prompts (English and German) were answered correctly on a CPU before the upload. **Not measured:** KL divergence, benchmarks, tool calling, computer use, image input and GPU speed. The draft head (MTP) is not included.

## License

[Qwen Community License 1.0](LICENSE), as the original model. Companies that offer the model as a service need a separate license from Qwen. **Changed files:** the weights were converted to GGUF and quantized by webmp3.

<sub>SHA-256 of `@@NAME@@`: `@@SHA@@`. Original model commit `bd86ac0f7238102bee291d7cc6e6057868b6cf92`.</sub>
