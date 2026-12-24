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
- moe
- agent
- computer-use
- tool-use
- multimodal
- imatrix
- llama.cpp
---

<p align="center"><img src="assets/sakura-logo.svg" alt="Sakura" width="560" /></p>

# Sakura · Agent-Venus-125BA6B (GGUF)

[中文说明](README_zh.md)

[Agent-Venus-125BA6B](https://huggingface.co/inclusionAI/Agent-Venus-125BA6B) by the Venus Team of Ant Group is an agent model for tools, files, browsers and desktop control. It is built on Qwen3.8-Flash-Next (125B parameters, 6B active per token, mixture of experts, image input). Here it comes in five sizes from **Q2_K to Q6_K** for llama.cpp. Independent community release, not an official release of the original authors.

**The n-gram table is stored once and shared by all sizes.** It stays on your SSD and does not need GPU memory. You always need all parts of **one** size plus `Sakura-Agent-Venus-125BA6B-NGRAM-IQ4_NL.gguf`. For images, add the `mmproj` file.
@@TQ@@
## Which file for which hardware?

| Quant | Parts | Weights in GPU memory | With 32k context, about | Fits on, for example |
|---|---:|---:|---:|---|
| **Q2_K** | 2 | 53.8 GB | 59 GB | 2× RTX 5090, 3× RTX 3090 / 4090, 96 GB Mac |
| **Q3_K_M** | 2 | 67.4 GB | 73 GB | RTX PRO 6000 (96 GB), 4× RTX 3090 / 4090, Strix Halo or DGX Spark with 128 GB |
| **Q4_K_M** | 2 | 86.2 GB | 92 GB | RTX PRO 6000 (tight), 4× RTX 5090, Strix Halo or DGX Spark with 128 GB |
| **Q5_K_M** | 3 | 98.1 GB | 104 GB | 4× RTX 5090, DGX Spark or Strix Halo with 128 GB (tight), 192 GB Mac |
| **Q6_K** | 3 | 115.7 GB | 121 GB | 2× RTX PRO 6000, 2× H100 80 GB, 192 GB Mac |

Add 28.8 GB of SSD space for the shared n-gram table and 0.9 GB for the vision projector.

**Not enough GPU memory?** This is a mixture of experts, so the experts can stay in system RAM: add `--n-cpu-moe 48` and lower the number until your GPU is full. GPU memory and RAM together should be larger than the weights. Q2_K then suits a 24 GB card with 64 GB of RAM.

The hardware column is calculated from the file sizes with a rough allowance for context and buffers. **We have not tested these machines.**

## Run it

Use llama.cpp **b13683 or newer** (the build used here). Download one size, the table and the projector:

```sh
hf download webmp3/Sakura-Agent-Venus-125BA6B-GGUF --include "*Q4_K_M*" "*NGRAM*" "mmproj*" --local-dir venus

llama-server \
  -m venus/Sakura-Agent-Venus-125BA6B-Q4_K_M-00001-of-00002.gguf \
  --ple venus/Sakura-Agent-Venus-125BA6B-NGRAM-IQ4_NL.gguf \
  --mmproj venus/mmproj-Sakura-Agent-Venus-125BA6B-F16.gguf \
  --jinja -c 32768 --temp 1.0 --top-p 0.95 --top-k 20
```

Load only the first part, llama.cpp finds the others in the same folder. **Without `--ple` the model does not load.** Then open http://127.0.0.1:8080 or point your agent at the OpenAI-compatible API at `http://127.0.0.1:8080/v1`. The sampling values are the defaults of the original model.

LM Studio, Ollama and other apps bundle their own llama.cpp. They need a version that supports this model **and** a way to pass the separate table. We have not tested any of them.

**An agent acts on your computer.** Start it with limited rights and check what it is allowed to do. The safety results below were measured on the original model, not on these files.

## Benchmarks of the original model

@@BENCH@@
## What was tested

| File | Inference test |
|---|---|
| Q2_K + n-gram table | Loaded and run on a CPU, two short prompts right (English and German) |
| Q3_K_M, Q4_K_M, Q5_K_M, Q6_K | Not run, too large for the build machine. Made by the same code |
| Vision projector | Converted with the official llama.cpp converter, image input not tested |

**Not measured:** KL divergence, benchmarks, tool calling, computer use, long context and speed.

## Limits

- The importance matrix comes from the **base model** Qwen3.8-Flash-Next, not from Agent-Venus.
- The built-in draft block (MTP) has no matrix data. It is kept at Q4_K or better.

## License

[Qwen Community License 1.0](LICENSE), as the original model. Companies that offer the model as a service need a separate license from Qwen. **Changed files:** the weights were converted to GGUF and quantized by webmp3. The model belongs to its original authors.

<details>
<summary>Technical details: versions, hashes, how it was made</summary>

- Original model commit: `bd86ac0f7238102bee291d7cc6e6057868b6cf92`, read with the official llama.cpp converter (BF16).
- Tensor types: chosen by the unmodified `llama-quantize` of llama.cpp b13683, with hyper-connection tensors at Q8_0. The rows were converted with its ggml library, one tensor at a time.
- Importance matrix: [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF). Thanks to Unsloth for publishing it.
- N-gram table: IQ4_NL.
- Every file's SHA-256 was compared with the Hub after the upload.

| File | Bytes | SHA-256 |
|---|---:|---|
@@HASHES@@

</details>
