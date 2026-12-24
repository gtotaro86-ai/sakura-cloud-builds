<p align="center"><img src="assets/sakura-logo.svg" alt="Sakura" width="560" /></p>

# 樱花 Sakura · Agent-Venus-125BA6B（GGUF）

[English version](README.md)

蚂蚁集团 Venus 团队的智能体模型 [Agent-Venus-125BA6B](https://huggingface.co/inclusionAI/Agent-Venus-125BA6B)，面向工具、文件、浏览器和桌面操作，基于 Qwen3.8-Flash-Next（1250 亿参数，每个 token 激活 60 亿，支持图像输入）。这里提供五种 llama.cpp 量化大小。独立的社区版本，并非原作者官方发布。

**N-gram 表只存放一份，供所有大小共用。**它留在固态硬盘上，不占用显存。您需要某一种大小的全部分片，以及 `Sakura-Agent-Venus-125BA6B-NGRAM-IQ4_NL.gguf`（28.8 GB）。使用图像时还需 `mmproj` 文件。

## 如何选择

| 量化 | 分片 | 权重所需显存 | 32k 上下文时约 | 适用硬件示例 |
|---|---:|---:|---:|---|
| **Q2_K** | 2 | 53.8 GB | 59 GB | 2× RTX 5090、3× RTX 3090/4090、96 GB Mac |
| **Q3_K_M** | 2 | 67.4 GB | 73 GB | RTX PRO 6000（96 GB）、4× RTX 3090/4090、128 GB Strix Halo 或 DGX Spark |
| **Q4_K_M** | 2 | 86.2 GB | 92 GB | RTX PRO 6000（紧张）、4× RTX 5090、128 GB Strix Halo 或 DGX Spark |
| **Q5_K_M** | 3 | 98.1 GB | 104 GB | 4× RTX 5090、128 GB DGX Spark 或 Strix Halo（紧张）、192 GB Mac |
| **Q6_K** | 3 | 115.7 GB | 121 GB | 2× RTX PRO 6000、2× H100 80 GB、192 GB Mac |

硬件一栏根据文件大小估算，**未在这些机器上实测**。显存不足时，可用 `--n-cpu-moe` 将部分专家层放在内存中。

## 运行

需要 llama.cpp **b13683 或更新版本**。

```sh
hf download webmp3/Sakura-Agent-Venus-125BA6B-GGUF --include "*Q4_K_M*" "*NGRAM*" "mmproj*" --local-dir venus

llama-server \
  -m venus/Sakura-Agent-Venus-125BA6B-Q4_K_M-00001-of-00002.gguf \
  --ple venus/Sakura-Agent-Venus-125BA6B-NGRAM-IQ4_NL.gguf \
  --mmproj venus/mmproj-Sakura-Agent-Venus-125BA6B-F16.gguf \
  --jinja -c 32768 --temp 1.0 --top-p 0.95 --top-k 20
```

只需加载第一个分片。**缺少 `--ple` 时模型无法加载。**

## 测试与限制

- Q2_K 与 N-gram 表已在 CPU 上实际运行，两个简短提示回答正确。其余大小由同一流程生成，但未运行；图像输入未测试。
- 未测量 KL 散度、基准成绩、工具调用、电脑操作和速度。
- 重要性矩阵来自**基础模型** Qwen3.8-Flash-Next（[Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)），而非 Agent-Venus。

原始模型的基准成绩见[英文说明](README.md)，这些成绩不代表本仓库的量化文件。

## 许可证

[Qwen Community License 1.0](LICENSE)，与原始模型相同。权重由 webmp3 转换为 GGUF 并量化，模型归原作者所有。
