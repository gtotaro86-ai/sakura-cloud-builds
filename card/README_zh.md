<p align="center"><img src="assets/sakura-logo.svg" alt="Sakura" width="560" /></p>

# 樱花 Sakura · Hy4.1-flash（GGUF）

[English version](README.md)

[腾讯 Hy4.1 flash](https://huggingface.co/tencent/Hy4.1-flash)（共 2200 亿参数，其中 640 亿为 N-gram 表，每个 token 约激活 120 亿）的 llama.cpp 量化版本，共五种大小。独立的社区版本，并非腾讯官方发布。仅支持文本。

**N-gram（Engram）表只存放一份，供所有大小共用。**它留在固态硬盘上，不占用显存。您需要下载某一种大小的全部分片，以及 `Sakura-Hy4.1-flash-NGRAM-IQ4_NL.gguf`（35.6 GB）。

## 如何选择

| 量化 | 分片 | 权重所需显存 | 32k 上下文时约 | 适用硬件示例 |
|---|---:|---:|---:|---|
| **Q2_K** | 2 | 56.8 GB | 62 GB | 2× RTX 5090（紧张）、3× RTX 3090/4090、96 GB Mac |
| **Q3_K_M** | 2 | 74.3 GB | 80 GB | RTX PRO 6000（96 GB）、4× RTX 3090/4090、128 GB Strix Halo 或 DGX Spark |
| **Q4_K_M** | 3 | 94.1 GB | 100 GB | 4× RTX 5090、128 GB DGX Spark 或 Strix Halo（紧张）、192 GB Mac |
| **Q5_K_M** | 3 | 110.5 GB | 116 GB | 2× RTX PRO 6000、2× H100 80 GB、192 GB Mac |
| **Q6_K** | 3 | 127.9 GB | 134 GB | 2× RTX PRO 6000、2× H100 80 GB、192 GB Mac |

硬件一栏根据文件大小估算，**未在这些机器上实测**。显存不足时，可用 `--n-cpu-moe` 将部分专家层放在内存中。

## 运行

需要 llama.cpp **b13683 或更新版本**。

```sh
hf download webmp3/Sakura-Hy4.1-flash-GGUF --include "*Q4_K_M*" "*NGRAM*" --local-dir hy41

llama-server \
  -m hy41/Sakura-Hy4.1-flash-Q4_K_M-00001-of-00003.gguf \
  --ple hy41/Sakura-Hy4.1-flash-NGRAM-IQ4_NL.gguf \
  --jinja -c 32768 --temp 0.9 --top-p 1.0
```

只需加载第一个分片。**缺少 `--ple` 时模型无法加载。**

## 测试与限制

- Q2_K 与 N-gram 表已在 CPU 上实际运行，最终检查的 4 个简短提示全部正确。其余大小由同一流程生成，但未运行。
- 未测量 KL 散度、基准成绩、工具调用、长上下文和速度。
- 不包含视觉投影文件和 DFly2.1 草稿层。
- 重要性矩阵来自**上一代** Hy4-flash（[Xylolabs](https://huggingface.co/Xylolabs/Hy4-flash-GGUF)），而非 Hy4.1-flash。

原始模型的基准成绩见[英文说明](README.md)，这些成绩不代表本仓库的量化文件。

## 许可证

[腾讯 Hy 许可证](LICENSE)，与原始模型相同。权重由 webmp3 转换为 GGUF 并量化，模型归腾讯所有。
