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

