Published by the Venus Team on the [original model card](https://huggingface.co/inclusionAI/Agent-Venus-125BA6B). Percentages, higher is better, **bold** is the best score. **They describe the unquantized model, not these files.** Quantized files score lower; by how much, we have not measured.

| Benchmark | Agent-Venus 125B | Qwen3.8-Flash-Next (base) | DeepSeek-V4.1-Flash-1017 | GLM-5.3-Flash | Hy4-Flash | Qwen4-35B-A3B |
|---|---:|---:|---:|---:|---:|---:|
| **Computer use** | | | | | | |
| OSWorld-Verified | **85.9** | 74.2 | 75.2 | 78.6 | 72.2 | 61.2 |
| OSWorld 2.1 | **70.4** | 58.8 | 69.6 | 64.0 | 68.1 | 60.1 |
| WeaveBench | **83.6** | 68.4 | 80.4 | 77.9 | 57.4 | 55.7 |
| **Browser and web search** | | | | | | |
| SaaS-Bench | **81.5** | 75.8 | 78.3 | 71.6 | 62.3 | 61.6 |
| WebArena-Verified | **67.2** | 64.9 | 67.1 | 62.1 | 66.1 | 65.5 |
| VisBrowse | **74.6** | 69.2 | 70.4 | 68.1 | 71.0 | 64.5 |
| BrowseComp-V³ | **60.0** | 58.3 | 56.0 | 55.7 | 58.7 | 52.3 |
| MMSearch-Plus | **65.2** | 63.9 | 61.9 | 59.0 | 62.9 | 55.8 |
| **Tools and skills** | | | | | | |
| MCP-Atlas | **89.8** | 78.5 | 83.9 | 81.0 | 78.0 | 83.0 |
| Toolathlon-Verified | **77.5** | 73.5 | 75.3 | 75.3 | 73.5 | 73.1 |
| AutomationBench | **63.7** | 48.3 | 55.7 | 46.5 | 52.5 | 53.0 |
| GAIA2 | **64.1** | 61.0 | 58.5 | 61.0 | 60.9 | 60.3 |
| SkillsBench | **73.2** | 63.4 | 64.9 | 54.0 | 66.9 | 58.9 |
| Skill-Use | **76.3** | 70.1 | 75.7 | 72.9 | 75.1 | 67.8 |
| **Terminal and files** | | | | | | |
| Terminal-Bench 2.1 | **88.8** | 86.5 | 87.6 | 84.3 | 83.1 | 85.4 |
| Terminal-Bench 4.1 | 34.3 | 24.2 | **39.4** | 25.3 | 11.6 | 5.6 |
| TUA-Bench | **69.5** | 57.2 | 67.8 | 61.4 | 67.2 | 64.0 |
| ALE-CLI | 34.9 | 26.7 | **36.0** | 29.1 | 31.4 | 27.9 |
| SpreadsheetBench 2 | **31.2** | 27.4 | 27.4 | 30.8 | 29.9 | 24.9 |
| Workspace-Bench-Lite | **71.7** | 68.7 | 63.8 | 68.3 | 66.3 | 65.8 |
| **Mean of all 20** | **68.2** | 61.0 | 64.7 | 61.3 | 60.8 | 57.3 |
| **Behavioral safety, mean** | **85.6** | 72.8 | 80.5 | 74.9 | 75.6 | 77.7 |

The original card also lists Agent-Venus-35BA3B, which ties the 125B model on Skill-Use, and the full safety results.
