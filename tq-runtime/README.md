# llama.cpp with TQ2_T, TQK6 and TQK7

Patch for llama.cpp **b13683** (`d5805a310531ead22814f7be4c148252bb0bcb4b`). It adds the trellis tensor types to CPU and Vulkan and allows them for Hy4.1-flash and Qwen3.8-Flash-Next models.

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout d5805a310531ead22814f7be4c148252bb0bcb4b
git apply llama-b13683-tq.patch
cmake -B build -DGGML_VULKAN=ON && cmake --build build --config Release -j --target llama-server
```

Format, codebook and kernels are the work of [AgentionAI](https://github.com/agentionai/llama.cpp) (MIT, taken from commit `dc255f2`). Ported to this version by webmp3. Not included: CUDA kernels, AgentionAI's speculative decoding and its other changes. License: MIT, as llama.cpp.
