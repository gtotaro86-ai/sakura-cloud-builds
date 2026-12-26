# llama.cpp with TQ2_T, TQK6 and TQK7

This is what you need to run the TQ file in this repository. It adds the trellis tensor types to llama.cpp **b13683**, for CPU and Vulkan. There are no CUDA kernels; NVIDIA cards run through Vulkan.

## Windows, ready to use

1. Unpack [`llama-b13683-tq-windows-vulkan.zip`](llama-b13683-tq-windows-vulkan.zip).
2. Create a folder `hy41` next to `llama-server.exe` and put the model file and the n-gram table into it.
3. Start `start-hy41.bat`. The server runs at `http://127.0.0.1:8080`.

The programs are not signed, so Windows may show a warning.

## Build it yourself

Download [`llama-b13683-tq.patch`](llama-b13683-tq.patch), then:

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout d5805a310531ead22814f7be4c148252bb0bcb4b
git apply /path/to/llama-b13683-tq.patch
cmake -B build -DGGML_VULKAN=ON && cmake --build build --config Release -j --target llama-server
```

## Credits and license

Format, codebook and kernels are the work of [AgentionAI](https://github.com/agentionai/llama.cpp) (MIT, taken from commit `dc255f2`). Ported to this version by webmp3. Not included: CUDA kernels, AgentionAI's speculative decoding and its other changes. License: MIT, as llama.cpp; see the two license files.
