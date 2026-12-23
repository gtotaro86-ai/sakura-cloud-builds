#!/usr/bin/env bash
# kl.sh ref | kl.sh quant <repo> <datei>
set -euo pipefail
df -h / | tail -1; free -g | sed -n 2p; grep -m1 'model name' /proc/cpuinfo; nproc
curl -fsSL --retry 4 https://github.com/ggml-org/llama.cpp/releases/download/b13642/llama-b13642-bin-ubuntu-x64.tar.gz | tar xz
T=$(find . -name llama-perplexity -type f | head -1); export LD_LIBRARY_PATH=$(cd "$(dirname "$T")" && pwd)
mkdir -p texts base m
L=https://raw.githubusercontent.com/ggml-org/llama.cpp/b580dc116e822c85138c7dfcfc396ec60645cb23
curl -fsSL --retry 4 -o t1 https://www.gutenberg.org/cache/epub/22367/pg22367.txt
curl -fsSL --retry 4 -o t2 $L/src/llama-sampler.cpp
curl -fsSL --retry 4 $L/docs/function-calling.md $L/docs/speculative.md $L/docs/multi-gpu.md > t3
python3 - <<'P'
for a,b,s in (('t1','deutsch',9000),('t2','code',2000),('t3','technik',0)):
    x=open(a,encoding='utf-8').read()[s:s+36000]; assert len(x)>30000,(a,len(x)); open(f'texts/{b}.txt','w',encoding='utf-8').write(x)
P
sha256sum texts/*
get(){ curl -fL --retry 6 --retry-all-errors -C - -sS -o "m/$(basename "$2")" "https://huggingface.co/$1/resolve/main/$2"; }
if [ "$1" = ref ]; then
  U=unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF; P=UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000
  get $U ${P}1-of-00002.gguf; get $U ${P}2-of-00002.gguf; M=m/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf; X=
else get "$2" "$3"; M="m/$(basename "$3")"; X=--kl-divergence; fi
ls -l m; df -h / | tail -1
for t in deutsch code technik; do s=$(date +%s)
  "$T" -m "$M" -f texts/$t.txt -c 512 -b 2048 -ub 2048 --chunks 12 -t "$(nproc)" -ngl 0 --no-repack --kl-divergence-base base/$t.kld $X > log.txt 2>&1 || { tail -40 log.txt; exit 1; }
  echo "RESULT $t $(( $(date +%s)-s ))s"; grep -E "Final estimate|Mean +KLD|Median +KLD|Same top|99.0%|Mean PPL|PPL\(Q\)" log.txt | sed "s/^/RESULT $t /"; done
ls -l base
