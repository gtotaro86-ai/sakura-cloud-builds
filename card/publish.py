import io, os, re, zipfile
from huggingface_hub import HfApi, CommitOperationAdd as Add
a = HfApi(token=os.environ['HF_TOKEN'].strip()); T = 'webmp3/Sakura-Neutrino-2-Uncensored-GGUF'; h = a.model_info(T).sha
BAD = re.compile(rb'sakura-cloud-builds|OWNER|NAME|NAME', re.I); B16 = re.compile(b'|'.join(s.encode('utf-16le') for s in ('sakura-cloud', 'OWNER', 'NAME')), re.I)
CMD = '''```sh
pip install -U fermion-research
fermion doctor
fermion chat neutrino-2      # chat in the terminal
fermion serve neutrino-2     # API at http://127.0.0.1:8000/v1
fermion studio neutrino-2    # chat in the browser
```
'''
O = 'https://huggingface.co/FermionResearch/Neutrino-2'
EN = f'''## Running the original Neutrino-2

Fermion has its own runtime for the [original model]({O}). **It loads the original, not the uncensored version in this repository:** it uses Fermion's own weight format, not GGUF.

{CMD}
The first start downloads the original weights (4.8 GB). It runs on NVIDIA cards from Turing on (Windows, Linux) and on Apple silicon; for AMD and Intel cards Fermion names `--backend vulkan`. If `fermion doctor` finds no CUDA on Windows, install [PyTorch with CUDA](https://pytorch.org/get-started/locally/) first. The runtime comes from Fermion and is not included here; its own licence terms apply. We have not tested this route.

'''
ZH = f'''## 运行原版 Neutrino-2

Fermion 为[原版模型]({O})提供了自己的运行时。**它加载的是原版，而不是本仓库的 Uncensored 版本：** 它使用 Fermion 自有的权重格式，而不是 GGUF。

{CMD}
首次启动会下载原版权重（4.8 GB）。支持 Turing 及更新的 NVIDIA 显卡（Windows、Linux）和 Apple 芯片；AMD 和 Intel 显卡请按 Fermion 的说明使用 `--backend vulkan`。如果在 Windows 上 `fermion doctor` 找不到 CUDA，请先安装[带 CUDA 的 PyTorch](https://pytorch.org/get-started/locally/)。该运行时由 Fermion 提供，本仓库不包含它，并适用其自身的许可条款。我们没有测试过这种方式。

'''
ops = []
for f, s, pat in (('README.md', EN, r'^## .*licen[cs]e.*$'), ('README_zh.md', ZH, r'^## .*(许可|授权|协议).*$')):
    t = open(a.hf_hub_download(T, f, revision=h), encoding='utf-8').read()
    print('OUT', f, [l for l in t.splitlines() if l.startswith('## ')])
    m = list(re.finditer(pat, t, re.I | re.M)); assert len(m) == 1 and 'fermion serve' not in t and not BAD.search(t.encode())
    ops.append(Add(f, (t[:m[0].start()] + s + t[m[0].start():]).encode()))
a.create_commit(T, ops, commit_message='Explain how to run the original Neutrino-2', parent_commit=h); print('OUT published')
n = 0; hits = {}
def scan(b, name):
    global n
    with zipfile.ZipFile(b) as z:
        for i in z.infolist():
            d = z.read(i); n += 1; c = len(BAD.findall(d)) + len(B16.findall(d)) + len(BAD.findall(i.filename.encode()))
            if c: hits[name + i.filename] = c
            if i.filename.endswith('.zip'): scan(io.BytesIO(d), i.filename + '!')
scan(a.hf_hub_download(T, 'Sakura-Neutrino-2-Windows-Vulkan.zip'), ''); print('OUT zip files', n, 'hits', hits)
print('OUT', [m.id for m in a.list_models(author='webmp3', search='Neutrino')])
