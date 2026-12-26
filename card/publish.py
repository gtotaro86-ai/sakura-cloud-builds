import os, re
from huggingface_hub import HfApi, CommitOperationAdd as Add
a = HfApi(token=os.environ['HF_TOKEN'].strip()); T = 'webmp3/Sakura-Hy4.1-flash-TQ-GGUF'; h = a.model_info(T).sha
B = f'https://huggingface.co/{T}'; Z = 'llama-b13683-tq-windows-vulkan.zip'
def get(f): return open(a.hf_hub_download(T, f, revision=h), encoding='utf-8').read()
def one(t, old, new):
    assert t.count(old) == 1, (t.count(old), old); return t.replace(old, new)
row = (f'| Runtime for Windows (Vulkan), **required** | [⬇ {Z}]({B}/resolve/main/runtime/{Z}?download=true) | 25 MB | any folder |\n'
       f'| Runtime for Linux and others, instead of the Windows one | [patch and build steps]({B}/tree/main/runtime) | | build it yourself |\n')
t = get('README.md')
t = one(t, '## ⚠ Download: you need two files', '## ⚠ What you need: runtime, model and n-gram table')
t = one(t, '**The model file alone does not start.** ', '**The model file alone does not start.** It needs our patched llama.cpp, which is in the [`runtime/`](' + B + '/tree/main/runtime) folder of this repository. ')
t = one(t, 'Put all files into the same folder.', 'Put the model and the n-gram table into the same folder.')
m = re.search(r'(\| File \| Download \| Size \| Goes to \|\n\|[-:|]+\|\n)', t); assert m
t = t[:m.end()] + row + t[m.end():]
i = t.index('It needs a small [patch for llama.cpp b13683]'); j = t.index('\n', i)
t = t[:i] + f'It needs the patched llama.cpp from the [`runtime/`]({B}/tree/main/runtime) folder, which adds the trellis type TQK7.' + t[j:]
t = one(t, '## Run it\n\n', f'## Run it\n\n**Windows:** unpack `{Z}`, create a folder `hy41` next to `llama-server.exe`, put the model and the n-gram table into it and start `start-hy41.bat`.\n\n**Command line**, with the `llama-server` from the runtime, not the regular one:\n\n')
t = one(t, '```sh\nhf download ' + T, '```sh\nhf download ' + T + ' --include "runtime/*" --local-dir .\nhf download ' + T)
assert not re.search('gtotaro|sakura-cloud', t, re.I)
a.create_commit(T, [Add('README.md', t.encode())], commit_message='List the runtime under what you need', parent_commit=h)
s = open(a.hf_hub_download(T, 'README.md'), encoding='utf-8').read(); assert s == t
for l in s[s.index('> **This file'):s.index('## Benchmarks')].splitlines(): print('OUT', l)
