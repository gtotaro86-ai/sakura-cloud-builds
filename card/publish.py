import os, pathlib, re
from huggingface_hub import HfApi, CommitOperationAdd as Add
a = HfApi(token=os.environ['HF_TOKEN'].strip()); T = 'webmp3/Sakura-Hy4.1-flash-TQ-GGUF'; h = a.model_info(T).sha
BAD = re.compile(r'gtotaro|sakura-cloud-builds', re.I)
def text(r, f, rev=None): return pathlib.Path(a.hf_hub_download(r, f, revision=rev)).read_bytes().decode()
old = 'https://github.com/gtotaro86-ai/sakura-cloud-builds/tree/tq-runtime/tq-runtime'
t = text(T, 'README.md', h); n = t.count(old); print('OUT links', n); assert n
t = t.replace(old, f'https://huggingface.co/{T}/tree/main/runtime')
assert not BAD.search(t), [l for l in t.splitlines() if BAD.search(l)]
ops = [Add('README.md', t.encode())] + [Add(f'runtime/{f.name}', str(f)) for f in sorted(pathlib.Path('runtime').iterdir())]
a.create_commit(T, ops, commit_message='Add the runtime to this repository', parent_commit=h)
print('OUT', a.list_repo_files(T))
for l in text(T, 'README.md').splitlines():
    if '/runtime' in l: print('OUT', l)
# read only: where else is the link?
for m in a.list_models(author='webmp3'):
    for f in a.list_repo_files(m.id):
        if f.endswith(('.md', '.txt', '.json')):
            c = len(BAD.findall(text(m.id, f)))
            if c: print('OUT FOUND', m.id, f, c)
print('OUT scan done')
