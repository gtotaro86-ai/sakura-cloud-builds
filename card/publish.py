import os
from huggingface_hub import HfApi, CommitOperationAdd as Add
a = HfApi(token=os.environ['HF_TOKEN'].strip()); U = 'https://huggingface.co/'
def size(r, f): return next(s.size for s in a.model_info(r, files_metadata=True).siblings if s.rfilename == f)
J = [('webmp3/Sakura-Hy4.1-flash-TQ-GGUF', 'webmp3/Sakura-Hy4.1-flash-GGUF', 'Sakura-Hy4.1-flash-TQK7-40GB.gguf', [('N-gram table, **required**', 'Sakura-Hy4.1-flash-NGRAM-IQ4_NL.gguf', 'SSD')]),
     ('webmp3/Sakura-Agent-Venus-125BA6B-TQ-GGUF', 'webmp3/Sakura-Agent-Venus-125BA6B-GGUF', 'Sakura-Agent-Venus-125BA6B-TQ-38GB.gguf', [('N-gram table, **required**', 'Sakura-Agent-Venus-125BA6B-NGRAM-IQ4_NL.gguf', 'SSD'), ('Vision projector, only for images', 'mmproj-Sakura-Agent-Venus-125BA6B-F16.gguf', 'GPU memory')])]
for T, M, model, extra in J:
    row = lambda what, r, f, where: f'| {what} | [⬇ {f}]({U}{r}/resolve/main/{f}?download=true) | {size(r, f) / 1e9:.1f} GB | {where} |\n'
    tab = '| File | Download | Size | Goes to |\n|---|---|---:|---|\n' + row('Model, **required**', T, model, 'GPU memory') + ''.join(row(w, M, f, p) for w, f, p in extra)
    box = f'## ⚠ Download: you need {"two" if len(extra) == 1 else "two or three"} files\n\n**The model file alone does not start.** The n-gram table is stored only once, in the [main repository]({U}{M}/tree/main), and shared by all sizes. Put all files into the same folder.\n\n{tab}\n'
    h = a.model_info(T).sha; t = open(a.hf_hub_download(T, 'README.md', revision=h)).read(); mark = '## Which hardware?'
    assert t.count(mark) == 1 and '## ⚠ Download' not in t
    t = t.replace(mark, box + mark)
    note = f'# The n-gram table is not in this repository\n\nThe model does not start without it. It is stored once in [{M}]({U}{M}/tree/main).\n\n{tab}'
    a.create_commit(T, [Add('README.md', t.encode()), Add('00_NGRAM_TABLE_REQUIRED.md', note.encode())], commit_message='Make the required n-gram table easier to find', parent_commit=h)
    print('OUT', T, a.list_repo_files(T)); print('OUT', tab.replace('\n', ' // '))
