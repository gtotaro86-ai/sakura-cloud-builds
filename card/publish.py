import json, os, pathlib, re
from huggingface_hub import HfApi, CommitOperationAdd as Add
a = HfApi(token=os.environ['HF_TOKEN'].strip()); T = 'webmp3/Sakura-Agent-Venus-125BA6B-TQ-GGUF'; s = json.loads(pathlib.Path('state.json').read_text())
ops = [Add(s['f'], 'clean.zip')]
for f in a.list_repo_files(T, revision=s['h']):
    if f.endswith(('.md', '.txt', '.sha256')):
        t = pathlib.Path(a.hf_hub_download(T, f, revision=s['h'])).read_bytes().decode(); u = t
        for o, n in s['swap'].items(): u = u.replace(o, n).replace(o.upper(), n.upper())
        if u != t: ops.append(Add(f, u.encode())); print('OUT checksum updated in', f)
        for l in u.splitlines():
            if re.search('sha-?256', l, re.I): print('OUT note', f, l[:250])
a.create_commit(T, ops, commit_message='Runtime archive: remove build paths', parent_commit=s['h'])
print('OUT published'); [print('OUT', c.commit_id[:8], c.title) for c in a.list_repo_commits(T)]
