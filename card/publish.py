import json, os, pathlib, re
from huggingface_hub import HfApi, CommitOperationAdd as Add, hf_hub_download
a = HfApi(token=os.environ['HF_TOKEN'].strip()); Z = 'Sakura-Neutrino-2-Windows-Vulkan.zip'
for s in json.loads(pathlib.Path('state.json').read_text()):
    T = s['T']; ops = [Add(Z, s['out'])]
    for f in a.list_repo_files(T, revision=s['h']):
        if f.endswith(('.md', '.txt', '.sha256')):
            t = pathlib.Path(a.hf_hub_download(T, f, revision=s['h'])).read_bytes().decode(); u = t
            for o, n in s['swap'].items(): u = re.sub(o, n, u, flags=re.I)
            if u != t: ops.append(Add(f, u.encode())); print('OUT checksum updated', T, f)
            assert s['old'][:8] not in u.lower(), (f, 'old short checksum left')
            assert not re.search('OWNER|sakura-cloud', u, re.I), f
    a.create_commit(T, ops, commit_message='Windows runtime: remove build paths', parent_commit=s['h'])
    e = next(x for x in a.model_info(T, files_metadata=True).siblings if x.rfilename == Z)
    print('OUT published', T, e.lfs.sha256 == s['swap'][s['old']], 'commits', len(a.list_repo_commits(T)))
