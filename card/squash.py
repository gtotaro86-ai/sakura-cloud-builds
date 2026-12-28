import os
from huggingface_hub import HfApi
a = HfApi(token=os.environ['HF_TOKEN'].strip()); Z = 'Sakura-Neutrino-2-Windows-Vulkan.zip'; plan = []
for T in ('webmp3/Sakura-Neutrino-2-Uncensored-GGUF', 'webmp3/Sakura-Neutrino-2-GGUF'):
    def files(rev): return {f.path: (f.blob_id, f.lfs.sha256 if f.lfs else None, f.size) for f in a.list_repo_tree(T, recursive=True, revision=rev) if hasattr(f, 'blob_id')}
    r = a.list_repo_refs(T, include_pull_requests=True); print('OUT', T, [b.name for b in r.branches], [t.name for t in r.tags], [p.ref for p in r.pull_requests or []])
    now = files('main'); keep = {v[1] for v in now.values() if v[1]}; bad = []; cs = a.list_repo_commits(T)
    for c in cs:
        old = files(c.commit_id); diff = [p for p, v in old.items() if now.get(p) != v]; print('OUT', c.commit_id[:8], c.title, diff)
        for p in diff:
            if p == Z or (old[p][1] and old[p][1] in keep): continue
            if old[p][1] or not (p.endswith(('.md', '.txt', '.svg')) or p in ('LICENSE', 'NOTICE', '.gitattributes')): bad.append((c.commit_id[:8], p, old[p][2]))
    if bad: print('OUT STOP', T, bad); continue
    assert a.model_info(T).sha == cs[0].commit_id
    a.super_squash_history(T, branch='main', commit_message=T.split('/')[1]); assert files('main') == now
    print('OUT done, files identical', T, len(a.list_repo_commits(T)))
