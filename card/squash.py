import os, sys
from huggingface_hub import HfApi
a = HfApi(token=os.environ['HF_TOKEN'].strip()); T = 'webmp3/Sakura-Hy4.1-flash-TQ-GGUF'
def files(rev):
    return {f.path: (f.blob_id, f.lfs.sha256 if f.lfs else None, f.size) for f in a.list_repo_tree(T, recursive=True, revision=rev) if hasattr(f, 'blob_id')}
refs = a.list_repo_refs(T, include_pull_requests=True)
print('OUT branches', [b.name for b in refs.branches], 'tags', [t.name for t in refs.tags], 'prs', [p.ref for p in refs.pull_requests or []])
now = files('main'); keep = {v[1] for v in now.values() if v[1]}; bad = []
cs = a.list_repo_commits(T); print('OUT commits', len(cs))
for c in cs:
    old = files(c.commit_id); diff = [p for p, v in old.items() if now.get(p) != v]
    print('OUT', c.commit_id[:8], c.created_at, c.title, '| differs:', diff)
    for p in diff:
        big = old[p][1] and old[p][1] not in keep
        if big or not (p.endswith(('.md', '.txt', '.svg')) or p in ('LICENSE', '.gitattributes')): bad.append((c.commit_id[:8], p, old[p][2]))
if bad: print('OUT STOP', bad); sys.exit(1)
assert a.model_info(T).sha == cs[0].commit_id
a.super_squash_history(T, branch='main', commit_message='Sakura-Hy4.1-flash TQ')
assert files('main') == now
print('OUT done, files identical, commits now', [(c.commit_id[:8], c.title) for c in a.list_repo_commits(T)])
for c in cs:
    try: files(c.commit_id); print('OUT still reachable by id', c.commit_id[:8])
    except Exception as e: print('OUT gone', c.commit_id[:8], type(e).__name__)
