import glob, json, os, statistics as st
from huggingface_hub import HfApi, CommitOperationAdd as Add
a = HfApi(token=os.environ['HF_TOKEN'].strip()); M = 'webmp3/Sakura-Hy4.1-flash-GGUF'; T = os.environ['REPO']
sha = lambda s: s.lfs['sha256'] if isinstance(s.lfs, dict) else s.lfs.sha256; read = lambda n: open('card/' + n).read()
i = a.model_info(T, files_metadata=True); f, = [s for s in i.siblings if s.rfilename.endswith('.gguf')]; e = {}; t = json.load(open('test.json'))
for p in glob.glob('stats/stats-*.json'): e |= json.load(open(p))
if len(e) != 123: raise SystemExit(f'{len(e)} Fehlerwerte')
gib = f.size / 2**30; kv = {k: v[0] / 1024 for k, v in t['mem'].items()}
if min(kv.values()) <= 0: raise SystemExit('Kontextspeicher unbekannt')
c = read('tq.md')
for k, v in {'GB': f'{f.size / 1e9:.1f}', 'GIB': f'{gib:.1f}', 'REPO': T, 'NAME': f.rfilename, 'SHA': sha(f), 'BENCH': read('bench.md'), 'GLANCE': read('glance.md'), 'OK': str(t['ok']), 'OF': str(t['of']),
             'KV32': f"{kv['32768']:.1f}", 'KV64': f"{kv['65536']:.1f}", 'SUM32': f"{gib + kv['32768']:.1f}", 'SUM64': f"{gib + kv['65536']:.1f}",
             **{k.upper(): f"{st.mean(v for n, v in e.items() if f'_{k}_' in n):.3f}" for k in ('gate', 'up', 'down')}}.items(): c = c.replace(f'@@{k}@@', v)
assert '@@' not in c
ops = [Add('README.md', c.encode()), Add('assets/sakura-logo.svg', open('hf-quant-agent/hfqa/assets/sakura-logo.svg', 'rb').read())]
for n in ('LICENSE', 'NOTICE'):
    if a.file_exists(M, n): ops.append(Add(n, open(a.hf_hub_download(M, n), 'rb').read()))
    elif n == 'LICENSE': raise SystemExit('Lizenz fehlt')
a.create_commit(T, ops, commit_message='Add model card, logo and license', parent_commit=i.sha); print('OUT TQ-Seite', a.list_repo_files(T))
h = a.model_info(M).sha; m = open(a.hf_hub_download(M, 'README.md', revision=h)).read(); mark = '## Which file for which hardware?'
if T not in m:
    assert m.count(mark) == 1
    m = m.replace(mark, f'**Only about 40 GiB of GPU memory?** There is an experimental [TQK7 version](https://huggingface.co/{T}) as one file of {f.size / 1e9:.1f} GB. It needs a patched llama.cpp.\n\n' + mark)
    a.create_commit(M, [Add('README.md', m.encode())], commit_message='Link the TQK7 version', parent_commit=h); print('OUT Hinweis auf der Hauptseite')
