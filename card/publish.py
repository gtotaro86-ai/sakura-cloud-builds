import os, re
from huggingface_hub import HfApi, CommitOperationAdd as Add
a = HfApi(token=os.environ['HF_TOKEN'].strip()); M = 'webmp3/Sakura-Agent-Venus-125BA6B-GGUF'; T = 'webmp3/Sakura-Agent-Venus-125BA6B-TQ-GGUF'
read = lambda n: open('card/' + n).read(); logo = open('hf-quant-agent/hfqa/assets/sakura-logo.svg', 'rb').read()
sha = lambda s: s.lfs['sha256'] if isinstance(s.lfs, dict) else s.lfs.sha256
# jede Benchmark-Zeile gegen die Originalkarte pruefen
orig = open(a.hf_hub_download('inclusionAI/Agent-Venus-125BA6B', 'README.md', revision='bd86ac0f7238102bee291d7cc6e6057868b6cf92')).read()
cells = lambda l: [c.strip(' *') for c in l.strip().strip('|').split('|')]
src = {cells(l)[0]: cells(l)[1:] for l in orig.split('\n') if l.startswith('| ') and len(cells(l)) == 8}
bs = next(cells(l)[2:] for l in orig.split('\n') if '10-benchmark mean' in l); n = 0
for l in read('bench.md').split('\n'):
    c = cells(l)
    if len(c) != 7 or not re.fullmatch(r'[\d.]+', c[1]): continue
    o = bs if 'safety' in c[0] else src['Mean' if c[0].startswith('Mean') else c[0]]  # DS, GLM, Hy4, Flash-Next, Qwen4, 35B, 125B
    if c[1:] != [o[6], o[3], o[0], o[1], o[2], o[4]]: raise SystemExit(f'Abweichung: {c} {o}')
    n += 1
if n != 22: raise SystemExit(f'{n} Zeilen geprueft')
def gg(r): i = a.model_info(r, files_metadata=True); return i.sha, sorted((s for s in i.siblings if s.rfilename.endswith('.gguf')), key=lambda s: s.rfilename)
tq = gg(T)[1] if a.repo_exists(T) else []
head, f = gg(M)
if len(f) != 14: raise SystemExit(f'{len(f)} Dateien')
for q, gb in (('Q2_K', '53.8'), ('Q3_K_M', '67.4'), ('Q4_K_M', '86.2'), ('Q5_K_M', '98.1'), ('Q6_K', '115.7'), ('NGRAM', '28.8')):
    got = sum(s.size for s in f if f'-{q}-' in s.rfilename) / 1e9
    if f'{got:.1f}' != gb: raise SystemExit(f'{q}: {got}')
note = f'\n**Only about 38 GB of GPU memory?** There is an experimental [TQ version](https://huggingface.co/{T}) as one file of {tq[0].size / 1e9:.1f} GB. It needs a different runtime.\n' if tq else ''
t = read('main.md').replace('@@TQ@@', note).replace('@@BENCH@@', read('bench.md')).replace('@@HASHES@@', '\n'.join(f'| `{s.rfilename}` | {s.size} | `{sha(s)}` |' for s in f)); assert '@@' not in t
a.create_commit(M, [Add('README.md', t.encode()), Add('README_zh.md', read('main_zh.md').encode()), Add('assets/sakura-logo.svg', logo)], commit_message='New model card: logo, hardware guide, original benchmarks', parent_commit=head)
print('OUT Hauptseite', open(a.hf_hub_download(M, 'README.md', revision=a.model_info(M).sha)).read() == t, n, 'Benchmark-Zeilen geprueft')
if not tq: print('OUT TQ-Datei noch nicht da'); raise SystemExit(0)
if not a.file_exists(T, 'LICENSE'): a.upload_file(path_or_fileobj=a.hf_hub_download(M, 'LICENSE'), path_in_repo='LICENSE', repo_id=T, commit_message='Add license'); print('OUT Lizenz ergaenzt')
head, f = gg(T); old = open(a.hf_hub_download(T, 'README.md', revision=head)).read(); e = re.search(r'gate ([\d.]+), up ([\d.]+), down ([\d.]+)', old) or re.search(r'TQK7, 1.875 bits \| ([\d.]+) \|\n.*TQK7, 1.875 bits \| ([\d.]+) \|\n.*2.125 bits \| (\d.\d+)', old)
t = read('tq.md').replace('@@BENCH@@', read('bench.md'))
for k, v in {'GB': f'{f[0].size / 1e9:.1f}', 'REPO': T, 'NAME': f[0].rfilename, 'SHA': sha(f[0]), 'GATE': e[1], 'UP': e[2], 'DOWN': e[3].rstrip('.')}.items(): t = t.replace(f'@@{k}@@', v)
assert '@@' not in t
a.create_commit(T, [Add('README.md', t.encode()), Add('assets/sakura-logo.svg', logo)], commit_message='New model card: logo, hardware guide, original benchmarks', parent_commit=head); print('OUT TQ-Seite gespeichert', [x.rfilename for x in a.model_info(T).siblings])
