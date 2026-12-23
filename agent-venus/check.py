"""Nur Dateikoepfe laden (Rest bleibt ein Loch) und llama-quantize trocken laufen lassen."""
import os, re, subprocess, sys, urllib.request
sys.path.insert(0, 'agent-venus'); import quant as q
from gguf import GGUFReader
U, rt = sys.argv[1], os.path.abspath(sys.argv[2]); os.makedirs('chk', exist_ok=True); names = {}
for i in (1, 2):
    r = urllib.request.Request(f'{U}-0000{i}-of-00003.gguf', headers={'Range': 'bytes=0-40000000'})
    with urllib.request.urlopen(r) as x: size = int(x.headers['Content-Range'].split('/')[1]); b = x.read()
    p = f'chk/src-0000{i}-of-00002.gguf'; open(p, 'wb').write(b); os.truncate(p, size); names.update(q.header(p)['tensors'])
for i in (1, 2): q.patch(f'chk/src-0000{i}-of-00002.gguf', 2, len(names))
im = {t.name[:-8] for t in GGUFReader('imatrix.gguf').tensors if t.name.endswith('.in_sum2')}
w = {n for n, t in names.items() if len(t['dims']) > 1}
print('RESULT Tensoren', len(names), 'imatrix', len(im), 'gemeinsam', len(im & w)); print('RESULT imatrix ohne Modell', sorted(im - w)[:12]); print('RESULT Modell ohne imatrix', len(w - im), sorted({re.sub(r'\d+', 'N', n) for n in w - im}))
for t in ('Q4_K_M', 'IQ3_XXS', 'IQ2_XS'):
    r = subprocess.run([rt + '/llama-quantize', '--dry-run', '--keep-split', '--imatrix', 'imatrix.gguf', '--exclude-weights', 'ple_conv1d', 'chk/src-00001-of-00002.gguf', 'chk/o.gguf', t], capture_output=True, text=True, env=q.clean_env(rt)); s = r.stdout + r.stderr
    print('RESULT', t, 'exit', r.returncode); print('\n'.join('RESULT   ' + l for l in s.splitlines() if re.search('no imatrix|size  *=|error|fail|Missing|mismatch|different|WARN', l))[:1800])
    from collections import Counter
    print('RESULT   Typen', Counter(re.findall(r'-> .*?\((\w+)\)|size =.*?(\w+)$', s)).most_common(6)); print('RESULT   ', [l[-190:] for l in s.splitlines() if 'blk.1.' in l][:26])
