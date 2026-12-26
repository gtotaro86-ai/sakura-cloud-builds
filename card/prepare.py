import pathlib, re, time, urllib.request, zipfile
BAD = re.compile(rb'sakura-cloud-builds|gtotaro86-ai|gtotaro|totaro|giuseppe', re.I)
BAD16 = re.compile(b'|'.join(s.encode('utf-16le') for s in ('sakura-cloud-builds', 'gtotaro', 'totaro', 'giuseppe')), re.I)
out = pathlib.Path('runtime'); out.mkdir()
for f in sorted(pathlib.Path('win').rglob('*')):
    if not f.is_file(): continue
    b = f.read_bytes()
    # same length, so offsets inside the program stay valid
    c, n = BAD.subn(lambda m: b'x' * len(m[0]), b)
    c, k = BAD16.subn(lambda m: 'x'.encode('utf-16le') * (len(m[0]) // 2), c)
    assert len(c) == len(b) and not BAD.search(c) and not BAD16.search(c)
    f.write_bytes(c); print('OUT', f, len(b), 'replaced', n + k)
def get(u):
    for i in range(6):
        try: return urllib.request.urlopen(u, timeout=60).read()
        except OSError:
            if i == 5: raise
            time.sleep(5 * (i + 1))
(out / 'LICENSE-llama.cpp').write_bytes(get('https://raw.githubusercontent.com/ggml-org/llama.cpp/d5805a310531ead22814f7be4c148252bb0bcb4b/LICENSE'))
(out / 'LICENSE-AgentionAI').write_bytes(get('https://raw.githubusercontent.com/agentionai/llama.cpp/dc255f2/LICENSE'))
for n in ('LICENSE-llama.cpp', 'LICENSE-AgentionAI'):
    t = (out / n).read_text(); assert 'MIT' in t; print('OUT', n, [l for l in t.splitlines() if 'opyright' in l][:2])
    (pathlib.Path('win') / (n + '.txt')).write_text(t)
(out / 'llama-b13683-tq.patch').write_bytes(pathlib.Path('tq-runtime/llama-b13683-tq.patch').read_bytes())
(out / 'README.md').write_bytes(pathlib.Path('card/runtime.md').read_bytes())
with zipfile.ZipFile(out / 'llama-b13683-tq-windows-vulkan.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(pathlib.Path('win').rglob('*')):
        if f.is_file(): z.write(f, f.name)
for f in out.iterdir():
    if f.suffix != '.zip': assert not BAD.search(f.read_bytes()), f
    print('OUT', f, f.stat().st_size)
