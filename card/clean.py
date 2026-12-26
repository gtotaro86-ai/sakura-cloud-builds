import hashlib, json, pathlib, re, sys, zipfile
from huggingface_hub import HfApi
a = HfApi(); T = 'webmp3/Sakura-Agent-Venus-125BA6B-TQ-GGUF'; h = a.model_info(T).sha
W = ('sakura-cloud-builds', 'gtotaro86-ai', 'gtotaro', 'totaro', 'giuseppe')
B8 = re.compile('|'.join(W).encode(), re.I); B16 = re.compile(b'|'.join(re.escape(w.encode('utf-16le')) for w in W), re.I)
sha = lambda b: hashlib.sha256(b).hexdigest()
fs = [f for f in a.list_repo_files(T, revision=h) if f.startswith('runtime/')]; print('OUT', fs)
zs = [f for f in fs if f.endswith('.zip')]; assert len(zs) == 1
p = pathlib.Path(a.hf_hub_download(T, zs[0], revision=h)); out = pathlib.Path('clean.zip'); swap = {}; total = 0; items = []
with zipfile.ZipFile(p) as z:
    for i in z.infolist():
        if i.is_dir(): continue
        assert '..' not in i.filename and not i.filename.endswith('.zip') and not B8.search(i.filename.encode())
        b = z.read(i); c, n = B8.subn(lambda m: b'x' * len(m[0]), b); c, k = B16.subn(lambda m: 'x'.encode('utf-16le') * (len(m[0]) // 2), c)
        assert len(c) == len(b); total += n + k; print('OUT', i.filename, len(b), 'found', n + k)
        if c != b: swap[sha(b)] = sha(c)
        items.append((i, b, c))
if not total: print('OUT zip is clean, nothing to do'); sys.exit(1)
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for i, b, c in items:
        for o, n in swap.items():
            for x, y in ((o, n), (o.upper(), n.upper())):
                if x.encode() in c: c = c.replace(x.encode(), y.encode()); print('OUT checksum updated in', i.filename)
        z.writestr(i, c, zipfile.ZIP_DEFLATED)
        for d, v in (('orig', b), ('new', c)):
            q = pathlib.Path(d, i.filename); q.parent.mkdir(parents=True, exist_ok=True); q.write_bytes(v)
swap[sha(p.read_bytes())] = sha(out.read_bytes())
pathlib.Path('state.json').write_text(json.dumps({'h': h, 'f': zs[0], 'swap': swap}))
print('OUT zip', p.stat().st_size, '->', out.stat().st_size)
