import hashlib, json, pathlib, re, zipfile
from huggingface_hub import HfApi
a = HfApi(); Z = 'Sakura-Neutrino-2-Windows-Vulkan.zip'
W = ('sakura-cloud-builds', 'OWNER', 'OWNER', 'NAME', 'NAME')
B8 = re.compile('|'.join(W).encode(), re.I); B16 = re.compile(b'|'.join(re.escape(w.encode('utf-16le')) for w in W), re.I)
sha = lambda b: hashlib.sha256(b).hexdigest()
state = []; done = {}
for k, T in enumerate(('webmp3/Sakura-Neutrino-2-Uncensored-GGUF', 'webmp3/Sakura-Neutrino-2-GGUF')):
    h = a.model_info(T).sha; zs = [f for f in a.list_repo_files(T, revision=h) if f.endswith('.zip')]; print('OUT', T, zs); assert zs == [Z]
    p = pathlib.Path(a.hf_hub_download(T, Z, revision=h)); old = sha(p.read_bytes())
    if old not in done:
        out = f'clean{k}.zip'; swap = {}; items = []
        with zipfile.ZipFile(p) as z:
            for i in z.infolist():
                assert '..' not in i.filename and not i.filename.endswith('.zip') and not B8.search(i.filename.encode())
                b = z.read(i); c, n = B8.subn(lambda m: b'x' * len(m[0]), b); c, m = B16.subn(lambda m: 'x'.encode('utf-16le') * (len(m[0]) // 2), c)
                assert len(b) == len(c)
                if n + m: print('OUT', i.filename, 'replaced', n + m); assert i.filename.endswith('.exe'); swap[sha(b)] = sha(c)
                items.append((i, b, c))
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
            for i, b, c in items:
                for o, n in swap.items():
                    if o.encode() in c.lower(): c = re.sub(o.encode(), n.encode(), c, flags=re.I); print('OUT inner checksum', i.filename)
                z.writestr(i, c)
                if not i.is_dir():
                    for d, v in (('orig', b), ('new', c)):
                        q = pathlib.Path(d, str(k), i.filename); q.parent.mkdir(parents=True, exist_ok=True); q.write_bytes(v)
        with zipfile.ZipFile(out) as z:
            assert z.testzip() is None and not any(B8.search(z.read(n)) or B16.search(z.read(n)) for n in z.namelist())
        swap[old] = sha(pathlib.Path(out).read_bytes()); done[old] = (out, swap)
        print('OUT size', p.stat().st_size, pathlib.Path(out).stat().st_size)
    else: print('OUT same zip as the first repository')
    state.append({'T': T, 'h': h, 'out': done[old][0], 'swap': done[old][1], 'old': old})
pathlib.Path('state.json').write_text(json.dumps(state))
