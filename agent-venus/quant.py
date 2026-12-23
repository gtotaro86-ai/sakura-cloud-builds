#!/usr/bin/env python3
"""Quantisiert ein grosses BF16-GGUF mit N-Gram-Tabelle auf einem kleinen Runner und veroeffentlicht es.

Die Tabelle (per_layer_token_embd) ist ein einzelner Tensor in der letzten Datei. Sie wird einmal getrennt umgerechnet (table).
Der Rest geht durch das unveraenderte llama-quantize (quant). Danach fuegt llama-gguf-split alles zu einer Datei zusammen.
Hochgeladen wird erst, wenn Struktur und echte Textausgabe stimmen.
"""
import argparse, ctypes, hashlib, json, os, re, struct, subprocess, sys, time, urllib.request
from pathlib import Path
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


def header(path):
    """Positionen der Split-Felder und Tensorangaben, direkt aus der Datei."""
    with open(path, 'rb') as f:
        def rd(fmt):
            s = struct.calcsize('<' + fmt); v = struct.unpack('<' + fmt, f.read(s)); return v[0] if len(v) == 1 else v
        def string(): return f.read(rd('Q')).decode('utf-8', 'replace')
        def skip(t):
            if t == 8: f.seek(rd('Q'), 1)
            elif t == 9:
                et, n = rd('I'), rd('Q')
                if et in SIZES: f.seek(SIZES[et] * n, 1)
                else:
                    for _ in range(n): skip(et)
            else: f.seek(SIZES[t], 1)
        if f.read(4) != b'GGUF' or rd('I') != 3: sys.exit(f'{path}: kein GGUF v3')
        nt, nk = rd('Q'), rd('Q'); fields, align = {}, 32
        for _ in range(nk):
            k, t = string(), rd('I'); p = f.tell()
            if k.startswith('split.'): fields[k] = (p, t)
            if k == 'general.alignment': align = rd('I'); f.seek(p)
            skip(t)
        tensors = {}
        for _ in range(nt):
            name = string(); dims = [rd('Q') for _ in range(rd('I'))]; p = f.tell(); t = rd('I'); off = rd('Q')
            tensors[name] = dict(dims=dims, type=t, type_pos=p, offset=off)
        data = (f.tell() + align - 1) // align * align
    return dict(fields=fields, tensors=tensors, data=data)


def patch(path, count, total, no=None):
    h = header(path); want = {'split.count': count, 'split.tensors.count': total}
    if no is not None: want['split.no'] = no
    fmt = {2: 'H', 3: 'h', 4: 'I', 5: 'i'}
    with open(path, 'r+b') as f:
        for k, v in want.items():
            p, t = h['fields'][k]; f.seek(p); f.write(struct.pack('<' + fmt[t], v))


def fetch(url, out, expect=None):
    for i in range(6):
        r = subprocess.run(['curl', '-fL', '-sS', '--retry', '8', '--retry-all-errors', '-C', '-', '-o', str(out), url])
        if r.returncode == 0: break
        time.sleep(20)
    else: sys.exit(f'Download gescheitert: {url}')
    log('geladen', out, os.path.getsize(out))


def run(cmd, name, timeout=None, env=None):
    log('starte', name); t = time.time()
    with open(f'{name}.log', 'w') as f: r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout, env=env)
    text = Path(f'{name}.log').read_text(errors='replace'); log(name, 'Ende', r.returncode, f'{time.time() - t:.0f}s')
    if r.returncode: print(text[-6000:]); sys.exit(f'{name} gescheitert')
    return text


def clean_env(rt): return {'PATH': os.environ['PATH'], 'HOME': os.environ.get('HOME', '/tmp'), 'LD_LIBRARY_PATH': str(rt)}


def table(a):
    """Tabelle stueckweise lesen und mit der offiziellen ggml-Bibliothek nach IQ4_NL umrechnen."""
    from concurrent.futures import ThreadPoolExecutor
    h = header(a.src); (name, t), = h['tensors'].items(); n = t['dims'][0]; rows = 1
    for d in t['dims'][1:]: rows *= d
    if name != 'per_layer_token_embd.weight' or t['type'] != 30: sys.exit(f'unerwarteter Tensor {name} {t}')
    g = ctypes.CDLL(str(next(Path(a.rt).glob('libggml-base.so*')))); T = 20
    g.ggml_row_size.restype = ctypes.c_size_t; g.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    g.ggml_quantize_chunk.restype = ctypes.c_size_t
    g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    import numpy as np
    g.ggml_quantize_init.argtypes = [ctypes.c_int]; g.ggml_quantize_init(T); rs = g.ggml_row_size(T, n); step = 65536
    def job(r0):
        k = min(step, rows - r0)
        with open(a.src, 'rb') as f: f.seek(h['data'] + t['offset'] + r0 * n * 2); raw = f.read(k * n * 2)
        x = (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32)
        if not np.isfinite(x).all(): raise ValueError('ungueltige Werte in der Tabelle')
        out = np.empty(k * rs, np.uint8)
        if g.ggml_quantize_chunk(T, x.ctypes.data, out.ctypes.data, 0, k, n, None) != out.nbytes: raise ValueError('falsche Groesse')
        return out
    with open(a.src, 'rb') as f: head = bytearray(f.read(h['data']))
    struct.pack_into('<I', head, t['type_pos'], T)
    with open(a.out, 'wb') as f, ThreadPoolExecutor(os.cpu_count()) as p:
        f.write(head); w = (os.cpu_count() or 1) * 2
        starts = list(range(0, rows, step))
        for i in range(0, len(starts), w):
            for o in p.map(job, starts[i:i + w]): f.write(o)
            if i % (w * 40) == 0: log('Tabelle', starts[i], 'von', rows)
        f.write(b'\0' * (-f.tell() % 32))
    log('Tabelle fertig', os.path.getsize(a.out))


def quant(a):
    rt = Path(a.rt).resolve(); env = clean_env(rt); w = Path(a.work); w.mkdir(exist_ok=True)
    total = 0; src = []
    for i in (1, 2):
        p = w / f'src-0000{i}-of-00002.gguf'
        if a.local: subprocess.run(['cp', f'{a.local}-0000{i}-of-00003.gguf', p], check=True)
        else: fetch(f'{a.url}-0000{i}-of-00003.gguf', p)
        src.append(p)
    names = set()
    for p in src: names |= set(header(p)['tensors'])
    total = len(names)
    for p in src: patch(p, 2, total)
    log('Tensoren ohne Tabelle', total)
    opt = ['--imatrix', a.imatrix, '--exclude-weights', 'ple_conv1d'] if a.imatrix else []
    text = run([rt / 'llama-quantize', '--keep-split', '--max-buffer-size', '3000', *opt, src[0], w / f'{a.stem}.gguf', a.type, os.cpu_count()], f'quantize-{a.type}', env=env)
    miss = re.search(r'(\d+) quantizable tensors have no imatrix data', text)
    if miss: print('\n'.join(l for l in text.splitlines() if 'imatrix' in l)[:3000])
    if a.imatrix and miss and int(miss.group(1)) > a.max_missing: sys.exit(f'{miss.group(1)} Tensoren ohne imatrix')
    for p in src: p.unlink()
    for i in (1, 2):
        o = w / f'{a.stem}-0000{i}-of-00002.gguf'; patch(o, 3, total + 1); o.rename(w / f'{a.stem}-0000{i}-of-00003.gguf')
    part3 = w / f'{a.stem}-00003-of-00003.gguf'; os.replace(a.table, part3)
    final = Path(f'{a.stem}.gguf')
    run([rt / 'llama-gguf-split', '--merge', w / f'{a.stem}-00001-of-00003.gguf', final], f'merge-{a.type}', env=env)
    for p in w.glob('*.gguf'): p.unlink()
    got = header(final)['tensors']
    if set(got) != names | {'per_layer_token_embd.weight'}: sys.exit('Tensorliste stimmt nicht')
    log('fertige Datei', final, final.stat().st_size)


def test(a):
    rt = Path(a.rt).resolve(); env = clean_env(rt); res = []
    for q, want in (('The capital of France is', 'Paris'), ('Die Hauptstadt von Deutschland ist', 'Berlin'), ('def add(a, b):\n    """Return the sum of a and b."""\n    return', 'a + b')):
        text = run([rt / 'llama-completion', '-m', a.file, '-p', q, '-n', '16', '--temp', '0', '-c', '512', '-ngl', '0', '-t', os.cpu_count(), '--no-repack', '-no-cnv', '--no-warmup'], f'test{len(res)}', timeout=5400, env=env)
        tail = text.split(q, 1)[-1][:300]; ok = want in tail; res.append(ok); log('Test', repr(q), 'ok' if ok else 'FALSCH', repr(tail[:120]))
    if not all(res): sys.exit('Testausgabe nicht plausibel, kein Upload')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def publish(a):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ['HF_TOKEN'].strip()); digest = sha(a.file); size = os.path.getsize(a.file)
    api.create_repo(a.repo, repo_type='model', private=False, exist_ok=True)
    for i in range(4):
        try: api.upload_file(path_or_fileobj=a.file, path_in_repo=os.path.basename(a.file), repo_id=a.repo, commit_message=f'Add {os.path.basename(a.file)}'); break
        except Exception as e:
            log('Upload', type(e).__name__, str(e)[:200])
            if i == 3: raise
            time.sleep(60)
    got = {s.rfilename: s for s in api.model_info(a.repo, files_metadata=True).siblings}[os.path.basename(a.file)]
    lfs = got.lfs['sha256'] if isinstance(got.lfs, dict) else got.lfs.sha256
    if got.size != size or lfs != digest: sys.exit('Datei auf Hugging Face weicht ab')
    log('veroeffentlicht und geprueft', a.file, size, digest)


def main():
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='c', required=True)
    q = s.add_parser('table'); q.add_argument('--src', required=True); q.add_argument('--out', required=True); q.add_argument('--rt', required=True)
    q = s.add_parser('quant')
    for k in ('type', 'stem', 'table', 'rt'): q.add_argument('--' + k, required=True)
    q.add_argument('--url'); q.add_argument('--local'); q.add_argument('--imatrix'); q.add_argument('--work', default='work'); q.add_argument('--max-missing', type=int, default=0)
    q = s.add_parser('test'); q.add_argument('--file', required=True); q.add_argument('--rt', required=True)
    q = s.add_parser('publish'); q.add_argument('--file', required=True); q.add_argument('--repo', required=True)
    a = p.parse_args(); globals()[a.c](a)


if __name__ == '__main__': main()
