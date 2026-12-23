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
    # kleine, empfindliche Tensoren genauer; der MTP-Block hat keine imatrix-Daten
    for rule in a.rules.split(): opt += ['--tensor-type', rule]
    text = run([rt / 'llama-quantize', '--keep-split', '--max-buffer-size', '3000', *opt, src[0], w / f'{a.stem}.gguf', a.type, os.cpu_count()], f'quantize-{a.type}', env=env)
    miss = re.search(r'(\d+) quantizable tensors have no imatrix data', text)
    if miss: print('\n'.join(l for l in text.splitlines() if 'imatrix' in l)[:3000])
    if a.imatrix and miss and int(miss.group(1)) > a.max_missing: sys.exit(f'{miss.group(1)} Tensoren ohne imatrix')
    for p in src: p.unlink()
    Path('names.json').write_text(json.dumps(sorted(names)))


def merge(a):
    rt = Path(a.rt).resolve(); env = clean_env(rt); w = Path(a.work); names = set(json.loads(Path('names.json').read_text())); total = len(names)
    for i in (1, 2):
        o = w / f'{a.stem}-0000{i}-of-00002.gguf'; patch(o, 3, total + 1); o.rename(w / f'{a.stem}-0000{i}-of-00003.gguf')
    part3 = w / f'{a.stem}-00003-of-00003.gguf'; os.replace(a.table, part3)
    final = Path(f'{a.stem}.gguf')
    run([rt / 'llama-gguf-split', '--merge', w / f'{a.stem}-00001-of-00003.gguf', final], f'merge', env=env)
    for p in w.glob('*.gguf'): p.unlink()
    got = header(final)['tensors']
    if set(got) != names | {'per_layer_token_embd.weight'}: sys.exit('Tensorliste stimmt nicht')
    log('fertige Datei', final, final.stat().st_size)


def test(a):
    rt = Path(a.rt).resolve(); env = clean_env(rt); res = []
    for q, want in (('The capital of France is', 'Paris'), ('Die Hauptstadt von Deutschland ist', 'Berlin'), ('def add(a, b):\n    """Return the sum of a and b."""\n    return', 'a + b')):
        text = run([rt / 'llama-completion', '-m', a.file, '-p', q, '-n', '16', '--temp', '0', '-c', '512', '-ngl', '0', '-t', os.cpu_count(), '--no-repack', '-no-cnv', '--no-warmup'], f'test{len(res)}', timeout=5400, env=env)
        tail = text.split(q, 1)[-1][:300]; ok = want in tail; res.append(ok); log('Test', repr(q), 'ok' if ok else 'FALSCH', repr(tail[:120]))
    if a.chat:  # nur zur Ansicht, blockiert nichts
        r = subprocess.run([rt / 'llama-completion', '-m', a.file, '--jinja', '-cnv', '-st', '-p', 'Was ist 17 mal 23? Antworte kurz auf Deutsch.', '-n', '300', '--temp', '0', '-c', '1024', '-ngl', '0', '-t', str(os.cpu_count()), '--no-repack', '--no-warmup'], capture_output=True, text=True, errors='replace', env=env, stdin=subprocess.DEVNULL)
        log('Chat-Test', r.returncode, '391' in r.stdout, repr(r.stdout[-900:]))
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


NOTE = {'Q4_K_M': 'Best quality of this set', 'IQ3_XXS': 'Smaller, for less memory', 'IQ2_XS': 'Smallest, clearly lossier'}


def card(a):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ['HF_TOKEN'].strip()); api.create_repo(a.repo, repo_type='model', private=False, exist_ok=True)
    files = {x.rfilename: x for x in api.model_info(a.repo, files_metadata=True).siblings if x.rfilename.endswith('.gguf')}
    if a.final and not any('mmproj' not in f for f in files): sys.exit('keine Quantisierung vorhanden')
    head = '''---
license: apache-2.0
base_model: inclusionAI/Agent-Venus-35BA3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
- gguf
- llama.cpp
- imatrix
- agent
---

# Sakura Agent-Venus 35BA3B · GGUF
'''
    if not a.final:
        body = '\n**This repository is still being filled.** Files appear as soon as they pass their test.\n'
    else:
        rows = ''
        for f in sorted(files, key=lambda f: -files[f].size):
            q = next((k for k in NOTE if f.endswith(f'-{k}.gguf')), None)
            sha = files[f].lfs['sha256'] if isinstance(files[f].lfs, dict) else files[f].lfs.sha256
            rows += f"| [`{f}`](https://huggingface.co/{a.repo}/blob/main/{f}) | {files[f].size / 1e9:.1f} GB | {NOTE[q] if q else 'Vision projector, needed for images'} | `{sha[:16]}` |\n"
        first = next(k for k in NOTE if any(f.endswith(f'-{k}.gguf') for f in files))
        vision = any('mmproj' in f for f in files)
        body = f'''
Independent community quantizations of [inclusionAI/Agent-Venus-35BA3B](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B), a multimodal agent model built on Qwen4-35B-A3B. Not an official release of the original authors.

They are standard GGUF files for upstream llama.cpp. Use build b13642 or newer (the build used here).

| File | Size | Use | SHA-256 (start) |
|---|---:|---|---|
{rows}
Full precision: [{a.bf16}](https://huggingface.co/{a.bf16})

## Usage

```bash
llama-server -hf {a.repo}:{first} --jinja -c 32768
```
{'llama.cpp fetches the vision projector automatically with `-hf`.' if vision else ''}

About 11.5 GB of every file is the n-gram table. llama.cpp can read it from disk on demand, so it does not have to fit into memory.

## How the files were made

- Source: our BF16 conversion of the original weights, quantized with the unmodified `llama-quantize` of llama.cpp b13642.
- Importance matrix: [Unsloth's matrix](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) for the **base model** Qwen4-35B-A3B, not one computed on Agent-Venus. Thanks to Unsloth for publishing it.
- N-gram table: IQ4_NL in every file. Hyper-connection tensors: Q8_0. The MTP block has no matrix data and stays at Q4_K or better.

## What was tested

Every file generated text on a CPU before upload and had to complete three simple prompts correctly (English, German, Python). The SHA-256 was checked again after the upload.

**Not measured:** KL divergence, benchmarks, tool calling, image input and speed. Results of the original model may not carry over to the small files.

## License

Apache 2.0, as the original model. The weights were changed only by quantization.
'''
    api.upload_file(path_or_fileobj=(head + body).encode(), path_in_repo='README.md', repo_id=a.repo, commit_message='Update model card' if a.final else 'Add provisional card')
    log('Karte geschrieben', list(files))


def main():
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='c', required=True)
    q = s.add_parser('table'); q.add_argument('--src', required=True); q.add_argument('--out', required=True); q.add_argument('--rt', required=True)
    q = s.add_parser('quant')
    for k in ('type', 'stem', 'rt'): q.add_argument('--' + k, required=True)
    q.add_argument('--rules', default='')
    q.add_argument('--url'); q.add_argument('--local'); q.add_argument('--imatrix'); q.add_argument('--work', default='work'); q.add_argument('--max-missing', type=int, default=0)
    q = s.add_parser('merge'); q.add_argument('--work', default='work')
    for k in ('stem', 'table', 'rt'): q.add_argument('--' + k, required=True)
    q = s.add_parser('card'); q.add_argument('--repo', required=True); q.add_argument('--bf16', required=True); q.add_argument('--final', action='store_true')
    q = s.add_parser('test'); q.add_argument('--chat', action='store_true'); q.add_argument('--file', required=True); q.add_argument('--rt', required=True)
    q = s.add_parser('publish'); q.add_argument('--file', required=True); q.add_argument('--repo', required=True)
    a = p.parse_args(); globals()[a.c](a)


if __name__ == '__main__': main()
