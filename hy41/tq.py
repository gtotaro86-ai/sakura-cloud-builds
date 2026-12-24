#!/usr/bin/env python3
"""Hy4.1-flash als eine TQ-Datei fuer rund 40 GB VRAM. Gelesen wird mit dem offiziellen llama.cpp-Konverter.

Experten: Hadamard-Drehung je 128 Werte, dann Trellis-Code TQK7 (1,875 Bit) mit eigenem Viterbi-Encoder.
Alles andere: Typen von llama-quantize (--rest). Die N-Gram-Tabelle bleibt eine eigene Datei.
"""
import argparse, collections, ctypes, glob, json, math, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quant as Q
from quant import log
FMT = {'gate': (7, 146, 64), 'up': (7, 146, 64), 'down': (7, 146, 64)}  # K, ggml-Typ, Strahlbreite
KIND = re.compile(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$')


class Encoder:
    def __init__(self, path):
        f = self.f = ctypes.CDLL(str(Path(path).resolve())).tqfast_chunk
        f.argtypes = [ctypes.c_void_p, ctypes.c_int64] + [ctypes.c_int] * 4 + [ctypes.c_void_p] * 2

    def run(self, x, kind, pool):
        """x: [Experten, Zeilen, Spalten] F32. Liefert Bytes und (Fehlerquadrat, Energie)."""
        K, _, B = FMT[kind]; cols = x.shape[-1]; y = np.array(x, dtype=np.float32, order='C').reshape(-1, cols); rb = cols // 128 * (2 + 4 * K)
        if not np.isfinite(y).all(): sys.exit('ungueltige Werte')
        out = np.zeros((len(y), rb), np.uint8); step = 64
        def job(r):
            n = min(step, len(y) - r); st = np.zeros(2)
            if self.f(y[r:].ctypes.data, n, cols, K, B, 1, out[r:].ctypes.data, st.ctypes.data): raise ValueError('Encoder')
            return st
        return out, sum(pool.map(job, range(0, len(y), step)))


def convert(a):
    import runpy
    llama = Path(a.llama).resolve(); sys.path[:0] = [str(llama), str(llama / 'gguf-py')]
    import huggingface_hub
    if a.mode == 'plan': Q.compare_revision()
    load = huggingface_hub.snapshot_download; huggingface_hub.snapshot_download = lambda **k: load(**{**k, 'revision': Q.REV})
    Q.patch_remote(Q.Cache(Path(a.work) / 'cache', ahead=0 if a.mode == 'plan' else 6))
    from conversion.hy_v4_flash import HYV4FlashModel as M
    from gguf import gguf_writer as gw, GGMLQuantizationType as T
    from gguf.lazy import LazyNumpyTensor
    ex = Q.Experts(M); W = gw.GGUFWriter; head = W.write_header_to_file; ggml = Q.Ggml(a.rt)

    def go(self, path=None):
        W.write_header_to_file = head; infos = {n: t for d in self.tensors for n, t in d.items()}; work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
        if Q.TABLE in infos: sys.exit('Tabelle darf hier nicht dabei sein')
        shapes = {n: tuple(int(x) for x in t.shape) for n, t in infos.items()}; src = {n: int(t.dtype) for n, t in infos.items()}
        exps = [n for n in infos if KIND.match(n)]
        if len(exps) != 123 or any(not ex.source(n) for n in exps): sys.exit(f'{len(exps)} Experten-Tensoren')
        def size(n, t): return math.prod(shapes[n][:-1]) * (shapes[n][-1] // 128 * (2 + 4 * FMT[KIND.match(n)[2]][0]) if KIND.match(n) else ggml.row(t, shapes[n][-1]))
        if a.mode == 'experts':
            enc = Encoder(a.lib); stats = {}; t0 = time.time(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); todo = [n for n in exps if int(KIND.match(n)[1]) in a.layers and KIND.match(n)[2] in a.kinds]
            with ThreadPoolExecutor(Q.CPUS) as pool, ThreadPoolExecutor(1) as one:
                for n in todo:
                    kind = KIND.match(n)[2]; tot = np.zeros(2); it = ex.slices(n, shapes[n]); cur = next(it, None)
                    with open(out / f'{n}.bin', 'wb') as f:
                        while cur is not None:
                            nxt = one.submit(next, it, None); b, st = enc.run(cur[1], kind, pool); f.write(b); tot += st; cur = nxt.result()
                    if (out / f'{n}.bin').stat().st_size != size(n, 0): sys.exit(f'{n}: falsche Groesse')
                    stats[n] = tot[0] / tot[1]; log(n, f'Fehler {stats[n]:.4f}', f'{time.time() - t0:.0f}s')
                    if stats[n] > .2: sys.exit('Fehler zu gross')
            (out / f'stats-{a.layers[0]}-{a.kinds[0]}.json').write_text(json.dumps(stats)); sys.stdout.flush(); os._exit(0)
        def fresh(tensors):
            self.tensors, self.kv_data, self.fout, self.state = [tensors], [dict(self.kv_data[0])], None, gw.WriterState.NO_FILE
            for k in ('split.no', 'split.count', 'split.tensors.count'): self.kv_data[0].pop(k, None)
        def header(p):
            self.path = Path(p); head(self, Path(p)); self.write_kv_data_to_file(); self.write_ti_data_to_file(); f = self.fout[0]; self.write_padding(f, f.tell()); f.flush(); return f
        fresh(infos); f = header(work / 'plan.gguf'); end = f.tell() + sum(self.ggml_pad(t.nbytes, self.data_alignment) for t in infos.values()); f.close(); os.truncate(work / 'plan.gguf', end)
        if a.mode == 'plan':
            for q in ('Q3_K_M', 'Q4_K_M', 'Q5_K_M', 'Q6_K'):
                t, _ = Q.plan_types(a.rt, ggml, work / 'plan.gguf', q, a.imatrix, infos); log('Rest in', q, f"{sum(size(n, t[n]) for n in infos if n not in exps) / 2**30:.2f} GiB")
            big = sorted((n for n in infos if n not in exps), key=lambda n: -math.prod(shapes[n]))[:14]; log('Groesste uebrige:', [(n, shapes[n], t[n]) for n in big])
        types, _ = Q.plan_types(a.rt, ggml, work / 'plan.gguf', a.rest, a.imatrix, infos); (work / 'plan.gguf').unlink(); im = Q.load_imatrix(a.imatrix)
        for n in exps: types[n] = FMT[KIND.match(n)[2]][1]
        sizes = {n: size(n, types[n]) for n in infos}; e = sum(sizes[n] for n in exps); total = sum(sizes.values())
        log(f'Experten {e / 2**30:.2f} GiB, Rest {(total - e) / 2**30:.2f} GiB, zusammen {total / 2**30:.2f} GiB ({total / 1e9:.1f} GB)', collections.Counter(types.values()))
        if total > Q.MAX_PART: sys.exit('Datei zu gross')
        if a.mode == 'plan':
            enc = Encoder(a.lib)
            with ThreadPoolExecutor(Q.CPUS) as pool:
                for n in [x for x in exps if '.20.' in x]:
                    _, x = next(ex.slices(n, shapes[n], 32)); x = x[:2]; t0 = time.time(); _, st = enc.run(x, KIND.match(n)[2], pool); log('Probe', n, x.shape, f'Fehler {st[0] / st[1]:.4f}', f'{x.size / (time.time() - t0) / 1e6:.2f} Mio. Gewichte/s')
            log('Plan in Ordnung'); sys.stdout.flush(); os._exit(0)
        for n, t in infos.items(): t.dtype, t.nbytes = (types[n] if n in exps else T(types[n])), sizes[n]
        self.kv_data[0].pop('general.file_type', None); fresh(infos); self.add_quantization_version(2)
        self.add_uint32('agention.trellis.state_bits', 15); H = 'prism.hadamard.'
        self.add_uint32(H + 'version', 1); self.add_uint32(H + 'block_size', 128); self.add_string(H + 'transform', 'normalized-sylvester-walsh-hadamard')
        self.add_string(H + 'axis', 'input-last-dimension'); self.add_string(H + 'sign_mode', 'identity'); self.add_array(H + 'weight_names', exps)
        f = header(a.out); parts = Path(a.parts); t0 = time.time()
        with ThreadPoolExecutor(Q.CPUS) as pool:
            for k, n in enumerate(infos):
                if n in exps:
                    p = parts / f'{n}.bin'; got = p.stat().st_size
                    with open(p, 'rb') as g: shutil.copyfileobj(g, f, 16 << 20)
                    p.unlink()
                else:
                    raw = np.ascontiguousarray(LazyNumpyTensor.to_eager(infos[n].tensor)).reshape(-1).view(np.uint8); infos[n].tensor = None
                    if types[n] == src[n]: f.write(raw); got = raw.nbytes
                    else: got = Q.write_tensor(ggml, f, raw, src[n], types[n], shapes[n], im.get(n), pool)
                if got != sizes[n]: sys.exit(f'{n}: {got} statt {sizes[n]}')
                self.write_padding(f, got)
                if k % 100 == 0: log(f'[{k + 1}/{len(infos)}]', n, f'{time.time() - t0:.0f}s')
        f.flush(); f.close(); log('Datei fertig', a.out, os.path.getsize(a.out)); sys.stdout.flush(); os._exit(0)
    W.write_header_to_file = go
    sys.argv = ['convert_hf_to_gguf.py', '--remote', '--no-ple', '--outtype', 'bf16', '--outfile', str(Path(a.work) / 'x.gguf'), Q.MODEL]
    runpy.run_path(str(llama / 'convert_hf_to_gguf.py'), run_name='__main__'); sys.exit('Konverter endete ohne Ausgabe')


def test(a):
    res = []
    for q, want in (('The capital of France is', 'Paris'), ('Die Hauptstadt von Deutschland ist', 'Berlin')):
        t = time.time(); r = subprocess.run([a.bin, '-m', a.file, '--model-ple', a.table, '-p', q, '-n', '6', '--temp', '0', '-c', '256', '-ngl', '0', '-t', str(Q.CPUS), '--no-repack', '-no-cnv', '--no-warmup'], capture_output=True, text=True, errors='replace', stdin=subprocess.DEVNULL, timeout=9000)
        tail = r.stdout.split(q, 1)[-1][:200]; ok = r.returncode == 0 and want in tail; res.append(ok); log('Test', repr(q), 'ok' if ok else 'FALSCH', repr(tail), f'{time.time() - t:.0f}s')
        if not ok: print(r.stderr[-6000:])
    if not all(res): sys.exit('Testausgabe nicht plausibel, kein Upload')


def card(a):
    import requests
    api = Q.hub(); f = {s.rfilename: s for s in api.model_info(a.repo, files_metadata=True).siblings}[a.name]; st = {}
    for p in glob.glob(a.stats + '/stats-*.json'): st |= json.loads(Path(p).read_text())
    mean = {k: np.mean([v for n, v in st.items() if f'_{k}_' in n]) for k in FMT}; main = a.repo.replace('-TQ-GGUF', '-GGUF'); stem = main.split('/')[1].removesuffix('-GGUF')
    lic = requests.get(f'https://huggingface.co/{Q.MODEL}/resolve/{Q.REV}/LICENSE', timeout=60); lic.raise_for_status()
    api.upload_file(path_or_fileobj=lic.content, path_in_repo='LICENSE', repo_id=a.repo, commit_message='Add LICENSE of the original model')
    text = f'''---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: {Q.MODEL}
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
- gguf
- trellis
- strix-halo
- sakura
---

# Sakura Agent-Venus 125BA6B · TQ (experimental)

One file for machines with about 38 GB of GPU memory, for example AMD Strix Halo with 64 GB. Independent community quantization of [{Q.MODEL}](https://huggingface.co/{Q.MODEL}), not an official release.

**This file does not load in upstream llama.cpp.** It needs a runtime with AgentionAI's trellis types (TQ2_T, TQK7), such as [agentionai/llama.cpp](https://github.com/agentionai/llama.cpp).

| File | Size |
|---|---:|
| `{a.name}` | {f.size / 1e9:.1f} GB ({f.size / 2**30:.1f} GiB) |

You also need the shared n-gram table and, for images, the projector. Both are in [{main}](https://huggingface.co/{main}).

```bash
hf download {a.repo} {a.name} --local-dir venus
hf download {main} {stem}-NGRAM-IQ4_NL.gguf mmproj-{stem}-F16.gguf --local-dir venus
llama-server -m venus/{a.name} --model-ple venus/{stem}-NGRAM-IQ4_NL.gguf --mmproj venus/mmproj-{stem}-F16.gguf \\
  -ngl 999 -fa on --jinja -c 65536 -ctk q8_0 -ctv q8_0
```

## How it was made

- Routed experts: normalized Hadamard rotation in blocks of 128, then trellis codes. gate/up TQK7 (1.875 bits), down TQ2_T (2.125 bits). Mean relative squared error: gate {mean['gate']:.3f}, up {mean['up']:.3f}, down {mean['down']:.3f}.
- Everything else: Q6_K or better, with [Unsloth's importance matrix](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) of the base model Qwen3.8-Flash-Next.
- The format and codebook are AgentionAI's (MIT). **The encoder is our own, not AgentionAI's production encoder**, so quality can differ from their Gyro files.

**Tested:** two short prompts were answered correctly on a CPU. **Not measured:** KL divergence, benchmarks, tool calling, image input, GPU speed. The MTP draft head is not included.

## License

[Qwen Community License 1.0](LICENSE), as the original. **Changed files:** the weights were converted to GGUF and quantized by webmp3.

SHA-256: `{Q.digest_of(f)}`
'''
    api.upload_file(path_or_fileobj=text.encode(), path_in_repo='README.md', repo_id=a.repo, commit_message='Add model card'); log('Karte geschrieben')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='c', required=True); q = s.add_parser('convert')
    for k in ('mode', 'llama', 'rt'): q.add_argument('--' + k, required=True)
    for k in ('imatrix', 'lib', 'out', 'parts'): q.add_argument('--' + k)
    q.add_argument('--rest', default='Q5_K_M'); q.add_argument('--kinds', type=lambda v: v.split(',')); q.add_argument('--work', default='work'); q.add_argument('--layers', type=lambda v: [int(x) for x in v.split(',')])
    q = s.add_parser('test'); [q.add_argument('--' + k, required=True) for k in ('bin', 'file', 'table')]
    q = s.add_parser('card'); [q.add_argument('--' + k, required=True) for k in ('repo', 'name', 'stats')]
    a = p.parse_args(); globals()[a.c](a)
