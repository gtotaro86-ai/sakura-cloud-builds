#!/usr/bin/env python3
"""Agent-Venus-125BA6B: Q2_K bis Q6_K ohne N-Gram-Tabelle, dazu die Tabelle genau einmal als eigene Datei (llama.cpp --ple).

Das BF16-Modell (rund 257 GB ohne Tabelle) liegt nie auf der Platte. Der offizielle Konverter liest die Gewichte ueber HTTP. Vor dem
Schreiben legt das unveraenderte llama-quantize (--dry-run auf einer Datei, die nur den Kopf enthaelt) den Typ jedes Tensors fest.
Danach wird Tensor fuer Tensor mit der offiziellen ggml-Bibliothek umgerechnet. Jeder Job schreibt genau einen Teil.
"""
import argparse, collections, ctypes, hashlib, json, math, os, re, struct, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

MODEL = 'inclusionAI/Agent-Venus-125BA6B'
REV = 'bd86ac0f7238102bee291d7cc6e6057868b6cf92'
PARTS = {'Q2_K': 2, 'Q3_K_M': 2, 'Q4_K_M': 2, 'Q5_K_M': 3, 'Q6_K': 3}
TRUNK = 48  # Block 48 ist der MTP-Block, fuer ihn gibt es keine imatrix-Daten
MAX_PART = 49_500_000_000  # Grenze des Hubs: 50 GB je Datei
TABLE = 'per_layer_token_embd.weight'
BLOCK = 64 << 20
CPUS = os.cpu_count() or 1


def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------- Lesen ueber HTTP ----------
def http_range(url, start, size):
    import requests
    for i in range(8):
        try:
            r = requests.get(url, headers={'Range': f'bytes={start}-{start + size - 1}', 'User-Agent': 'sakura-venus'}, timeout=(20, 120))
            if r.status_code == 416: return b''
            if r.status_code != 206: raise OSError(f'HTTP {r.status_code}')
            total = int(r.headers['Content-Range'].split('/')[-1])
            if len(r.content) != min(size, total - start): raise OSError('Antwort unvollstaendig')
            return r.content
        except Exception as e:
            if i == 7: raise
            log('neuer Versuch', url.rsplit('/', 1)[-1], start, type(e).__name__, str(e)[:100]); time.sleep(min(60, 3 * 2 ** i))


class Cache:
    """Liest 64-MB-Bloecke voraus und haelt sie auf der Platte. Die Experten einer Schicht liegen verstreut, jeder Block wird aber nur einmal geladen."""
    def __init__(self, folder, limit=30 << 30, ahead=6):
        self.dir = Path(folder); self.dir.mkdir(parents=True, exist_ok=True)
        self.limit, self.ahead = limit // BLOCK, ahead
        self.pool, self.lock, self.items = ThreadPoolExecutor(8), threading.Lock(), collections.OrderedDict()

    def _load(self, url, i, path):
        data = http_range(url, i * BLOCK, BLOCK); path.write_bytes(data); return path

    def _want(self, url, i):
        with self.lock:
            key = (url, i)
            if key not in self.items:
                self.items[key] = self.pool.submit(self._load, url, i, self.dir / (hashlib.sha1(url.encode()).hexdigest()[:12] + f'-{i}'))
            self.items.move_to_end(key)
            while len(self.items) > self.limit and next(iter(self.items.values())).done():
                _, f = self.items.popitem(last=False)
                if not f.exception(): f.result().unlink(missing_ok=True)
            return self.items[key]

    def read(self, url, start, size):
        out, pos = bytearray(size), 0
        while pos < size:
            i, off = divmod(start + pos, BLOCK); f = self._want(url, i)
            for k in range(1, self.ahead + 1): self._want(url, i + k)
            with open(f.result(), 'rb') as h: h.seek(off); data = h.read(min(size - pos, BLOCK - off))
            if not data: raise OSError(f'Ende der Datei erreicht: {url}')
            out[pos:pos + len(data)] = data; pos += len(data)
        return bytes(out)


def patch_remote(cache):
    import requests
    from gguf.utility import SafetensorRemote
    def get(cls, url, start, size=-1):
        url = url.replace('/resolve/main/', f'/resolve/{REV}/')
        if size < 0:
            r = requests.get(url, timeout=120); r.raise_for_status(); return r.content[start:]
        if size == 0: return b''
        return http_range(url, start, size) if start == 0 or cache is None else cache.read(url, start, size)
    def exists(cls, url): return not url.endswith('/model.safetensors')
    SafetensorRemote.get_data_by_range, SafetensorRemote.check_file_exist = classmethod(get), classmethod(exists)


# ---------- ggml ----------
class Ggml:
    def __init__(self, rt):
        g = self.g = ctypes.CDLL(str(next(Path(rt).resolve().glob('libggml-base.so*'))))
        g.ggml_row_size.restype = ctypes.c_size_t; g.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        g.ggml_type_name.restype = ctypes.c_char_p; g.ggml_type_name.argtypes = [ctypes.c_int]
        g.ggml_quantize_init.argtypes = [ctypes.c_int]
        g.ggml_quantize_chunk.restype = ctypes.c_size_t
        g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        g.ggml_validate_row_data.restype = ctypes.c_bool; g.ggml_validate_row_data.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        self.ids = {}
        for i in range(43):
            n = g.ggml_type_name(i)
            if n: self.ids[n.decode().lower()] = i

    def row(self, t, n): return self.g.ggml_row_size(t, n)

    def quantize(self, raw, src, dst, cols, weights=None):
        """raw: Zeilen als Bytes (F32, F16 oder BF16). weights: eine Zeile imatrix oder None."""
        if src == 30: x = (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32)
        elif src == 1: x = np.frombuffer(raw, '<f2').astype(np.float32)
        elif src == 0: x = np.frombuffer(raw, '<f4')
        else: raise ValueError(f'Quelltyp {src}')
        if not np.isfinite(x).all(): raise ValueError('ungueltige Werte in der Quelle')
        rows = x.size // cols; out = np.empty(rows * self.row(dst, cols), np.uint8)
        w = None if weights is None else weights.ctypes.data
        if self.g.ggml_quantize_chunk(dst, x.ctypes.data, out.ctypes.data, 0, rows, cols, w) != out.nbytes: raise ValueError('falsche Groesse')
        if not self.g.ggml_validate_row_data(dst, out.ctypes.data, out.nbytes): raise ValueError('ungueltige Ausgabe')
        return out


def load_imatrix(path):
    """Wie load_imatrix in llama-quantize: Summe geteilt durch Anzahl je Experte, 1 fuer Experten ohne Daten."""
    from gguf import GGUFReader
    t = {x.name: np.array(x.data, dtype=np.float32) for x in GGUFReader(str(path)).tensors}; res = {}
    for name, sums in t.items():
        if not name.endswith('.in_sum2'): continue
        base = name[:-len('.in_sum2')]
        if 'ple_conv1d' in base: continue  # wie --exclude-weights unten
        counts = t[base + '.counts'].reshape(-1); v = sums.reshape(counts.size, -1)
        res[base] = np.where(counts[:, None] > 0, v / np.maximum(counts[:, None], 1e-30), 1).astype(np.float32)
    if not res: sys.exit('imatrix ist leer')
    # Der Konverter legt Gewichte mit demselben Eingang zusammen ([a | b]). Aeltere Matrizen kennen nur die Einzelnamen, die Werte gelten fuer beide.
    new = 0
    for base in list(res):
        for old, merged in (('.attn_qkv.weight', '.attn_qkv_gate.weight'), ('.hc_attn_down.weight', '.hc_attn_down_inject.weight'), ('.hc_ffn_down.weight', '.hc_ffn_down_inject.weight'), ('.ssm_beta.weight', '.ssm_beta_alpha.weight')):
            if base.endswith(old) and base[:-len(old)] + merged not in res: res[base[:-len(old)] + merged] = res[base]; new += 1
    log(len(res), 'imatrix-Eintraege, davon', new, 'fuer zusammengelegte Gewichte', collections.Counter(re.sub(r'\d+', 'N', b) for b in res))
    return res


def write_tensor(ggml, out, raw, src, dst, shape, im, pool):
    """shape in numpy-Reihenfolge (..., Zeilen, Spalten). Zeilen verschiedener Experten kommen nie in denselben Block."""
    cols = shape[-1]; rows = math.prod(shape[:-1]); per = shape[-2] if len(shape) > 1 else 1; rs = ggml.row(src, cols); mv = memoryview(raw)
    if len(mv) != rows * rs: raise ValueError(f'Laenge {len(mv)} statt {rows * rs}')
    if im is not None: im = im.reshape(rows // per, cols)  # 3D-Tensoren ohne Experten (attn_k_b, attn_v_b) haben nur einen Zaehler
    step = max(1, (4 << 20) // cols); jobs = []
    for e in range(rows // per):
        w = None if im is None else np.ascontiguousarray(im[e])
        jobs += [(e * per + r, min(step, per - r), w) for r in range(0, per, step)]
    run = lambda j: ggml.quantize(mv[j[0] * rs:(j[0] + j[1]) * rs], src, dst, cols, j[2])
    n = 0; w = CPUS * 4
    for i in range(0, len(jobs), w):
        for o in pool.map(run, jobs[i:i + w]): out.write(o); n += o.nbytes
    return n


# ---------- Modell ----------
class Experts:
    """Experten-Tensoren in Scheiben. Als Ganzes braucht der Konverter dafuer ueber 10 GB, mehr als ein Runner uebrig hat.

    Merkt sich, aus welchem Original der Konverter einen Experten-Tensor macht. Beim Schreiben laeuft jede Scheibe durch dieselbe
    Konverterfunktion (modify_tensors) wie sonst der ganze Tensor."""
    STEP = 32

    def __init__(self, cls):
        self.whole, self.single = {}, {}; self.orig = orig = cls.modify_tensors; me = self
        def modify(model, data, name, bid):
            m = re.search(r'mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$', name)
            if m: me.single.setdefault((bid, m[2]), {})[int(m[1])] = me.remote(model, name)
            for new, t in orig(model, data, name, bid):
                if not m and new.endswith('_exps.weight') and '.experts.' in name:
                    r = me.remote(model, name)  # beim MTP-Block ruft sich die Funktion mit neuem Namen selbst auf, dann gilt der aeussere Name
                    if r is not None: me.whole[new] = (model, name, bid, r)
                yield new, t
        cls.modify_tensors = modify

    @staticmethod
    def remote(model, name):
        get = model.model_tensors.get(name); t = get() if get else None
        args = getattr(t, '_args', ()) if t is not None else ()
        return args[0] if args and hasattr(args[0], 'offset_start') else None

    def source(self, n):
        m = re.match(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$', n)
        if not m: return None
        one = self.single.get((int(m[1]), m[2]))
        if one: return None if None in one.values() else ('einzeln', [one[i] for i in range(len(one))])
        w = self.whole.get(n); return ('gestapelt', w) if w and w[3] is not None else None

    def slices(self, n, shape, limit=None):
        """Liefert (erster Experte, F32-Werte [Experten, Zeilen, Spalten])."""
        import torch
        from gguf.utility import SafetensorRemote as S
        kind, src = self.source(n); dt = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32}
        def load(r, start, size, sh): return torch.frombuffer(bytearray(S.get_data_by_range(r.url, r.offset_start + start, size)), dtype=dt[r.dtype]).reshape(sh).to(torch.float32)
        for e in range(0, limit or shape[0], self.STEP):
            k = min(self.STEP, shape[0] - e)
            if kind == 'einzeln': t = torch.stack([load(r, 0, r.size, tuple(r.shape)) for r in src[e:e + k]])
            else:
                model, name, bid, r = src
                if r.shape[0] != shape[0]: raise ValueError(f'{name}: {r.shape} passt nicht zu {shape}')
                per = r.size // shape[0]; part = load(r, e * per, k * per, (k, *r.shape[1:]))
                t = dict(self.orig(model, part, name, bid))[n]; del part
            if tuple(t.shape) != (k, *shape[1:]): raise ValueError(f'{n}: Scheibe {tuple(t.shape)} statt {(k, *shape[1:])}')
            yield e, np.ascontiguousarray(t.numpy())


def rss():
    import resource
    return f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB RAM hoechstens'


def clean_env(rt): return {'PATH': os.environ['PATH'], 'HOME': os.environ.get('HOME', '/tmp'), 'LD_LIBRARY_PATH': str(Path(rt).resolve())}


def rules(qtype):
    """Wie bei Agent-Venus-35B: kleine, empfindliche Tensoren genauer, der MTP-Block nie unter Q4_K."""
    r = ['hc_=q8_0', 'beta_alpha=q8_0'] + ([rf'blk\.{TRUNK}\.=q4_k'] if qtype in ('Q2_K', 'Q3_K_M') else [])
    return [x for y in r for x in ('--tensor-type', y)]


def plan_types(rt, ggml, head, qtype, imatrix, infos):
    cmd = [Path(rt).resolve() / 'llama-quantize', '--dry-run'] + (['--imatrix', imatrix, '--exclude-weights', 'ple_conv1d'] if imatrix else []) + rules(qtype) + [head, qtype]
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, errors='replace', env=clean_env(rt)); text = r.stdout + r.stderr
    if r.returncode: print(text[-5000:]); sys.exit('llama-quantize --dry-run gescheitert')
    types = {}
    for m in re.finditer(r'^.*?\[\s*\d+/\s*\d+\]\s+(\S+)\s+- \[[^\]]*\], type =\s*(\S+), size = [\d.]+ MiB(?: -> [\d.]+ MiB \((\S+)\))?', text, re.M):
        types[m[1]] = ggml.ids[(m[3] or m[2]).lower()]
    if set(types) != set(infos): print(text[-3000:]); sys.exit(f'Plan passt nicht: {len(types)} statt {len(infos)} Tensoren')
    missing = re.findall(r'^.*?:\s{5}(\S+\.weight)$', text, re.M)
    if missing: log(len(missing), 'Tensoren ohne imatrix laut llama-quantize')
    return types, missing


def split(infos, sizes, count):
    goal = sum(sizes.values()) / count; parts, acc = [{}], 0
    for n, ti in infos.items():
        if parts[-1] and len(parts) < count and acc + sizes[n] / 2 > goal * len(parts): parts.append({})
        parts[-1][n] = ti; acc += sizes[n]
    return parts


def takeover(a, ggml, experts=None):
    """Haengt sich an die Stelle, an der der Konverter alle Tensoren kennt, aber noch keine Gewichte gelesen hat."""
    from gguf import gguf_writer as gw
    from gguf import GGMLQuantizationType as T
    from gguf.lazy import LazyNumpyTensor
    W = gw.GGUFWriter; head_orig = W.write_header_to_file

    def fresh(self, tensors):
        self.tensors, self.kv_data, self.fout, self.state = tensors, [dict(self.kv_data[0])], None, gw.WriterState.NO_FILE
        for k in ('split.no', 'split.count', 'split.tensors.count'): self.kv_data[0].pop(k, None)

    def headers(self, path):
        self.path = Path(path); head_orig(self, Path(path)); self.write_kv_data_to_file(); self.write_ti_data_to_file()
        names = [Path(f.name) for f in self.fout]
        for f in self.fout: self.write_padding(f, f.tell()); f.flush()
        return names

    def go(self, path=None):
        W.write_header_to_file = head_orig
        infos = {n: t for d in self.tensors for n, t in d.items()}; work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
        if TABLE in infos: sys.exit('Tabelle darf hier nicht dabei sein')
        fresh(self, [infos]); plan = headers(self, work / 'plan.gguf')[0]
        end = self.fout[0].tell() + sum(self.ggml_pad(t.nbytes, self.data_alignment) for t in infos.values())
        for f in self.fout: f.close()
        os.truncate(plan, end); log('Modellkopf', len(infos), 'Tensoren', f'{end / 1e9:.1f} GB BF16 ohne Tabelle')
        im = load_imatrix(a.imatrix) if a.imatrix else {}; src = {n: int(t.dtype) for n, t in infos.items()}; shapes = {n: tuple(int(x) for x in t.shape) for n, t in infos.items()}
        plans = {}
        for q in (a.type.split(',')):
            types, missing = plan_types(a.rt, ggml, plan, q, a.imatrix, infos)
            bad = [n for n in missing if '_exps' in n and int(n.split('.')[1]) < a.trunk]
            if bad: sys.exit(f'Experten ohne imatrix: {bad[:5]}')
            for n in infos:
                if types[n] != src[n] and n in im and im[n].size != shapes[n][-1] * math.prod(shapes[n][:-2]): sys.exit(f'imatrix passt nicht zu {n}: {im[n].shape} {shapes[n]}')
            plans[q] = types
            sizes = {n: math.prod(shapes[n][:-1]) * ggml.row(types[n], shapes[n][-1]) for n in infos}
            count = a.parts or PARTS[q]; parts = split(infos, sizes, count)
            per = [sum(sizes[n] for n in p) for p in parts]
            log(q, f'{sum(per) / 1e9:.1f} GB in {len(parts)} Teilen', [f'{x / 1e9:.1f}' for x in per], collections.Counter(types.values()))
            if len(parts) != count or max(per) > MAX_PART: sys.exit('Aufteilung passt nicht')
        plan.unlink()
        if a.plan and experts:
            names = [n for n in infos if n.endswith('_exps.weight')]; miss = [n for n in names if not experts.source(n)]
            log(len(names), 'Experten-Tensoren, davon ohne Scheibenweg:', miss[:5])
            if not names or miss: sys.exit('Scheibenweg fehlt')
            for n in names[:3]:
                e, x = next(experts.slices(n, shapes[n], Experts.STEP)); buf = open(os.devnull, 'wb')
                for q, t in plans.items():
                    with ThreadPoolExecutor(CPUS) as pool: size = write_tensor(ggml, buf, x.reshape(-1).view(np.uint8), 0, t[n], x.shape, im[n].reshape(shapes[n][0], -1)[:len(x)], pool)
                    if size != math.prod(x.shape[:-1]) * ggml.row(t[n], x.shape[-1]): sys.exit(f'{n}: falsche Groesse')
                log('Probe', n, experts.source(n)[0], x.shape, f'Streuung {x.std():.5f}', [t[n] for t in plans.values()], rss())
        if a.plan and experts:  # jede uebrige Tensorform einmal wirklich umrechnen
            seen = {}
            for n in infos:
                if types[n] != src[n] and not experts.source(n): seen.setdefault((shapes[n], types[n], n in im and im[n].shape), n)
            with ThreadPoolExecutor(CPUS) as pool, open(os.devnull, 'wb') as buf:
                for n in seen.values():
                    raw = np.ascontiguousarray(LazyNumpyTensor.to_eager(infos[n].tensor)).reshape(-1).view(np.uint8); infos[n].tensor = None
                    for t in plans.values():
                        if t[n] != src[n] and write_tensor(ggml, buf, raw, src[n], t[n], shapes[n], im.get(n), pool) != math.prod(shapes[n][:-1]) * ggml.row(t[n], shapes[n][-1]): sys.exit(f'{n}: falsche Groesse')
                    del raw
            log(len(seen), 'weitere Tensorformen umgerechnet', rss())
        if a.plan: log('Plan in Ordnung'); sys.stdout.flush(); os._exit(0)
        for n, t in infos.items(): t.dtype, t.nbytes = T(types[n]), sizes[n]
        self.kv_data[0].pop('general.file_type', None)
        fresh(self, parts); self.add_file_type(FTYPE[a.type]); self.add_quantization_version(2)
        names = headers(self, work / f'{a.stem}.gguf'); i = a.part - 1
        for k, f in enumerate(self.fout):
            if k != i: f.close(); names[k].unlink()
            for n in ([] if k == i else parts[k]): parts[k][n].tensor = None
        out = self.fout[i]; todo = list(parts[i]); t0 = time.time(); done = 0

        def fetch(n):
            if experts and types[n] != src[n] and experts.source(n): parts[i][n].tensor = None; return None
            x = LazyNumpyTensor.to_eager(parts[i][n].tensor); parts[i][n].tensor = None
            return np.ascontiguousarray(x).reshape(-1).view(np.uint8)
        with ThreadPoolExecutor(1) as ahead, ThreadPoolExecutor(CPUS) as pool:
            nxt = ahead.submit(fetch, todo[0])
            for k, n in enumerate(todo):
                raw = nxt.result(); nxt = ahead.submit(fetch, todo[k + 1]) if k + 1 < len(todo) else None
                if raw is None:
                    size, it = 0, experts.slices(n, shapes[n]); weights = im[n].reshape(shapes[n][0], -1) if n in im else None
                    with ThreadPoolExecutor(1) as one:  # die naechste Scheibe laden, waehrend die aktuelle umgerechnet wird
                        cur = next(it, None)
                        while cur is not None:
                            f = one.submit(next, it, None); e, x = cur
                            size += write_tensor(ggml, out, x.reshape(-1).view(np.uint8), 0, types[n], x.shape, None if weights is None else weights[e:e + len(x)], pool)
                            del x; cur = f.result()
                elif types[n] == src[n]: out.write(raw); size = raw.nbytes
                else: size = write_tensor(ggml, out, raw, src[n], types[n], shapes[n], im.get(n), pool)
                if size != sizes[n]: sys.exit(f'{n}: {size} statt {sizes[n]} Bytes')
                self.write_padding(out, size); done += size
                if k % 20 == 0 or raw is None: log(f'[{k + 1}/{len(todo)}]', n, f'{done / per[i] * 100:.0f} %', f'{time.time() - t0:.0f}s', rss())
                del raw
        out.flush(); out.close(); log('Teil fertig', names[i], names[i].stat().st_size); sys.stdout.flush(); os._exit(0)
    W.write_header_to_file = go


FTYPE = {'Q2_K': 10, 'Q3_K_M': 12, 'Q4_K_M': 15, 'Q5_K_M': 17, 'Q6_K': 18}


def compare_revision():
    """Hat Tencent seit dem festgelegten Stand etwas geaendert, das ins GGUF eingeht? Texte und Bilder zaehlen nicht."""
    from huggingface_hub import HfApi
    api = HfApi(); now = api.model_info(MODEL).sha
    if now == REV: return
    old, new = ({f.path: f.blob_id for f in api.list_repo_tree(MODEL, recursive=True, revision=r) if hasattr(f, 'blob_id')} for r in (REV, now))
    diff = sorted(n for n in set(old) | set(new) if old.get(n) != new.get(n)); log('Original jetzt', now, 'geaendert:', diff)
    if any(n.endswith(('.safetensors', '.json', '.jinja', '.jsonl', '.txt', '.model', '.tiktoken', '.py')) for n in diff): sys.exit('Das Original hat sich inhaltlich geaendert, bitte pruefen')


def convert(a):
    import runpy
    llama = Path(a.llama).resolve(); sys.path[:0] = [str(llama), str(llama / 'gguf-py')]
    import huggingface_hub
    if a.plan: compare_revision()
    load = huggingface_hub.snapshot_download  # Einstellungen und Tokenizer vom selben festen Stand wie die Gewichte
    huggingface_hub.snapshot_download = lambda **k: load(**{**k, 'revision': REV})
    ggml = Ggml(a.rt)
    for q in a.type.split(','): ggml.g.ggml_quantize_init(ggml.ids[{'Q2_K': 'q2_k', 'Q6_K': 'q6_k'}.get(q, q.lower()[:4])])
    patch_remote(Cache(Path(a.work) / 'cache', ahead=0 if a.plan else 6))
    from conversion.qwen4exp import Qwen4ExpTextModel
    takeover(a, ggml, Experts(Qwen4ExpTextModel))
    sys.argv = ['convert_hf_to_gguf.py', '--remote', '--no-ple', '--outtype', 'bf16', '--outfile', str(Path(a.work) / 'x.gguf'), MODEL]
    runpy.run_path(str(llama / 'convert_hf_to_gguf.py'), run_name='__main__'); sys.exit('Konverter endete ohne Ausgabe')


def table(a):
    """Die 128 Teile der N-Gram-Tabelle nach Nummer hintereinander, als IQ4_NL."""
    llama = Path(a.llama).resolve(); sys.path[:0] = [str(llama), str(llama / 'gguf-py')]
    import requests
    from gguf import GGUFWriter, GGMLQuantizationType as T
    from gguf.utility import SafetensorRemote
    patch_remote(None); g = Ggml(a.rt); g.g.ggml_quantize_init(20)
    cfg = requests.get(f'https://huggingface.co/{MODEL}/resolve/{REV}/config.json', timeout=60).json(); cfg = {**cfg, **(cfg.get('text_config') or {})}
    found = {}
    for n, t in SafetensorRemote.get_list_tensors_hf_model(MODEL).items():
        m = re.search(r'\.ngram_embedding\.shard_(\d+)(?:\.weight)?$', n)
        if m: found[int(m[1])] = t
    ids = sorted(found)
    if ids != list(range(cfg['split_ngram_parts'])): sys.exit(f"{len(ids)} Tabellenteile statt {cfg['split_ngram_parts']}")
    if len({(t.shape[1], t.dtype) for t in found.values()}) != 1 or found[0].dtype not in ('BF16', 'F16', 'F32'): sys.exit('Tabellenteile sind uneinheitlich')
    cols = found[0].shape[1]; rows = sum(found[i].shape[0] for i in ids); rs = g.row(20, cols)
    log('Tabelle', len(ids), 'Teile', rows, 'x', cols, f'{rows * rs / 1e9:.1f} GB')
    w = GGUFWriter(a.out, 'qwen4exp' if not a.arch else a.arch); w.add_name('Agent-Venus 125BA6B n-gram table'); w.add_quantization_version(2)
    w.add_tensor_info(TABLE, (rows, cols), np.dtype(np.float32), rows * rs, raw_dtype=T(20))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file(); f = w.fout[0]; w.write_padding(f, f.tell()); start = f.tell()
    jobs = []
    for i in ids:
        t = found[i]; b = cols * {'BF16': 2, 'F16': 2, 'F32': 4}[t.dtype]; step = BLOCK // b
        jobs += [(t.url.replace('/resolve/main/', f'/resolve/{REV}/'), t.offset_start + r * b, min(step, t.shape[0] - r) * b, {'BF16': 30, 'F16': 1, 'F32': 0}[t.dtype]) for r in range(0, t.shape[0], step)]
    t0 = time.time()
    with ThreadPoolExecutor(12) as p:
        for k in range(0, len(jobs), 24):
            for o in p.map(lambda j: g.quantize(http_range(j[0], j[1], j[2]), j[3], 20, cols), jobs[k:k + 24]): f.write(o)
            if k % 240 == 0: log(f'Tabelle {k / len(jobs) * 100:.0f} %', f'{time.time() - t0:.0f}s')
    if f.tell() - start != rows * rs: sys.exit('Tabelle hat die falsche Laenge')
    w.write_padding(f, rows * rs); f.close(); log('Tabelle fertig', os.path.getsize(a.out)); os._exit(0)


def mmproj(a):
    import runpy
    llama = Path(a.llama).resolve(); sys.path[:0] = [str(llama), str(llama / 'gguf-py')]
    import huggingface_hub
    load = huggingface_hub.snapshot_download; huggingface_hub.snapshot_download = lambda **k: load(**{**k, 'revision': REV})
    patch_remote(None); sys.argv = ['convert_hf_to_gguf.py', '--remote', '--mmproj', '--outtype', 'f16', '--outfile', a.out, MODEL]
    runpy.run_path(str(llama / 'convert_hf_to_gguf.py'), run_name='__main__')
    if os.path.getsize(a.out) < 5e8: sys.exit('mmproj ist zu klein')
    log('mmproj fertig', os.path.getsize(a.out))


def test(a):
    files = sorted(Path(a.dir).glob('*-00001-of-*.gguf')); env = clean_env(a.rt); res = []
    for q, want in (('The capital of France is', 'Paris'), ('Die Hauptstadt von Deutschland ist', 'Berlin')):
        t = time.time()
        r = subprocess.run([str(x) for x in (Path(a.rt).resolve() / 'llama-completion', '-m', files[0], '--ple', a.table, '-p', q, '-n', 8, '--temp', 0, '-c', 256, '-ngl', 0, '-t', CPUS, '--no-repack', '-no-cnv', '--no-warmup')],
                           capture_output=True, text=True, errors='replace', env=env, stdin=subprocess.DEVNULL, timeout=7200)
        tail = r.stdout.split(q, 1)[-1][:200]; ok = r.returncode == 0 and want in tail; res.append(ok)
        log('Test', repr(q), 'ok' if ok else 'FALSCH', repr(tail), f'{time.time() - t:.0f}s')
        if not ok: print(r.stderr[-5000:])
    if not all(res): sys.exit('Testausgabe nicht plausibel')


# ---------- Hugging Face ----------
def hub():
    from huggingface_hub import HfApi
    return HfApi(token=os.environ['HF_TOKEN'].strip())


def digest_of(s): return s.lfs['sha256'] if isinstance(s.lfs, dict) else s.lfs.sha256


def publish(a):
    api = hub(); p = Path(a.file); h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    for i in range(5):
        try: api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=a.repo, commit_message=f'Add {p.name}'); break
        except Exception as e:
            log('Upload', type(e).__name__, str(e)[:200])
            if i == 4: raise
            time.sleep(60)
    got = {s.rfilename: s for s in api.model_info(a.repo, files_metadata=True).siblings}[p.name]
    if got.size != p.stat().st_size or digest_of(got) != h.hexdigest(): sys.exit('Datei auf Hugging Face weicht ab')
    log('veroeffentlicht und geprueft', p.name, got.size, h.hexdigest())


def card(a):
    api = hub(); api.create_repo(a.repo, repo_type='model', private=False, exist_ok=True)
    if not a.final:
        import requests
        for n in ('LICENSE',):
            r = requests.get(f'https://huggingface.co/{MODEL}/resolve/{REV}/{n}', timeout=60)
            if r.ok: api.upload_file(path_or_fileobj=r.content, path_in_repo=n, repo_id=a.repo, commit_message=f'Add {n} of the original model')
            elif n == 'LICENSE': sys.exit('Lizenztext nicht geladen')
    files = {s.rfilename: s for s in api.model_info(a.repo, files_metadata=True).siblings if s.rfilename.endswith('.gguf')}
    if a.final and f'mmproj-{a.stem}-F16.gguf' not in files: sys.exit('mmproj fehlt')
    head = f'''---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: {MODEL}
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
- gguf
- llama.cpp
- imatrix
- sakura
---

# Sakura Agent-Venus 125BA6B · GGUF
'''
    tab = f'{a.stem}-NGRAM-IQ4_NL.gguf'
    if not a.final: body = '\n**This repository is still being filled. Do not use the files until this notice is gone.**\n'
    else:
        rows, ready = '', []
        for q, n in PARTS.items():
            names = [f'{a.stem}-{q}-{i:05d}-of-{n:05d}.gguf' for i in range(1, n + 1)]
            if all(x in files for x in names): ready.append(q); rows += f"| {q} | {n} | {sum(files[x].size for x in names) / 1e9:.1f} GB | {'Two short prompts answered correctly' if q == 'Q2_K' else 'Not run'} |\n"
        if not ready or tab not in files: sys.exit('Dateien fehlen')
        q = 'Q4_K_M' if 'Q4_K_M' in ready else ready[0]; n = PARTS[q]
        shas = ''.join(f'| `{x}` | `{digest_of(files[x])}` |\n' for x in sorted(files))
        body = f'''
Independent community quantizations of [{MODEL}](https://huggingface.co/{MODEL}). Not an official release of the original authors.

**The n-gram table is stored once** and shared by all sizes. You always need two things: all parts of one size, and `{tab}` ({files[tab].size / 1e9:.1f} GB).

| Size | Parts | Download without table | Inference test |
|---|---:|---:|---|
{rows}
## Usage

You need llama.cpp **b13683 or newer** (the build used here). The table is passed with `--ple`. Without it the model does not load.

```bash
hf download {a.repo} --include "*{q}*" "*NGRAM*" "mmproj*" --local-dir venus
llama-server -m venus/{a.stem}-{q}-00001-of-{n:05d}.gguf --ple venus/{tab} --mmproj venus/mmproj-{a.stem}-F16.gguf --jinja -c 32768
```

The table can stay on an SSD, llama.cpp reads the rows it needs. The `mmproj` file is only needed for images.

## How the files were made

- Source: the original weights at commit `{REV}`, read with the official llama.cpp converter (BF16).
- Tensor types: chosen by the unmodified `llama-quantize` of b13683. The rows were converted with its ggml library, one tensor at a time.
- Importance matrix: [Unsloth's matrix](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) for the **base model** Qwen3.8-Flash-Next, not one computed on Agent-Venus. Thanks to Unsloth for publishing it.
- N-gram table: IQ4_NL. Hyper-connection tensors: Q8_0. The MTP block has no matrix data and stays at Q4_K or better.

**Not measured:** KL divergence, benchmarks, tool calling, image input and speed. Only Q2_K was run, because the larger files do not fit on the build machine. All sizes come from the same code.

## License

[Qwen Community License 1.0](LICENSE), as the original model. **Changed files:** the weights were converted to GGUF and quantized by webmp3.

<details><summary>SHA-256</summary>

| File | SHA-256 |
|---|---|
{shas}
</details>
'''
    api.upload_file(path_or_fileobj=(head + body).encode(), path_in_repo='README.md', repo_id=a.repo, commit_message='Update model card' if a.final else 'Add provisional card'); log('Karte geschrieben', list(files))


def main():
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='c', required=True)
    q = s.add_parser('convert')
    for k in ('type', 'stem', 'rt', 'llama'): q.add_argument('--' + k, required=True)
    q.add_argument('--imatrix'); q.add_argument('--work', default='work'); q.add_argument('--part', type=int, default=1); q.add_argument('--parts', type=int); q.add_argument('--trunk', type=int, default=TRUNK); q.add_argument('--plan', action='store_true')
    q = s.add_parser('table')
    for k in ('out', 'rt', 'llama'): q.add_argument('--' + k, required=True)
    q.add_argument('--arch')
    q = s.add_parser('mmproj'); q.add_argument('--out', required=True); q.add_argument('--llama', required=True)
    q = s.add_parser('test')
    for k in ('dir', 'table', 'rt'): q.add_argument('--' + k, required=True)
    q = s.add_parser('publish'); q.add_argument('--file', required=True); q.add_argument('--repo', required=True)
    q = s.add_parser('card'); q.add_argument('--repo', required=True); q.add_argument('--stem', required=True); q.add_argument('--final', action='store_true')
    a = p.parse_args(); globals()[a.c](a)


if __name__ == '__main__': main()
