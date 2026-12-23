#!/usr/bin/env python3
"""Vergleicht Quantisierungsformate an echten Experten-Gewichten, ohne das ganze Modell zu laden.

Gelesen werden nur die Bytes der gewaehlten Experten (HTTP-Range). Modellcode wird nie ausgefuehrt, nichts wird hochgeladen.
Fehlermass: relativer quadratischer Fehler. Mit imatrix zusaetzlich mit den Aktivierungen gewichtet; das naehert den Fehler
am Ausgang der Matrix an, ersetzt aber keine KL-Messung am ganzen Modell.
"""
import argparse, ctypes, json, os, re, struct, sys, time, urllib.request
from pathlib import Path
import numpy as np

FORMATS = [  # Name, GGML-Typ, Viterbi, Rotation
    ('TQK6 Viterbi', 145, 1, 1), ('TERNAER direkt', -3, 0, 0), ('TERNAER rotiert', -3, 0, 1), ('TQK7 Viterbi', 146, 1, 1),
    ('IQ2_XXS', 'IQ2_XXS', 0, 0), ('TQ2_T Viterbi', 144, 1, 1), ('IQ2_XS', 'IQ2_XS', 0, 0),
    ('FUENFSTUFIG direkt', -5, 0, 0), ('Q2_K', 'Q2_K', 0, 0), ('IQ3_XXS', 'IQ3_XXS', 0, 0)]
STOCK = {'IQ2_XXS': 16, 'IQ2_XS': 17, 'Q2_K': 10, 'IQ3_XXS': 18}
DTYPES = {'BF16': 2, 'F16': 2, 'F32': 4}


class Source:
    def __init__(self, model, revision):
        self.local = Path(model) if Path(model).is_dir() else None
        if not self.local and not re.fullmatch(r'[\w.-]+/[\w.-]+', model): sys.exit('Ungueltiger Modellname')
        if not re.fullmatch(r'[\w.-]+', revision): sys.exit('Ungueltige Revision')
        self.base = f'https://huggingface.co/{model}/resolve/{revision}/'
        self.headers = {}

    def read(self, name, start=0, size=None):
        if self.local:
            with open(self.local / name, 'rb') as f:
                f.seek(start); return f.read() if size is None else f.read(size)
        for attempt in range(5):
            try:
                head = {'User-Agent': 'tq-bench'}
                if size is not None: head['Range'] = f'bytes={start}-{start + size - 1}'
                with urllib.request.urlopen(urllib.request.Request(self.base + name, headers=head), timeout=120) as r:
                    if size is not None and r.status != 206: raise OSError('Server ignoriert Range')
                    data = r.read()
                if size is not None and len(data) != size: raise OSError('Antwort unvollstaendig')
                return data
            except OSError as e:
                if attempt == 4: raise
                print('Neuer Versuch:', name, e, flush=True); time.sleep(3 * 2 ** attempt)

    def header(self, shard):
        if shard not in self.headers:
            n = struct.unpack('<Q', self.read(shard, 0, 8))[0]
            if n > 50_000_000: sys.exit('Unerwartet grosser Dateikopf')
            self.headers[shard] = (json.loads(self.read(shard, 8, n)), 8 + n)
        return self.headers[shard]

    def expert(self, shard, name, index):
        """Ein Experte aus einem Tensor [Experten, Zeilen, Spalten]."""
        head, base = self.header(shard); info = head[name]; shape = info['shape']
        if len(shape) != 3 or info['dtype'] not in DTYPES: sys.exit(f'Unerwartete Form bei {name}: {shape} {info["dtype"]}')
        if index >= shape[0]: sys.exit(f'Experte {index} gibt es nicht, nur 0 bis {shape[0] - 1}')
        size = shape[1] * shape[2] * DTYPES[info['dtype']]
        raw = self.read(shard, base + info['data_offsets'][0] + index * size, size)
        if info['dtype'] == 'BF16': a = (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32)
        else: a = np.frombuffer(raw, '<f2' if info['dtype'] == 'F16' else '<f4').astype(np.float32)
        return a.reshape(shape[1], shape[2])


def load_imatrix(path):
    from gguf import GGUFReader
    return {t.name: np.array(t.data, dtype=np.float32) for t in GGUFReader(path).tensors}


def importance(table, layer, kind, index, cols):
    names = ['ffn_down_exps'] if kind == 'down' else ['ffn_gate_up_exps', 'ffn_gate_exps', 'ffn_up_exps']
    for n in names:
        key = f'blk.{layer}.{n}.weight'
        if key + '.in_sum2' not in table: continue
        s = table[key + '.in_sum2'].reshape(-1); c = table[key + '.counts'].reshape(-1)
        if s.size % cols: continue
        s = s.reshape(-1, cols); i = index if len(s) > 1 else 0
        if i >= len(s): continue
        count = c[i] if c.size > 1 else c[0]
        if count <= 0 or not s[i].any(): return None   # Experte wurde bei der Kalibrierung nie benutzt
        w = s[i] / count
        return (w / w.mean()).astype(np.float32)
    return None


def main():
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--revision', default='main')
    p.add_argument('--layers', default='1,20,38'); p.add_argument('--experts', type=int, default=4); p.add_argument('--rows', type=int, default=256)
    p.add_argument('--imatrix'); p.add_argument('--lib', required=True); p.add_argument('--out', default='result'); a = p.parse_args()
    layers = [int(x) for x in a.layers.split(',')]
    if not 1 <= a.experts <= 64 or a.rows < 1: sys.exit('experts 1 bis 64, rows mindestens 1')
    lib = ctypes.CDLL(os.path.abspath(a.lib)); fp = ctypes.POINTER(ctypes.c_float)
    lib.tq_bits.restype = ctypes.c_double; lib.tq_bits.argtypes = [ctypes.c_int] * 2
    lib.tq_roundtrip.argtypes = [ctypes.c_int] * 3 + [fp, fp, ctypes.c_int64, ctypes.c_int, fp]
    table = load_imatrix(a.imatrix) if a.imatrix else {}
    src = Source(a.model, a.revision); index = json.loads(src.read('model.safetensors.index.json'))['weight_map']
    acc = {f[0]: {'plain': [], 'weighted': [], 'plain_i': [], 'sec': 0.0, 'n': 0, 'bits': []} for f in FORMATS}; rows_out = []
    for layer in layers:
        found = [n for n in index if re.search(rf'(^|\.)layers\.{layer}\.mlp\.experts\.(gate_up_proj|down_proj)(\.weight)?$', n) and 'mtp' not in n]
        if len(found) != 2: sys.exit(f'Schicht {layer}: erwartet gate_up_proj und down_proj, gefunden {found}')
        n_exp = src.header(index[found[0]])[0][found[0]]['shape'][0]
        picks = np.unique(np.linspace(0, n_exp - 1, a.experts).round().astype(int))
        for name in found:
            kind = 'down' if 'down_proj' in name else 'gate_up'
            for e in picks:
                full = src.expert(index[name], name, int(e)); cols = full.shape[1]
                x = np.ascontiguousarray(full[np.unique(np.linspace(0, len(full) - 1, min(a.rows, len(full))).round().astype(int))])
                w = importance(table, layer, kind, int(e), cols)
                for label, t, vit, rot in FORMATS:
                    typ = STOCK.get(t, t); y = np.empty_like(x); t0 = time.time()
                    code = lib.tq_roundtrip(typ, vit, rot, x.ctypes.data_as(fp), w.ctypes.data_as(fp) if w is not None else None, len(x), cols, y.ctypes.data_as(fp))
                    if code or not np.isfinite(y).all(): sys.exit(f'{label}: Fehler {code} bei {name} {x.shape}')
                    d2 = (x.astype(np.float64) - y) ** 2; x2 = x.astype(np.float64) ** 2; r = acc[label]
                    plain = d2.sum() / x2.sum(); wt = (d2 * w).sum() / (x2 * w).sum() if w is not None else None
                    r['sec'] += time.time() - t0; r['n'] += x.size; r['bits'].append(lib.tq_bits(typ, cols)); r['plain'].append(plain)
                    if wt is not None: r['weighted'].append(wt)
                    rows_out.append({'layer': layer, 'tensor': kind, 'expert': int(e), 'format': label, 'error': plain, 'weighted_error': wt})
                print(f'Schicht {layer} {kind} Experte {e}: {x.shape}, imatrix {"ja" if w is not None else "nein"}', flush=True)
    total = len(acc['Q2_K']['plain']); nw = len(acc['Q2_K']['weighted'])
    md = [f'## Quant-Vergleich: {a.model}', '', f'Schichten {a.layers}, {total} Stichproben, davon {nw} mit imatrix. Kleiner ist besser.', '',
          '| Format | Bits | Fehler | Fehler mit imatrix | Mio. Gewichte/s |', '|---|---:|---:|---:|---:|']
    for f in sorted(acc, key=lambda f: np.mean(acc[f]['bits'])):
        r = acc[f]; md.append(f"| {f} | {np.mean(r['bits']):.2f} | {np.mean(r['plain']):.4f} | {np.mean(r['weighted']):.4f} | {r['n'] / r['sec'] / 1e6:.3f} |" if nw else f"| {f} | {np.mean(r['bits']):.2f} | {np.mean(r['plain']):.4f} | - | {r['n'] / r['sec'] / 1e6:.3f} |")
    key = 'weighted' if nw else 'plain'; tq, iq = np.array(acc['TQ2_T Viterbi'][key]), np.array(acc['IQ2_XS'][key])
    gain = 1 - tq.mean() / iq.mean()
    md += ['', f"**TQ2_T gegen IQ2_XS{' (mit imatrix)' if nw else ''}:** Fehler {abs(gain):.0%} {'kleiner' if gain > 0 else 'groesser'}, besser bei {(tq < iq).sum()} von {len(tq)} Stichproben.", '',
           'TERNAER und FUENFSTUFIG sind direkte Naeherungen mit der Bitrate von TernaryNet, nicht deren fertiges Modell. Der Fehler ersetzt keine KL-Messung.']
    text = '\n'.join(md) + '\n'; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.md').write_text(text, encoding='utf-8'); (out / 'samples.json').write_text(json.dumps(rows_out, indent=1), encoding='utf-8'); print(text)


if __name__ == '__main__': main()
