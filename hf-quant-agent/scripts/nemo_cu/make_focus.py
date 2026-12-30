"""FocusCoder build: the pinned ISTA IQ3_XXS file in which the trunk tensors changed by the Concise fine-tune are replaced by
the fine-tune's own BF16 weights (stored Q8_0, rounded once), and the residual-writer tensors among them additionally carry
the refusal edit, computed from those same weights: W' = W - strength Q Q^T W (Q = the upstream author's direction).
The same code builds the local file and the runner file; elementwise arithmetic, so both give the same bytes.
--src and --trunk take a local path or the pinned URL."""
import argparse, hashlib, json, os, struct, sys
from pathlib import Path
import numpy as np
from patch import fetch, read, edit

HERE = Path(__file__).resolve().parent
ISTA = ('https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/'
        'e91443894077fb5c48c426c242fe05e277bf9137/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf')
TUNED = 'https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise/resolve/aa7707ba93ccb277053cc4f3e35b54b7eca3039a/'
BASE = 'https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/001e8a39c5a0559a4da5683056bcc5547f0a2a18/'
SIZE = 37009231456
PATTERN = 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-'
QK, STEPS = 24, 3
NAMES = {'attention.wq': 'attn_q', 'attention.wk': 'attn_k', 'attention.wv': 'attn_v', 'attention.wo': 'attn_output',
         'attention.wo_gate': 'attn_gate', 'ffn.ffn.w1': 'ffn_up', 'ffn.ffn.w2': 'ffn_down', 'shared_experts.w1': 'ffn_up_shexp',
         'shared_experts.w2': 'ffn_down_shexp', 'routed_expert_up_proj': 'ffn_latent_up', 'routed_expert_down_proj': 'ffn_latent_down'}


def remote_index(root=TUNED):
    out = {}
    for s in range(1, 5):
        url = root + f'consolidated-0000{s}-of-00004.safetensors'
        n = struct.unpack('<Q', fetch(url, 0, 8)[0])[0]
        for k, v in json.loads(read(url, 8, n)).items():
            if k != '__metadata__':
                out[k] = (url, 8 + n + v['data_offsets'][0], v['data_offsets'][1] - v['data_offsets'][0], v['dtype'], v['shape'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=ISTA)
    ap.add_argument('--trunk', help='folder with the fine-tune tensors as <name>.bin and index.json; default: pinned URL')
    ap.add_argument('--lora', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gguf-py', required=True)
    ap.add_argument('--no-edit', action='store_true', help='fine-tune only, for comparison')
    ap.add_argument('--strength', type=float, default=1.0)
    ap.add_argument('--alpha', type=float, default=1.0, help='share of the fine-tune: base + alpha * (tuned - base)')
    ap.add_argument('--base', help='folder with the original consolidated-*.safetensors; default: pinned URL')
    a = ap.parse_args()
    sys.path.insert(0, a.gguf_py)
    import gguf
    from gguf import GGMLQuantizationType as QT, GGUFReader, GGUFWriter
    from gguf.quants import dequantize, quantize

    blocks, i = [], 0
    while i < len(PATTERN):
        n = 2 if i + 1 < len(PATTERN) and PATTERN[i + 1] in '-E' else 1
        blocks.append(PATTERN[i:i + n])
        i += n
    block_of = [b for b, x in enumerate(blocks) for _ in x]
    assert len(blocks) == 40 and len(block_of) == 72

    skeleton = None
    if a.src.startswith('https://'):
        skeleton = a.out + '.skeleton'
        with open(skeleton, 'wb') as f:
            f.write(read(a.src, 0, 64 << 20))
            f.truncate(SIZE)
        reader = GGUFReader(skeleton)

        def load(t):
            return np.frombuffer(read(a.src, int(t.data_offset), int(t.data.nbytes)), dtype=t.data.dtype).reshape(t.data.shape)
    else:
        assert os.path.getsize(a.src) == SIZE
        reader = GGUFReader(a.src)

        def load(t):
            return t.data
    assert len(reader.tensors) == 1048

    lora = {t.name: np.array(t.data, dtype=np.float32) for t in GGUFReader(a.lora).tensors}
    keys = json.loads((HERE / 'tensors.json').read_text())
    if a.trunk:
        shapes = json.loads((Path(a.trunk) / 'index.json').read_text())['tensors']

        def tuned(k):
            raw = (Path(a.trunk) / (k + '.bin')).read_bytes()
            return raw, shapes[k]['dtype'], shapes[k]['shape']
    else:
        remote = remote_index()

        def tuned(k):
            url, off, n, dtype, shape = remote[k]
            return read(url, off, n), dtype, shape

    assert 0 < a.alpha <= 1
    where = {}
    if a.alpha < 1 and not a.base:
        where = remote_index(BASE)
        assert all(k in where for k in keys)
    elif a.alpha < 1:
        for f in sorted(Path(a.base).glob('**/consolidated-*.safetensors')):
            with open(f, 'rb') as h:
                n = struct.unpack('<Q', h.read(8))[0]
                for k, v in json.loads(h.read(n)).items():
                    if k != '__metadata__':
                        where[k] = (f, 8 + n + v['data_offsets'][0], v['data_offsets'][1] - v['data_offsets'][0], v['dtype'], v['shape'])
        assert all(k in where for k in keys)

    def base(k):
        f, off, n, dtype, shape = where[k]
        if isinstance(f, str):
            raw = read(f, off, n)
        else:
            with open(f, 'rb') as h:
                h.seek(off)
                raw = h.read(n)
        assert dtype == 'BF16' and len(raw) == n
        return (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32).reshape(shape)

    tensors = {t.name: t for t in reader.tensors}
    plan = {}
    for k in keys:
        _, idx, rest = k.split('.', 2)
        name = f"blk.{block_of[int(idx)]}.{NAMES[rest.removesuffix('.weight')]}.weight"
        assert name in tensors and name not in plan, (k, name)
        plan[name] = k
    assert len(plan) == 312 and sum(n + '.lora_b' in lora for n in plan) == 72

    new, strength, fit, share = {}, [], [], []
    for count, (name, k) in enumerate(sorted(plan.items()), 1):
        raw, dtype, shape = tuned(k)
        assert dtype == 'BF16', (k, dtype)
        W = (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32).reshape(shape)
        B = None
        if a.alpha < 1:
            B = base(k)
            assert B.shape == W.shape
            delta = W - B
            W = (B + np.float32(a.alpha) * delta).astype(np.float32)
        bid = int(name.split('.')[1])
        if B is not None and name + '.lora_b' not in lora:  # what survives the rounding, measured in file order of the fine-tune
            back = np.asarray(dequantize(quantize(np.ascontiguousarray(W), QT.Q8_0), QT.Q8_0), dtype=np.float32)
            share.append(float(((back - B) * delta).sum(dtype=np.float64) / (delta * delta).sum(dtype=np.float64)))
        if 'M' in blocks[bid] and name.split('.')[2] in ('attn_k', 'attn_v'):
            W = W.reshape(QK, STEPS, -1, W.shape[1]).transpose(1, 0, 2, 3).reshape(W.shape)
        t = tensors[name]
        old = np.asarray(dequantize(load(t), t.tensor_type), dtype=np.float32)
        assert old.shape == W.shape, (name, old.shape, W.shape)
        fit.append(float(np.linalg.norm(old - W) / np.linalg.norm(W)))
        assert fit[-1] < 0.45, (name, 'mapping does not fit', fit[-1])
        if not a.no_edit and name + '.lora_b' in lora:
            W, s = edit(W, lora[name + '.lora_b'], a.strength)
            strength.append(s)
            new[name] = quantize(W, QT.Q8_0)
        else:
            new[name] = quantize(np.ascontiguousarray(W, dtype=np.float32), QT.Q8_0)
        if count % 50 == 0:
            print('computed', count, '/', len(plan), flush=True)
    print(f'distance to the ISTA tensors: median {np.median(fit):.4f} worst {max(fit):.4f}', flush=True)
    if share:
        print(f'fine-tune share after rounding ({a.alpha} intended): median {np.median(share):.3f} range {min(share):.3f} .. {max(share):.3f}', flush=True)
        assert abs(np.median(share) - a.alpha) < 0.05, 'fine-tune share is off'
    if strength:
        print(f'refusal direction after the edit (1 = untouched, {1 - a.strength:+.2f} intended): median {np.median(strength):.4f} '
              f'range {min(strength):.4f} .. {max(strength):.4f}, {len(strength)} tensors', flush=True)
        want = 1 - a.strength
        assert len(strength) == 72 and want - 0.05 < min(strength) and max(strength) < want + 0.05, 'edit strength is off'

    assert not os.path.exists(a.out), 'output exists'
    writer = GGUFWriter(a.out, arch=reader.get_field(gguf.Keys.General.ARCHITECTURE).contents(), endianess=reader.endianess)
    for f in reader.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith('GGUF.'):
            continue
        writer.add_key_value(f.name, f.contents(), f.types[0], sub_type=f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None)
    for t in reader.tensors:
        d = new.get(t.name, t.data)
        writer.add_tensor_info(t.name, d.shape, d.dtype, d.nbytes, QT.Q8_0 if t.name in new else t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for n, t in enumerate(reader.tensors):
        writer.write_tensor_data(new[t.name] if t.name in new else load(t), tensor_endianess=reader.endianess)
        if n % 100 == 0:
            print('written', n, '/', len(reader.tensors), flush=True)
    writer.close()
    if skeleton:
        del reader
        os.remove(skeleton)
    h = hashlib.sha256()
    with open(a.out, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    print('RESULT', os.path.getsize(a.out), h.hexdigest(), flush=True)


if __name__ == '__main__':
    main()
