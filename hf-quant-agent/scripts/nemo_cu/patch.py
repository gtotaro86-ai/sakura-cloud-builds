"""Write a copy of one pinned GGUF shard in which the residual-writer tensors named by the adapter carry the edit and are
stored as Q8_0. The header key/values are copied verbatim, every other tensor byte for byte. The source is streamed by
range requests and never stored. Fails if the edit does not remove the direction (wrong layout would show up here)."""
import argparse, hashlib, json, struct, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

pool = ThreadPoolExecutor(8)


def fetch(url, a, n):
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={a}-{a + n - 1}', 'User-Agent': 'sakura-build'})
            with urllib.request.urlopen(req, timeout=300) as r:
                assert r.status == 206, r.status
                d = r.read()
                total = int(r.headers['Content-Range'].rsplit('/', 1)[1])
            assert len(d) == n or a + len(d) == total, (len(d), n)
            return d, total
        except Exception as e:
            print('retry', attempt, repr(e)[:120], flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError('range request failed')


def read(url, a, n):
    step = 32 << 20
    return b''.join(pool.map(lambda o: fetch(url, a + o, min(step, n - o))[0], range(0, n, step)))


def parse(head):
    """-> (bytes up to the end of the key/values, [(name, dims, type, offset)], data_start, alignment)"""
    o = 4
    def num(fmt, n):
        nonlocal o
        v = struct.unpack_from(fmt, head, o)[0]
        o += n
        return v
    def string():
        nonlocal o
        n = num('<Q', 8)
        v = head[o:o + n]
        o += n
        return v.decode()
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    def value(t):
        nonlocal o
        if t == 8:
            return string()
        if t == 9:
            et, n = num('<I', 4), num('<Q', 8)
            return [value(et) for _ in range(n)]
        v = head[o:o + sizes[t]]
        o += sizes[t]
        return int.from_bytes(v, 'little')
    assert head[:4] == b'GGUF'
    num('<I', 4)
    n_tensors, n_kv = num('<Q', 8), num('<Q', 8)
    align = 32
    for _ in range(n_kv):
        key, t = string(), num('<I', 4)
        v = value(t)
        if key == 'general.alignment':
            align = v
    kv_end = o
    tensors = []
    for _ in range(n_tensors):
        name, nd = string(), num('<I', 4)
        dims = [num('<Q', 8) for _ in range(nd)]
        tensors.append((name, dims, num('<I', 4), num('<Q', 8)))
    return head[:kv_end], tensors, (o + align - 1) // align * align, align


def edit(W, B, strength=1.0):
    """The refusal edit computed from the weights it is applied to. B is the adapter's lora_B (= -1.15 x an orthonormal
    basis of the direction), so Q Q^T W = B (B^T W) / 1.3225 and W' = W - strength Q Q^T W. Elementwise sums, no BLAS: same result on
    every CPU. -> (W', remaining share of the direction, signed)"""
    gram = np.array([[float((B[:, i].astype(np.float64) * B[:, j]).sum()) for j in range(3)] for i in range(3)])
    assert np.abs(gram - 1.3225 * np.eye(3)).max() < 0.01, gram
    P = np.stack([(W * B[:, k:k + 1]).sum(axis=0, dtype=np.float64) for k in range(3)]).astype(np.float32)
    D = B[:, 0:1] * P[0:1, :] + B[:, 1:2] * P[1:2, :] + B[:, 2:3] * P[2:3, :]
    out = (W - D / np.float32(1.3225 / strength)).astype(np.float32)
    Q = np.stack([(out * B[:, k:k + 1]).sum(axis=0, dtype=np.float64) for k in range(3)])
    return out, float((Q * P).sum() / (P.astype(np.float64) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--strength', type=float, default=1.0)
    ap.add_argument('--lora', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gguf-py', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.gguf_py)
    import gguf
    from gguf import GGMLQuantizationType as QT, GGUFReader
    from gguf.quants import dequantize, quantize

    lora = {t.name: np.array(t.data, dtype=np.float32) for t in GGUFReader(a.lora).tensors}
    names = {n[:-len('.lora_b')] for n in lora if n.endswith('.lora_b')}
    assert len(names) == 72

    first, total = fetch(a.src, 0, 64 << 20)
    kv, tensors, data_start, align = parse(first)
    order = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
    raw = {}
    for j, i in enumerate(order):
        end = tensors[order[j + 1]][3] if j + 1 < len(order) else total - data_start
        raw[i] = end - tensors[i][3]
    pad = lambda n: (n + align - 1) // align * align

    new, left = {}, []
    for i, (name, dims, typ, off) in enumerate(tensors):
        if name not in names:
            continue
        qt = QT(typ)
        block, size = gguf.GGML_QUANT_SIZES[qt]
        rows, cols = dims[1], dims[0]
        nbytes = rows * cols // block * size
        assert nbytes <= raw[i] <= pad(nbytes), (name, nbytes, raw[i])
        q = np.frombuffer(read(a.src, data_start + off, nbytes), dtype=np.int8 if qt == QT.Q8_0 else np.uint8).reshape(rows, nbytes // rows)
        W = np.asarray(dequantize(q.view(np.uint8), qt), dtype=np.float32).reshape(rows, cols)
        B = lora[name + '.lora_b']
        assert W.shape[0] == B.shape[0], (name, W.shape, B.shape)
        edited, _ = edit(W, B, a.strength)
        out = quantize(edited, QT.Q8_0)
        back = np.asarray(dequantize(out, QT.Q8_0), dtype=np.float32)
        before = np.stack([(W * B[:, k:k + 1]).sum(axis=0, dtype=np.float64) for k in range(3)])
        after = np.stack([(back * B[:, k:k + 1]).sum(axis=0, dtype=np.float64) for k in range(3)])
        left.append(float((after * before).sum() / (before ** 2).sum()))
        new[i] = out.tobytes()
    if new:
        print(f'edited {len(new)}, refusal direction after the edit ({1 - a.strength:+.2f} intended): median {np.median(left):.4f} '
              f'range {min(left):.4f} .. {max(left):.4f}', flush=True)
        want = 1 - a.strength
        assert abs(np.median(left) - want) < 0.07 and want - 0.3 < min(left) and max(left) < want + 0.3, 'the edit does not fit this file'

    offsets, at = {}, 0
    for i in order:
        offsets[i] = at
        at += pad(len(new[i])) if i in new else (raw[i] if i != order[-1] else pad(raw[i]))
    info = bytearray()
    for i, (name, dims, typ, off) in enumerate(tensors):
        b = name.encode()
        info += struct.pack('<Q', len(b)) + b + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims)
        info += struct.pack('<IQ', int(QT.Q8_0) if i in new else typ, offsets[i])

    h = hashlib.sha256()
    with open(a.out, 'xb') as f:
        def put(d):
            f.write(d)
            h.update(d)
        put(kv)
        put(bytes(info))
        put(b'\0' * (pad(f.tell()) - f.tell()))
        start = f.tell()
        j = 0
        while j < len(order):
            i = order[j]
            assert f.tell() - start == offsets[i], (tensors[i][0], f.tell() - start, offsets[i])
            if i in new:
                put(new[i])
                put(b'\0' * (pad(len(new[i])) - len(new[i])))
                j += 1
                continue
            begin, length = tensors[i][3], 0
            while j < len(order) and order[j] not in new:  # one stream for a run of unchanged tensors
                length += raw[order[j]]
                j += 1
            for o in range(0, length, 256 << 20):
                put(read(a.src, data_start + begin + o, min(256 << 20, length - o)))
            print('copied up to', j, '/', len(order), flush=True)
        tail = f.tell() - start
        put(b'\0' * (pad(tail) - tail))
        size_out = f.tell()
    print('RESULT', size_out, h.hexdigest(), flush=True)
    with open(a.out + '.json', 'w') as f:
        json.dump({'size': size_out, 'sha256': h.hexdigest(), 'edited': len(new)}, f)


if __name__ == '__main__':
    main()
