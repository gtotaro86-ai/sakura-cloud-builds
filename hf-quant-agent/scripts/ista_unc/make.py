"""Write a copy of the pinned GGUF in which the 72 residual-writer tensors carry the rank-3 edit and are stored as Q8_0.
All other tensors are copied byte for byte. The same code runs locally (source = file) and on the build runner
(source = URL, streamed, never stored), with deterministic arithmetic, so both give the same bytes."""
import argparse, hashlib, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

SIZE = 37009231456
HEAD = 64 << 20


def url_reader(url):
    def get(a, n):
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, headers={'Range': f'bytes={a}-{a + n - 1}', 'User-Agent': 'sakura-build'})
                with urllib.request.urlopen(req, timeout=300) as r:
                    assert r.status == 206, r.status
                    d = r.read()
                assert len(d) == n, (len(d), n)
                return d
            except Exception as e:
                print('retry', attempt, repr(e)[:120], flush=True)
                time.sleep(5 * (attempt + 1))
        raise RuntimeError('range request failed')

    pool = ThreadPoolExecutor(8)

    def read(a, n):
        step = 32 << 20
        return b''.join(pool.map(lambda o: get(a + o, min(step, n - o)), range(0, n, step)))
    return read


def file_reader(path):
    f = open(path, 'rb')

    def read(a, n):
        f.seek(a)
        d = f.read(n)
        assert len(d) == n
        return d
    return read


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='GGUF file or URL')
    ap.add_argument('--lora', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gguf-py', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.gguf_py)
    import gguf
    from gguf import GGMLQuantizationType as QT, GGUFReader, GGUFWriter
    from gguf.quants import dequantize, quantize

    remote = a.src.startswith('https://')
    read = url_reader(a.src) if remote else file_reader(a.src)
    if remote:  # header plus a hole of the right size: the reader only needs the header
        skeleton = a.out + '.skeleton'
        with open(skeleton, 'wb') as f:
            f.write(read(0, HEAD))
            f.truncate(SIZE)
        reader = GGUFReader(skeleton)
    else:
        assert os.path.getsize(a.src) == SIZE
        reader = GGUFReader(a.src)
    assert len(reader.tensors) == 1048 and min(t.data_offset for t in reader.tensors) < HEAD

    def load(t):
        return np.frombuffer(read(int(t.data_offset), int(t.data.nbytes)), dtype=t.data.dtype).reshape(t.data.shape)

    lora = {t.name: np.array(t.data, dtype=np.float32) for t in GGUFReader(a.lora).tensors}
    names = sorted(n[:-len('.lora_a')] for n in lora if n.endswith('.lora_a'))
    assert len(names) == 72
    new = {}
    for t in reader.tensors:
        if t.name not in names:
            continue
        A, B = lora[t.name + '.lora_a'], lora[t.name + '.lora_b']  # (3, in), (out, 3); alpha 3 / rank 3 = 1
        D = B[:, 0:1] * A[0:1, :] + B[:, 1:2] * A[1:2, :] + B[:, 2:3] * A[2:3, :]  # elementwise: same result on any CPU
        W = np.asarray(dequantize(load(t), t.tensor_type), dtype=np.float32)
        assert W.shape == D.shape, (t.name, W.shape, D.shape)
        new[t.name] = quantize((W + D).astype(np.float32), QT.Q8_0)
    assert len(new) == 72
    print('edited tensors ready', flush=True)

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
        d = new[t.name] if t.name in new else load(t)
        writer.write_tensor_data(d, tensor_endianess=reader.endianess)
        if n % 100 == 0:
            print('written', n, '/', len(reader.tensors), flush=True)
    writer.close()
    if remote:
        del reader
        os.remove(skeleton)
    h = hashlib.sha256()
    with open(a.out, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    print('RESULT', os.path.getsize(a.out), h.hexdigest(), flush=True)


if __name__ == '__main__':
    main()
