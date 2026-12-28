"""Overwrite the owner and repository name in every file below a folder with x, same length, so program offsets stay valid."""
import os, pathlib, re, sys


def patterns(names):
    names = sorted({n for n in names if len(n) >= 4}, key=len, reverse=True)
    if not names:
        raise SystemExit('no names to strip')
    make = lambda enc: re.compile(b'|'.join(re.escape(n.encode(enc)) for n in names), re.I)
    return make('utf-8'), make('utf-16-le')


def strip(data, p8, p16):
    data, a = p8.subn(lambda m: b'x' * len(m[0]), data)
    data, b = p16.subn(lambda m: b'x\0' * (len(m[0]) // 2), data)
    return data, a + b


def main(folder):
    p8, p16 = patterns(os.environ['GITHUB_REPOSITORY'].split('/'))
    root = pathlib.Path(folder)
    files = [f for f in sorted(root.rglob('*')) if f.is_file() and not f.is_symlink()]
    if not files:
        raise SystemExit(f'no files in {folder}')
    for f in files:
        # names inside a compressed archive are invisible here: strip first, pack afterwards
        if f.suffix.lower() in ('.zip', '.gz', '.xz', '.7z', '.tgz', '.whl'):
            raise SystemExit(f'{f}: strip the files before packing them')
        if p8.search(str(f.relative_to(root)).encode()):
            raise SystemExit('a file name contains the owner or repository name')
        old = f.read_bytes()
        new, n = strip(old, p8, p16)
        if len(new) != len(old) or p8.search(new) or p16.search(new):
            raise SystemExit(f'{f}: could not be cleaned')
        if n:
            f.write_bytes(new)
        print(f'{f.relative_to(root)}: {n} replaced')


if __name__ == '__main__':
    main(sys.argv[1])
