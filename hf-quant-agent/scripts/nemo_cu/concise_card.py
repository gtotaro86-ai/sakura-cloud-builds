"""Remove the FocusCoder test figures from the two Concise cards. Only this passage changes; anything unexpected stops the run."""
import sys, urllib.request
REPO = 'webmp3/Sakura-Mistral-5-Nano-Concise-Uncensored-GGUF'
CUTS = {'README.md': (' The same refusal edit on our IQ3_XXS build', 'The model can produce harmful', ' '),
        'README_zh.md': (' 同样的去拒答修改用在', '模型可能生成有害', ' ')}


def new_text(name):
    with urllib.request.urlopen(f'https://huggingface.co/{REPO}/raw/main/{name}', timeout=60) as r:
        s = r.read().decode()
    a, b, glue = CUTS[name]
    assert s.count(a) == 1 and s.count(b) == 1, name
    i, j = s.index(a), s.index(b)
    assert 0 < j - i < 500, name
    out = s[:i] + glue + s[j:]
    assert 'FocusCoder' not in out, name
    return s, out


if __name__ == '__main__':
    texts = {n: new_text(n) for n in CUTS}
    if '--dry' in sys.argv:
        import difflib
        for n, (s, t) in texts.items():
            print(*difflib.unified_diff(s.splitlines(), t.splitlines(), n, n, lineterm='', n=0), sep='\n')
    else:
        from huggingface_hub import CommitOperationAdd, HfApi
        api = HfApi()
        api.create_commit(REPO, [CommitOperationAdd(n, t.encode()) for n, (_, t) in texts.items()], commit_message='Card: remove test figures of another build')
        for n, (_, t) in texts.items():
            assert open(api.hf_hub_download(REPO, n), encoding='utf-8', newline='').read() == t, n
        print('VERIFY OK')
