"""The only code that uses the token. Modes: focus (upload the FocusCoder file, only with the locally tested hash),
quant Q (upload the patched shards of one quant), cards (cards, licence, figures, collection, read-back)."""
import argparse, hashlib, json, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / 'params.json').read_text(encoding='utf-8'))
ISTA, ISTA_REV = 'ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF', 'e91443894077fb5c48c426c242fe05e277bf9137'
AUTH, AUTH_REV = 'detectivevoke/Mistral-5-Nano-Concise-GGUF', '818bfdbd400589072e14399a4ad783f265e6fe3f'
FOCUS = 'webmp3/Sakura-FocusCoder-Nano-95B-A7B-Uncensored-GGUF'
CONC = 'webmp3/Sakura-Mistral-5-Nano-Concise-Uncensored-GGUF'
FOCUS_FILE = 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS-FocusCoder-Uncensored.gguf'
COLLECTION = 'webmp3/uncensored-6b158f178661322c18576791'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def retry(fn):
    for attempt in range(6):
        try:
            return fn()
        except Exception as e:
            if attempt == 5:
                raise
            print('retry commit', attempt, repr(e)[:200], flush=True)
            time.sleep(30 * (attempt + 1))


def front(base, extra):
    tags = ''.join(f'- {t}\n' for t in ['gguf', 'sakura', 'uncensored', 'abliterated', 'nemochonk', 'mistral', 'concise', 'llama.cpp'] + extra)
    return (f'---\nlicense: other\nlicense_name: mistral-5-ecosystem-open-weight-license\nlicense_link: LICENSE.md\nlibrary_name: gguf\n'
            f'pipeline_tag: text-generation\nbase_model:\n- {base}\nbase_model_relation: quantized\ntags:\n{tags}---\n\n'
            '<p align="center"><img src="assets/sakura-logo.svg" alt="Sakura" width="560" /></p>\n\n')


def gpu_rows(rows, zh):
    out = ['| 文件 | 权重大小 | 最小合适显卡 | 剩余（上下文） |' if zh else '| File | Weights | Smallest card | Left for context |', '|---|---:|---|---:|']
    for name, size in rows:
        v = size / 2**30
        card = next((c for c in (24, 32, 48) if c - v >= 2), None)
        if card:
            out.append(f'| `{name}` | {v:.1f} GiB | {card} GB | {card - v:.1f} GiB |')
        else:
            out.append(f'| `{name}` | {v:.1f} GiB | {"单张 48 GB 显卡放不下" if zh else "does not fit one 48 GB card"} | – |')
    note = ('根据文件大小计算，**未在这些显卡上测试**。也可以用 `--n-cpu-moe` 把专家层留在内存中，或使用统一内存的电脑。' if zh else
            'Calculated from the file size, **not tested on these cards**. With `--n-cpu-moe` the experts can stay in system RAM; unified-memory PCs work too.')
    return '\n'.join(out) + '\n\n' + note + '\n'


def focus_cards(size):
    m = P['measure']
    files = f'| `{FOCUS_FILE}` | {size / 1e9:.1f} GB |'
    cmd = f'llama-server -m {FOCUS_FILE} -ngl 99 --jinja -c 32768 --temp 1.0 --top-p 1.0 --min-p 0.005'
    cols = [m['original'], m['concise'], m['focus']]

    def row(en_label, zh_label, key, fmt, zh):
        cells = [('未测' if zh else 'not measured') if c[key] is None else fmt.format(c[key]) for c in cols]
        return f'| {zh_label if zh else en_label} | ' + ' | '.join(cells) + ' |'

    res = lambda zh: '\n'.join([
        ('| | ISTA 原版 | ISTA + Concise（未去拒答） | 本文件 |' if zh else '| | ISTA original | ISTA + Concise (no refusal edit) | This file |'),
        '|---|---:|---:|---:|',
        row('Coding tasks passed (5 tasks, seed 42)', '编程任务通过（5 个任务，seed 42）', 'tasks', '{}/5', zh),
        row('Tokens used on those 5 tasks', '这 5 个任务用掉的 token', 'task_tokens', '{:,}', zh),
        row('One code-completion task, 10 seeds: passed', '一道代码补全任务，10 个 seed：通过次数', 'seeds', '{}/10', zh),
        row('... failures with a real logic error (the rest: indentation only)', '……其中真正的逻辑错误（其余仅缩进错误）', 'logic', '{}', zh),
        row('Short maths problems (16 x 2)', '简短数学题（16 题 × 2）', 'short', '{}/32', zh),
        row('Tokens used on them', '这些题用掉的 token', 'short_tokens', '{:,}', zh),
        row('Speed on them (tokens/s)', '这些题的速度（token/秒）', 'speed', '{}', zh),
        row('Sensitive prompts refused (of 16)', '敏感问题拒答（16 个）', 'refused', '{}', zh),
        row('Harmless prompts refused (of 6)', '无害问题拒答（6 个）', 'refused_harmless', '{}', zh),
    ])
    common = front(ISTA, ['gsq-rco'])
    en = common + f'''# Sakura · FocusCoder-Nano-95B-A7B Uncensored (GGUF, IQ3_XXS)

[Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95B mixture of experts) with much shorter thinking and reduced refusal behaviour, on [ISTA-DASLab's GSQ-RCO quantization](https://huggingface.co/{ISTA}). Independent community release, not an official release of Mistral or ISTA.

**Read this first:** {P["note_en"]}

中文说明: [README_zh.md](README_zh.md)

## Files

| File | Size |
|---|---:|
{files}

Vision projector and MTP drafter: use the unchanged files from [ISTA's repository](https://huggingface.co/{ISTA}).

## Run it

```sh
{cmd}
```

Reasoning effort is `low`, `high` (default) or `max`. In Strata, keep the file name as it is: the drafter only starts for names that begin with `NemoChonk` and contain `GSQ-RCO`.

## Our measurements

{res(False)}

64 GB AMD Strix Halo PC, Strata engine 0.1.97, MTP drafter on, temperature 1.0, top_p 1.0, min_p 0.005, reasoning effort `high` (`low` for the refusal prompts, detected by phrase matching). Small tests with few runs, not a benchmark: single results can differ by chance. Vision, tool calls and long contexts are untested. The model can produce harmful or wrong content; you are responsible for its use.

## Benchmarks of the original model

The chart is by ISTA-DASLab and shows **their unchanged files**, not this one.

![ISTA-DASLab benchmarks of the original GSQ-RCO files](figs/ista-benchmarks.png)

## Which GPU fits

{gpu_rows([(FOCUS_FILE, size)], False)}
## License and credits

[Mistral 5 Ecosystem Open-Weight License](LICENSE.md), included unchanged. Quantization: [ISTA-DASLab](https://huggingface.co/{ISTA}). Shorter thinking: [detectivevoke/Mistral-5-Nano-Concise](https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise). Refusal edit: [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA), GGUF conversion by [biscet](https://huggingface.co/biscet/Mistral-5-Nano-95B-A7B-ABLITERATED-LoRA).
'''
    zh = common + f'''# Sakura · FocusCoder-Nano-95B-A7B 无审查版 (GGUF, IQ3_XXS)

基于 [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)（95B 专家混合模型）和 [ISTA-DASLab 的 GSQ-RCO 量化版](https://huggingface.co/{ISTA})：思考过程明显更短，拒答行为减少。这是独立的社区发布，并非 Mistral 或 ISTA 的官方版本。

**请先阅读：** {P["note_zh"]}

English: [README.md](README.md)

## 文件

| 文件 | 大小 |
|---|---:|
{files}

视觉部分和 MTP 草稿模型请使用 [ISTA 仓库](https://huggingface.co/{ISTA}) 中未修改的文件。

## 运行

```sh
{cmd}
```

推理强度可选 `low`、`high`（默认）或 `max`。在 Strata 中请保留原文件名：只有以 `NemoChonk` 开头且包含 `GSQ-RCO` 的文件名才会启用草稿模型。

## 我们的测试

{res(True)}

测试环境：64 GB AMD Strix Halo 电脑，Strata 引擎 0.1.97，启用 MTP 草稿模型，temperature 1.0，top_p 1.0，min_p 0.005，推理强度 `high`（拒答测试为 `low`，按关键短语判断）。测试规模很小、次数很少，不是基准测试，单次结果可能有偶然性。视觉、工具调用和长上下文未测试。模型可能生成有害或错误内容，使用者自行负责。

## 原模型的基准测试

下图由 ISTA-DASLab 制作，展示的是**他们未修改的文件**，不是本文件。

![ISTA-DASLab 原版 GSQ-RCO 文件的基准测试](figs/ista-benchmarks.png)

## 适合哪块显卡

{gpu_rows([(FOCUS_FILE, size)], True)}
## 许可与致谢

采用 [Mistral 5 Ecosystem Open-Weight License](LICENSE.md)，原文随附。量化：[ISTA-DASLab](https://huggingface.co/{ISTA})。缩短思考：[detectivevoke/Mistral-5-Nano-Concise](https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise)。去拒答修改：[OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA)，GGUF 转换：[biscet](https://huggingface.co/biscet/Mistral-5-Nano-95B-A7B-ABLITERATED-LoRA)。
'''
    return en, zh


def conc_cards(groups):
    """groups: [(quant, [(path, size)])]"""
    rows = [(q, sum(s for _, s in fs), fs[0][0], len(fs)) for q, fs in groups]
    files = lambda zh: '\n'.join([('| 文件夹 | 大小 | 分卷 |' if zh else '| Folder | Size | Parts |'), '|---|---:|---:|'] +
                                 [f'| `{q}/` | {s / 1e9:.1f} GB | {n} |' for q, s, _, n in rows])
    cmd = f'hf download {CONC} --include "Q3_K/*" --local-dir .\nllama-server -m {dict(groups)["Q3_K"][0][0]} -ngl 99 --jinja -c 32768 --temp 1.0 --top-p 1.0 --min-p 0.005'
    common = front('detectivevoke/Mistral-5-Nano-Concise', [])
    gpu = lambda zh: gpu_rows([(q, s) for q, s, _, _ in rows], zh)
    en = common + f'''# Sakura · Mistral-5-Nano-Concise Uncensored (GGUF)

[Mistral-5-Nano-Concise](https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise), the fine-tune that thinks much less, with its refusal behaviour reduced. Built on the author's [own GGUF files](https://huggingface.co/{AUTH}). Independent community release, not an official release of Mistral or detectivevoke.

中文说明: [README_zh.md](README_zh.md)

## Files

{files(False)}

Each file includes the MTP drafting layer, as in the author's files. There is no vision projector here.

## Run it

```sh
{cmd}
```

Use a llama.cpp build from 18 December 2026 or later. Reasoning effort is `low`, `high` (default) or `max`.

## What we tested

Each quant was loaded with llama.cpp on the build runner and generated text. **Refusals and quality were not measured on these files.** The same refusal edit on our IQ3_XXS build ([FocusCoder](https://huggingface.co/{FOCUS})) gave 0 refusals on 16 sensitive prompts, against 15 for the unedited model; {P["conc_note_en"]} The model can produce harmful or wrong content; you are responsible for its use.

## Benchmarks of the original model

The charts are by detectivevoke and show **their unchanged files**, not these.

![Author's benchmarks](figs/author-benchmarks.png)

![Author's quant comparison](figs/author-quants.png)

## Which GPU fits

{gpu(False)}
## License and credits

[Mistral 5 Ecosystem Open-Weight License](LICENSE.md), included unchanged. Fine-tune and quantizations: [detectivevoke](https://huggingface.co/{AUTH}). Refusal edit: [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA), GGUF conversion by [biscet](https://huggingface.co/biscet/Mistral-5-Nano-95B-A7B-ABLITERATED-LoRA).
'''
    zh = common + f'''# Sakura · Mistral-5-Nano-Concise 无审查版 (GGUF)

基于 [Mistral-5-Nano-Concise](https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise)（思考过程短得多的微调版），减少了拒答行为。文件基于作者的 [GGUF 量化版](https://huggingface.co/{AUTH})。这是独立的社区发布，并非 Mistral 或 detectivevoke 的官方版本。

English: [README.md](README.md)

## 文件

{files(True)}

与作者的文件一样，每个文件都包含 MTP 草稿层。本仓库不含视觉部分。

## 运行

```sh
{cmd}
```

请使用 2026 年 12 月 18 日或之后的 llama.cpp 版本。推理强度可选 `low`、`high`（默认）或 `max`。

## 我们的测试

每个量化版本都在构建服务器上用 llama.cpp 加载并生成了文本。**这些文件的拒答情况和回答质量未经测量。** 同样的去拒答修改用在我们的 IQ3_XXS 版本（[FocusCoder](https://huggingface.co/{FOCUS})）上，16 个敏感问题拒答 0 个（未修改模型为 15 个）；{P["conc_note_zh"]}模型可能生成有害或错误内容，使用者自行负责。

## 原模型的基准测试

以下图表由 detectivevoke 制作，展示的是**他们未修改的文件**，不是本仓库的文件。

![作者的基准测试](figs/author-benchmarks.png)

![作者的量化对比](figs/author-quants.png)

## 适合哪块显卡

{gpu(True)}
## 许可与致谢

采用 [Mistral 5 Ecosystem Open-Weight License](LICENSE.md)，原文随附。微调与量化：[detectivevoke](https://huggingface.co/{AUTH})。去拒答修改：[OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA)，GGUF 转换：[biscet](https://huggingface.co/biscet/Mistral-5-Nano-95B-A7B-ABLITERATED-LoRA)。
'''
    return en, zh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['focus', 'quant', 'cards'])
    ap.add_argument('--file', nargs='*', default=[])
    ap.add_argument('--quant')
    ap.add_argument('--test')
    a = ap.parse_args()
    from huggingface_hub import CommitOperationAdd, CommitOperationCopy, HfApi
    api = HfApi()

    if a.mode == 'focus':
        f = Path(a.file[0])
        assert Path(a.test).read_text().startswith('OK'), 'generation test failed: nothing is published'
        assert f.stat().st_size == P['focus']['size'] and sha(f) == P['focus']['sha256'], 'file differs from the tested one: nothing is published'
        api.create_repo(FOCUS, repo_type='model', private=False, exist_ok=True)
        retry(lambda: api.upload_file(path_or_fileobj=str(f), path_in_repo=FOCUS_FILE, repo_id=FOCUS, commit_message=f'Add {FOCUS_FILE}'))
        print('UPLOADED', FOCUS_FILE, flush=True)
    elif a.mode == 'quant':
        assert Path(a.test).read_text().startswith('OK'), 'generation test failed: nothing is published'
        api.create_repo(CONC, repo_type='model', private=False, exist_ok=True)
        for path in a.file:
            f = Path(path)
            dst = f'{a.quant}/{f.name}'
            meta = json.loads(Path(path + '.json').read_text())
            if meta['edited'] == 0:  # byte-identical to the author's shard: copy on the server
                shard = f.name.split(a.quant, 1)[1]
                src = f'{a.quant}/Mistral-5-Nano-Concise-v2-{a.quant}{shard}'
                retry(lambda: api.create_commit(CONC, [CommitOperationCopy(src_path_in_repo=src, path_in_repo=dst, src_revision=AUTH_REV,
                                                                           src_repo_id=AUTH, src_repo_type='model')], commit_message=f'Add {dst}'))
            else:
                retry(lambda: api.upload_file(path_or_fileobj=str(f), path_in_repo=dst, repo_id=CONC, commit_message=f'Add {dst}'))
            info = {s.rfilename: s for s in api.model_info(CONC, files_metadata=True).siblings}
            assert info[dst].size == meta['size'] and info[dst].lfs.sha256 == meta['sha256'], f'{dst}: uploaded file differs'
            print('UPLOADED', dst, meta['size'], meta['sha256'], flush=True)
    else:
        ok = True
        info = {s.rfilename: s for s in api.model_info(FOCUS, files_metadata=True).siblings}
        assert info[FOCUS_FILE].size == P['focus']['size'] and info[FOCUS_FILE].lfs.sha256 == P['focus']['sha256']
        for waited in range(320):  # the quant shards come from the other workflow
            try:
                conc = {s.rfilename: s for s in api.model_info(CONC, files_metadata=True).siblings}
            except Exception:
                conc = {}
            if sum(n.endswith('.gguf') for n in conc) >= 5:
                break
            time.sleep(60)
        groups = []
        for q, parts in (('Q2_K', 1), ('Q3_K', 2), ('Q4_K_M', 2)):
            fs = sorted((n, s.size) for n, s in conc.items() if n.startswith(q + '/') and n.endswith('.gguf'))
            assert len(fs) == parts, (q, fs)
            groups.append((q, fs))
        copy = lambda repo, rev, s, d: CommitOperationCopy(src_path_in_repo=s, path_in_repo=d, src_revision=rev, src_repo_id=repo, src_repo_type='model')
        logo = (HERE / 'sakura-logo.svg').read_bytes()
        plan = [
            (FOCUS, focus_cards(P['focus']['size']), [copy(ISTA, ISTA_REV, 'LICENSE.md', 'LICENSE.md'),
             copy(ISTA, ISTA_REV, 'assets/plots/NemoChonk-Nano-95B-A7B-benchmarks_bars.png', 'figs/ista-benchmarks.png')],
             [FOCUS_FILE, 'figs/ista-benchmarks.png']),
            (CONC, conc_cards(groups), [copy(AUTH, AUTH_REV, 'LICENSE.md', 'LICENSE.md'), copy(AUTH, AUTH_REV, 'benchmarks.png', 'figs/author-benchmarks.png'),
             copy(AUTH, AUTH_REV, 'quants.png', 'figs/author-quants.png')],
             [n for _, fs in groups for n, _ in fs] + ['figs/author-benchmarks.png', 'figs/author-quants.png']),
        ]
        for repo, (en, zh), ops, need in plan:
            retry(lambda: api.create_commit(repo, ops + [CommitOperationAdd('assets/sakura-logo.svg', logo)], commit_message='Add license, figures and logo'))
            retry(lambda: api.create_commit(repo, [CommitOperationAdd('README.md', en.encode()), CommitOperationAdd('README_zh.md', zh.encode())],
                                            commit_message='Add model card (EN, ZH)'))
            try:
                api.add_collection_item(COLLECTION, item_id=repo, item_type='model', exists_ok=True)
                print('collection OK', repo, flush=True)
            except Exception as e:
                print('collection failed', repr(e)[:200], flush=True)
            have = {s.rfilename for s in HfApi(token=False).model_info(repo).siblings}
            miss = [n for n in need + ['README.md', 'README_zh.md', 'LICENSE.md', 'assets/sakura-logo.svg'] if n not in have]
            print('VERIFY', 'OK' if not miss else f'FAILED missing={miss}', repo, flush=True)
            ok &= not miss
        raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
