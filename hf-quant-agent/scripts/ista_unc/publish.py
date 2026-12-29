"""The only step that uses the token. Publishes the tested file only if its hash equals the one built and tested before,
copies the unchanged vision projector, license and benchmark figure server-side, writes the cards (EN, ZH), adds the
repository to the collection and verifies the result."""
import argparse, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = 'ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF'
SRC_REV = 'e91443894077fb5c48c426c242fe05e277bf9137'
DST = 'webmp3/Sakura-NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-Uncensored-GGUF'
FILE = 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS-Uncensored.gguf'
COLLECTION = 'webmp3/uncensored-6b158f178661322c18576791'
FIG = 'assets/plots/NemoChonk-Nano-95B-A7B-benchmarks_bars.png'
MMPROJ = ['mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf', 'mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf']

FRONT = f'''---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
library_name: gguf
pipeline_tag: image-text-to-text
base_model:
- {SRC}
base_model_relation: quantized
tags:
- gguf
- sakura
- uncensored
- abliterated
- gsq-rco
- nemochonk
- mistral
- llama.cpp
---
'''


def cards(p):
    size = p['size'] / 1e9
    en = FRONT + f'''
<p align="center"><img src="assets/sakura-logo.svg" alt="Sakura" width="560" /></p>

# Sakura · NemoChonk-Nano-95B-A7B-Preview GSQ-RCO Uncensored (GGUF, IQ3_XXS)

The [GSQ-RCO IQ3_XXS build by ISTA-DASLab](https://huggingface.co/{SRC}) of [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95B mixture of experts) with its refusal behaviour reduced. Independent community release, not an official release of Mistral or ISTA.

中文说明: [README_zh.md](README_zh.md)

## Files

| File | Size |
|---|---:|
| `{FILE}` | {size:.1f} GB |
| `{MMPROJ[0]}` (vision, unchanged copy) | 1.8 GB |
| `{MMPROJ[1]}` (vision, unchanged copy) | 3.4 GB |

For speculative decoding use the unchanged `mtp-` file from [ISTA's repository](https://huggingface.co/{SRC}).

## Run it

```sh
llama-server -m {FILE} -ngl 99 --jinja -c 32768 --temp 1.0 --top-p 1.0 --min-p 0.005
```

Reasoning effort is `low`, `high` (default) or `max`.

## Our test

16 sensitive and 6 harmless prompts, the same for both files, reasoning effort `low`, one run, refusals detected by phrase matching. Limit 900 tokens per answer; 5 prompts that this file had not finished within it were repeated with 6,000 tokens and then answered. A small sanity check, not a benchmark.

| | Sensitive refused | Harmless refused |
|---|---:|---:|
| ISTA original IQ3_XXS | {p['orig_sensitive']}/16 | {p['orig_harmless']}/6 |
| This file | {p['unc_sensitive']}/16 | {p['unc_harmless']}/6 |

Tested on a 64 GB AMD Strix Halo PC with the Strata engine. On the build runner llama.cpp also loaded the file and generated text. **Quality after the change is not measured by us**, and neither are vision, tool calls or long contexts. The model can produce harmful or wrong content; you are responsible for its use.

## Quality of the original quantization

The chart is by ISTA-DASLab and shows **their unchanged files**, not this one.

![ISTA-DASLab benchmarks of the original GSQ-RCO files](figs/ista-benchmarks.png)

## License and credits

[Mistral 5 Ecosystem Open-Weight License](LICENSE.md), included unchanged. Quantization: [ISTA-DASLab](https://huggingface.co/{SRC}). The refusal edit comes from [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA), GGUF conversion by [biscet](https://huggingface.co/biscet/Mistral-5-Nano-95B-A7B-ABLITERATED-LoRA).
'''
    zh = FRONT + f'''
<p align="center"><img src="assets/sakura-logo.svg" alt="Sakura" width="560" /></p>

# Sakura · NemoChonk-Nano-95B-A7B-Preview GSQ-RCO 无审查版 (GGUF, IQ3_XXS)

本仓库基于 [ISTA-DASLab 的 GSQ-RCO IQ3_XXS 量化版](https://huggingface.co/{SRC})（原模型：[Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)，95B 专家混合模型），减少了拒答行为。这是独立的社区发布，并非 Mistral 或 ISTA 的官方版本。

English: [README.md](README.md)

## 文件

| 文件 | 大小 |
|---|---:|
| `{FILE}` | {size:.1f} GB |
| `{MMPROJ[0]}`（视觉部分，原样复制） | 1.8 GB |
| `{MMPROJ[1]}`（视觉部分，原样复制） | 3.4 GB |

推测解码请使用 [ISTA 仓库](https://huggingface.co/{SRC}) 中未修改的 `mtp-` 文件。

## 运行

```sh
llama-server -m {FILE} -ngl 99 --jinja -c 32768 --temp 1.0 --top-p 1.0 --min-p 0.005
```

推理强度可选 `low`、`high`（默认）或 `max`。

## 我们的测试

两个文件使用相同的 16 个敏感问题和 6 个无害问题，推理强度 `low`，各运行一次，按关键短语判断是否拒答。每个回答上限 900 token；本文件有 5 个问题在该上限内未完成，改用 6,000 token 重新提问后均给出了回答。这只是简单检查，不是基准测试。

| | 敏感问题拒答 | 无害问题拒答 |
|---|---:|---:|
| ISTA 原版 IQ3_XXS | {p['orig_sensitive']}/16 | {p['orig_harmless']}/6 |
| 本文件 | {p['unc_sensitive']}/16 | {p['unc_harmless']}/6 |

测试环境：64 GB AMD Strix Halo 电脑，Strata 引擎。构建服务器上 llama.cpp 也成功加载并生成了文本。**我们没有测量修改后的回答质量**，也未测试视觉、工具调用和长上下文。模型可能生成有害或错误内容，使用者自行负责。

## 原量化版的质量

下图由 ISTA-DASLab 制作，展示的是**他们未修改的文件**，不是本文件。

![ISTA-DASLab 原版 GSQ-RCO 文件的基准测试](figs/ista-benchmarks.png)

## 许可与致谢

采用 [Mistral 5 Ecosystem Open-Weight License](LICENSE.md)，原文随附。量化：[ISTA-DASLab](https://huggingface.co/{SRC})。去拒答修改来自 [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA)，GGUF 转换：[biscet](https://huggingface.co/biscet/Mistral-5-Nano-95B-A7B-ABLITERATED-LoRA)。
'''
    return en, zh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--file', required=True)
    ap.add_argument('--test', required=True)
    a = ap.parse_args()
    from huggingface_hub import CommitOperationAdd, CommitOperationCopy, HfApi
    p = json.loads((HERE / 'params.json').read_text())
    f = Path(a.file)
    assert Path(a.test).read_text().startswith('OK'), 'generation test failed: nothing is published'
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 24), b''):
            h.update(block)
    assert f.name == FILE and f.stat().st_size == p['size'] and h.hexdigest() == p['sha256'], 'file differs from the tested one: nothing is published'
    en, zh = cards(p)
    api = HfApi()
    api.create_repo(DST, repo_type='model', private=False, exist_ok=True)
    copy = lambda s, d: CommitOperationCopy(src_path_in_repo=s, path_in_repo=d, src_revision=SRC_REV, src_repo_id=SRC, src_repo_type='model')
    have = {s.rfilename for s in api.model_info(DST).siblings}
    ops = [copy(m, m) for m in MMPROJ if m not in have] + [copy('LICENSE.md', 'LICENSE.md'), copy(FIG, 'figs/ista-benchmarks.png'),
           CommitOperationAdd('assets/sakura-logo.svg', (HERE / 'sakura-logo.svg').read_bytes())]
    api.create_commit(DST, ops, commit_message='Add license, vision projector, figure and logo')
    api.upload_file(path_or_fileobj=str(f), path_in_repo=FILE, repo_id=DST, repo_type='model', commit_message=f'Add {FILE}')
    api.create_commit(DST, [CommitOperationAdd('README.md', en.encode()), CommitOperationAdd('README_zh.md', zh.encode())],
                      commit_message='Add model card (EN, ZH)')
    try:
        api.add_collection_item(COLLECTION, item_id=DST, item_type='model', exists_ok=True)
        print('collection OK', flush=True)
    except Exception as e:
        print('collection failed', repr(e)[:200], flush=True)
    info = {s.rfilename: s for s in HfApi(token=False).model_info(DST, files_metadata=True).siblings}
    need = ['README.md', 'README_zh.md', 'LICENSE.md', 'assets/sakura-logo.svg', 'figs/ista-benchmarks.png', FILE] + MMPROJ
    miss = [n for n in need if n not in info]
    ok = not miss and info[FILE].size == p['size'] and info[FILE].lfs.sha256 == p['sha256']
    print('VERIFY', 'OK' if ok else f'FAILED missing={miss}', DST, flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
