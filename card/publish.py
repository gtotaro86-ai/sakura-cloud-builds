import os
from huggingface_hub import HfApi, CommitOperationAdd as Add
a = HfApi(token=os.environ['HF_TOKEN'].strip()); T = 'webmp3/Sakura-Hy4.1-flash-TQ-GGUF'; h = a.model_info(T).sha
t = open(a.hf_hub_download(T, 'README.md', revision=h)).read(); m = 'were answered correctly on a CPU before the upload. '
assert t.count(m) == 1 and 'loop' not in t
t = t.replace(m, m + 'The miss: "The capital of France is" was continued with a blank to fill in. In two longer continuations (plain text, greedy, no chat template), the German one was sound, while the English one gave a correct definition and then **fell into a repetition loop**. ')
a.create_commit(T, [Add('README.md', t.encode())], commit_message='Describe the test results in full', parent_commit=h); print('OUT ergaenzt')
