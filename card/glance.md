| | |
|---|---|
| Parameters | 155.5B backbone + 63.5B n-gram table |
| Active per token | 11.3B (text) |
| Layers | 42 (1 dense, 41 mixture of experts) |
| Experts | 512 per layer, 16 active, plus 1 shared |
| Attention | sparse and sliding-window layers, 1:3 |
| Context | up to 1M tokens (original model) |

