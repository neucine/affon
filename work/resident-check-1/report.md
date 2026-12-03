# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `466263076208976ce8e7c26c1ef534af40662675ea9da0ef54d4ab895ff3d725`  
Binary SHA-256: `a6d2ac1f3ea876f4c15b1167dafc71994d947bcd32005d64d3f4b028325854b3`  
Timing: 10 iterations × 5 samples × 3 rounds

## Checks

- Cases run: 4
- Numerical check passed: 4
- Operator check and timing passed: 4
- Program check and timing passed: 4
- Numerical failures: 0
- Operator failures: 0
- Program failures: 0
- Operator checks pending: 0
- Program checks pending: 0

## Cases

| Case | Family | Shape | Layout | Numerical | Operator | Affon / PyTorch ms | Program | Affon / PyTorch ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `metal/f32/add/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__f32__add__small_dense.json) | 0.3887 / 0.1771 | [passed](program_peer/metal__f32__add__small_dense.json) | 0.4031 / 0.1827 |
| `metal/f32/matmul/prefill` | matrix | 128 × 768 × 768 | dense | correct | [passed](operator_peer/metal__f32__matmul__prefill.json) | 5.467 / 1.413 | [passed](program_peer/metal__f32__matmul__prefill.json) | 5.645 / 1.481 |
| `metal/f32/squeeze/view_only` | structural | 1 × 64 | dense | correct | [passed](operator_peer/metal__f32__squeeze__view_only.json) | 0.2203 / 0.1601 | [passed](program_peer/metal__f32__squeeze__view_only.json) | 0.3953 / 0.1841 |
| `metal/f32/topk/small/dense_axis0_r3_c3_k2` | indexing | 3 × 3 | dense | correct | [passed](operator_peer/metal__f32__topk__small__dense_axis0_r3_c3_k2.json) | 0.5823 / 0.4166 | [passed](program_peer/metal__f32__topk__small__dense_axis0_r3_c3_k2.json) | 0.5744 / 0.4211 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
