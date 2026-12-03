# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `466263076208976ce8e7c26c1ef534af40662675ea9da0ef54d4ab895ff3d725`  
Binary SHA-256: `083061a79e9e3847bd2d7d3babde1409702185dc099f71085fe30af52c5a5dd2`  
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
| `metal/f32/add/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__f32__add__small_dense.json) | 0.3541 / 0.1761 | [passed](program_peer/metal__f32__add__small_dense.json) | 0.3878 / 0.1838 |
| `metal/f32/matmul/prefill` | matrix | 128 × 768 × 768 | dense | correct | [passed](operator_peer/metal__f32__matmul__prefill.json) | 2.887 / 1.456 | [passed](program_peer/metal__f32__matmul__prefill.json) | 2.92 / 1.389 |
| `metal/f32/squeeze/view_only` | structural | 1 × 64 | dense | correct | [passed](operator_peer/metal__f32__squeeze__view_only.json) | 0.2157 / 0.1671 | [passed](program_peer/metal__f32__squeeze__view_only.json) | 0.3802 / 0.1888 |
| `metal/f32/topk/small/dense_axis0_r3_c3_k2` | indexing | 3 × 3 | dense | correct | [passed](operator_peer/metal__f32__topk__small__dense_axis0_r3_c3_k2.json) | 0.5628 / 0.4275 | [passed](program_peer/metal__f32__topk__small__dense_axis0_r3_c3_k2.json) | 0.5835 / 0.4218 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
