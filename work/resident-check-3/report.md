# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `466263076208976ce8e7c26c1ef534af40662675ea9da0ef54d4ab895ff3d725`  
Binary SHA-256: `e39a9328d7de1b3f84730ef91863cf7bb98b43e5289c9bd20ef27cbfb8102c43`  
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
| `metal/f32/add/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__f32__add__small_dense.json) | 0.2147 / 0.1891 | [passed](program_peer/metal__f32__add__small_dense.json) | 0.236 / 0.181 |
| `metal/f32/matmul/prefill` | matrix | 128 × 768 × 768 | dense | correct | [passed](operator_peer/metal__f32__matmul__prefill.json) | 2.732 / 1.438 | [passed](program_peer/metal__f32__matmul__prefill.json) | 2.866 / 1.48 |
| `metal/f32/squeeze/view_only` | structural | 1 × 64 | dense | correct | [passed](operator_peer/metal__f32__squeeze__view_only.json) | 0.0181 / 0.1797 | [passed](program_peer/metal__f32__squeeze__view_only.json) | 0.2301 / 0.1881 |
| `metal/f32/topk/small/dense_axis0_r3_c3_k2` | indexing | 3 × 3 | dense | correct | [passed](operator_peer/metal__f32__topk__small__dense_axis0_r3_c3_k2.json) | 0.3278 / 0.4235 | [passed](program_peer/metal__f32__topk__small__dense_axis0_r3_c3_k2.json) | 0.328 / 0.4231 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
