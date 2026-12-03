# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `a54092d200face11a74b1ff8ce34e1762216b3278e9b8c14e1defdb629f38a59`  
Binary SHA-256: `f8cf44d1b643a4753388b3900c209980d5ce1e6d7a8c4ad254cfb35770e10487`  
Timing: 10 iterations × 5 samples × 3 rounds

## Checks

- Cases run: 12
- Numerical check passed: 12
- Operator check and timing passed: 12
- Program check and timing passed: 12
- Numerical failures: 0
- Operator failures: 0
- Program failures: 0
- Operator checks pending: 0
- Program checks pending: 0

## Cases

| Case | Family | Shape | Layout | Numerical | Operator | Affon / PyTorch ms | Program | Affon / PyTorch ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `metal/f32/add/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__f32__add__small_dense.json) | 0.3642 / 0.1788 | [passed](program_peer/metal__f32__add__small_dense.json) | 0.3539 / 0.1833 |
| `metal/bf16/mul/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__bf16__mul__small_dense.json) | 0.4115 / 0.1833 | [passed](program_peer/metal__bf16__mul__small_dense.json) | 0.4498 / 0.1881 |
| `metal/f32/matmul/decode_m1` | matrix | 1 × 768 × 768 | dense | correct | [passed](operator_peer/metal__f32__matmul__decode_m1.json) | 1.451 / 0.3125 | [passed](program_peer/metal__f32__matmul__decode_m1.json) | 1.406 / 0.3056 |
| `metal/bf16/matmul/decode_m1` | matrix | 1 × 128 × 128 | dense | correct | [passed](operator_peer/metal__bf16__matmul__decode_m1.json) | 0.4708 / 0.1905 | [passed](program_peer/metal__bf16__matmul__decode_m1.json) | 0.4881 / 0.1995 |
| `metal/f32/sum_axis/short_axis` | reduction | 4 × 32 | dense | correct | [passed](operator_peer/metal__f32__sum_axis__short_axis.json) | 0.4272 / 0.1959 | [passed](program_peer/metal__f32__sum_axis__short_axis.json) | 0.4253 / 0.2037 |
| `metal/bf16/softmax/short_row` | normalization | 4 × 32 | dense | correct | [passed](operator_peer/metal__bf16__softmax__short_row.json) | 0.436 / 0.1931 | [passed](program_peer/metal__bf16__softmax__short_row.json) | 0.5012 / 0.2064 |
| `metal/f32/variance_axis/long_axis` | reduction | 128 × 768 | dense | correct | [passed](operator_peer/metal__f32__variance_axis__long_axis.json) | 0.5948 / 0.216 | [passed](program_peer/metal__f32__variance_axis__long_axis.json) | 0.5981 / 0.2224 |
| `metal/bf16/index_select/small` | indexing | 8 × 16 | dense | correct | [passed](operator_peer/metal__bf16__index_select__small.json) | 0.4386 / 0.1995 | [passed](program_peer/metal__bf16__index_select__small.json) | 0.4496 / 0.1961 |
| `metal/f32/scatter_add/small/axis0_r3_c3` | indexing | 3 × 3 | dense | correct | [passed](operator_peer/metal__f32__scatter_add__small__axis0_r3_c3.json) | 0.39 / 0.309 | [passed](program_peer/metal__f32__scatter_add__small__axis0_r3_c3.json) | 0.4573 / 0.3135 |
| `metal/bf16/topk/small/dense_axis0_r3_c3_k2` | indexing | 3 × 3 | dense | correct | [passed](operator_peer/metal__bf16__topk__small__dense_axis0_r3_c3_k2.json) | 0.5842 / 0.4306 | [passed](program_peer/metal__bf16__topk__small__dense_axis0_r3_c3_k2.json) | 0.5967 / 0.4295 |
| `metal/f32/cross_entropy_indexed/small` | loss | 4 × 8 | dense | correct | [passed](operator_peer/metal__f32__cross_entropy_indexed__small.json) | 0.3772 / 0.2779 | [passed](program_peer/metal__f32__cross_entropy_indexed__small.json) | 0.4557 / 0.2766 |
| `metal/bf16/quantized_matmul/decode_m1/grid_m1_k32_n1_b2_g16` | quantized_matrix | 1 × 32 × 1 | dense | correct | [passed](operator_peer/metal__bf16__quantized_matmul__decode_m1__grid_m1_k32_n1_b2_g16.json) | 0.4409 / 0.2638 | [passed](program_peer/metal__bf16__quantized_matmul__decode_m1__grid_m1_k32_n1_b2_g16.json) | 0.4404 / 0.264 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
