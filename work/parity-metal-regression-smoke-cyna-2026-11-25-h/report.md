# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `a54092d200face11a74b1ff8ce34e1762216b3278e9b8c14e1defdb629f38a59`  
Binary SHA-256: `50c67f34be1634ab5da80f6083390d969a4936d95410985ff05bce6100118c00`  
Timing: 10 iterations × 5 samples × 3 rounds

## Checks

- Cases run: 12
- Numerical check passed: 11
- Operator check and timing passed: 11
- Program check and timing passed: 11
- Numerical failures: 1
- Operator failures: 0
- Program failures: 0
- Operator checks pending: 0
- Program checks pending: 0

## Cases

| Case | Family | Shape | Layout | Numerical | Operator | Affon / PyTorch ms | Program | Affon / PyTorch ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `metal/f32/add/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__f32__add__small_dense.json) | 0.4041 / 0.1893 | [passed](program_peer/metal__f32__add__small_dense.json) | 0.3593 / 0.1831 |
| `metal/bf16/mul/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__bf16__mul__small_dense.json) | 0.4287 / 0.1893 | [passed](program_peer/metal__bf16__mul__small_dense.json) | 0.3701 / 0.182 |
| `metal/f32/matmul/decode_m1` | matrix | 1 × 768 × 768 | dense | correct | [passed](operator_peer/metal__f32__matmul__decode_m1.json) | 5.031 / 0.3015 | [passed](program_peer/metal__f32__matmul__decode_m1.json) | 5.113 / 0.3346 |
| `metal/bf16/matmul/decode_m1` | matrix | 1 × 128 × 128 | dense | correct | [passed](operator_peer/metal__bf16__matmul__decode_m1.json) | 0.5066 / 0.1995 | [passed](program_peer/metal__bf16__matmul__decode_m1.json) | 0.5284 / 0.2113 |
| `metal/f32/sum_axis/short_axis` | reduction | 4 × 32 | dense | correct | [passed](operator_peer/metal__f32__sum_axis__short_axis.json) | 0.4382 / 0.1963 | [passed](program_peer/metal__f32__sum_axis__short_axis.json) | 0.373 / 0.2006 |
| `metal/bf16/softmax/short_row` | normalization | 4 × 32 | dense | correct | [passed](operator_peer/metal__bf16__softmax__short_row.json) | 0.4293 / 0.1994 | [passed](program_peer/metal__bf16__softmax__short_row.json) | 0.4306 / 0.2035 |
| `metal/f32/variance_axis/long_axis` | reduction | 128 × 768 | dense | correct | [passed](operator_peer/metal__f32__variance_axis__long_axis.json) | 1.658 / 0.2948 | [passed](program_peer/metal__f32__variance_axis__long_axis.json) | 1.663 / 0.2644 |
| `metal/bf16/index_select/small` | indexing | 8 × 16 | dense | correct | [passed](operator_peer/metal__bf16__index_select__small.json) | 0.4549 / 0.2042 | [passed](program_peer/metal__bf16__index_select__small.json) | 0.3996 / 0.2058 |
| `metal/f32/scatter_add/small/axis0_r3_c3` | indexing | 3 × 3 | dense | correct | [passed](operator_peer/metal__f32__scatter_add__small__axis0_r3_c3.json) | 0.4586 / 0.313 | [passed](program_peer/metal__f32__scatter_add__small__axis0_r3_c3.json) | 0.4388 / 0.3124 |
| `metal/bf16/topk/small/dense_axis0_r3_c3_k2` | indexing | 3 × 3 | dense | correct | [passed](operator_peer/metal__bf16__topk__small__dense_axis0_r3_c3_k2.json) | 0.5789 / 0.436 | [passed](program_peer/metal__bf16__topk__small__dense_axis0_r3_c3_k2.json) | 0.5844 / 0.4224 |
| `metal/f32/cross_entropy_indexed/small` | loss | 4 × 8 | dense | correct | [passed](operator_peer/metal__f32__cross_entropy_indexed__small.json) | 0.3905 / 0.2727 | [passed](program_peer/metal__f32__cross_entropy_indexed__small.json) | 0.4198 / 0.2781 |
| `metal/bf16/quantized_matmul/decode_m1/grid_m1_k32_n1_b2_g16` | quantized_matrix | 1 × 32 × 1 | dense | incorrect | probe_not_correct | — | probe_not_correct | — |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
