# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `a54092d200face11a74b1ff8ce34e1762216b3278e9b8c14e1defdb629f38a59`  
Binary SHA-256: `f3003ae15e27cba9367065f021bd374d13d73b6af0d2e09f3d92ae990455d12d`  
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
| `metal/f32/add/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__f32__add__small_dense.json) | 0.4011 / 0.1901 | [passed](program_peer/metal__f32__add__small_dense.json) | 0.4062 / 0.1827 |
| `metal/bf16/mul/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__bf16__mul__small_dense.json) | 0.3876 / 0.1954 | [passed](program_peer/metal__bf16__mul__small_dense.json) | 0.4445 / 0.1867 |
| `metal/f32/matmul/decode_m1` | matrix | 1 × 768 × 768 | dense | correct | [passed](operator_peer/metal__f32__matmul__decode_m1.json) | 5.007 / 0.3177 | [passed](program_peer/metal__f32__matmul__decode_m1.json) | 5.078 / 0.3266 |
| `metal/bf16/matmul/decode_m1` | matrix | 1 × 128 × 128 | dense | correct | [passed](operator_peer/metal__bf16__matmul__decode_m1.json) | 0.5136 / 0.1939 | [passed](program_peer/metal__bf16__matmul__decode_m1.json) | 0.6152 / 0.2039 |
| `metal/f32/sum_axis/short_axis` | reduction | 4 × 32 | dense | correct | [passed](operator_peer/metal__f32__sum_axis__short_axis.json) | 0.3735 / 0.1976 | [passed](program_peer/metal__f32__sum_axis__short_axis.json) | 0.3681 / 0.203 |
| `metal/bf16/softmax/short_row` | normalization | 4 × 32 | dense | correct | [passed](operator_peer/metal__bf16__softmax__short_row.json) | 0.4933 / 0.2052 | [passed](program_peer/metal__bf16__softmax__short_row.json) | 0.4401 / 0.2047 |
| `metal/f32/variance_axis/long_axis` | reduction | 128 × 768 | dense | correct | [passed](operator_peer/metal__f32__variance_axis__long_axis.json) | 1.664 / 0.2686 | [passed](program_peer/metal__f32__variance_axis__long_axis.json) | 1.656 / 0.2547 |
| `metal/bf16/index_select/small` | indexing | 8 × 16 | dense | correct | [passed](operator_peer/metal__bf16__index_select__small.json) | 0.4092 / 0.2087 | [passed](program_peer/metal__bf16__index_select__small.json) | 0.4028 / 0.2046 |
| `metal/f32/scatter_add/small/axis0_r3_c3` | indexing | 3 × 3 | dense | correct | [passed](operator_peer/metal__f32__scatter_add__small__axis0_r3_c3.json) | 0.4128 / 0.3137 | [passed](program_peer/metal__f32__scatter_add__small__axis0_r3_c3.json) | 0.3922 / 0.3139 |
| `metal/bf16/topk/small/dense_axis0_r3_c3_k2` | indexing | 3 × 3 | dense | correct | [passed](operator_peer/metal__bf16__topk__small__dense_axis0_r3_c3_k2.json) | 0.5755 / 0.4297 | [passed](program_peer/metal__bf16__topk__small__dense_axis0_r3_c3_k2.json) | 0.5923 / 0.4289 |
| `metal/f32/cross_entropy_indexed/small` | loss | 4 × 8 | dense | correct | [passed](operator_peer/metal__f32__cross_entropy_indexed__small.json) | 0.4299 / 0.2733 | [passed](program_peer/metal__f32__cross_entropy_indexed__small.json) | 0.3917 / 0.2755 |
| `metal/bf16/quantized_matmul/decode_m1/grid_m1_k32_n1_b2_g16` | quantized_matrix | 1 × 32 × 1 | dense | incorrect | probe_not_correct | — | probe_not_correct | — |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
