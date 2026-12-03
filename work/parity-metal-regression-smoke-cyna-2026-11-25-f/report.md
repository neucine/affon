# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `a54092d200face11a74b1ff8ce34e1762216b3278e9b8c14e1defdb629f38a59`  
Binary SHA-256: `27787823801b07213da14c4e72aae25293712483ad448645b92a1be46c099805`  
Timing: 10 iterations × 5 samples × 3 rounds

## Checks

- Cases run: 12
- Numerical check passed: 10
- Operator check and timing passed: 9
- Program check and timing passed: 9
- Numerical failures: 2
- Operator failures: 1
- Program failures: 1
- Operator checks pending: 0
- Program checks pending: 0

## Cases

| Case | Family | Shape | Layout | Numerical | Operator | Affon / PyTorch ms | Program | Affon / PyTorch ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `metal/f32/add/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__f32__add__small_dense.json) | 0.3984 / 0.1898 | [passed](program_peer/metal__f32__add__small_dense.json) | 0.4038 / 0.1838 |
| `metal/bf16/mul/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__bf16__mul__small_dense.json) | 0.3565 / 0.1854 | [passed](program_peer/metal__bf16__mul__small_dense.json) | 0.4265 / 0.1876 |
| `metal/f32/matmul/decode_m1` | matrix | 1 × 768 × 768 | dense | correct | [passed](operator_peer/metal__f32__matmul__decode_m1.json) | 5.032 / 0.3062 | [passed](program_peer/metal__f32__matmul__decode_m1.json) | 5.092 / 0.3275 |
| `metal/bf16/matmul/decode_m1` | matrix | 1 × 128 × 128 | dense | correct | [passed](operator_peer/metal__bf16__matmul__decode_m1.json) | 0.5052 / 0.1951 | [passed](program_peer/metal__bf16__matmul__decode_m1.json) | 0.5671 / 0.2051 |
| `metal/f32/sum_axis/short_axis` | reduction | 4 × 32 | dense | correct | [passed](operator_peer/metal__f32__sum_axis__short_axis.json) | 0.438 / 0.196 | [passed](program_peer/metal__f32__sum_axis__short_axis.json) | 0.3645 / 0.1955 |
| `metal/bf16/softmax/short_row` | normalization | 4 × 32 | dense | correct | [passed](operator_peer/metal__bf16__softmax__short_row.json) | 0.476 / 0.1978 | [passed](program_peer/metal__bf16__softmax__short_row.json) | 0.4419 / 0.202 |
| `metal/f32/variance_axis/long_axis` | reduction | 128 × 768 | dense | correct | [passed](operator_peer/metal__f32__variance_axis__long_axis.json) | 1.649 / 0.2299 | [passed](program_peer/metal__f32__variance_axis__long_axis.json) | 1.665 / 0.2966 |
| `metal/bf16/index_select/small` | indexing | 8 × 16 | dense | correct | [passed](operator_peer/metal__bf16__index_select__small.json) | 0.4635 / 0.1969 | [passed](program_peer/metal__bf16__index_select__small.json) | 0.4177 / 0.2021 |
| `metal/f32/scatter_add/small/axis0_r3_c3` | indexing | 3 × 3 | dense | correct | [error](operator_peer_failures/metal__f32__scatter_add__small__axis0_r3_c3.json) | — | [error](program_peer_failures/metal__f32__scatter_add__small__axis0_r3_c3.json) | — |
| `metal/bf16/topk/small/dense_axis0_r3_c3_k2` | indexing | 3 × 3 | dense | probe_failed | probe_not_correct | — | probe_not_correct | — |
| `metal/f32/cross_entropy_indexed/small` | loss | 4 × 8 | dense | correct | [passed](operator_peer/metal__f32__cross_entropy_indexed__small.json) | 0.4576 / 0.2781 | [passed](program_peer/metal__f32__cross_entropy_indexed__small.json) | 0.3867 / 0.2799 |
| `metal/bf16/quantized_matmul/decode_m1/grid_m1_k32_n1_b2_g16` | quantized_matrix | 1 × 32 × 1 | dense | incorrect | probe_not_correct | — | probe_not_correct | — |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
