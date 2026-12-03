# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `a54092d200face11a74b1ff8ce34e1762216b3278e9b8c14e1defdb629f38a59`  
Binary SHA-256: `be945f98b51f3b01536307e5df39ca0ca575b2dddf002e9720ba09b57cbe2d95`  
Timing: 10 iterations × 5 samples × 3 rounds

## Checks

- Cases run: 12
- Numerical check passed: 6
- Operator check and timing passed: 6
- Program check and timing passed: 6
- Numerical failures: 6
- Operator failures: 0
- Program failures: 0
- Operator checks pending: 0
- Program checks pending: 0

## Cases

| Case | Family | Shape | Layout | Numerical | Operator | Affon / PyTorch ms | Program | Affon / PyTorch ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `metal/f32/add/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__f32__add__small_dense.json) | 0.3997 / 0.1872 | [passed](program_peer/metal__f32__add__small_dense.json) | 0.424 / 0.1855 |
| `metal/bf16/mul/small_dense` | arithmetic | 2 × 4 | dense | correct | [passed](operator_peer/metal__bf16__mul__small_dense.json) | 0.4327 / 0.1888 | [passed](program_peer/metal__bf16__mul__small_dense.json) | 0.3903 / 0.1865 |
| `metal/f32/matmul/decode_m1` | matrix | 1 × 768 × 768 | dense | correct | [passed](operator_peer/metal__f32__matmul__decode_m1.json) | 5.082 / 0.3171 | [passed](program_peer/metal__f32__matmul__decode_m1.json) | 5.092 / 0.3274 |
| `metal/bf16/matmul/decode_m1` | matrix | 1 × 128 × 128 | dense | correct | [passed](operator_peer/metal__bf16__matmul__decode_m1.json) | 0.5011 / 0.1981 | [passed](program_peer/metal__bf16__matmul__decode_m1.json) | 0.5301 / 0.2099 |
| `metal/f32/sum_axis/short_axis` | reduction | 4 × 32 | dense | correct | [passed](operator_peer/metal__f32__sum_axis__short_axis.json) | 0.3692 / 0.1974 | [passed](program_peer/metal__f32__sum_axis__short_axis.json) | 0.4063 / 0.2019 |
| `metal/bf16/softmax/short_row` | normalization | 4 × 32 | dense | probe_failed | probe_not_correct | — | probe_not_correct | — |
| `metal/f32/variance_axis/long_axis` | reduction | 128 × 768 | dense | correct | [passed](operator_peer/metal__f32__variance_axis__long_axis.json) | 1.647 / 0.2864 | [passed](program_peer/metal__f32__variance_axis__long_axis.json) | 1.646 / 0.2788 |
| `metal/bf16/index_select/small` | indexing | 8 × 16 | dense | probe_failed | probe_not_correct | — | probe_not_correct | — |
| `metal/f32/scatter_add/small/axis0_r3_c3` | indexing | 3 × 3 | dense | probe_failed | probe_not_correct | — | probe_not_correct | — |
| `metal/bf16/topk/small/dense_axis0_r3_c3_k2` | indexing | 3 × 3 | dense | probe_failed | probe_not_correct | — | probe_not_correct | — |
| `metal/f32/cross_entropy_indexed/small` | loss | 4 × 8 | dense | probe_failed | probe_not_correct | — | probe_not_correct | — |
| `metal/bf16/quantized_matmul/decode_m1/grid_m1_k32_n1_b2_g16` | quantized_matrix | 1 × 32 × 1 | dense | probe_failed | probe_not_correct | — | probe_not_correct | — |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
