# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `89344a4865b3f08b85a0d8359b32d9820a6121113c60b5c3b39ce02c75d1e99b`  
Binary SHA-256: `6aee7e24e214dd28bd62d0a41d0e7033843322becd0a570d6eac9fd97136b578`  
Timing: 10 iterations × 5 samples × 3 rounds

## Checks

- Cases run: 9
- Numerical check passed: 9
- Operator check and timing passed: 9
- Program check and timing passed: 9
- Numerical failures: 0
- Operator failures: 0
- Program failures: 0
- Operator checks pending: 0
- Program checks pending: 0

## Cases

| Case | Family | Shape | Layout | Numerical | Operator | Affon / PyTorch ms | Program | Affon / PyTorch ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `metal/f32/matmul/transposed` | matrix | 32 × 64 × 96 | transposed | correct | [passed](operator_peer/metal__f32__matmul__transposed.json) | 0.6057 / 0.2374 | [passed](program_peer/metal__f32__matmul__transposed.json) | 0.5978 / 0.2395 |
| `metal/f32/matmul/transposed/r32_k64_n127` | matrix | 32 × 64 × 127 | transposed | correct | [passed](operator_peer/metal__f32__matmul__transposed__r32_k64_n127.json) | 0.6026 / 0.2454 | [passed](program_peer/metal__f32__matmul__transposed__r32_k64_n127.json) | 0.6533 / 0.2476 |
| `metal/f32/rms_norm/outer_axis/r127_c64` | normalization | 127 × 64 | dense | correct | [passed](operator_peer/metal__f32__rms_norm__outer_axis__r127_c64.json) | 0.8788 / 0.3986 | [passed](program_peer/metal__f32__rms_norm__outer_axis__r127_c64.json) | 0.8817 / 0.3364 |
| `metal/bf16/dot/dot_or_vector/n32` | matrix | 32 | dense | correct | [passed](operator_peer/metal__bf16__dot__dot_or_vector__n32.json) | 0.4463 / 0.1979 | [passed](program_peer/metal__bf16__dot__dot_or_vector__n32.json) | 0.3824 / 0.2054 |
| `metal/f32/one_hot/small` | indexing | 1 × 1 | dense | correct | [passed](operator_peer/metal__f32__one_hot__small.json) | 0.3835 / 0.2651 | [passed](program_peer/metal__f32__one_hot__small.json) | 0.3643 / 0.2505 |
| `metal/f32/quantized_matmul/matrix/grid_m8_k64_n8_b2_g4` | quantized_matrix | 8 × 64 × 8 | dense | correct | [passed](operator_peer/metal__f32__quantized_matmul__matrix__grid_m8_k64_n8_b2_g4.json) | 0.3894 / 0.2537 | [passed](program_peer/metal__f32__quantized_matmul__matrix__grid_m8_k64_n8_b2_g4.json) | 0.3905 / 0.2582 |
| `metal/bf16/quantized_matmul/matrix/grid_m8_k64_n8_b2_g4` | quantized_matrix | 8 × 64 × 8 | dense | correct | [passed](operator_peer/metal__bf16__quantized_matmul__matrix__grid_m8_k64_n8_b2_g4.json) | 0.3886 / 0.2742 | [passed](program_peer/metal__bf16__quantized_matmul__matrix__grid_m8_k64_n8_b2_g4.json) | 0.4002 / 0.2745 |
| `metal/f32/matmul/transposed/lhs_m1_k7_n17` | matrix | 1 × 7 × 17 | transposed | correct | [passed](operator_peer/metal__f32__matmul__transposed__lhs_m1_k7_n17.json) | 0.4453 / 0.2026 | [passed](program_peer/metal__f32__matmul__transposed__lhs_m1_k7_n17.json) | 0.4688 / 0.202 |
| `metal/f32/layer_norm/outer_axis/outer_strided_r128_c129` | normalization | 128 × 129 | strided | correct | [passed](operator_peer/metal__f32__layer_norm__outer_axis__outer_strided_r128_c129.json) | 1.345 / 0.4387 | [passed](program_peer/metal__f32__layer_norm__outer_axis__outer_strided_r128_c129.json) | 1.374 / 0.4422 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
