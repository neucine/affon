# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `642efbc3bd6f39e7e08c000741ab3f592b267bac0b6ba48124b7624999bde3d4`  
Binary SHA-256: `a9f45e4eb079e7d7ce6e1eaecd61785f33a00a80b1493a4f7e7d406667febcbc`  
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
| `metal/f32/slice/materialized` | structural | 32 × 32 | dense | correct | [passed](operator_peer/metal__f32__slice__materialized.json) | 0.0185 / 0.2028 | [passed](program_peer/metal__f32__slice__materialized.json) | 0.218 / 0.1935 |
| `metal/f32/transpose/materialized` | structural | 32 × 33 | dense | correct | [passed](operator_peer/metal__f32__transpose__materialized.json) | 0.0278 / 0.1895 | [passed](program_peer/metal__f32__transpose__materialized.json) | 0.2266 / 0.1945 |
| `metal/f32/squeeze/materialized` | structural | 1 × 64 | dense | correct | [passed](operator_peer/metal__f32__squeeze__materialized.json) | 0.0134 / 0.1926 | [passed](program_peer/metal__f32__squeeze__materialized.json) | 0.2013 / 0.1807 |
| `metal/bf16/permute/materialized` | structural | 32 × 33 | dense | correct | [passed](operator_peer/metal__bf16__permute__materialized.json) | 0.027 / 0.1946 | [passed](program_peer/metal__bf16__permute__materialized.json) | 0.2696 / 0.1919 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
