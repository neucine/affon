# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `8f502b13cc46e3bbc6d1818c0d1d61d95c4d5dbeb9c067c529f96db12c243190`  
Binary SHA-256: `5fa90e5ba505ec3db9929217eb541429b806cb60e357f6e8af798394d485729c`  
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
| `metal/f32/transpose/materialized` | structural | 32 × 33 | dense | correct | [passed](operator_peer/metal__f32__transpose__materialized.json) | 1.812 / 0.1888 | [passed](program_peer/metal__f32__transpose__materialized.json) | 0.2235 / 0.1889 |
| `metal/bf16/transpose/materialized` | structural | 32 × 33 | dense | correct | [passed](operator_peer/metal__bf16__transpose__materialized.json) | 1.778 / 0.1978 | [passed](program_peer/metal__bf16__transpose__materialized.json) | 0.2661 / 0.1873 |
| `metal/f32/permute/materialized` | structural | 32 × 33 | dense | correct | [passed](operator_peer/metal__f32__permute__materialized.json) | 1.808 / 0.1939 | [passed](program_peer/metal__f32__permute__materialized.json) | 0.2284 / 0.1918 |
| `metal/bf16/permute/materialized` | structural | 32 × 33 | dense | correct | [passed](operator_peer/metal__bf16__permute__materialized.json) | 1.777 / 0.1934 | [passed](program_peer/metal__bf16__permute__materialized.json) | 0.2706 / 0.1953 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
