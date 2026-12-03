# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `99788fcb95081bd436cfb7a4badfd0247fd58039033cafad5bef070d8e9e4929`  
Binary SHA-256: `2ec069323ae9665f1261673fff1371c8d79a610e2c53a55253fa25b0c1dd7b55`  
Timing: 10 iterations × 5 samples × 3 rounds

## Checks

- Cases run: 1
- Numerical check passed: 1
- Operator check and timing passed: 1
- Program check and timing passed: 1
- Numerical failures: 0
- Operator failures: 0
- Program failures: 0
- Operator checks pending: 0
- Program checks pending: 0

## Cases

| Case | Family | Shape | Layout | Numerical | Operator | Affon / PyTorch ms | Program | Affon / PyTorch ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `metal/f32/matmul/decode_m1` | matrix | 1 × 768 × 768 | dense | correct | [passed](operator_peer/metal__f32__matmul__decode_m1.json) | 1.418 / 0.323 | [passed](program_peer/metal__f32__matmul__decode_m1.json) | 1.425 / 0.2658 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
