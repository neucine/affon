# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `99788fcb95081bd436cfb7a4badfd0247fd58039033cafad5bef070d8e9e4929`  
Binary SHA-256: `30f56d55f493f9376eda11153bcdc638e81984ae6140d8175f2eaa7ae56933cc`  
Timing: 10 iterations × 5 samples × 3 rounds

## Checks

- Cases run: 1
- Numerical check passed: 0
- Operator check and timing passed: 0
- Program check and timing passed: 0
- Numerical failures: 1
- Operator failures: 0
- Program failures: 0
- Operator checks pending: 0
- Program checks pending: 0

## Cases

| Case | Family | Shape | Layout | Numerical | Operator | Affon / PyTorch ms | Program | Affon / PyTorch ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `metal/f32/matmul/decode_m1` | matrix | 1 × 768 × 768 | dense | incorrect | probe_not_correct | — | probe_not_correct | — |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
