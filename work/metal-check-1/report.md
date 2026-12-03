# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `425f475b21fa76b435be046819abddf42d418622890933b7513ae9109f1cb7a6`  
Binary SHA-256: `ae6812302810132f383cd83dced20823b8a34b9cd99e8877e9f5aca506d9d110`  
Timing: 10 iterations × 5 samples × 3 rounds

## Checks

- Cases run: 2
- Numerical check passed: 2
- Operator check and timing passed: 2
- Program check and timing passed: 2
- Numerical failures: 0
- Operator failures: 0
- Program failures: 0
- Operator checks pending: 0
- Program checks pending: 0

## Cases

| Case | Family | Shape | Layout | Numerical | Operator | Affon / PyTorch ms | Program | Affon / PyTorch ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `metal/f32/squeeze/offset` | structural | 1 × 16 | offset | correct | [passed](operator_peer/metal__f32__squeeze__offset.json) | 0.2037 / 0.1824 | [passed](program_peer/metal__f32__squeeze__offset.json) | 0.2209 / 0.1979 |
| `metal/f32/unsqueeze/offset` | structural | 8 × 16 | offset | correct | [passed](operator_peer/metal__f32__unsqueeze__offset.json) | 0.2157 / 0.1883 | [passed](program_peer/metal__f32__unsqueeze__offset.json) | 0.2194 / 0.2015 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
