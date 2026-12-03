# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `38311b0a898096b32cf34293715e314ac32369c4293fbb4a23a15e0c8e66204a`  
Binary SHA-256: `6aee7e24e214dd28bd62d0a41d0e7033843322becd0a570d6eac9fd97136b578`  
Timing: 10 iterations × 5 samples × 3 rounds

## Checks

- Cases run: 2
- Numerical check passed: 2
- Operator check and timing passed: 1
- Program check and timing passed: 1
- Numerical failures: 0
- Operator failures: 1
- Program failures: 1
- Operator checks pending: 0
- Program checks pending: 0

## Cases

| Case | Family | Shape | Layout | Numerical | Operator | Affon / PyTorch ms | Program | Affon / PyTorch ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `metal/bf16/log_softmax/long_row` | normalization | 128 × 512 | dense | correct | [passed](operator_peer/metal__bf16__log_softmax__long_row.json) | 6.649 / 1.084 | [passed](program_peer/metal__bf16__log_softmax__long_row.json) | 6.869 / 1.375 |
| `metal/f32/rms_norm/long_row` | normalization | 128 × 512 | dense | correct | [incorrect](operator_peer_failures/metal__f32__rms_norm__long_row.json) | 6.56 / 1.229 | [incorrect](program_peer_failures/metal__f32__rms_norm__long_row.json) | 6.482 / 1.202 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
