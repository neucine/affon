# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `de570a0ba83370065df1c7f2fdd870133b0e0f28389fc61c7470a3a9c49bf3ff`  
Binary SHA-256: `72b5d5584dfec6dff13505f4658482411a9a0cfc1adb5b1e64a7d96e5f21e224`  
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
| `metal/bf16/log_softmax/ragged/offset_r128_c129` | normalization | 128 × 129 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 2.526 / 0.6311 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 2.724 / 0.418 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
