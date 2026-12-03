# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `aa504331233fd50c5412410db6f2ae40409d5174ef5c612560d5ad8e1c46fbe0`  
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
| `metal/bf16/log_softmax/ragged/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 4.196 / 0.7874 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 4.217 / 0.6507 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
