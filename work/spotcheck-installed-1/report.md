# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `22cf065012eb28f518a24c47202af3a0ffb6c06027ce373beaed6c6a564a813b`  
Binary SHA-256: `8dc2bba61d6886546053f1a88f2e043bc315e8d2100b5d3d6dbbd6dbaa78a154`  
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
| `metal/bf16/log_softmax/ragged/offset_r128_c129` | normalization | 128 × 129 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 3.732 / 1.336 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 4.335 / 0.883 |
| `metal/bf16/log_softmax/ragged/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 5.41 / 1.412 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 5.971 / 1.386 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
