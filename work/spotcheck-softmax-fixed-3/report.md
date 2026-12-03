# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `eb55208cf24e73f690d7017844fa96b310a119e760655b6414d9e97c8e618bb5`  
Binary SHA-256: `8dc2bba61d6886546053f1a88f2e043bc315e8d2100b5d3d6dbbd6dbaa78a154`  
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
| `metal/bf16/log_softmax/ragged/offset_r128_c129` | normalization | 128 × 129 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 2.588 / 0.4577 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 2.723 / 0.4455 |
| `metal/bf16/softmax/strided/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__softmax__strided__strided_r129_c257.json) | 4.281 / 0.646 | [passed](program_peer/metal__bf16__softmax__strided__strided_r129_c257.json) | 4.442 / 0.5432 |
| `metal/bf16/softmax/ragged/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__softmax__ragged__offset_r129_c257.json) | 4.595 / 0.5541 | [passed](program_peer/metal__bf16__softmax__ragged__offset_r129_c257.json) | 4.235 / 0.6153 |
| `metal/bf16/softmax/outer_axis/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__softmax__outer_axis__strided_r129_c257.json) | 4.53 / 0.952 | [passed](program_peer/metal__bf16__softmax__outer_axis__strided_r129_c257.json) | 4.389 / 0.6521 |
| `metal/bf16/softmax/outer_axis/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__softmax__outer_axis__offset_r129_c257.json) | 4.457 / 0.6909 | [passed](program_peer/metal__bf16__softmax__outer_axis__offset_r129_c257.json) | 4.58 / 0.625 |
| `metal/bf16/log_softmax/strided/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__log_softmax__strided__strided_r129_c257.json) | 4.194 / 0.7098 | [passed](program_peer/metal__bf16__log_softmax__strided__strided_r129_c257.json) | 4.468 / 0.7509 |
| `metal/bf16/log_softmax/ragged/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 4.171 / 0.6974 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 4.365 / 0.6605 |
| `metal/bf16/log_softmax/outer_axis/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__log_softmax__outer_axis__strided_r129_c257.json) | 4.141 / 1.038 | [passed](program_peer/metal__bf16__log_softmax__outer_axis__strided_r129_c257.json) | 4.57 / 0.6109 |
| `metal/bf16/log_softmax/outer_axis/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__outer_axis__offset_r129_c257.json) | 4.234 / 0.6516 | [passed](program_peer/metal__bf16__log_softmax__outer_axis__offset_r129_c257.json) | 4.242 / 0.6173 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
