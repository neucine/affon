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
| `metal/bf16/log_softmax/ragged/offset_r128_c129` | normalization | 128 × 129 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 4.422 / 1.656 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 2.735 / 0.4794 |
| `metal/bf16/softmax/strided/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__softmax__strided__strided_r129_c257.json) | 5.721 / 1.407 | [passed](program_peer/metal__bf16__softmax__strided__strided_r129_c257.json) | 4.63 / 0.6431 |
| `metal/bf16/softmax/ragged/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__softmax__ragged__offset_r129_c257.json) | 5.682 / 1.231 | [passed](program_peer/metal__bf16__softmax__ragged__offset_r129_c257.json) | 4.385 / 0.5728 |
| `metal/bf16/softmax/outer_axis/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__softmax__outer_axis__strided_r129_c257.json) | 6.643 / 1.803 | [passed](program_peer/metal__bf16__softmax__outer_axis__strided_r129_c257.json) | 4.575 / 1.164 |
| `metal/bf16/softmax/outer_axis/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__softmax__outer_axis__offset_r129_c257.json) | 6.29 / 1.941 | [passed](program_peer/metal__bf16__softmax__outer_axis__offset_r129_c257.json) | 4.386 / 1.123 |
| `metal/bf16/log_softmax/strided/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__log_softmax__strided__strided_r129_c257.json) | 6.301 / 1.895 | [passed](program_peer/metal__bf16__log_softmax__strided__strided_r129_c257.json) | 4.521 / 1.321 |
| `metal/bf16/log_softmax/ragged/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 4.68 / 0.6848 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 4.621 / 1.334 |
| `metal/bf16/log_softmax/outer_axis/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__log_softmax__outer_axis__strided_r129_c257.json) | 4.39 / 0.6307 | [passed](program_peer/metal__bf16__log_softmax__outer_axis__strided_r129_c257.json) | 4.156 / 0.7527 |
| `metal/bf16/log_softmax/outer_axis/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__outer_axis__offset_r129_c257.json) | 4.1 / 0.6449 | [passed](program_peer/metal__bf16__log_softmax__outer_axis__offset_r129_c257.json) | 4.531 / 0.705 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
