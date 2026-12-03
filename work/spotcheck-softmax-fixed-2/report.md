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
| `metal/bf16/log_softmax/ragged/offset_r128_c129` | normalization | 128 × 129 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 2.708 / 0.5671 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 2.868 / 0.5968 |
| `metal/bf16/softmax/strided/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__softmax__strided__strided_r129_c257.json) | 4.076 / 0.5509 | [passed](program_peer/metal__bf16__softmax__strided__strided_r129_c257.json) | 4.275 / 0.5487 |
| `metal/bf16/softmax/ragged/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__softmax__ragged__offset_r129_c257.json) | 4.194 / 0.5843 | [passed](program_peer/metal__bf16__softmax__ragged__offset_r129_c257.json) | 4.453 / 0.5937 |
| `metal/bf16/softmax/outer_axis/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__softmax__outer_axis__strided_r129_c257.json) | 4.291 / 0.6104 | [passed](program_peer/metal__bf16__softmax__outer_axis__strided_r129_c257.json) | 4.362 / 0.5978 |
| `metal/bf16/softmax/outer_axis/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__softmax__outer_axis__offset_r129_c257.json) | 4.442 / 0.6266 | [passed](program_peer/metal__bf16__softmax__outer_axis__offset_r129_c257.json) | 4.277 / 0.7054 |
| `metal/bf16/log_softmax/strided/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__log_softmax__strided__strided_r129_c257.json) | 4.157 / 0.6001 | [passed](program_peer/metal__bf16__log_softmax__strided__strided_r129_c257.json) | 4.445 / 0.6493 |
| `metal/bf16/log_softmax/ragged/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 4.075 / 0.6203 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 4.335 / 0.6427 |
| `metal/bf16/log_softmax/outer_axis/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__log_softmax__outer_axis__strided_r129_c257.json) | 4.182 / 1.087 | [passed](program_peer/metal__bf16__log_softmax__outer_axis__strided_r129_c257.json) | 4.391 / 0.8957 |
| `metal/bf16/log_softmax/outer_axis/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__outer_axis__offset_r129_c257.json) | 4.229 / 0.6134 | [passed](program_peer/metal__bf16__log_softmax__outer_axis__offset_r129_c257.json) | 4.529 / 0.635 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
