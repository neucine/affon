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
| `metal/bf16/log_softmax/ragged/offset_r128_c129` | normalization | 128 × 129 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 2.618 / 0.55 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 3.76 / 1.31 |
| `metal/bf16/softmax/strided/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__softmax__strided__strided_r129_c257.json) | 4.319 / 0.5464 | [passed](program_peer/metal__bf16__softmax__strided__strided_r129_c257.json) | 5.72 / 1.535 |
| `metal/bf16/softmax/ragged/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__softmax__ragged__offset_r129_c257.json) | 4.28 / 0.5279 | [passed](program_peer/metal__bf16__softmax__ragged__offset_r129_c257.json) | 5.69 / 1.567 |
| `metal/bf16/softmax/outer_axis/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__softmax__outer_axis__strided_r129_c257.json) | 4.289 / 0.5787 | [passed](program_peer/metal__bf16__softmax__outer_axis__strided_r129_c257.json) | 6.494 / 1.787 |
| `metal/bf16/softmax/outer_axis/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__softmax__outer_axis__offset_r129_c257.json) | 4.311 / 0.5884 | [passed](program_peer/metal__bf16__softmax__outer_axis__offset_r129_c257.json) | 5.988 / 1.937 |
| `metal/bf16/log_softmax/strided/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__log_softmax__strided__strided_r129_c257.json) | 5.154 / 1.531 | [passed](program_peer/metal__bf16__log_softmax__strided__strided_r129_c257.json) | 6.396 / 1.991 |
| `metal/bf16/log_softmax/ragged/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 5.632 / 1.674 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 6.223 / 1.819 |
| `metal/bf16/log_softmax/outer_axis/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__log_softmax__outer_axis__strided_r129_c257.json) | 5.511 / 2.155 | [passed](program_peer/metal__bf16__log_softmax__outer_axis__strided_r129_c257.json) | 6.509 / 2.122 |
| `metal/bf16/log_softmax/outer_axis/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__outer_axis__offset_r129_c257.json) | 6.062 / 1.863 | [passed](program_peer/metal__bf16__log_softmax__outer_axis__offset_r129_c257.json) | 5.908 / 1.747 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
