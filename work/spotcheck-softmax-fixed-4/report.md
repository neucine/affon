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
| `metal/bf16/log_softmax/ragged/offset_r128_c129` | normalization | 128 × 129 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 2.519 / 0.4273 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r128_c129.json) | 2.586 / 0.4448 |
| `metal/bf16/softmax/strided/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__softmax__strided__strided_r129_c257.json) | 3.997 / 0.7502 | [passed](program_peer/metal__bf16__softmax__strided__strided_r129_c257.json) | 4.567 / 0.5797 |
| `metal/bf16/softmax/ragged/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__softmax__ragged__offset_r129_c257.json) | 4.186 / 0.6785 | [passed](program_peer/metal__bf16__softmax__ragged__offset_r129_c257.json) | 4.442 / 0.5645 |
| `metal/bf16/softmax/outer_axis/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__softmax__outer_axis__strided_r129_c257.json) | 4.48 / 0.5726 | [passed](program_peer/metal__bf16__softmax__outer_axis__strided_r129_c257.json) | 4.645 / 0.6856 |
| `metal/bf16/softmax/outer_axis/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__softmax__outer_axis__offset_r129_c257.json) | 4.3 / 0.8365 | [passed](program_peer/metal__bf16__softmax__outer_axis__offset_r129_c257.json) | 4.328 / 0.5925 |
| `metal/bf16/log_softmax/strided/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__log_softmax__strided__strided_r129_c257.json) | 4.23 / 0.6048 | [passed](program_peer/metal__bf16__log_softmax__strided__strided_r129_c257.json) | 4.281 / 0.9387 |
| `metal/bf16/log_softmax/ragged/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 4.26 / 0.8134 | [passed](program_peer/metal__bf16__log_softmax__ragged__offset_r129_c257.json) | 4.177 / 0.9278 |
| `metal/bf16/log_softmax/outer_axis/strided_r129_c257` | normalization | 129 × 257 | strided | correct | [passed](operator_peer/metal__bf16__log_softmax__outer_axis__strided_r129_c257.json) | 4.351 / 0.6945 | [passed](program_peer/metal__bf16__log_softmax__outer_axis__strided_r129_c257.json) | 4.368 / 0.6772 |
| `metal/bf16/log_softmax/outer_axis/offset_r129_c257` | normalization | 129 × 257 | offset | correct | [passed](operator_peer/metal__bf16__log_softmax__outer_axis__offset_r129_c257.json) | 4.412 / 0.7008 | [passed](program_peer/metal__bf16__log_softmax__outer_axis__offset_r129_c257.json) | 4.186 / 0.9646 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
