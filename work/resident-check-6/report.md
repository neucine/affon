# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `8d2750f161a04044ffdaecf0ca02a5e926608c5aa083a4668f18e49729abe672`  
Binary SHA-256: `f682aea6c15ac158d5ecc8a29b69067c8275e103dc4fceb265a0d1929bc30b4e`  
Timing: 10 iterations × 5 samples × 3 rounds

## Checks

- Cases run: 4
- Numerical check passed: 4
- Operator check and timing passed: 4
- Program check and timing passed: 4
- Numerical failures: 0
- Operator failures: 0
- Program failures: 0
- Operator checks pending: 0
- Program checks pending: 0

## Cases

| Case | Family | Shape | Layout | Numerical | Operator | Affon / PyTorch ms | Program | Affon / PyTorch ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `metal/f32/variance_all/outer_axis` | reduction | 64 × 128 | dense | correct | [passed](operator_peer/metal__f32__variance_all__outer_axis.json) | 0.2981 / 0.213 | [passed](program_peer/metal__f32__variance_all__outer_axis.json) | 0.299 / 0.2142 |
| `metal/f32/std_all/outer_axis` | reduction | 64 × 128 | dense | correct | [passed](operator_peer/metal__f32__std_all__outer_axis.json) | 0.2964 / 0.2046 | [passed](program_peer/metal__f32__std_all__outer_axis.json) | 0.293 / 0.2122 |
| `metal/f32/variance_all/strided/r64_c127` | reduction | 64 × 127 | strided | correct | [passed](operator_peer/metal__f32__variance_all__strided__r64_c127.json) | 0.3841 / 0.2199 | [passed](program_peer/metal__f32__variance_all__strided__r64_c127.json) | 0.3278 / 0.2207 |
| `metal/f32/std_all/strided/r64_c127` | reduction | 64 × 127 | strided | correct | [passed](operator_peer/metal__f32__std_all__strided__r64_c127.json) | 0.3275 / 0.2163 | [passed](program_peer/metal__f32__std_all__strided__r64_c127.json) | 0.3245 / 0.2197 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
