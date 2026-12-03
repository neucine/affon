# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `8d2750f161a04044ffdaecf0ca02a5e926608c5aa083a4668f18e49729abe672`  
Binary SHA-256: `25f8569a41d2e28385b6933630ecdc98bc83add7f100070adc27c2a28c425013`  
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
| `metal/f32/variance_all/outer_axis` | reduction | 64 × 128 | dense | correct | [passed](operator_peer/metal__f32__variance_all__outer_axis.json) | 12.33 / 0.2261 | [passed](program_peer/metal__f32__variance_all__outer_axis.json) | 12.39 / 0.2293 |
| `metal/f32/std_all/outer_axis` | reduction | 64 × 128 | dense | correct | [passed](operator_peer/metal__f32__std_all__outer_axis.json) | 12.37 / 0.2238 | [passed](program_peer/metal__f32__std_all__outer_axis.json) | 12.4 / 0.2214 |
| `metal/f32/variance_all/strided/r64_c127` | reduction | 64 × 127 | strided | correct | [passed](operator_peer/metal__f32__variance_all__strided__r64_c127.json) | 14.25 / 0.2306 | [passed](program_peer/metal__f32__variance_all__strided__r64_c127.json) | 14.37 / 0.2308 |
| `metal/f32/std_all/strided/r64_c127` | reduction | 64 × 127 | strided | correct | [passed](operator_peer/metal__f32__std_all__strided__r64_c127.json) | 14.32 / 0.2251 | [passed](program_peer/metal__f32__std_all__strided__r64_c127.json) | 14.35 / 0.2301 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
