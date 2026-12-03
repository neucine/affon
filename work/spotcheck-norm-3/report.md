# Parity batch report

Target: `Mac16,1/26.6.2/arm64`  
Catalog SHA-256: `51e361015ed99ad3fda2b743656a7a61c28960e8ba90ca22e094d2433cd17d02`  
Binary SHA-256: `72b5d5584dfec6dff13505f4658482411a9a0cfc1adb5b1e64a7d96e5f21e224`  
Timing: 10 iterations × 5 samples × 3 rounds

## Checks

- Cases run: 3
- Numerical check passed: 3
- Operator check and timing passed: 3
- Program check and timing passed: 3
- Numerical failures: 0
- Operator failures: 0
- Program failures: 0
- Operator checks pending: 0
- Program checks pending: 0

## Cases

| Case | Family | Shape | Layout | Numerical | Operator | Affon / PyTorch ms | Program | Affon / PyTorch ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `metal/f32/layer_norm/long_row` | normalization | 128 × 512 | dense | correct | [passed](operator_peer/metal__f32__layer_norm__long_row.json) | 4.403 / 0.9729 | [passed](program_peer/metal__f32__layer_norm__long_row.json) | 4.473 / 0.9189 |
| `metal/bf16/log_softmax/long_row` | normalization | 128 × 512 | dense | correct | [passed](operator_peer/metal__bf16__log_softmax__long_row.json) | 6.651 / 0.9454 | [passed](program_peer/metal__bf16__log_softmax__long_row.json) | 7.038 / 1.144 |
| `metal/f32/rms_norm/long_row` | normalization | 128 × 512 | dense | correct | [passed](operator_peer/metal__f32__rms_norm__long_row.json) | 4.628 / 1.178 | [passed](program_peer/metal__f32__rms_norm__long_row.json) | 4.638 / 1.017 |

Numerical results are in [capability.json](capability.json).
Timing changes are diagnostic. The saved files contain the raw checks, including failures.
