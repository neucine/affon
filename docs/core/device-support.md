# Device Support

Affon keeps one public compute contract across CPU, Metal, and CUDA:

```text
Program -> Session.compile -> Executable.run -> Tensor
```

Choose the device when creating a `Session`:

```ts
import { Session } from 'affon:core'

const cpu = new Session({ device: 'cpu' })
const metal = new Session({ device: 'metal' })
const cuda = new Session({ device: 'cuda' })
```

`Tensor.from(...)` and the other top-level value constructors use the runtime's
default Session. Prefer an explicit Session when device choice, ownership, or
resource lifetime matters.

## Portable contract

The canonical operation vocabulary is exported by `affon:ops`. It includes:

- arithmetic, comparisons, selection, and common activations
- floating-point sine and cosine (`sin`, `cos`), with native F32/BF16 Metal kernels
- reductions and softmax
- dot products and matrix multiplication
- affine packed-weight `quantized_matmul` on CPU and Metal; see [Quantized Inference](./quantized-inference.md) for its dtype/layout contract and current limits
- reshape, transpose, slicing, casting, concatenation, and stacking
- embedding, index selection, gather, and one-hot encoding
- layer normalization and the documented loss functions

The same functions accept formal tensors while a Program is authored and
evaluated tensors for immediate calculations. Shape, dtype, and axis validation
is shared across both uses.

CPU is the reference device implementation and the broadest compatibility
target. Metal and
CUDA accelerate supported combinations of `f32` and `bf16` model computation.
Storage support for a dtype does not imply that every operation implements that
dtype on every accelerator.
Native BF16 execution also does not imply a fast matrix or reduction kernel.
The sibling Compute repository's `docs/bf16-backend-audit.md` records current
CUDA and Metal performance limitations.

## Compatibility rules

- Supported public dtypes are `bf16`, `f32`, `f64`, `u32`, and `i64`.
- `bf16` uses two-byte storage and round-to-nearest-even conversion. `u32`
  values are integers from `0` through `4294967295`; elementwise integer
  arithmetic and matrix multiplication wrap at 32 bits.
- On Metal, `bf16`/`u32` arithmetic, comparisons, selection, indexing reads,
  top-k, scatter-add, unary operations, reductions, matrix multiplication,
  and dot products use native kernels. `bf16` softmax, normalization, and
  cross entropy also use native kernels. Casts involving `bf16` or `u32`
  and `f32`, `f64`, or `i64` are native. CUDA also has native kernels for
  `bf16`/`u32` arithmetic, unary operations, comparisons, selection, casts,
  matrix products, reductions, indexing reads, top-k, scatter-add, and
  structural copies. `bf16` softmax, normalization, and cross entropy are
  native on CUDA. GPU checks report zero divisors, out-of-range unsigned
  casts, and invalid indices. Unsupported accelerator combinations fail
  explicitly instead of running on the CPU.
- Elementwise broadcasting is right-aligned: dimensions must be equal or one
  side must be `1`.
- Values used as indices are `i64` and are bounds-checked.
- Operations reject tensors owned by different Sessions or devices.
- Host reads such as `item()` and `to_array()` synchronize accelerator work.
- Unsupported device, dtype, or shape combinations fail explicitly; Affon does
  not silently move a Program to another device.

Treat `not_implemented` or `unsupported_lowering` as a scoped device gap, not
as evidence that the operation is absent from the public API. Run the same
Program in a CPU Session when you need a compatibility baseline.

## CUDA requirements

Affon packages CUDA with its Linux and Windows distributions. CUDA execution is
currently verified on Linux with a working NVIDIA driver, NVRTC, and cuBLAS.
`AFFON_CUDA_DEVICE` selects the process CUDA ordinal before startup.
Use `cuda:N` in a Session device when the runtime and installation support that
ordinal. Simultaneous multi-device execution is not a documented contract.

## Verifying a workload

Device support is best established for the exact Program, dtype, and shape you
intend to run:

1. Compile and run the Program on CPU as the reference.
2. Run it on the selected device with the same inputs.
3. Compare evaluated outputs using tolerances appropriate to the computation.
4. Exercise the training Program separately if you use `gradient(...)` or
   `optimize(...)`; forward support alone does not establish gradient coverage.

First-party package and app tests provide evidence for the configurations they
name. They should not be read as a blanket promise for every model or exported
graph.

## Measured coverage

[Full-catalog parity evidence](./parity-evidence.md) records sweeps against
PyTorch for every Metal case in the master capability catalog and every case in
the reviewed CUDA mirror. It lists numerical coverage, terminal unsupported
cases, parity and timing results for the operator and Program checks, and the
slowest cells on each target.
