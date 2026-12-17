# Changelog

All notable user-facing changes to Affon will be documented in this file.

The format is based on Keep a Changelog and the project follows Semantic Versioning.

## [Unreleased]

### Changed

- upgraded the Affon Cyna host and its pinned Hao and Tensor dependencies to
  Cyna 0.9.4
- upgraded the Affon Cyna host and its pinned Hao and Tensor dependencies to
  Cyna 0.9.3
- upgraded the Affon Cyna host and its pinned Hao and Tensor dependencies to
  Cyna 0.9.2, and updated environment reads for the current `std.process` API
- aligned the public and internal compute vocabulary with Tensor: use `device`
  for the public execution choice, `provider` for the implementation package,
  and `PreparedBackend` only for the internal callback contract
- renamed Session-owned storage wording and one-shot execution APIs; the old
  `resident` names are removed
- runtime evidence schema 12 reports `device`, `prepared_execution`, and
  `tensor_layout`; compiler explanation schema 4 reports `execution_provider` and
  `executable_plan_provider`

## [0.5.0] - 2026-12-08

### Changed

- upgraded the Affon Cyna host and its pinned Hao and Tensor dependencies to Cyna 0.8.0
- updated environment, JSON, and ownership calls for the Cyna 0.8.0 standard APIs

## [0.4.2] - 2026-11-15

### Added

- added an OLMoE model and checkpoint loader
- added a Chinese getting started guide

### Changed

- improved training and inference paths and public program types
- moved checks and approved macOS and Linux releases to one Buildkite pipeline
- ended Windows releases; v0.4.1 remains the last Windows build

## [0.4.1] - 2026-11-13

### Changed

- renamed the core API and updated its public declarations and documentation
- added Windows x64 release packaging and smoke coverage
- synchronized the Affon site during the local release flow
- published the PowerShell installer with release assets

### Fixed

- fixed Windows Rust linkage with the LLVM target

## [0.4.0] - 2026-11-11

### Added

- added Cyna graph integration for resident tensor operations and metadata-aware execution
- added automatic device discovery for operation end-to-end tests across available CPU, Metal, and CUDA devices

### Changed

- moved quick public CI checks to GitHub-hosted runners and kept local native release tooling
- refreshed pinned dependencies and release packaging for the current runtime

## [0.3.0] - 2026-09-05

### Added

- added a Linux CUDA backend with runtime device selection, CUDA ordinal
  selection, runtime-loaded NVRTC and cuBLAS, and device memory telemetry
- added CUDA `f32` training coverage for tensor math, autograd, Adam/AdamW,
  gradient clipping, losses, indexing, normalization, graph execution, and
  cuBLAS-backed matmul
- added CUDA regression suites and synchronized benchmark tooling, including
  CPU/GPU parity checks and decoder-LM training validation on an RTX 3090

### Changed

- made decoder-LM training device-selectable through `AFFON_TRAIN_DEVICE` and
  added neutral CPU/Metal/CUDA progress metrics
- separated compiled decoder training from eager validation so validation
  always observes the current parameters
- updated release and CI dependency pins for the CUDA-capable compute stack

### Fixed

- fixed stale validation results after compiled training updated parameters
- fixed CUDA loss, view, reduction, indexing, cast, and empty-matmul edge cases
  found by backend parity testing

## [0.2.0] - 2026-07-21

### Added

- added first-party package and app coverage to CI, including runtime e2e suites
  and TypeScript contract checks
- added public TypeScript declarations for `std:test`, `std:fs`,
  `std:process`, and `std:telemetry`
- added `affon --version` and `affon version`

### Changed

- moved the next Affon package boundary onto the Hao runtime and shared `zig-libs`
  helpers
- made `affon <file.ts|file.js>` the default script execution form while
  keeping `affon run <file.ts|file.js>` available
- moved filesystem and process usage to the underlying `std:fs` and
  `std:process` runtime modules instead of Affon-specific aliases
- refreshed runtime diagnostics docs around `std:telemetry.metrics()` and
  `scope`-based metric snapshots
- documented schema-backed runtime configuration environment variables
- enriched public docs indexes and install guidance
- updated dataset and LM tests to match the current tokenizer package and graph
  plan metadata surfaces

## [0.1.0] - 2026-05-20

### Added

- initial public release of the Affon runtime
- built-in TypeScript runtime modules for compute tensors, neural networks,
  datasets, checkpoints, process/fs interop, and testing
- eager autograd tensor execution and experimental graph capture
- CPU execution plus partial Metal acceleration for supported paths
- notebook-oriented workflows, examples, rich repr output, and SVG plotting
- public runtime docs under `docs/` and declaration docs under `types/`

### Notes

- `0.1.0` is the first public release and the supported surface is intentionally narrower than Node, NumPy, or PyTorch.
- Prefer the docs for the exact current behavior and limitations of module loading, FFI, Metal coverage, and graph capture.
