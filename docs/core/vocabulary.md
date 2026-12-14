# Compute Vocabulary

Affon uses the same names in public documentation and in the Tensor package.
This page defines the words that appear across Programs, Sessions,
Executables, devices, storage, and runtime evidence.

## The execution model

```text
Program -> Executable -> PreparedExecution -> device invocation
```

### Program

An immutable description of a computation. A Program declares its inputs,
parameters, model state, constants, operations, and outputs. It has no device
resources and no device-specific execution order.

### ProgramInstruction

One operation inside a Program. Use `ProgramInstruction`, not `node`, `task`,
or `kernel`, for work that the user authored.

### ProgramValue

A numbered value inside a Program. After compilation, the corresponding value
is an `ExecutionValue`. A runtime tensor is a `Tensor`.

### formal tensor

The public Affon name for a `ProgramValue` used while authoring a Program.
Operations on a formal tensor add instructions to that Program.

### evaluated tensor

The public Affon name for a `SessionTensor`. It contains computed data and
executes operations immediately.

### Executable

A compiled Program bound to one Session. An Executable contains the selected
`ExecutionGraph`, execution steps, storage assignments, input guards, and
output bindings.

### ExecutionStep

One work unit in an Executable. Use `BackendKernel` for the device launch that
implements a step.

### compile

Turn a Program into an Executable. Compilation does not acquire device
resources.

### prepare

Acquire device resources for an Executable. A Session retains prepared
execution state so repeated runs do not prepare or compile again.

### PreparedExecution

An Executable plus its acquired device handles, buffers, mappings, and scratch.
It is an internal Tensor concept and normally appears in Affon docs only when
explaining runtime behavior.

### invoke

Run one prepared execution on its device implementation.

### run

Bind inputs to an Executable, invoke it, and return Tensors. A Session run
reuses Session-owned tensors and cached prepared execution. A one-shot run
uploads host tensors and reads outputs back before returning.

## Devices and implementations

### Device

The public execution choice: `cpu`, `metal`, `cuda`, or `cuda:N`.

### Target

The internal device-and-ordinal record used to resolve a provider. Use
`build profile` for a Cyna build selection and `loss target` for the expected
value in a loss.

### Provider

The package that supplies device facts, physical offers, and execution
callbacks for a target. CPU, Metal, and CUDA are providers.

### PreparedBackend

The internal callback contract implemented by a provider. Public docs should
say `device` or `provider` unless the contract itself is meant.

## Tensors and storage

### Tensor

A runtime tensor value. A Tensor may own host storage or refer to storage
owned by a Session.

### SessionTensor

The entity stored by a Session: a specification, a `TensorLayout`, and a
reference to backing storage. Public Affon docs call this an evaluated tensor.
Prefer this term over the old bare `resident tensor`.

### TensorLayout

The dimensions, strides, byte offset, and backing byte size that map logical
positions into shared `BackingStorage`. A layout is not a Tensor. Transpose,
slice, squeeze, and unsqueeze commonly produce a SessionTensor with a strided
layout.

### TensorId

A Session-owned, generational identity for a `SessionTensor`. It encodes the
owner, slot, and generation and does not dereference on its own. The C ABI
passes it as an opaque `TensorHandle`.

### contiguous

The tensor's strides match the standard row-major layout for its shape.

### dense input

A contiguous input with zero byte offset.

### materialize

Create an owned concrete buffer instead of a strided tensor layout over shared
storage.

### readback

Copy device data back to host memory. Readback is not the same as
materialization: materialization may happen on the device.

## Sessions and caches

### Session

The owner of evaluated tensors, prepared execution state, and device resources
for one target. A Session is the right choice for repeated work.

### one-shot run

Execution without a Session. Use `run_one_shot` to run and
`compile_for_execution` to compile for that path. A one-shot run uploads host
tensors and reads outputs back before returning.

### ExecutableCache

Executables retained for repeated compilation requests.

### PreparedExecutionCache

Prepared execution state retained by a Session for repeated runs.

### AllocatorCache

Memory retained by an allocator or pool for reuse.

## Evidence

### CompilerExplanation

What the compiler selected and why, including predicted costs. It does not
measure runtime.

### RuntimeEvidence

What was observed during a run, including timings and implementation
identities.

### ParityResult

A numerical or timing comparison with another implementation.

### resident memory

The operating-system meaning: process memory currently in RAM. Write
`process resident memory (RSS)` when this meaning could be confused with
Tensor storage.

## Naming rules

- Use one name for one concept in public docs, internal types, evidence, and
  APIs.
- Keep `Target` for a device and ordinal.
- Use `device`, `provider`, and `PreparedBackend` for the three distinct
  implementation concepts.
- Use `SessionTensor` for the stored entity, and `evaluated tensor` in public
  prose. Do not say bare `resident tensor`.
- Use `ExecutionStep`, not `Task` or `node`, in user-facing text.
- Use `ProgramValue` and `ExecutionValue` instead of bare `value`.
- Use `TensorLayout` instead of `layout view`, `physical view`, or `resident
  view`.
- Do not add a synonym when an existing canonical term already names the
  concept.
