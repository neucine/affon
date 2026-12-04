import { testDevices } from '../../devices.ts'
import { describe, expect, test } from 'std:test'
import { Session, Tensor, program } from 'affon:core'
import { add, div, eq, gt, lt, mul, slice, sub } from 'affon:ops'

function expectOneMetalKernel(
  session: Session,
  executable: object,
  operations: readonly string[],
): void {
  const evidence = session.runtimeEvidence(executable as any) as any
  expect(evidence.kernel_count_evidence).toBe('exact')
  for (const operation of operations) {
    const entries = evidence.entries.filter((entry: any) => entry.operation === operation)
    expect(entries.length).toBe(1)
    expect(entries[0].materialized_view_count).toBe(0)
    expect(entries[0].kernel_count).toBe(1)
  }
}

for (const device of testDevices(['cpu', 'metal', 'cuda'] as const)) describe(`${device} f32 view binary inputs`, () => {
  test('uses both view offsets and strides in all seven operations', () => {
    const session = new Session({ device, telemetry: { captureRecords: 64 } })
    const x = session.tensor([[0, 1, 2, 3, 0, 0], [0, 4, 5, 6, 0, 0]])
    const y = session.tensor([[0, 10, 20, 30, 0, 0], [0, 40, 50, 60, 0, 0]])
    const source = program('view_binary_f32_contract', p => {
      const a = slice(p.argument('x', Tensor.f32([2, 6])), [{ start: 0, stop: 2 }, { start: 1, stop: 4 }])
      const b = slice(p.argument('y', Tensor.f32([2, 6])), [{ start: 0, stop: 2 }, { start: 1, stop: 4 }])
      return [add(a, b), sub(b, a), mul(a, b), div(b, a), eq(a, b), lt(a, b), gt(b, a)]
    })
    const executable = session.compile(source)
    session.resetEvidence()
    const outputs = executable.run({ x, y })
    expect(outputs.map(output => output.to_array())).toEqual([
      [[11, 22, 33], [44, 55, 66]],
      [[9, 18, 27], [36, 45, 54]],
      [[10, 40, 90], [160, 250, 360]],
      [[10, 10, 10], [10, 10, 10]],
      [[0, 0, 0], [0, 0, 0]],
      [[1, 1, 1], [1, 1, 1]],
      [[1, 1, 1], [1, 1, 1]],
    ])
    if (device === 'metal') {
      expectOneMetalKernel(session, executable, ['add', 'sub', 'mul', 'div', 'eq', 'lt', 'gt'])
    }
    outputs.forEach(output => output.dispose())
    executable.dispose(); x.dispose(); y.dispose(); session.dispose()
  })

  test('uses dense view offsets without materialization', () => {
    const session = new Session({ device, telemetry: { captureRecords: 64 } })
    const x = session.tensor([[0, 0, 0], [20, 56, 24], [80, 14, -24], [0, 0, 0]])
    const y = session.tensor([[0, 0, 0], [2, 7, 4], [2, 7, 4], [0, 0, 0]])
    const source = program('view_binary_dense_offset_f32_contract', p => {
      const a = slice(p.argument('x', Tensor.f32([4, 3])), [{ start: 1, stop: 3 }, { start: 0, stop: 3 }])
      const b = slice(p.argument('y', Tensor.f32([4, 3])), [{ start: 1, stop: 3 }, { start: 0, stop: 3 }])
      return [add(a, b), sub(a, b), mul(a, b), div(a, b)]
    })
    const executable = session.compile(source)
    session.resetEvidence()
    const outputs = executable.run({ x, y })
    expect(outputs.map(output => output.to_array())).toEqual([
      [[22, 63, 28], [82, 21, -20]],
      [[18, 49, 20], [78, 7, -28]],
      [[40, 392, 96], [160, 98, -96]],
      [[10, 8, 6], [40, 2, -6]],
    ])
    if (device === 'metal') {
      expectOneMetalKernel(session, executable, ['add', 'sub', 'mul', 'div'])
    }
    outputs.forEach(output => output.dispose())
    executable.dispose(); x.dispose(); y.dispose(); session.dispose()
  })
})

for (const device of testDevices(['metal'] as const)) describe(`${device} BF16 view binary inputs`, () => {
  test('uses offsets and strides for arithmetic and comparison', () => {
    const session = new Session({ device, telemetry: { captureRecords: 64 } })
    const x = session.tensor([[0, 1, 2, 3, 0, 0], [0, 4, 5, 6, 0, 0]], { dtype: 'bf16' })
    const y = session.tensor([[0, 10, 20, 30, 0, 0], [0, 40, 50, 60, 0, 0]], { dtype: 'bf16' })
    const source = program('view_binary_bf16_contract', p => {
      const a = slice(p.argument('x', Tensor.bf16([2, 6])), [{ start: 0, stop: 2 }, { start: 1, stop: 4 }])
      const b = slice(p.argument('y', Tensor.bf16([2, 6])), [{ start: 0, stop: 2 }, { start: 1, stop: 4 }])
      return [add(a, b), sub(b, a), mul(a, b), div(b, a), eq(a, b), lt(a, b), gt(b, a)]
    })
    const executable = session.compile(source)
    session.resetEvidence()
    const outputs = executable.run({ x, y })
    expect(outputs.map(output => output.to_array())).toEqual([
      [[11, 22, 33], [44, 55, 66]],
      [[9, 18, 27], [36, 45, 54]],
      [[10, 40, 90], [160, 250, 360]],
      [[10, 10, 10], [10, 10, 10]],
      [[0, 0, 0], [0, 0, 0]],
      [[1, 1, 1], [1, 1, 1]],
      [[1, 1, 1], [1, 1, 1]],
    ])
    expectOneMetalKernel(session, executable, ['add', 'sub', 'mul', 'div', 'eq', 'lt', 'gt'])
    outputs.forEach(output => output.dispose())
    executable.dispose(); x.dispose(); y.dispose(); session.dispose()
  })
})

for (const device of testDevices(['metal'] as const)) describe(`${device} u32 view comparisons`, () => {
  test('compares unsigned values through offsets and strides', () => {
    const session = new Session({ device, telemetry: { captureRecords: 32 } })
    const x = session.tensor([[0, 0xffffffff, 2, 100, 0, 0], [0, 4, 5, 6, 0, 0]], { dtype: 'u32' })
    const y = session.tensor([[0, 1, 3, 99, 0, 0], [0, 4, 4, 7, 0, 0]], { dtype: 'u32' })
    const source = program('view_comparison_u32_contract', p => {
      const a = slice(p.argument('x', Tensor.u32([2, 6])), [{ start: 0, stop: 2 }, { start: 1, stop: 4 }])
      const b = slice(p.argument('y', Tensor.u32([2, 6])), [{ start: 0, stop: 2 }, { start: 1, stop: 4 }])
      return [eq(a, b), lt(a, b), gt(a, b)]
    })
    const executable = session.compile(source)
    session.resetEvidence()
    const outputs = executable.run({ x, y })
    expect(outputs.map(output => output.to_array())).toEqual([
      [[0, 0, 0], [1, 0, 0]],
      [[0, 1, 0], [0, 0, 1]],
      [[1, 0, 1], [0, 1, 0]],
    ])
    expectOneMetalKernel(session, executable, ['eq', 'lt', 'gt'])
    outputs.forEach(output => output.dispose())
    executable.dispose(); x.dispose(); y.dispose(); session.dispose()
  })
})

for (const device of testDevices(['metal'] as const)) describe(`${device} i64 view binary inputs`, () => {
  test('uses offsets and strides for arithmetic division and comparison', () => {
    const session = new Session({ device, telemetry: { captureRecords: 64 } })
    const x = session.tensor([[0, 20, 49, 24, 0, 0], [0, 80, -14, -24, 0, 0]], { dtype: 'i64' })
    const y = session.tensor([[1, 2, -7, 4, 5, 6], [1, 2, -7, 4, 5, 6]], { dtype: 'i64' })
    const source = program('view_binary_i64_contract', p => {
      const a = slice(p.argument('x', Tensor.i64([2, 6])), [{ start: 0, stop: 2 }, { start: 1, stop: 4 }])
      const b = slice(p.argument('y', Tensor.i64([2, 6])), [{ start: 0, stop: 1 }, { start: 1, stop: 4 }])
      return [add(a, b), sub(a, b), mul(a, b), div(a, b), eq(a, b), lt(a, b), gt(a, b)]
    })
    const executable = session.compile(source)
    session.resetEvidence()
    const outputs = executable.run({ x, y })
    expect(outputs.map(output => output.to_array())).toEqual([
      [[22, 42, 28], [82, -21, -20]],
      [[18, 56, 20], [78, -7, -28]],
      [[40, -343, 96], [160, 98, -96]],
      [[10, -7, 6], [40, 2, -6]],
      [[0, 0, 0], [0, 0, 0]],
      [[0, 0, 0], [0, 1, 1]],
      [[1, 1, 1], [1, 0, 0]],
    ])
    expectOneMetalKernel(session, executable, ['add', 'sub', 'mul', 'div', 'eq', 'lt', 'gt'])
    outputs.forEach(output => output.dispose())
    executable.dispose(); x.dispose(); y.dispose(); session.dispose()
  })
})
