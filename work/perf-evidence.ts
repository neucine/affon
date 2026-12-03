import { Session, Tensor, program } from 'affon:core'
import { add, matmul } from 'affon:ops'

const flat = (rows: number, cols: number, base: number): ArrayBuffer => {
  const values = new Float32Array(rows * cols)
  for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) values[row * cols + col] = base + row / 8 + col / 8
  return values.buffer
}

for (const [label, build, inputs] of [
  ['add2x4', (p: any) => add(p.argument('x', Tensor.f32([2, 4])), p.argument('y', Tensor.f32([2, 4]))), null],
  ['matmul128x768x768', (p: any) => matmul(p.argument('x', Tensor.f32([128, 768])), p.argument('y', Tensor.f32([768, 768]))), null],
] as const) {
  const session = new Session({ device: 'metal', telemetry: { computeTiming: 'invocation', bridgeTiming: true, profilerMarkers: true, captureRecords: 65536 } })
  try {
    const x = label.startsWith('add') ? session.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]) : session.fromBytes(flat(128, 768, 1), Tensor.f32([128, 768]))
    const y = label.startsWith('add') ? session.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]) : session.fromBytes(flat(768, 768, 0.5), Tensor.f32([768, 768]))
    const exe = session.compile(program(label, build))
    for (let i = 0; i < 20; i++) { const r = exe.run({ x, y }); r.dispose() }
    session.resetEvidence()
    const N = 50
    const t = performance.now()
    for (let i = 0; i < N; i++) { const r = exe.run({ x, y }); r.dispose() }
    const elapsed = (performance.now() - t) / N
    const ev = session.runtimeEvidence(exe) as any
    console.log(label, 'wall', elapsed.toFixed(4), 'evidence', JSON.stringify(ev))
    exe.dispose(); x.dispose(); y.dispose()
  } finally { session.dispose() }
}
