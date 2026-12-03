import { Session, Tensor, program } from 'affon:core'
import { std, variance } from 'affon:ops'

const shape = [64, 128]
const values = new Float32Array(64 * 128)
for (let index = 0; index < values.length; index++) values[index] = index / 100

for (const [label, build] of [
  ['std_all', (p: any) => std(p.argument('x', Tensor.f32(shape)))],
  ['variance_all', (p: any) => variance(p.argument('x', Tensor.f32(shape)))],
] as const) {
  const session = new Session({ device: 'metal', telemetry: { computeTiming: 'invocation', bridgeTiming: true, profilerMarkers: true, captureRecords: 65536 } })
  try {
    const x = session.fromBytes(values.buffer.slice(0), Tensor.f32(shape))
    const exe = session.compile(program(label, build))
    for (let index = 0; index < 20; index++) { const result = exe.run({ x }); result.dispose() }
    session.resetEvidence()
    const count = 50
    const start = performance.now()
    for (let index = 0; index < count; index++) { const result = exe.run({ x }); result.dispose() }
    const elapsed = (performance.now() - start) / count
    const evidence = session.runtimeEvidence(exe) as any
    console.log(label, 'wall', elapsed.toFixed(4), 'entries',
      JSON.stringify(evidence.entries.map((entry: any) => ({
        operation: entry.operation,
        implementation: entry.physical_implementation,
        total_ns: entry.total_ns,
        count: entry.invocation_count }))))
    exe.dispose(); x.dispose()
  } finally { session.dispose() }
}
