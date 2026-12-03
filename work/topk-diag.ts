import { Session, Tensor, program } from 'affon:core'
import { topk } from 'affon:ops'

const shape = [128, 257]
const values = new Float32Array(shape[0] * shape[1])
for (let index = 0; index < values.length; index++) values[index] = (index * 37) % 101

const session = new Session({ device: 'cuda', telemetry: { computeTiming: 'invocation', bridgeTiming: true, profilerMarkers: true, captureRecords: 65536 } })
try {
  const x = session.fromBytes(values.buffer, Tensor.f32(shape))
  const source = program('topk_diag', p => topk(p.argument('x', Tensor.f32(shape)), 1, 0, false))
  const exe = session.compile(source, { explanationLevel: 'detailed', denseInputs: false })
  const explanation = exe.explain() as any
  console.log('explain', JSON.stringify(explanation).slice(0, 4000))
  for (let index = 0; index < 20; index++) { const r = exe.run({ x }); r[0].dispose(); r[1].dispose() }
  session.resetEvidence()
  const start = performance.now()
  for (let index = 0; index < 50; index++) { const r = exe.run({ x }); r[0].dispose(); r[1].dispose() }
  console.log('wall', ((performance.now() - start) / 50).toFixed(4))
  console.log('evidence', JSON.stringify((session.runtimeEvidence(exe) as any).entries))
  exe.dispose(); x.dispose()
} finally { session.dispose() }
