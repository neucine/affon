import { Session, Tensor, program } from 'affon:core'
import { sin } from 'affon:ops'
import telemetry from 'std:telemetry'

const source = program('cyna_timing_debug', p => sin(
  p.argument('value', Tensor.f32([2])),
))

for (const computeTiming of ['invocation', 'kernel'] as const) {
  const session = new Session({
    device: 'cpu',
    telemetry: { computeTiming, captureRecords: 64 },
  })
  const executable = session.compile(source)
  const value = session.tensor([0, 1])
  const before = telemetry.metrics()
  const result = executable.run({ value })
  const after = telemetry.metrics()
  console.log(computeTiming, {
    before: before.filter(metric => metric.scope === 'compute.backend'),
    after: after.filter(metric => metric.scope === 'compute.backend'),
    evidence: session.runtimeEvidence(executable),
  })
  result.dispose()
  value.dispose()
  executable.dispose()
  session.dispose()
}
