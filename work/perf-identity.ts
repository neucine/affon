import { getEnv } from 'std:process'
import { Session, Tensor, program } from 'affon:core'
import { squeeze } from 'affon:ops'

const device = (getEnv('AFFON_DEVICE') ?? 'metal') as 'metal' | 'cpu'
const session = new Session({ device })
try {
  const x = session.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
  const id = program('identity', p => squeeze(p.argument('x', Tensor.f32([1, 2, 4])), 0))
  const x3 = session.tensor([[[1, 2, 3, 4], [5, 6, 7, 8]]])
  const exe = session.compile(id)
  for (let i = 0; i < 30; i++) { const r = exe.run({ x: x3 }); r.dispose() }
  let total = 0
  for (let i = 0; i < 200; i++) { const t = performance.now(); const r = exe.run({ x: x3 }); total += performance.now() - t; r.dispose() }
  console.log(device, 'identity run', (total / 200).toFixed(4))
  exe.dispose(); x.dispose(); x3.dispose()
} finally { session.dispose() }
