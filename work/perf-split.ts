import { getEnv } from 'std:process'
import { Session, Tensor, program } from 'affon:core'
import { add, matmul } from 'affon:ops'

const device = (getEnv('AFFON_DEVICE') ?? 'metal') as 'metal' | 'cuda' | 'cpu'
const flat = (rows: number, cols: number, base: number): ArrayBuffer => {
  const values = new Float32Array(rows * cols)
  for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) values[row * cols + col] = base + row / 8 + col / 8
  return values.buffer
}

function bench(label: string, session: Session, exe: any, inputs: Record<string, any>): void {
  for (let i = 0; i < 30; i++) { const r = exe.run(inputs); r.dispose() }
  const N = 100
  let runTotal = 0, bytesTotal = 0, arrayTotal = 0
  for (let i = 0; i < N; i++) {
    let t = performance.now()
    const r = exe.run(inputs)
    runTotal += performance.now() - t
    t = performance.now()
    const bytes = r.to_bytes()
    bytesTotal += performance.now() - t
    t = performance.now()
    const arr = (r as any).to_array()
    arrayTotal += performance.now() - t
    if (bytes.byteLength === 0 || arr.length === 0) throw Error('empty output')
    r.dispose()
  }
  console.log(label, 'run', (runTotal / N).toFixed(4), 'to_bytes', (bytesTotal / N).toFixed(4), 'to_array', (arrayTotal / N).toFixed(4))
}

{
  const session = new Session({ device })
  try {
    const x = session.fromBytes(flat(128, 768, 1), Tensor.f32([128, 768]))
    const y = session.fromBytes(flat(768, 768, 0.5), Tensor.f32([768, 768]))
    const exe = session.compile(program('m', p => matmul(p.argument('x', Tensor.f32([128, 768])), p.argument('y', Tensor.f32([768, 768])))))
    bench('matmul128x768x768', session, exe, { x, y })
    exe.dispose(); x.dispose(); y.dispose()
  } finally { session.dispose() }
}

{
  const session = new Session({ device })
  try {
    const x = session.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    const y = session.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    const exe = session.compile(program('a', p => add(p.argument('x', Tensor.f32([2, 4])), p.argument('y', Tensor.f32([2, 4])))))
    bench('add2x4', session, exe, { x, y })
    exe.dispose(); x.dispose(); y.dispose()
  } finally { session.dispose() }
}
