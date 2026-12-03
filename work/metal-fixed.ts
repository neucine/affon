import { Session, Tensor, program } from 'affon:core'
import { add, neg, transpose } from 'affon:ops'

const session = new Session({ device: 'metal' })
try {
  for (const [label, shape] of [['tiny', [2, 4]], ['mid', [64, 128]], ['big', [128, 512]]] as const) {
    const count = shape[0] * shape[1]
    const input = new Float32Array(count)
    for (let i = 0; i < count; i++) input[i] = 1 + i / 512
    const spec = Tensor.f32(shape as any)
    const x = session.fromBytes(input.buffer, spec)
    const y = session.fromBytes(input.buffer, spec)
    const make = (name: string, build: (a: any, b: any) => any) => session.compile(program(name, p => build(p.argument('x', spec), p.argument('y', spec))), { explanationLevel: 'detailed', denseInputs: true })
    for (const [kind, executable] of [['add', make('f_add', (a, b) => add(a, b))], ['neg', make('f_neg', (a, b) => neg(b))], ['transpose', make('f_tr', (a, b) => transpose(b, [1, 0]))]] as const) {
      for (let i = 0; i < 50; i++) { const r = executable.run({ x, y }); r.dispose() }
      let total = 0
      const rounds = 100
      for (let i = 0; i < rounds; i++) { const start = performance.now(); const r = executable.run({ x, y }); total += performance.now() - start; r.dispose() }
      console.log(label, kind, 'run_ms', (total / rounds).toFixed(4))
    }
  }
} finally { session.dispose() }
