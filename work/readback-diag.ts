import { Session, Tensor } from 'affon:core'

for (const [device, shape] of [['metal', [64, 128]], ['metal', [128, 768]], ['cpu', [64, 128]]] as const) {
  const session = new Session({ device })
  try {
    const count = shape[0] * shape[1]
    const values = new Float32Array(count)
    for (let index = 0; index < count; index++) values[index] = index / 100
    const x = session.fromBytes(values.buffer, Tensor.f32(shape as any))
    for (let index = 0; index < 20; index++) x.to_array()
    const start = performance.now()
    for (let index = 0; index < 50; index++) x.to_array()
    console.log(device, shape.join('x'), 'to_array_ms', ((performance.now() - start) / 50).toFixed(4))
    x.dispose()
  } finally { session.dispose() }
}
