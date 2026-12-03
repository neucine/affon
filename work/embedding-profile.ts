import { Session, Tensor, program } from 'affon:core'
import { embedding } from 'affon:ops'

const source = program('embedding_profile', p => embedding(
  p.argument('table', Tensor.f32([256, 64])),
  p.argument('indices', Tensor.i64([128])),
))
const session = new Session({ device: 'cpu' })
const executable = session.compile(source)
const state = session.initialize(source)
const table = session.tensor(
  Array.from({ length: 256 }, (_, row) =>
    Array.from({ length: 64 }, (_, column) => ((row * 17 + column * 13) % 101) / 101)),
  { dtype: 'f32' },
)
const indices = session.tensor(
  Array.from({ length: 128 }, (_, index) => (index * 7) % 256),
  { dtype: 'i64' },
)
for (let repeat = 0; repeat < 10_000; repeat++) {
  const output = executable.run({ table, indices }, state)
  const tensors = Array.isArray(output) ? output : [output]
  for (const tensor of tensors) tensor.dispose()
}
table.dispose()
indices.dispose()
state.dispose()
executable.dispose()
session.dispose()
