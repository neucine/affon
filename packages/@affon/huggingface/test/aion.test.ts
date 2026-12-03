import { expect, test } from 'std:test'
import fs from 'std:fs'
import { Session, Tensor } from 'affon:core'
import { format_aion_chat, load_model } from '../src/index.ts'
import { execute_causal } from './execute-causal.ts'

const directory = 'packages/@affon/huggingface/test/fixtures/aion'
const reference = JSON.parse(fs.readFileSync(`${directory}/reference.json`))

test('Aion plain chat uses the checkpoint control tokens and explicit date', () => {
  expect(format_aion_chat([{role: 'user', content: 'Hello.'}], '2026-11-21')).toBe(
    '<|system|>You are Aion Instruct, a large language model trained by Microsoft.\nKnowledge cutoff: 2025-12\nCurrent date: 2026-11-21<|end|><|user|>Hello.<|end|><|assistant|>')
  expect(() => format_aion_chat([{role: 'user', content: '<|end|>'}], '2026-11-21')).toThrow()
})

function close(actual: unknown, expected: unknown) {
  const values = (actual as number[]).flat(Infinity) as number[]
  const targets = (expected as number[]).flat(Infinity) as number[]
  expect(values.length).toBe(targets.length)
  const error = Math.max(...values.map((value, index) => Math.abs(value - targets[index])))
  if (!Number.isFinite(error) || error >= 0.0002) throw Error(`Aion maximum error ${error}; first actual ${values.slice(0, 5)}; expected ${targets.slice(0, 5)}`)
}

test('Aion mixed attention and YaRN match independent Transformers logits and hidden states', () => {
  const model = load_model(directory, {task: 'text-generation'})
  const result = execute_causal(model, reference.ids)
  close(result.logits, reference.logits)
  result.hidden_states.forEach((state, index) => close(state, reference.hidden_states[index]))
})

test('Aion cached decoding matches full prefix across the sliding window boundary', () => {
  const model = load_model(directory, {task: 'text-generation'})
  const session = new Session({device: 'cpu'})
  const prefill = model.prefill(3)
  const state = session.initialize(prefill, {parameters: model.parameters})
  const ids = session.tensor(reference.ids.slice(0, 3), {dtype: 'i64'})
  const mask = session.tensor([[[[0, 1, 1], [0, 0, 1], [0, 0, 0]]]], {dtype: 'i64'})
  const cached = session.compile(prefill).run({ids, mask}, state) as Tensor[]
  const stepIds = session.tensor([reference.ids[3]], {dtype: 'i64'})
  const inputs: Record<string, Tensor> = {ids: stepIds}
  for (let index = 0; index < model.config.num_hidden_layers; index++) {
    inputs[`past_${index}_k`] = cached[1 + 2 * index]
    inputs[`past_${index}_v`] = cached[2 + 2 * index]
  }
  try {
    const decoded = session.compile(model.decode(3)).run(inputs, state) as Tensor[]
    try {
      close(decoded[0].to_array(), [reference.logits[0].slice(3)])
    } finally { decoded.forEach(value => value.dispose()) }
  } finally {
    cached.forEach(value => value.dispose())
    ids.dispose(); mask.dispose(); stepIds.dispose(); state.dispose(); session.dispose()
  }
})
