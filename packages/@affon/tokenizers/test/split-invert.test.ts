import { expect, test } from 'std:test'
import { createHFTokenizerFromJSON } from '../src/index.ts'

test('inverted Removed Split keeps matched ByteLevel pieces separate', () => {
  const tokenizer = createHFTokenizerFromJSON({
    model: {type: 'BPE', vocab: {Hello: 0, '.': 1, '123': 2, Hello123: 3}, merges: ['H e', 'He l', 'Hel l', 'Hell o', '1 2', '12 3', 'Hello 123']},
    pre_tokenizer: {type: 'Sequence', pretokenizers: [
      {type: 'Split', pattern: {Regex: '[A-Za-z]+|\\d{1,3}|[^\\sA-Za-z\\d]+|\\s+'}, behavior: 'Removed', invert: true},
      {type: 'ByteLevel', add_prefix_space: false, use_regex: false},
    ]},
  })
  expect(tokenizer.encode('Hello123.')).toEqual([0, 2, 1])
})
