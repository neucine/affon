import { load_model, load_processor } from '../src/index.ts'
import { getEnv } from 'std:process'

const directory = getEnv('AFFON_AION_DIR')
if (!directory) throw Error('Set AFFON_AION_DIR to an Aion snapshot before running this script')
const processor = load_processor(directory, {task: 'text-generation'})
const messages = [{role: 'user' as const, content: 'Hello.'}]
const ids = processor.encode_chat(messages, '2026-11-21')
const expected = [200022, 3575, 553, 355, 294, 730, 2204, 11, 261, 4410, 6439, 2359, 22203, 656, 8321, 558,
  87447, 100594, 25, 220, 1323, 20, 12, 899, 198, 6576, 3521, 25, 220, 1323, 21, 12, 994, 12, 2040,
  200020, 200021, 13225, 13, 200020, 200019]
if (JSON.stringify(ids) !== JSON.stringify(expected)) throw Error('Aion prompt tokens differ from the pinned Transformers reference')
console.log('Aion token IDs:', ids)
console.log('Aion decoded prompt:', processor.decode(ids))
const model = load_model(directory, {task: 'text-generation'})
console.log('Aion checkpoint tensors:', Object.keys(model.parameters).length)
console.log('Aion one-token Program arguments:', model.forward(1).inspect().arguments.map(value => value.name))
