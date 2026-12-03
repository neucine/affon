import fs from 'std:fs'
import { createHFTokenizerFromFile } from '../../../tokenizers/src/index.ts'

export interface AionMessage { role: 'system' | 'user' | 'assistant'; content: string }

const controlTokens = ['<|system|>', '<|user|>', '<|assistant|>', '<|end|>', '<|endofprompt|>', '<|tool|>', '<|/tool|>', '<|tool_call|>', '<|/tool_call|>', '<|tool_response|>']

/** Format plain text messages using the pinned Aion Instruct chat template. */
export function format_aion_chat(messages: readonly AionMessage[], currentDate: string, addGenerationPrompt = true) {
  if (!messages.length || !/^\d{4}-\d{2}-\d{2}$/.test(currentDate)
    || messages.some((message, index) => !['system', 'user', 'assistant'].includes(message.role)
      || (message.role === 'system' && index !== 0)
      || typeof message.content !== 'string' || controlTokens.some(token => message.content.includes(token))))
    throw Error('Invalid Aion chat messages or date')
  let text = '<|system|>You are Aion Instruct, a large language model trained by Microsoft.'
    + `\nKnowledge cutoff: 2025-12\nCurrent date: ${currentDate}`
  let index = 0
  if (messages[0].role === 'system') {
    text += `\n\n${messages[0].content}`
    index++
  }
  text += '<|end|>'
  for (; index < messages.length; index++) text += `<|${messages[index].role}|>${messages[index].content}<|end|>`
  return text + (addGenerationPrompt ? '<|assistant|>' : '')
}

export function load_aion_processor(directory: string) {
  const config = JSON.parse(fs.readFileSync(`${directory}/tokenizer_config.json`))
  if (config.bos_token !== '<|endoftext|>' || config.eos_token !== '<|end|>' || config.pad_token !== '<|endoftext|>')
    throw Error('Unsupported Aion tokenizer configuration')
  const tokenizer = createHFTokenizerFromFile(`${directory}/tokenizer.json`, {
    specialTokens: {bos: '<|endoftext|>', eos: '<|end|>', pad: '<|endoftext|>', unk: '<|endoftext|>'},
  })
  return {...tokenizer, encode_chat: (messages: readonly AionMessage[], currentDate = new Date().toISOString().slice(0, 10)) =>
    tokenizer.encode(format_aion_chat(messages, currentDate))}
}
