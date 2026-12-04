import { add, cat, contiguous, div, embedding, index_select, masked_fill, matmul, mean, mul, neg, reshape, silu, slice, softmax, sqrt, transpose } from 'affon:ops'
import { Tensor, program, type FormalTensor, type ProgramBuilder } from 'affon:core'
import { f32_parameter, parameter_checks, positive_dimensions } from '../shared/parameters.ts'
import type { ModelTensor } from '../shared/parameters.ts'

export interface LlamaConfig {
  width: number; innerWidth: number; heads: number; kvHeads: number; layers: number
  contextLength: number; vocabSize: number; epsilon: number; ropeTheta: number; eosTokenId?: number
  headWidth?: number; layerTypes?: ('full_attention' | 'sliding_attention')[]; slidingWindow?: number
  rope?: { default: { theta: number }; yarn: { theta: number; factor: number; originalLength: number; betaFast: number; betaSlow: number } }
}
export interface LlamaWeights {
  tokenEmbedding: ModelTensor; finalNorm: ModelTensor
  blocks: { attentionNorm: ModelTensor; feedForwardNorm: ModelTensor; query: ModelTensor; key: ModelTensor; value: ModelTensor; attentionOutput: ModelTensor; gate: ModelTensor; up: ModelTensor; down: ModelTensor; queryNorm?: ModelTensor; keyNorm?: ModelTensor }[]
}

/** Author shape-specialized, tied-head, bias-free Llama Programs and their parameter initializer. */
export function create_llama(config: LlamaConfig, weights: LlamaWeights) {
  const { width, innerWidth, heads, kvHeads, layers, contextLength, vocabSize } = config
  positive_dimensions(width, innerWidth, heads, kvHeads, layers, contextLength, vocabSize)
  const headWidth = config.headWidth ?? width / heads, kvWidth = kvHeads * headWidth, queryWidth = heads * headWidth
  if (heads % kvHeads || !Number.isInteger(headWidth) || headWidth <= 0 || headWidth % 2 || weights.blocks.length !== layers || !Number.isFinite(config.epsilon) || config.epsilon <= 0 || !Number.isFinite(config.ropeTheta) || config.ropeTheta <= 0
    || (config.layerTypes && (config.layerTypes.length !== layers || !Number.isInteger(config.slidingWindow) || (config.slidingWindow ?? 0) <= 0))) throw Error('Invalid Llama dimensions, RoPE or normalization')
  if (config.eosTokenId !== undefined && (!Number.isInteger(config.eosTokenId) || config.eosTokenId < 0 || config.eosTokenId >= vocabSize)) throw Error('Invalid EOS token')
  const check = parameter_checks().tensor
  check(weights.tokenEmbedding, [vocabSize, width]); check(weights.finalNorm, [width])
  for (const block of weights.blocks) {
    check(block.attentionNorm, [width]); check(block.feedForwardNorm, [width])
    check(block.query, [width, queryWidth]); check(block.key, [width, kvWidth]); check(block.value, [width, kvWidth]); check(block.attentionOutput, [queryWidth, width])
    if (block.queryNorm) check(block.queryNorm, [headWidth])
    if (block.keyNorm) check(block.keyNorm, [headWidth])
    check(block.gate, [width, innerWidth]); check(block.up, [width, innerWidth]); check(block.down, [innerWidth, width])
  }

  const parameterValues: Record<string, ModelTensor> = { token_embedding: weights.tokenEmbedding, final_norm: weights.finalNorm }
  weights.blocks.forEach((block, index) => {
    for (const [part, value] of Object.entries(block) as [string, ModelTensor][]) parameterValues[`block_${index}_${part}`] = value
  })
  const parameter = (p: any, name: string, shape: readonly number[]) => f32_parameter(p, name, shape, parameterValues[name])

  function ropeValues(position: number, layer: number) {
    const kind = config.layerTypes?.[layer] === 'full_attention' ? 'yarn' : 'default'
    const settings = config.rope?.[kind]
    const theta = settings?.theta ?? config.ropeTheta
    const factor = kind === 'yarn' && config.rope ? config.rope.yarn.factor : 1
    const yarn = kind === 'yarn' ? config.rope?.yarn : undefined
    const correction = (rotations: number) => yarn ? Math.max(0, Math.min(headWidth - 1, headWidth * Math.log(yarn.originalLength / (rotations * 2 * Math.PI)) / (2 * Math.log(theta)))) : 0
    const low = yarn ? Math.floor(correction(yarn.betaFast)) : 0
    const high = yarn ? Math.ceil(correction(yarn.betaSlow)) : 0
    const amplitude = yarn ? 1 + 0.1 * Math.log(factor) : 1
    return Array.from({length: headWidth}, (_, index) => {
      const pair = index % (headWidth / 2)
      const ramp = yarn ? Math.max(0, Math.min(1, (pair - low) / (high === low ? 0.001 : high - low))) : 0
      const inverse = (1 - ramp + ramp / factor) / Math.pow(theta, 2 * pair / headWidth)
      return [Math.cos(position * inverse) * amplitude, Math.sin(position * inverse) * amplitude]
    })
  }

  function attentionMask(p: ProgramBuilder, mask: FormalTensor, length: number, layer: number, position = 0) {
    if (config.layerTypes?.[layer] !== 'sliding_attention' || position + length <= (config.slidingWindow ?? 0)) return mask
    const window = config.slidingWindow!
    const extra = Array.from({length}, (_, row) => Array.from({length: position + length}, (_, column) => column <= position + row - window ? 1 : 0))
    return add(mask, p.constant(`sliding_mask_${layer}`, [[extra]], Tensor.i64([1, 1, length, position + length])))
  }

  function forward(length: number, outputStart = 0) {
    positive_dimensions(length)
    if (length > contextLength || !Number.isInteger(outputStart) || outputStart < 0 || outputStart >= length) throw Error('Invalid Llama sequence or output window')
    const source = program('llama', p => {
      const ids = p.argument('ids', Tensor.i64([length]))
      const mask = p.argument('mask', Tensor.i64([1, 1, length, length]))
      const tokenEmbedding = parameter(p, 'token_embedding', [vocabSize, width])
      const finalNorm = parameter(p, 'final_norm', [width])
      const scalar = (name: string, value: number) => p.constant(name, value, Tensor.f32([1]))
      const epsilon = scalar('epsilon', config.epsilon)
      const one = scalar('one', 1)
      const scale = scalar('attention_scale', 1 / Math.sqrt(headWidth))
      const repeatIds = p.constant('repeat_ids', Array.from({ length: heads }, (_, index) => Math.floor(index / (heads / kvHeads))), Tensor.i64([heads]))
      const norm = (x: FormalTensor, weight: FormalTensor) => mul(mul(x, div(one, sqrt(add(mean(mul(x, x), 2, true), epsilon)))), weight)
      const headNorm = (value: FormalTensor, weight: FormalTensor) => mul(mul(value, div(one, sqrt(add(mean(mul(value, value), 3, true), epsilon)))), weight)
      const rope = (value: FormalTensor, headCount: number, layer: number, part: string) => {
        const reshaped = reshape(value, [1, length, headCount, headWidth])
        const values = Array.from({length}, (_, token) => ropeValues(token, layer))
        const cosine = p.constant(`rope_cosine_${layer}_${part}`, [values.map(row => [row.map(pair => pair[0])])], Tensor.f32([1, length, 1, headWidth]))
        const sine = p.constant(`rope_sine_${layer}_${part}`, [values.map(row => [row.map(pair => pair[1])])], Tensor.f32([1, length, 1, headWidth]))
        const first = contiguous(slice(reshaped, [{ start: 0, stop: 1 }, { start: 0, stop: length }, { start: 0, stop: headCount }, { start: 0, stop: headWidth / 2 }]))
        const second = contiguous(slice(reshaped, [{ start: 0, stop: 1 }, { start: 0, stop: length }, { start: 0, stop: headCount }, { start: headWidth / 2, stop: headWidth }]))
        return add(mul(reshaped, cosine), mul(cat([neg(second), first], 3), sine))
      }
      const expand = (value: FormalTensor) => index_select(transpose(reshape(value, [1, length, kvHeads, headWidth]), [0, 2, 1, 3]), 1, repeatIds)
      let x = reshape(embedding(tokenEmbedding, ids), [1, length, width])
      const hiddenStates: FormalTensor[] = []
      for (let index = 0; index < layers; index++) {
        hiddenStates.push(x)
        const prefix = `block_${index}`
        const attentionNorm = parameter(p, `${prefix}_attentionNorm`, [width])
        const feedForwardNorm = parameter(p, `${prefix}_feedForwardNorm`, [width])
        const query = parameter(p, `${prefix}_query`, [width, queryWidth])
        const key = parameter(p, `${prefix}_key`, [width, kvWidth])
        const value = parameter(p, `${prefix}_value`, [width, kvWidth])
        const attentionOutput = parameter(p, `${prefix}_attentionOutput`, [queryWidth, width])
        const gate = parameter(p, `${prefix}_gate`, [width, innerWidth])
        const up = parameter(p, `${prefix}_up`, [width, innerWidth])
        const down = parameter(p, `${prefix}_down`, [innerWidth, width])
        const normalized = norm(x, attentionNorm)
        const queryValue = matmul(normalized, query), keyValue = matmul(normalized, key)
        const queryNorm = weights.blocks[index].queryNorm ? headNorm(reshape(queryValue, [1, length, heads, headWidth]), parameter(p, `${prefix}_queryNorm`, [headWidth])) : queryValue
        const keyNorm = weights.blocks[index].keyNorm ? headNorm(reshape(keyValue, [1, length, kvHeads, headWidth]), parameter(p, `${prefix}_keyNorm`, [headWidth])) : keyValue
        const q = transpose(rope(queryNorm, heads, index, 'q'), [0, 2, 1, 3])
        const k = reshape(rope(keyNorm, kvHeads, index, 'k'), [1, length, kvWidth])
        const v = matmul(normalized, value)
        const scores = masked_fill(mul(matmul(q, transpose(expand(k), [0, 1, 3, 2])), scale), attentionMask(p, mask, length, index), -3.4028234663852886e38)
        const attention = reshape(contiguous(transpose(matmul(softmax(scores, 3), expand(v)), [0, 2, 1, 3])), [1, length, queryWidth])
        x = add(x, matmul(attention, attentionOutput))
        const normalizedFeedForward = norm(x, feedForwardNorm)
        x = add(x, matmul(mul(silu(matmul(normalizedFeedForward, gate)), matmul(normalizedFeedForward, up)), down))
      }
      x = norm(x, finalNorm)
      hiddenStates.push(x)
      const suffix = (value: FormalTensor) => contiguous(slice(value, [{ start: 0, stop: 1 }, { start: outputStart, stop: length }, { start: 0, stop: width }]))
      return [matmul(suffix(x), transpose(tokenEmbedding, [1, 0])), ...hiddenStates.map(suffix)]
    })
    return source
  }

  const prefillPrograms = new Map<number, ReturnType<typeof program>>()
  function prefill(length: number) {
    positive_dimensions(length)
    if (length > contextLength) throw Error('Invalid Llama prefill length')
    const cached = prefillPrograms.get(length)
    if (cached) return cached
    const source = program('llama', p => {
      const ids = p.argument('ids', Tensor.i64([length]))
      const mask = p.argument('mask', Tensor.i64([1, 1, length, length]))
      const tokenEmbedding = parameter(p, 'token_embedding', [vocabSize, width])
      const finalNorm = parameter(p, 'final_norm', [width])
      const scalar = (name: string, value: number) => p.constant(name, value, Tensor.f32([1]))
      const epsilon = scalar('epsilon', config.epsilon), one = scalar('one', 1)
      const scale = scalar('attention_scale', 1 / Math.sqrt(headWidth))
      const repeatIds = p.constant('repeat_ids', Array.from({ length: heads }, (_, index) => Math.floor(index / (heads / kvHeads))), Tensor.i64([heads]))
      const norm = (x: FormalTensor, weight: FormalTensor) => mul(mul(x, div(one, sqrt(add(mean(mul(x, x), 2, true), epsilon)))), weight)
      const headNorm = (value: FormalTensor, weight: FormalTensor) => mul(mul(value, div(one, sqrt(add(mean(mul(value, value), 3, true), epsilon)))), weight)
      const rope = (value: FormalTensor, headCount: number, layer: number, part: string) => {
        const reshaped = reshape(value, [1, length, headCount, headWidth])
        const values = Array.from({length}, (_, token) => ropeValues(token, layer))
        const cosine = p.constant(`rope_cosine_${layer}_${part}`, [values.map(row => [row.map(pair => pair[0])])], Tensor.f32([1, length, 1, headWidth]))
        const sine = p.constant(`rope_sine_${layer}_${part}`, [values.map(row => [row.map(pair => pair[1])])], Tensor.f32([1, length, 1, headWidth]))
        const first = contiguous(slice(reshaped, [{ start: 0, stop: 1 }, { start: 0, stop: length }, { start: 0, stop: headCount }, { start: 0, stop: headWidth / 2 }]))
        const second = contiguous(slice(reshaped, [{ start: 0, stop: 1 }, { start: 0, stop: length }, { start: 0, stop: headCount }, { start: headWidth / 2, stop: headWidth }]))
        return add(mul(reshaped, cosine), mul(cat([neg(second), first], 3), sine))
      }
      const expand = (value: FormalTensor) => index_select(value, 1, repeatIds)
      let x = reshape(embedding(tokenEmbedding, ids), [1, length, width])
      const caches: FormalTensor[] = []
      for (let index = 0; index < layers; index++) {
        const prefix = `block_${index}`
        const attentionNorm = parameter(p, `${prefix}_attentionNorm`, [width])
        const feedForwardNorm = parameter(p, `${prefix}_feedForwardNorm`, [width])
        const query = parameter(p, `${prefix}_query`, [width, queryWidth])
        const key = parameter(p, `${prefix}_key`, [width, kvWidth])
        const value = parameter(p, `${prefix}_value`, [width, kvWidth])
        const attentionOutput = parameter(p, `${prefix}_attentionOutput`, [queryWidth, width])
        const gate = parameter(p, `${prefix}_gate`, [width, innerWidth])
        const up = parameter(p, `${prefix}_up`, [width, innerWidth])
        const down = parameter(p, `${prefix}_down`, [innerWidth, width])
        const normalized = norm(x, attentionNorm)
        const queryValue = matmul(normalized, query), keyValue = matmul(normalized, key)
        const queryNorm = weights.blocks[index].queryNorm ? headNorm(reshape(queryValue, [1, length, heads, headWidth]), parameter(p, `${prefix}_queryNorm`, [headWidth])) : queryValue
        const keyNorm = weights.blocks[index].keyNorm ? headNorm(reshape(keyValue, [1, length, kvHeads, headWidth]), parameter(p, `${prefix}_keyNorm`, [headWidth])) : keyValue
        const q = transpose(rope(queryNorm, heads, index, 'q'), [0, 2, 1, 3])
        const k = contiguous(transpose(rope(keyNorm, kvHeads, index, 'k'), [0, 2, 1, 3]))
        const v = contiguous(transpose(reshape(matmul(normalized, value), [1, length, kvHeads, headWidth]), [0, 2, 1, 3]))
        caches.push(k, v)
        const scores = masked_fill(mul(matmul(q, transpose(expand(k), [0, 1, 3, 2])), scale), attentionMask(p, mask, length, index), -3.4028234663852886e38)
        const attention = reshape(contiguous(transpose(matmul(softmax(scores, 3), expand(v)), [0, 2, 1, 3])), [1, length, queryWidth])
        x = add(x, matmul(attention, attentionOutput))
        const normalizedFeedForward = norm(x, feedForwardNorm)
        x = add(x, matmul(mul(silu(matmul(normalizedFeedForward, gate)), matmul(normalizedFeedForward, up)), down))
      }
      x = norm(x, finalNorm)
      const last = contiguous(slice(x, [{ start: 0, stop: 1 }, { start: length - 1, stop: length }, { start: 0, stop: width }]))
      return [matmul(last, transpose(tokenEmbedding, [1, 0])), ...caches]
    })
    prefillPrograms.set(length, source)
    return source
  }

  const decodePrograms = new Map<number, ReturnType<typeof program>>()
  function decode(position: number) {
    if (!Number.isInteger(position) || position < 1 || position >= contextLength) throw Error('Invalid Llama cache position')
    const cached = decodePrograms.get(position)
    if (cached) return cached
    const source = program('llama', p => {
      const id = p.argument('ids', Tensor.i64([1]))
      const tokenEmbedding = parameter(p, 'token_embedding', [vocabSize, width])
      const finalNorm = parameter(p, 'final_norm', [width])
      const scalar = (name: string, value: number) => p.constant(name, value, Tensor.f32([1]))
      const epsilon = scalar('epsilon', config.epsilon), one = scalar('one', 1)
      const scale = scalar('attention_scale', 1 / Math.sqrt(headWidth))
      const repeatIds = p.constant('repeat_ids', Array.from({ length: heads }, (_, index) => Math.floor(index / (heads / kvHeads))), Tensor.i64([heads]))
      const norm = (x: FormalTensor, weight: FormalTensor) => mul(mul(x, div(one, sqrt(add(mean(mul(x, x), 2, true), epsilon)))), weight)
      const headNorm = (value: FormalTensor, weight: FormalTensor) => mul(mul(value, div(one, sqrt(add(mean(mul(value, value), 3, true), epsilon)))), weight)
      const rope = (value: FormalTensor, headCount: number, layer: number, part: string) => {
        const reshaped = reshape(value, [1, 1, headCount, headWidth])
        const values = ropeValues(position, layer)
        const cosine = p.constant(`rope_cosine_${layer}_${part}`, [[[values.map(pair => pair[0])]]], Tensor.f32([1, 1, 1, headWidth]))
        const sine = p.constant(`rope_sine_${layer}_${part}`, [[[values.map(pair => pair[1])]]], Tensor.f32([1, 1, 1, headWidth]))
        const first = contiguous(slice(reshaped, [{ start: 0, stop: 1 }, { start: 0, stop: 1 }, { start: 0, stop: headCount }, { start: 0, stop: headWidth / 2 }]))
        const second = contiguous(slice(reshaped, [{ start: 0, stop: 1 }, { start: 0, stop: 1 }, { start: 0, stop: headCount }, { start: headWidth / 2, stop: headWidth }]))
        return add(mul(reshaped, cosine), mul(cat([neg(second), first], 3), sine))
      }
      const expand = (value: FormalTensor) => index_select(value, 1, repeatIds)
      let x = reshape(embedding(tokenEmbedding, id), [1, 1, width])
      const caches: FormalTensor[] = []
      for (let index = 0; index < layers; index++) {
        const prefix = `block_${index}`
        const attentionNorm = parameter(p, `${prefix}_attentionNorm`, [width])
        const feedForwardNorm = parameter(p, `${prefix}_feedForwardNorm`, [width])
        const query = parameter(p, `${prefix}_query`, [width, queryWidth])
        const key = parameter(p, `${prefix}_key`, [width, kvWidth])
        const value = parameter(p, `${prefix}_value`, [width, kvWidth])
        const attentionOutput = parameter(p, `${prefix}_attentionOutput`, [queryWidth, width])
        const gate = parameter(p, `${prefix}_gate`, [width, innerWidth])
        const up = parameter(p, `${prefix}_up`, [width, innerWidth])
        const down = parameter(p, `${prefix}_down`, [innerWidth, width])
        const pastK = p.argument(`past_${index}_k`, Tensor.f32([1, kvHeads, position, headWidth]))
        const pastV = p.argument(`past_${index}_v`, Tensor.f32([1, kvHeads, position, headWidth]))
        const normalized = norm(x, attentionNorm)
        const queryValue = matmul(normalized, query), keyValue = matmul(normalized, key)
        const queryNorm = weights.blocks[index].queryNorm ? headNorm(reshape(queryValue, [1, 1, heads, headWidth]), parameter(p, `${prefix}_queryNorm`, [headWidth])) : queryValue
        const keyNorm = weights.blocks[index].keyNorm ? headNorm(reshape(keyValue, [1, 1, kvHeads, headWidth]), parameter(p, `${prefix}_keyNorm`, [headWidth])) : keyValue
        const q = transpose(rope(queryNorm, heads, index, 'q'), [0, 2, 1, 3])
        const currentK = contiguous(transpose(rope(keyNorm, kvHeads, index, 'k'), [0, 2, 1, 3]))
        const currentV = contiguous(transpose(reshape(matmul(normalized, value), [1, 1, kvHeads, headWidth]), [0, 2, 1, 3]))
        const k = cat([pastK, currentK], 2), v = cat([pastV, currentV], 2)
        caches.push(k, v)
        const scores = mul(matmul(q, transpose(expand(k), [0, 1, 3, 2])), scale)
        const attentionMaskValue = config.layerTypes?.[index] === 'sliding_attention' && position + 1 > config.slidingWindow!
          ? p.constant(`sliding_mask_${index}`, [[[Array.from({length: position + 1}, (_, column) => column <= position - config.slidingWindow! ? 1 : 0)]]], Tensor.i64([1, 1, 1, position + 1]))
          : undefined
        const maskedScores = attentionMaskValue ? masked_fill(scores, attentionMaskValue, -3.4028234663852886e38) : scores
        const attention = reshape(contiguous(transpose(matmul(softmax(maskedScores, 3), expand(v)), [0, 2, 1, 3])), [1, 1, queryWidth])
        x = add(x, matmul(attention, attentionOutput))
        const normalizedFeedForward = norm(x, feedForwardNorm)
        x = add(x, matmul(mul(silu(matmul(normalizedFeedForward, gate)), matmul(normalizedFeedForward, up)), down))
      }
      x = norm(x, finalNorm)
      return [matmul(x, transpose(tokenEmbedding, [1, 0])), ...caches]
    })
    decodePrograms.set(position, source)
    return source
  }

  return { config, forward, prefill, decode, parameters: parameterValues }
}
