import fs from 'std:fs'
import { create_llama, type LlamaWeights } from '../../../models/src/llama/index.ts'
import { prepare_encoder_checkpoint } from './encoder-checkpoint.ts'

/** Load Aion Instruct's tied-head decoder, including per-head norms and mixed attention. */
export function load_aion(directory: string) {
  const config = JSON.parse(fs.readFileSync(`${directory}/config.json`))
  const { hidden_size: width, intermediate_size: innerWidth, head_dim: headWidth,
    num_attention_heads: heads, num_key_value_heads: kvHeads, num_hidden_layers: layers } = config
  const rope = config.rope_parameters
  if (config.model_type !== 'aion_instruct' || config.hidden_act !== 'silu' || config.tie_word_embeddings !== true
    || config.attention_bias !== false || config.attention_dropout !== 0 || config.mlp_bias || config.rope_interleaved
    || (config.partial_rotary_factor ?? 1) !== 1 || (config.pretraining_tp ?? 1) !== 1
    || !Array.isArray(config.layer_types) || config.layer_types.length !== layers
    || config.layer_types.some((kind: string) => kind !== 'full_attention' && kind !== 'sliding_attention')
    || rope?.full_attention?.rope_type !== 'yarn' || rope?.sliding_attention?.rope_type !== 'default'
    || rope.full_attention.attention_factor != null || rope.full_attention.mscale != null
    || rope.full_attention.mscale_all_dim != null || rope.full_attention.truncate === false
    || [width, innerWidth, headWidth, heads, kvHeads, layers, config.vocab_size, config.max_position_embeddings, config.sliding_window,
      rope.full_attention.factor, rope.full_attention.original_max_position_embeddings].some(value => !Number.isInteger(value) || value <= 0)
    || heads % kvHeads || headWidth % 2 || config.sliding_window > config.max_position_embeddings
    || [rope.full_attention.rope_theta, rope.sliding_attention.rope_theta, rope.full_attention.beta_fast, rope.full_attention.beta_slow, config.rms_norm_eps].some(value => !Number.isFinite(value) || value <= 0)
    || !Number.isInteger(config.eos_token_id) || config.eos_token_id < 0 || config.eos_token_id >= config.vocab_size)
    throw Error('Unsupported Aion Instruct configuration')

  const checkpoint = prepare_encoder_checkpoint(directory)
  const require = checkpoint.require_weight, weights = checkpoint.weights
  require('model.embed_tokens.weight', [config.vocab_size, width])
  require('model.norm.weight', [width])
  const blocks: LlamaWeights['blocks'] = []
  for (let index = 0; index < layers; index++) {
    const prefix = `model.layers.${index}`
    require(`${prefix}.input_layernorm.weight`, [width])
    require(`${prefix}.post_attention_layernorm.weight`, [width])
    require(`${prefix}.self_attn.q_norm.weight`, [headWidth])
    require(`${prefix}.self_attn.k_norm.weight`, [headWidth])
    for (const [name, input, output] of [
      ['self_attn.q_proj', width, heads * headWidth], ['self_attn.k_proj', width, kvHeads * headWidth],
      ['self_attn.v_proj', width, kvHeads * headWidth], ['self_attn.o_proj', heads * headWidth, width],
      ['mlp.gate_proj', width, innerWidth], ['mlp.up_proj', width, innerWidth], ['mlp.down_proj', innerWidth, width],
    ] as const) require(`${prefix}.${name}.weight`, [output, input], true)
    const weight = (name: string) => weights[`${prefix}.${name}.weight`]
    blocks.push({ attentionNorm: weight('input_layernorm'), feedForwardNorm: weight('post_attention_layernorm'),
      queryNorm: weight('self_attn.q_norm'), keyNorm: weight('self_attn.k_norm'),
      query: weight('self_attn.q_proj'), key: weight('self_attn.k_proj'), value: weight('self_attn.v_proj'),
      attentionOutput: weight('self_attn.o_proj'), gate: weight('mlp.gate_proj'), up: weight('mlp.up_proj'), down: weight('mlp.down_proj') })
  }
  checkpoint.finish()
  const model = create_llama({width, innerWidth, headWidth, heads, kvHeads, layers,
    contextLength: config.max_position_embeddings, vocabSize: config.vocab_size,
    epsilon: config.rms_norm_eps, ropeTheta: rope.sliding_attention.rope_theta, eosTokenId: config.eos_token_id,
    layerTypes: config.layer_types, slidingWindow: config.sliding_window,
    rope: {default: {theta: rope.sliding_attention.rope_theta},
      yarn: {theta: rope.full_attention.rope_theta, factor: rope.full_attention.factor,
        originalLength: rope.full_attention.original_max_position_embeddings,
        betaFast: rope.full_attention.beta_fast, betaSlow: rope.full_attention.beta_slow}}},
  {tokenEmbedding: weights['model.embed_tokens.weight'], finalNorm: weights['model.norm.weight'], blocks})
  return {...model, config}
}
