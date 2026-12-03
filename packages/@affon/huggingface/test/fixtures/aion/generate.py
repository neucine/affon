"""Regenerate this tiny Aion fixture with torch, transformers, and safetensors.

Run from the repository root with a Python environment containing those packages.
The pinned HF revision supplies the model implementation; the tiny weights and
expected outputs are created here without using Affon.
"""

import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM


directory = Path(__file__).resolve().parent
config = AutoConfig.from_pretrained(
    'microsoft/Aion-1.0-Instruct-2.3B',
    revision='28902cbfd9f4e0347d6c853aa1301f5d559b2fc0',
    trust_remote_code=True,
)
config.hidden_size = 8
config.intermediate_size = 12
config.head_dim = 8
config.num_attention_heads = 2
config.num_key_value_heads = 1
config.num_hidden_layers = 2
config.vocab_size = 16
config.max_position_embeddings = 16
config.sliding_window = 2
config.layer_types = ['sliding_attention', 'full_attention']
config.rope_parameters['full_attention']['original_max_position_embeddings'] = 4
config.rope_parameters['full_attention']['factor'] = 4
config.eos_token_id = 2
config.bos_token_id = 1
config.pad_token_id = 1
config.dtype = 'float32'

model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).eval()
with torch.no_grad():
    for name, parameter in model.named_parameters():
        values = torch.arange(parameter.numel(), dtype=torch.float32)
        if 'norm.weight' in name:
            values = 0.8 + 0.1 * torch.sin(values * 0.7)
        else:
            values = 0.12 * torch.sin(values * 0.31 + len(name))
        parameter.copy_(values.reshape(parameter.shape))

model.save_pretrained(directory, safe_serialization=True)
for name in ('configuration_aion_instruct.py', 'modeling_aion_instruct.py', 'generation_config.json'):
    (directory / name).unlink(missing_ok=True)
ids = [1, 5, 7, 3]
with torch.no_grad():
    result = model(torch.tensor([ids]), output_hidden_states=True, use_cache=False)
(directory / 'reference.json').write_text(json.dumps({
    'ids': ids,
    'logits': result.logits.tolist(),
    'hidden_states': [state.tolist() for state in result.hidden_states],
}, indent=2) + '\n')
