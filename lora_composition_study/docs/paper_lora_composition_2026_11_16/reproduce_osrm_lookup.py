"""CPU-only reproduction of the zero-penalty lookup defect in saved OSRM runs.

Uses the original project regularizer; no checkpoints or GPUs are required.
Run from project home using sceneweaver_runtime Python. An expected zero
confirms the historical defect, not a desired behavior for future training.
"""
import json
from pathlib import Path
import sys

# Direct script execution otherwise exposes only this report directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parents[3]))

import torch
from diffusers import WanTransformer3DModel
from peft import LoraConfig
from video_physical.lora_composition_study.methods.osrm import orthogonality_penalty


def main():
    model = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=8,
        in_channels=4, out_channels=4, text_dim=16, freq_dim=16,
        ffn_dim=32, num_layers=1,
    )
    model.add_adapter(LoraConfig(r=2, lora_alpha=2,
        target_modules=['to_q', 'to_k', 'to_v', 'to_out.0'], bias='none'))
    for name, parameter in model.named_parameters():
        if 'lora_' in name:
            parameter.data.fill_(1.)
    key = 'transformer.blocks.0.attn1.to_q.lora_A.weight'
    references = {key: [torch.ones(16, 16)]}
    names = [name for name, _ in model.named_parameters() if 'attn1.to_q.lora_' in name]
    observed = orthogonality_penalty(model, references).item()
    # Remove only the exported pipeline prefix to prove the missing-key cause.
    prefix_corrected = {key.removeprefix('transformer.'): value for key, value in references.items()}
    corrected = orthogonality_penalty(model, prefix_corrected).item()
    result = {'exported_key': key, 'actual_parameter_names': names,
              'expected_aligned_squared_cosine': 1., 'observed_original_penalty': observed,
              'penalty_after_reference_prefix_correction': corrected,
              'uses_gpu': False, 'modifies_experiments': False}
    print(json.dumps(result, indent=2), flush=True)
    assert observed == 0. and abs(corrected-1.) < 1e-6
    (Path(__file__).resolve().parent/'data/osrm_lookup_reproduction.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
