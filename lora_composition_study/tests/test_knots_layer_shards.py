from pathlib import Path
import pytest
import torch
from safetensors.torch import save_file, load_file
from video_physical.lora_composition_study.methods.knots import merge


@pytest.mark.parametrize('dare', [0.0, 0.2])
def test_shards_reconstruct_unsplit_merge(tmp_path: Path, dare: float):
    torch.manual_seed(12)
    paths = []
    for expert in range(3):
        path = tmp_path / f'expert{expert}'
        path.mkdir()
        data = {}
        for layer in range(8):
            key = f'block{layer}.to_q.lora_A.weight'
            data[key] = torch.randn(2, 6)
            data[key.replace('lora_A', 'lora_B')] = torch.randn(5, 2)
        save_file(data, str(path / 'pytorch_lora_weights.safetensors'))
        paths.append(path)
    merge(paths, tmp_path / 'whole', density=.5, dare_drop=dare, basis_rank=4, rank=2, seed=42)
    expected = load_file(str(tmp_path / 'whole/pytorch_lora_weights.safetensors'))
    actual = {}
    for shard in range(4):
        out = tmp_path / f'shard{shard}'
        merge(paths, out, density=.5, dare_drop=dare, basis_rank=4, rank=2, seed=42,
              shard_index=shard, num_shards=4)
        tensors = load_file(str(out / 'pytorch_lora_weights.safetensors'))
        assert not (set(actual) & set(tensors))
        actual.update(tensors)
    assert actual.keys() == expected.keys()
    for key in expected:
        assert torch.allclose(actual[key], expected[key], atol=1e-6, rtol=1e-6), key
