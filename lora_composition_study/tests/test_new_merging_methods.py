"""CPU correctness checks for KnOTS, CAT, and OSRM primitives."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

safetensors = pytest.importorskip("safetensors.torch")

from video_physical.lora_composition_study.methods.cat_soup import compose
from video_physical.lora_composition_study.methods.knots import merge
from video_physical.lora_composition_study.methods.osrm import orthogonality_penalty


def _write_adapter(path: Path, a: torch.Tensor, b: torch.Tensor) -> None:
    path.mkdir()
    safetensors.save_file({"block.to_q.lora_A.weight": a, "block.to_q.lora_B.weight": b}, str(path / "pytorch_lora_weights.safetensors"))


def test_cat_is_exact_weighted_dense_sum(tmp_path: Path):
    torch.manual_seed(2)
    paths = {}
    expected = 0
    for name, weight in {"force": 0.25, "friction": 0.75}.items():
        a, b = torch.randn(2, 5), torch.randn(4, 2)
        path = tmp_path / name; _write_adapter(path, a, b); paths[name] = path
        expected = expected + weight * b @ a
    out = tmp_path / "cat"
    audit = compose(paths, {"force": .25, "friction": .75}, out)
    result = safetensors.load_file(str(out / "pytorch_lora_weights.safetensors"))
    actual = result["block.to_q.lora_B.weight"] @ result["block.to_q.lora_A.weight"]
    assert torch.allclose(actual, expected, atol=2e-6)
    assert audit["block.to_q.lora_A.weight"]["output_rank"] == 4


def test_knots_serializes_rank_limited_adapter(tmp_path: Path):
    torch.manual_seed(3)
    paths = []
    for name in ("force", "friction", "restitution"):
        path = tmp_path / name
        _write_adapter(path, torch.randn(2, 7), torch.randn(6, 2))
        paths.append(path)
    out = tmp_path / "knots"
    audit = merge(paths, out, density=.5, basis_rank=4, rank=2, seed=42)
    result = safetensors.load_file(str(out / "pytorch_lora_weights.safetensors"))
    assert result["block.to_q.lora_A.weight"].shape == (2, 7)
    assert result["block.to_q.lora_B.weight"].shape == (6, 2)
    assert audit["block.to_q.lora_A.weight"]["shared_basis_rank"] == 4


def test_osrm_penalty_is_zero_for_orthogonal_update():
    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A = torch.nn.Module(); self.lora_A.default = torch.nn.Linear(2, 1, bias=False)
            self.lora_B = torch.nn.Module(); self.lora_B.default = torch.nn.Linear(1, 2, bias=False)
            self.lora_A.default.weight.data[:] = torch.tensor([[1., 0.]])
            self.lora_B.default.weight.data[:] = torch.tensor([[0.], [1.]])
    model = Adapter()
    # Name deliberately matches the exported fragment handled by the utility.
    refs = {"lora_A.weight": [torch.tensor([[1., 0.], [0., 0.]])]} 
    value = orthogonality_penalty(model, refs)
    assert value.item() == pytest.approx(0., abs=1e-7)
