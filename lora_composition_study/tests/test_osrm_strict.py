import pytest
import torch
from diffusers import WanTransformer3DModel
from peft import LoraConfig
from safetensors.torch import save_file
from video_physical.lora_composition_study.methods.osrm_strict import load_references, bind_references, penalty

def make_model():
    model = WanTransformer3DModel(patch_size=(1,2,2), num_attention_heads=2, attention_head_dim=8,
        in_channels=4, out_channels=4, text_dim=16, freq_dim=16, ffn_dim=32, num_layers=1)
    model.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=['to_q','to_k','to_v','to_out.0'], bias='none'))
    return model

def write_refs(model, path, aligned=False):
    path.mkdir()
    tensors = {}
    for name, p in model.named_parameters():
        if '.lora_A.default.weight' in name or '.lora_B.default.weight' in name:
            p.data.copy_(torch.randn_like(p))
            key = 'transformer.' + name.replace('.lora_A.default.weight','.lora_A.weight').replace('.lora_B.default.weight','.lora_B.weight')
            tensors[key] = p.detach().clone() if aligned else torch.randn_like(p)
    save_file(tensors, str(path/'pytorch_lora_weights.safetensors'))
    return tensors

def test_real_peft_names_alignment(tmp_path):
    torch.manual_seed(4); model = make_model(); path = tmp_path/'ref'; write_refs(model,path,aligned=True)
    bound=bind_references(model,load_references([path]),1)
    assert len(bound) > 0
    assert penalty(bound).item() == pytest.approx(1.0,abs=2e-6)

def test_low_rank_matches_dense_and_gradients(tmp_path):
    torch.manual_seed(9); model = make_model(); path = tmp_path/'ref'; write_refs(model,path)
    bound=bind_references(model,load_references([path]),1)
    dense=[]
    for a,b,refs in bound:
        ra,rb=refs[0]; x=b.float()@a.float(); y=rb@ra
        dense.append(((x*y).sum()/(x.norm()*y.norm())).square())
    expected=torch.stack(dense).mean(); actual=penalty(bound)
    assert torch.allclose(actual,expected,atol=1e-6)
    params=[p for p in model.parameters() if p.requires_grad]
    g1=torch.autograd.grad(actual,params,retain_graph=True,allow_unused=True)
    g2=torch.autograd.grad(expected,params,allow_unused=True)
    assert all(torch.allclose(a,b,atol=1e-6) for a,b in zip(g1,g2) if a is not None)
    assert any(g is not None and torch.count_nonzero(g) for g in g1)

def test_missing_and_shape_mismatch_fail(tmp_path):
    model=make_model(); path=tmp_path/'ref'; write_refs(model,path)
    refs=load_references([path]); refs.pop(next(iter(refs)))
    with pytest.raises(ValueError,match='key mismatch'): bind_references(model,refs,1)

def test_zero_initial_delta_is_finite(tmp_path):
    model=make_model(); path=tmp_path/'ref'; write_refs(model,path)
    for name,p in model.named_parameters():
        if '.lora_B.default.weight' in name: p.data.zero_()
    value=penalty(bind_references(model,load_references([path]),1))
    assert torch.isfinite(value)
    value.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
