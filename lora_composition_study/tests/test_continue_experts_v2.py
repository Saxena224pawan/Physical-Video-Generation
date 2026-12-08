import torch
import pytest
from safetensors.torch import save_file
from video_physical.lora_composition_study.continue_experts_v2 import BalancedSampler, load_lora_exact


def test_balanced_sampler_covers_both_scenarios_reproducibly():
    rows=[{'scenario':s,'sample_id':f'{s}-{i}'} for s,n in [('a',3),('b',5)] for i in range(n)]
    first=BalancedSampler(rows,42); second=BalancedSampler(rows,42)
    a=[first.next() for _ in range(10)]; b=[second.next() for _ in range(10)]
    assert a==b
    assert [x['scenario'] for x in a]==['a','b']*5
    assert len({x['sample_id'] for x in a if x['scenario']=='b'})==5


def test_exact_loader_rejects_incomplete_and_loads_all(tmp_path):
    class Lora(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A=torch.nn.Module(); self.lora_A.default=torch.nn.Linear(4,2,bias=False)
            self.lora_B=torch.nn.Module(); self.lora_B.default=torch.nn.Linear(2,3,bias=False)
    model=torch.nn.Module(); model.block=Lora()
    tensors={'transformer.block.lora_A.weight':torch.ones(2,4),'transformer.block.lora_B.weight':torch.full((3,2),2.)}
    path=tmp_path/'weights.safetensors'; save_file(tensors,str(path))
    assert load_lora_exact(model,path)==2
    assert torch.all(model.block.lora_A.default.weight==1)
    assert torch.all(model.block.lora_B.default.weight==2)
    save_file({'transformer.block.lora_A.weight':torch.ones(2,4)},str(path))
    with pytest.raises(ValueError,match='mismatch'): load_lora_exact(model,path)
