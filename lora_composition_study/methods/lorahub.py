"""Deterministic, validation-only LoraHub-style static coefficient selection."""
from __future__ import annotations
import itertools, json
from pathlib import Path
from ..contract import validate_weights

def candidates(active: tuple[str,...], step: float=.25):
    values=[round(i*step,6) for i in range(int(1/step)+1)]
    for vector in itertools.product(values,repeat=len(active)):
        if any(vector): yield dict(zip(active,vector))

def select(active, score, output: Path, l1: float=.01, step:float=.25):
    """`score(weights)` must use only the frozen validation manifest."""
    trace=[]
    for raw in candidates(active,step):
        normalized=validate_weights(raw,active); value=float(score(normalized));
        trace.append({'raw_weights':raw,'normalized_weights':normalized,'validation_loss':value,
                      'objective':value+l1*sum(normalized.values())})
    best=min(trace,key=lambda x:x['objective']); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({'method':'lorahub','l1':l1,'selection_split':'validation','selected':best,'trace':trace},indent=2)+'\n')
    return best['normalized_weights']
