"""Deterministic prompt-conditioned physics router; no differentiable claim."""
from __future__ import annotations
import math
from ..contract import active_experts, validate_weights

def route(conditions: dict, temperature: float=1.0):
    if temperature <= 0: raise ValueError("temperature must be positive")
    active=active_experts(conditions)
    # Explicit low/high controls produce deterministic retrieval priorities.
    # The temperature is selected only on validation loss.
    base={name:(1.25 if conditions.get(name)=="high" else .75) for name in active}
    raw={name:math.exp(value/temperature) for name,value in base.items()}
    return active, raw, validate_weights(raw,active)
