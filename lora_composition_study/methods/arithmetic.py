from __future__ import annotations
from ..contract import validate_weights

def compose(active: tuple[str,...]) -> tuple[dict[str,float],dict[str,float]]:
    raw={name:1.0 for name in active}
    return raw, validate_weights(raw,active)
