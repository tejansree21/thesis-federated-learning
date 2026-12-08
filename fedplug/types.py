"""Plain data types that cross the client/server boundary. Nothing in here can carry raw training data: a FitResult
holds model tensors, a sample count and a few scalars, and that is all a Strategy ever sees of a client."""
from dataclasses import dataclass, field, replace
from typing import Optional


@dataclass
class FitConfig:
    """What the server asks a client to do this round. Mechanisms only ever change these fields."""
    round: int = 1
    epochs: int = 1
    lr: float = 0.05
    mu: float = 0.0                    # FedProx: proximal pull towards the weights received this round
    c_global: Optional[list] = None    # SCAFFOLD: server control variate (one array per tensor)
    local_idx: tuple = ()              # FedPer: tensors this client keeps; they are never uploaded
    probe: Optional[str] = None        # confound-aware: None, "legacy" or "chance_corrected"
    seed: int = 0                      # run seed; 0 = the same per-client batch order as the live demo

    def with_(self, **kw):
        return replace(self, **kw)


@dataclass
class FitResult:
    client_id: str
    weights: list                      # updated tensors; None where the tensor stays on the client (FedPer)
    n: int                             # local training examples (the usual FedAvg weight)
    metrics: dict = field(default_factory=dict)   # train_loss, val_acc, steps
    extras: dict = field(default_factory=dict)    # strategy-specific scalars/tensors: dampening, score, c_delta
