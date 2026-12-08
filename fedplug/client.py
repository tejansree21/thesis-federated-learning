"""The only thing a user's model has to implement to join a federation. Everything a mechanism needs from a site
goes through these methods, so adding a new model type means writing one adapter, not touching any mechanism."""
from abc import ABC, abstractmethod

from .types import FitConfig, FitResult


class FedClient(ABC):
    id: str

    @property
    @abstractmethod
    def n_examples(self) -> int:
        """Number of local training examples (the sample count is shared; the examples never are)."""

    def reset(self):
        """Forget everything that persists between rounds (SCAFFOLD control variate, FedPer head, caches).
        The simulator calls this before every run, so a second run on the same client objects starts clean."""

    @abstractmethod
    def fit(self, weights: list, cfg: FitConfig) -> FitResult:
        """Train locally starting from `weights`, honouring cfg:
             cfg.mu > 0          add mu * (w - w_start) to every gradient (FedProx)
             cfg.c_global        subtract the local control variate, add c_global, and return extras['c_delta'] (SCAFFOLD)
             cfg.local_idx       keep these tensors (and their trained values) local; return None for them (FedPer)
             cfg.probe           compute extras['dampening'] and extras['score'] (confound-aware)
        and return a FitResult with metrics train_loss, val_acc, steps."""

    @abstractmethod
    def evaluate(self, weights: list, data=None, personalised: bool = False):
        """Return (loss, accuracy). `data` = (X, y) overrides the local validation set (used for the shared test
        set). personalised=True overlays this client's own kept tensors (FedPer)."""
