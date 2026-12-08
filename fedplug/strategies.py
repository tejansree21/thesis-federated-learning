"""The seven federated mechanisms of the thesis as server-side Strategy objects.

Two tiers, and the difference matters for the "drop in any model" claim:
  Tier 1, aggregation only (FedAvg, Adaptive, ConfoundAware, AgentPolicy, FedPer): the server only re-weights or
          splits what clients upload, so any model that can expose its weights as a list of arrays works.
  Tier 2, changes the local training step (FedProx, SCAFFOLD): the client must apply a proximal term or a gradient
          correction inside its own training loop (FedClient.fit honours cfg.mu / cfg.c_global). Black-box models
          that only offer fit()/predict() cannot do this.
(Adaptive, ConfoundAware and AgentPolicy default to the FedProx local step, as in the thesis, so they are Tier 2 at
mu > 0; set mu=0 to make them pure Tier 1.)
"""
import numpy as np

from .agent import CoordinationAgent
from .core import weighted_average
from .types import FitConfig

PROX_MU = 0.01          # the thesis's FedProx coefficient


class Strategy:
    name = "base"
    personalised = False    # True when the meaningful model is each client's own (FedPer)

    def start(self, sizes, init_weights):
        """Called once at the start of every run. ALL cross-round server state is created here, never in __init__,
        so a Strategy object can be reused for a second run without inheriting the first run's state."""
        self.sizes = dict(sizes)
        self.n_tensors = len(init_weights)

    def select(self, rnd):
        return list(self.sizes)

    def configure_fit(self, rnd, cfg: FitConfig) -> FitConfig:
        return cfg

    def weight(self, res):
        return float(res.n)

    def aggregate(self, rnd, weights, results):
        avg = weighted_average([(r.weights, self.weight(r)) for r in results])
        new = list(weights)
        for i, v in avg.items():
            new[i] = v
        return new


class FedAvg(Strategy):
    name = "fedavg"


class FedProx(Strategy):
    name = "fedprox"

    def __init__(self, mu=PROX_MU):
        self.mu = mu

    def configure_fit(self, rnd, cfg):
        return cfg.with_(mu=self.mu)


class Adaptive(FedProx):
    """weight = n * max(local validation accuracy, 0.05)"""
    name = "adaptive"

    def weight(self, res):
        return res.n * max(res.metrics["val_acc"], 0.05)


class ConfoundAware(FedProx):
    """weight = n * dampening, where each client's probe asks whether nuisance features predict its label.
    Clients must be constructed with nuisance features. mode: 'legacy' (thesis rule) or 'chance_corrected'."""
    name = "confound"

    def __init__(self, mu=PROX_MU, mode="legacy"):
        super().__init__(mu)
        self.mode = mode

    def configure_fit(self, rnd, cfg):
        return super().configure_fit(rnd, cfg).with_(probe=self.mode)

    def weight(self, res):
        return res.n * res.extras["dampening"]


class AgentPolicy(FedProx):
    """Agent-based coordination: weight = n * boost, boost adapted each round from each client's representation in
    the recent aggregate. `groups` maps client id -> modality/source group. gain=0 reproduces FedProx exactly."""
    name = "agent"

    def __init__(self, groups, mu=PROX_MU, **agent_kwargs):
        super().__init__(mu)
        self.groups, self.agent_kwargs = dict(groups), agent_kwargs

    def start(self, sizes, init_weights):
        super().start(sizes, init_weights)
        self.agent = CoordinationAgent(sizes, self.groups, **self.agent_kwargs)
        self._plan = None

    def select(self, rnd):
        self._plan = self.agent.plan_round(rnd)
        return list(self._plan.selected)

    def weight(self, res):
        return self._plan.weights[res.client_id]

    def aggregate(self, rnd, weights, results):
        new = super().aggregate(rnd, weights, results)
        self.agent.observe(rnd, {r.client_id: self.weight(r) for r in results})
        return new


class FedPer(Strategy):
    """Backbone is shared and averaged; the tensors in `local_idx` (the classification head) stay on each client."""
    name = "fedper"
    personalised = True

    def __init__(self, local_idx=(2, 3)):
        self.local_idx = tuple(local_idx)

    def configure_fit(self, rnd, cfg):
        return cfg.with_(local_idx=self.local_idx)


class Scaffold(Strategy):
    """SCAFFOLD option II. Needs plain SGD locally (the derivation assumes it); see fl/scaffold.py for why."""
    name = "scaffold"

    def start(self, sizes, init_weights):
        super().start(sizes, init_weights)
        self.c_global = [np.zeros_like(a) for a in init_weights]

    def configure_fit(self, rnd, cfg):
        return cfg.with_(c_global=[c.copy() for c in self.c_global])

    def aggregate(self, rnd, weights, results):
        new = super().aggregate(rnd, weights, results)
        frac = len(results) / len(self.sizes)
        for i in range(self.n_tensors):
            self.c_global[i] = self.c_global[i] + frac * np.mean([r.extras["c_delta"][i] for r in results], axis=0)
        return new


ALL = {"fedavg": FedAvg, "fedprox": FedProx, "adaptive": Adaptive, "confound": ConfoundAware,
       "agent": AgentPolicy, "fedper": FedPer, "scaffold": Scaffold}
