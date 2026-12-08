# COPY of ../fl/agent_policy.py so this folder is a self-contained Docker build context. Keep in sync.
"""
Agent-based client / modality coordination policy (Practicum Part 1, Section IV-C -- the paper's own
novelty claim, previously "described, not built"; see CHECKLIST.md Phase 3).

The specification (Part 1, IV-C): "The AI agent runs client selection and modality weighting over
federated rounds to reduce bias from underrepresented imaging types ... the agent adjusts the sampling
probability for each client in inverse proportion to its current representation within the aggregate
update history, so the client modality that has provided less contribution in recent rounds is increased
in weight rather than being diluted by data-rich modalities."

What this module implements, as a deterministic, checkpointable controller (no model, no training):

  * REPRESENTATION  rep[i] = exponential moving average of client i's share of the aggregate update
    (the share of the total aggregation weight it actually received). It starts at the client's
    data-volume share, i.e. what a FedAvg server would already be giving it.
  * TARGET          target[i] = (1 / M) * n_i / sum(n_j for j in the same modality group): every
    modality group (here "2d_public" vs "3d_derived" acquisition sources) is meant to receive an equal
    share of the aggregate, split inside a group in proportion to data volume.
  * SELECTION       sampling probability p[i] proportional to target[i] / (rep[i] + eps), i.e. in inverse
    proportion to current representation, as specified. Used when participation < 1 (a subset of m
    clients is drawn without replacement); with participation = 1.0 (the default, so the comparison with
    the other mechanisms keeps all 8 clients in every round) every client is selected.
  * WEIGHTING       aggregation weight w[i] = n_i * exp(log_boost[i]). After each round the controller
    nudges log_boost[i] by gain * (log target[i] - log rep[i]) and clips it to +/- log(max_boost), so a
    client under-represented in the recent aggregate is up-weighted and an over-represented one is
    down-weighted until the two meet. This is an integral controller: it converges without oscillating,
    which a memoryless boost = target / rep rule does not.
  * gain = 0 freezes every boost at 1, so w[i] = n_i exactly: the FedProx fixed-weighting baseline
    (the ablation the specification asks the agent to be compared against).

Not claimed: that this improves accuracy. That needs real federated rounds (not run). Known risk, stated
up front: the policy is class-blind, and 5 of the 8 clients hold a single class, so equalising
representation can also equalise single-class pull on the global model.
"""
import math
import random
from dataclasses import dataclass, field

# modality / acquisition-source group of each real client (data/partition_clients.py manifests:
# manifest_train_2d.csv -> the three 2D public sources; the *_from3d manifests -> the five 3D-derived ones)
SOURCE_TYPE = {
    "kaggle_nickparvar": "2d_public",
    "kaggle_sartaj_br35h": "2d_public",
    "cheng_figshare": "2d_public",
    "utsw_glioma": "3d_derived",
    "openneuro_eu_gbm": "3d_derived",
    "upenn_gbm_train": "3d_derived",
    "remind_glioma": "3d_derived",
    "aomic_notumor": "3d_derived",
}


@dataclass
class Plan:
    round: int
    selected: list
    weights: dict          # aggregation weight per SELECTED client
    sampling_probs: dict   # p[i] over all clients (inverse-proportion rule)
    boosts: dict           # exp(log_boost) per client
    representation: dict   # rep[i] going into this round
    target: dict = field(default_factory=dict)


class CoordinationAgent:
    def __init__(self, client_sizes, source_type=None, gain=0.5, decay=0.7, max_boost=4.0,
                 participation=1.0, eps=1e-3, seed=0):
        assert client_sizes and all(n > 0 for n in client_sizes.values()), "every client needs n > 0"
        assert 0.0 <= gain and 0.0 <= decay < 1.0 and max_boost >= 1.0 and 0.0 < participation <= 1.0
        self.sizes = dict(client_sizes)
        self.names = list(self.sizes)
        self.source_type = dict(source_type or SOURCE_TYPE)
        missing = [c for c in self.names if c not in self.source_type]
        assert not missing, f"no modality group for {missing}"
        self.gain, self.decay, self.max_boost, self.eps = gain, decay, max_boost, eps
        self.m = max(1, round(participation * len(self.names)))
        self._rng = random.Random(seed)

        total = sum(self.sizes.values())
        groups = {}
        for c in self.names:
            groups.setdefault(self.source_type[c], []).append(c)
        self.groups = groups
        self.target = {}
        for g, members in groups.items():
            g_total = sum(self.sizes[c] for c in members)
            for c in members:
                self.target[c] = (1.0 / len(groups)) * self.sizes[c] / g_total
        self.rep = {c: self.sizes[c] / total for c in self.names}   # data-volume share = starting history
        self.log_boost = {c: 0.0 for c in self.names}

    # ------------------------------------------------------------------ planning
    def sampling_probs(self):
        raw = {c: self.target[c] / (self.rep[c] + self.eps) for c in self.names}
        z = sum(raw.values())
        return {c: v / z for c, v in raw.items()}

    def _select(self, probs):
        if self.m >= len(self.names):
            return list(self.names)
        # weighted sampling without replacement (Efraimidis-Spirakis): key = u ** (1 / p)
        keys = {c: self._rng.random() ** (1.0 / probs[c]) for c in self.names}
        return sorted(sorted(self.names, key=lambda c: -keys[c])[:self.m], key=self.names.index)

    def plan_round(self, rnd):
        probs = self.sampling_probs()
        selected = self._select(probs)
        boosts = {c: math.exp(self.log_boost[c]) for c in self.names}
        weights = {c: self.sizes[c] * boosts[c] for c in selected}
        return Plan(round=rnd, selected=selected, weights=weights, sampling_probs=probs, boosts=boosts,
                    representation=dict(self.rep), target=dict(self.target))

    # ------------------------------------------------------------------ feedback
    def observe(self, rnd, applied_weights):
        """applied_weights: the aggregation weight each client actually received this round (clients that
        did not participate are simply absent -> a share of 0 enters their history)."""
        total = sum(applied_weights.values())
        assert total > 0 and all(math.isfinite(w) and w >= 0 for w in applied_weights.values())
        lim = math.log(self.max_boost)
        for c in self.names:
            share = applied_weights.get(c, 0.0) / total
            self.rep[c] = self.decay * self.rep[c] + (1.0 - self.decay) * share
            err = math.log(self.target[c]) - math.log(self.rep[c] + self.eps)
            self.log_boost[c] = max(-lim, min(lim, self.log_boost[c] + self.gain * err))

    # ------------------------------------------------------------------ checkpointing
    def state_dict(self):
        return {"rep": dict(self.rep), "log_boost": dict(self.log_boost), "rng": self._rng.getstate()}

    def load_state_dict(self, state):
        self.rep, self.log_boost = dict(state["rep"]), dict(state["log_boost"])
        self._rng.setstate(state["rng"])

    # ------------------------------------------------------------------ diagnostics
    def modality_shares(self, shares):
        return {g: sum(shares.get(c, 0.0) for c in members) for g, members in self.groups.items()}
