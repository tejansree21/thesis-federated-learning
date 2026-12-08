"""Agent-based client / modality coordination policy (thesis Practicum Part 1 IV-C; the same controller as
fl/agent_policy.py, with the client->group map passed in instead of hard-coded). tests/ checks the two give identical
plans on the thesis clients. It is a deterministic, checkpointable controller: no model, no training.

  representation  rep[i] = EMA of client i's share of the aggregate (starts at its data share)
  target          each group gets an equal share, split inside a group by data volume
  weighting       w[i] = n_i * exp(log_boost[i]); after each round log_boost += gain * (log target - log rep),
                  clipped to +/- log(max_boost)   (integral controller)
  gain = 0        every boost stays 1, so w[i] = n_i exactly (the FedProx fixed-weighting baseline)

Not claimed: that it improves accuracy. That has not been evaluated in any real federated run.
"""
import math
import random
from dataclasses import dataclass, field


@dataclass
class Plan:
    round: int
    selected: list
    weights: dict
    sampling_probs: dict
    boosts: dict
    representation: dict
    target: dict = field(default_factory=dict)


class CoordinationAgent:
    def __init__(self, client_sizes, groups, gain=0.5, decay=0.7, max_boost=4.0, participation=1.0, eps=1e-3, seed=0):
        assert client_sizes and all(n > 0 for n in client_sizes.values()), "every client needs n > 0"
        assert 0.0 <= gain and 0.0 <= decay < 1.0 and max_boost >= 1.0 and 0.0 < participation <= 1.0
        self.sizes = dict(client_sizes)
        self.names = list(self.sizes)
        self.group_of = dict(groups)
        missing = [c for c in self.names if c not in self.group_of]
        assert not missing, f"no group given for {missing}"
        self.gain, self.decay, self.max_boost, self.eps = gain, decay, max_boost, eps
        self.m = max(1, round(participation * len(self.names)))
        self._rng = random.Random(seed)
        total = sum(self.sizes.values())
        members = {}
        for c in self.names:
            members.setdefault(self.group_of[c], []).append(c)
        self.groups = members
        self.target = {}
        for g, ms in members.items():
            g_total = sum(self.sizes[c] for c in ms)
            for c in ms:
                self.target[c] = (1.0 / len(members)) * self.sizes[c] / g_total
        self.rep = {c: self.sizes[c] / total for c in self.names}
        self.log_boost = {c: 0.0 for c in self.names}

    def sampling_probs(self):
        raw = {c: self.target[c] / (self.rep[c] + self.eps) for c in self.names}
        z = sum(raw.values())
        return {c: v / z for c, v in raw.items()}

    def _select(self, probs):
        if self.m >= len(self.names):
            return list(self.names)
        keys = {c: self._rng.random() ** (1.0 / probs[c]) for c in self.names}
        return sorted(sorted(self.names, key=lambda c: -keys[c])[:self.m], key=self.names.index)

    def plan_round(self, rnd):
        probs = self.sampling_probs()
        selected = self._select(probs)
        boosts = {c: math.exp(self.log_boost[c]) for c in self.names}
        weights = {c: self.sizes[c] * boosts[c] for c in selected}
        return Plan(round=rnd, selected=selected, weights=weights, sampling_probs=probs, boosts=boosts,
                    representation=dict(self.rep), target=dict(self.target))

    def observe(self, rnd, applied_weights):
        total = sum(applied_weights.values())
        assert total > 0 and all(math.isfinite(w) and w >= 0 for w in applied_weights.values())
        lim = math.log(self.max_boost)
        for c in self.names:
            share = applied_weights.get(c, 0.0) / total
            self.rep[c] = self.decay * self.rep[c] + (1.0 - self.decay) * share
            err = math.log(self.target[c]) - math.log(self.rep[c] + self.eps)
            self.log_boost[c] = max(-lim, min(lim, self.log_boost[c] + self.gain * err))

    def modality_shares(self, shares):
        return {g: sum(shares.get(c, 0.0) for c in ms) for g, ms in self.groups.items()}
