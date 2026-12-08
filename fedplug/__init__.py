"""fedplug: the thesis's federated mechanisms as a model-agnostic plugin layer.
A model joins by implementing FedClient (see client.py); a mechanism is a Strategy (see strategies.py)."""
from .client import FedClient
from .simulate import simulate
from .strategies import ALL, Adaptive, AgentPolicy, ConfoundAware, FedAvg, FedPer, FedProx, Scaffold, Strategy
from .types import FitConfig, FitResult

__all__ = ["FedClient", "simulate", "ALL", "Adaptive", "AgentPolicy", "ConfoundAware", "FedAvg", "FedPer", "FedProx",
           "Scaffold", "Strategy", "FitConfig", "FitResult"]
