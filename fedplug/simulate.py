"""In-process federation runner: a Strategy (server) and a list of FedClients, round by round. The same Strategy and
FedClient objects are what a networked transport would drive, so results here are the reference behaviour."""
import math

from .core import all_finite, nbytes
from .types import FitConfig


def simulate(strategy, clients, init_weights, rounds=15, epochs=2, lr=0.05, test=None, seed=0):
    """Returns a dict: history (per round), final_acc, diverged. `test` = (X, y) shared held-out set (optional).
    For a personalised strategy (FedPer) the reported accuracy is the mean over clients of each client's own head on
    the test set; otherwise it is the global model's."""
    for c in clients:
        c.reset()
    byid = {c.id: c for c in clients}
    strategy.start({c.id: c.n_examples for c in clients}, init_weights)
    weights = [a.copy() for a in init_weights]
    history, diverged = [], False
    for r in range(1, rounds + 1):
        selected = strategy.select(r)
        cfg = strategy.configure_fit(r, FitConfig(round=r, epochs=epochs, lr=lr, seed=seed))
        results = [byid[i].fit(weights, cfg) for i in selected]
        weights = strategy.aggregate(r, weights, results)
        rec = dict(round=r, selected=list(selected),
                   bytes_up=sum(nbytes(x.weights) + nbytes(x.extras.get("c_delta", [])) for x in results),
                   train_loss=float(sum(x.metrics["train_loss"] * x.n for x in results) / sum(x.n for x in results)))
        if test is not None:
            if strategy.personalised:
                rec["acc"] = float(sum(c.evaluate(weights, test, personalised=True)[1] for c in clients) / len(clients))
            else:
                loss, acc = clients[0].evaluate(weights, test)
                rec["acc"], rec["loss"] = float(acc), (float(loss) if math.isfinite(loss) else None)
        history.append(rec)
        if not all_finite(weights):
            diverged = True
            break
    final = history[-1].get("acc") if history else None
    return dict(history=history, final_acc=final, diverged=diverged, weights=weights)
