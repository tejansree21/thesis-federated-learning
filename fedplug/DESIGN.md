# fedplug: the thesis's federated mechanisms as a plugin layer

Status: first slice built and tested (2026-11-10). In-process only; no torch/scikit-learn adapter, no network transport,
no Flower/FLARE bridge yet. Nothing in `fl/`, `live/` or the thesis was changed.

## The idea in one paragraph
A customer already has a model and data in several places. fedplug lets them add federated training without rewriting
either: each site wraps its model in a small `FedClient`, and the coordinator runs a `Strategy` (FedAvg, FedProx,
adaptive weighting, confound-aware, agent policy, FedPer, SCAFFOLD). The mechanisms only ever see lists of numpy arrays,
sample counts and a few scalars, never data and never model code.

## The two interfaces (the whole contract)
```
FedClient  (one per site, runs where the data is)        Strategy  (one, runs on the coordinator)
  n_examples                                               start(sizes, init_weights)   # all cross-round state lives here
  reset()                                                  select(round)
  fit(weights, cfg) -> FitResult                           configure_fit(round, cfg)
  evaluate(weights, data=None, personalised=False)         weight(result)
                                                           aggregate(round, weights, results)
```
`cfg` (a `FitConfig`) carries what a mechanism may ask of a client: `mu` (FedProx), `c_global` (SCAFFOLD),
`local_idx` (FedPer), `probe` (confound-aware). A `FitResult` is tensors + `n` + scalar metrics, and that is all that
crosses the boundary. Tests check that nothing row-level can be in it.

## Which mechanisms really drop in, and which do not
| Tier | Mechanisms | What the user's model must offer | Works with a black-box `fit()/predict()` model? |
|---|---|---|---|
| 1, aggregation only | FedAvg, Adaptive (mu=0), ConfoundAware (mu=0), AgentPolicy (mu=0), FedPer | get/set weights as arrays; FedPer needs a backbone/head split; ConfoundAware needs per-sample nuisance features supplied by the site | Weights must be averageable arrays. Tree models (XGBoost, random forests) are not. |
| 2, changes the local training step | FedProx, SCAFFOLD, and Adaptive/Confound/Agent at the thesis default mu=0.01 | the client's own training loop must add a proximal term (FedProx) or a gradient correction (SCAFFOLD) | No. Needs a gradient-level hook, so a torch / numpy / JAX adapter, not an opaque library call |

So "drop in the model they already trained" is true for Tier 1. For Tier 2 the adapter has to reach into the training
loop. Federated learning is also a training procedure: an existing trained model can be the **starting point**
(`init_weights`), but it cannot be federated after the fact.

## Requirements that fedplug cannot remove (they come from averaging weights)
* Every site uses the same architecture and the same feature preprocessing. `clients_from_csvs` takes the shared
  `scaler` and `classes` explicitly for this reason.
* Weights must be float arrays of agreed shapes.
* Confound-aware needs someone to name the nuisance columns (scanner, site, protocol).

## What was verified (not just written)
* `tests/test_fedplug.py`: 22 unit tests, all passing, including: FedProx(mu=0) is FedAvg; agent gain 0 is
  fixed-weight FedProx; agent plans identical to `fl/agent_policy.py`; legacy confound probe identical to
  `live/fl_core.py`; SCAFFOLD round 1 is FedAvg and the server variate is the mean of client deltas; FedPer head never
  uploaded; **a second run on the same objects is identical to the first** (regression for the live-demo state-leak bug);
  constant-column scaling cannot overflow.
* `tests/check_vs_live_demo.py`: all seven mechanisms run on the live demo's eight hospitals and compared with the
  audited `live/live_run_results.json` over 15 rounds. Six match exactly (0.00 point gap). FedPer differs by up to
  1.38 points only because the live demo scores each hospital's model straight after local training, while fedplug scores
  the aggregated backbone with the hospital's own head; scoring the live way reproduces the live curve with a 0.0 gap.
* `examples/csv_demo.py`: the same mechanisms, unchanged, on eight label-skewed CSV sites. See the table below.

### CSV drop-in result (digits table, 8 sites, Dirichlet 0.3, 20 rounds x 2 epochs, 3 seeds, mean +- SD)
| Method | Test acc % |
|---|---|
| centralized (upper bound) | 96.11 +- 1.73 |
| local only (mean of sites) | 50.10 +- 2.03 |
| FedAvg | 92.04 +- 1.40 |
| FedProx | 91.94 +- 1.55 |
| Adaptive | 91.39 +- 1.73 |
| Confound-aware, thesis rule | 91.30 +- 1.12 |
| Confound-aware, chance-corrected (experimental) | 91.76 +- 0.85 |
| Agent policy | 92.22 +- 1.00 |
| FedPer (head personalised, scored on the global test) | 56.67 +- 3.81 |
| SCAFFOLD | 92.69 +- 1.79 |
| existing model alone (10% sample) | 80.28 +- 2.20 |
| FedAvg starting from that existing model | 93.52 +- 0.85 |

How to read it: every federated mechanism recovers most of the gap between local-only and centralized, and all the
aggregation variants are within one SD of each other, so **no mechanism is shown to be better than another** here (3 seeds
cannot separate them). The confound-aware rows are not a test of the idea: the one injected leaky column is easy and the
rule's effect is inside the noise. FedPer scores low because it is scored on the global test while each head
specialises to its own skewed site; its natural metric is accuracy on the site's own distribution, which this demo does not
report. Starting from the existing model ended 1.5 points above starting from scratch, which is about one SD, so it is
not shown to help.

## What this does NOT show
* Nothing here runs on real tabular business or clinical data: `digits` is a bundled pixel table chosen because it needs
  no download. It tests the plumbing and non-IID behaviour only.
* Not run against torch or scikit-learn models (torch is not installed in this Python).
* No networking, authentication, TLS or differential privacy; the in-process runner shares one machine.
* The agent policy's effect on accuracy is still unevaluated on real training.
* The chance-corrected confound probe is new and untested on the thesis data.

## Relationship to existing frameworks
Flower, NVIDIA FLARE, OpenFL and FedML already provide transport, scheduling and security. fedplug's value is the
mechanisms and their honest evaluation, so the intended path is to expose each `Strategy` as a plugin to one of those
rather than to replace them. Flower's strategy abstraction has the same shape (configure, then aggregate), but its
current API has not been checked here and no bridge has been written.

## Next steps (estimates; none started)
1. Torch adapter with FedProx / SCAFFOLD hooks, checked against `fl/local_train.py` and `fl/scaffold.py` on a tiny model: about 1 day.
2. scikit-learn adapter (Tier 1 for `SGDClassifier` / `LogisticRegression`): about 0.5 day.
3. Put the live demo's HTTP server and hospital processes on the `Strategy` / `FedClient` interfaces, so one set of
   mechanisms serves both the simulator and the containers: about 1 to 1.5 days.
4. Bridge to Flower or FLARE after reading their current APIs: about 1 to 2 days.
5. DP-SGD as a Tier 2 hook, reusing the accountant tests in `tests/`: about 1 day.
6. Run on one real tabular dataset from Paul or the supervisor's contacts, with the nuisance columns they name.
