# Live federated demo (8 hospital containers + server)

A running version of the thesis's federation: eight "hospitals" and one server exchange model updates over a real
network, and a browser dashboard shows each round as it happens.

```
 hospital-nickparvar â”€â”
 hospital-sartaj      â”‚   HTTP (long-poll task, POST update)
 hospital-cheng       â”œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â–º  server  â”€â”€â–º  dashboard  http://localhost:8080/
 hospital-utsw        â”‚   parameters + a few      â”‚        (same page the server hosts)
 hospital-openneuro   â”‚   scalars only            â””â”€ aggregates, evaluates on a shared test set
 hospital-upenn       â”‚
 hospital-remind      â”‚   each hospital generates its own images INSIDE its own container
 hospital-aomic â”€â”€â”€â”€â”€â”€â”˜   (no volumes, no shared files, nothing but the HTTP POST leaves)
```

## Run it

Easiest: double-click `START_DEMO.bat` in the project folder (starts Docker if needed, brings everything up, opens the
dashboard; add `-Local` to run without Docker) and `STOP_DEMO.bat` when done. `OPEN_REPLAY.bat` opens the replay dashboard.
The commands below do the same by hand.

With Docker (needs Docker Desktop / Docker Engine running):

```bash
cd live
docker compose up --build        # then open http://localhost:8080/
docker compose down              # stop and remove

# If Docker Desktop will not start with 'initializing Inference manager / Secrets Engine: listening on unix://...
# remove ...: The file cannot be accessed by the system', run start_docker.ps1 first (it moves the stale socket
# folders aside; nothing in Docker's data is touched). Fixed for good by updating Docker Desktop to 4.98.
```

Without Docker (same code, plain processes on localhost):

```bash
cd live
python run_local.py --latency-ms 350      # then open http://localhost:8080/
```

On the dashboard: pick one or more mechanisms, press **Run selected** (or **Run all 7**), and watch. Things worth trying:
run all seven and compare the curves; set the learning rate to 0.5 or 1.0 (in a test here FedAvg stayed near 94% while SCAFFOLD fell to about 74% and then 26%); run the agent
policy with participation 0.5 (only four hospitals train each round, chosen by the agent).

## What is real and what is a stand-in

Real: the separate processes/containers, the HTTP transport, the per-hospital local data that never leaves its
container, the byte counters (measured from the actual request bodies), and the aggregation rules: FedAvg, FedProx
(proximal term), FedPer (backbone averaged, head stays local), Adaptive (n x validation accuracy), Confound-aware
(client-side probe on nuisance features, weight n x max(0.2, 1 - probe accuracy), single-class hospitals neutral),
SCAFFOLD (control variates, option II, plain SGD) and the Agent policy (`agent_policy.py`, the same code as
`fl/agent_policy.py`).

Stand-in: the task. Images are 12x12 synthetic blobs for four classes and the model is a 144-32-4 MLP in numpy, so a round
takes milliseconds. The eight hospitals mirror the real partition (which hospital holds which classes, relative
sizes, 2D-public vs 3D-derived source, one scanner whose nuisance features track the label), but **accuracies from this
demo are not BiomedCLIP's and are not expected to reproduce the thesis**. For example, in a first full run here SCAFFOLD did
not diverge at the default learning rate (87% after 15 rounds), FedPer scored about 47% (most likely because the local heads of
the five single-class hospitals learn to predict their one class; the thesis's much smaller learning rate may have left them
nearly untrained, which is untested), and the confound-aware dampening hits multi-class hospitals for the same structural
reason the thesis found (probe accuracy is not chance-corrected).

Not in this demo: differential privacy (RQ3), the real data, any security (no TLS, no authentication), or a real privacy
guarantee. All containers run on one machine.

## Files

| file | role |
|---|---|
| `fl_core.py` | synthetic data, MLP, local-training step of each mechanism, aggregation rules, wire format (numpy only) |
| `hospital.py` | one hospital: registers, long-polls tasks, trains locally, posts updates |
| `server.py` | rounds, aggregation, evaluation, state API, hosts the dashboard (stdlib HTTP) |
| `agent_policy.py` | copy of `../fl/agent_policy.py` (keeps this folder a self-contained Docker build context) |
| `dashboard.html` | the live page (built by `assemble_dashboard.py` from `dashboard_body.html`, `dashboard_live.js` and the replay dashboard's styles) |
| `Dockerfile`, `docker-compose.yml` | one image, nine containers |
| `run_local.py` | the same thing without Docker |
| `test_live.py` | unit tests plus an end-to-end run of the real server and eight hospital processes |

Tests: `python test_live.py` (12 tests; the last one starts the real processes on a free port).

