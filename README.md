# Artefact: Explainable Federated Learning for Multi-Cancer Detection

MSc in Artificial Intelligence, National College of Ireland. Student 24318116 (Tejan Sree Chowdary Challa). Supervisor: Anderson Simiscuka. Portfolio due 10 December 2026.

This package accompanies the research report and the Configuration Manual. The manual is the full guide (installation, every command, expected outputs, troubleshooting); this file is the short version.

## What is here

| Folder | What it is |
|---|---|
| `fl/` | Brain-MRI federated harness: eight clients, six aggregation mechanisms, DP-SGD sweep, explanation-fidelity test. `fl/history/` holds the 25 logged runs |
| `data/` | Client partition, 300-scan evaluation manifest, scoring scripts, RQ1 results, client-overlap check |
| `fedplug/` | Model-agnostic plug-in layer for the same mechanisms, with tests |
| `cms/` | Pre-registered Medicare payment case study: pre-registration, deviations, scripts, all result files |
| `viz/` | Replay dashboard of the logged brain runs (`replay_dashboard.html`, one self-contained page) |
| `live/` | Live demonstration: one server and eight hospital processes exchanging updates over HTTP |
| `workbench/` | fedplug workbench: runs the mechanisms on your own CSVs and writes a verdict (this is the "CMS dashboard") |
| `tests/` | Brain-harness tests |
| `writing/` | The long thesis draft that `audit_v2_numbers.py` checks against the result files. **Only in the zip uploaded to Moodle, not in the public repository** (the draft is unpublished) |
| `submission/` | Sources that rebuild the report and manual, and `report/stats_tests.py` |

## What you can run, and what it needs

| Level | Needs | Gives you |
|---|---|---|
| 0 | Python 3.11 only, a few minutes | Every number in the report recomputed from the stored result files; the replay dashboard; the CMS analyses; the unit tests |
| 1 | Level 0 plus internet access (public CMS files) | The CMS study (about 50 minutes on a CPU), the live demonstration, the workbench |
| 2 | A GPU (8 GB) and the image collections | Repeating the brain training (3 to 4 hours per 15-round run). Documented in the manual; **not** runnable from this package alone |

The brain images, model checkpoints and raw CMS downloads are not included (size and licence). The manual lists where each public data source comes from.

## Quick start (Windows, PowerShell, from this folder)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-core.txt

python audit_v2_numbers.py                    # needs writing\ (Moodle zip only); expect: 144 PASS, 12 CHECK, 0 FAIL, 156 checks
python submission\report\stats_tests.py       # significance tests quoted in the report
python viz\build_replay_dashboard.py          # rebuilds viz\replay_dashboard.html
python -m pytest workbench\tests fedplug\tests -q
```

Open the dashboards:

```powershell
.\OPEN_REPLAY.bat                             # replay dashboard, no server needed
cd live; python run_local.py --latency-ms 350 # then open http://localhost:8080/  (Docker is not required)
python workbench\server.py                    # then open the exact address it prints, including the #token
```

The workbench's CMS example needs `python cms\download_cms.py` and `python cms\prepare_cms.py` first (Level 1).

## Where the dashboards are published

| Item | Link |
|---|---|
| Artefact package (this repository) | https://github.com/tejansree21/thesis-federated-learning |
| Replay dashboard (brain experiments) | https://tejansree21.github.io/thesis-federated-learning/replay_dashboard.html |
| CMS dashboard: exported verdict of the fedplug workbench on the CMS example (static page; the live workbench runs locally, see above) | https://tejansree21.github.io/thesis-federated-learning/cms_example.html |

## What to read the results with

- The federated brain study has **three seeds** per mechanism and no per-method tuning; "tied" means the mechanisms cannot be separated, not that they are equal.
- Two of the nine data sources overlap: 3,127 of 5,600 images of the Nickparvar client are byte-identical to files in the Sartaj+Br35H client, and 10 of the 120 2D evaluation images are exact copies of training images (`data/check_client_overlap.py`, `data/client_overlap_check.json`). The 2D accuracies are probably optimistic.
- The live demonstration uses a small synthetic task. It demonstrates the protocol and the aggregation rules, not the thesis accuracies, and it has no security and no differential privacy.
- The CMS case study was pre-registered (`cms/PREREGISTRATION.md`); later changes are in `cms/DEVIATIONS.md`; the tuned comparison is exploratory (`cms/EXPLORATORY_BUDGET.md`).

## Versions

Python 3.11.9. Level 0 and 1 packages are pinned in `requirements-core.txt`. Level 2 packages (torch 2.10.0+cu126, open_clip_torch 3.3.0, opacus 1.6.0) are in `requirements-brain.txt`. Checked on Windows 11 on 2026-12-08. The `.bat`/`.ps1` launchers and the `.sh` orchestration scripts were only used on Windows (the `.sh` files need Git Bash).
