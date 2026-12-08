# fedplug workbench

A local web app that runs the thesis's federated mechanisms (fedplug) on **your** sites' data and gives an honest verdict. Audience: supervisors and examiners.

Run it:

```
python workbench/server.py            # prints http://127.0.0.1:8765/#<token>; open that exact link
```

Everything stays on this machine: the server listens on 127.0.0.1 only, every API call needs the per-launch token, uploads live in `workbench/sessions/` (git-ignored) and "Delete my data" removes them.

## What you do
1. **Add data.** One CSV per site, or one CSV with a column naming the site. Optionally a starting-weights `.npz` (arrays `w0, w1, ...` in tensor order; MLP: W1, b1, W2, b2; linear: W, b). Or load an example (two synthetic sets, and a 20% sample of the real public CMS inpatient-payment data if `cms/download_cms.py` has been run).
2. **Describe and check.** Target, task (auto-detected), optional group column (whole groups held out as an "unseen groups" test), column roles, model (MLP or linear). The check reports whether federated averaging is possible (same columns, one label vocabulary, usable features, missing values, tiny sites), profiles the sites (size imbalance, label shift, feature shift), and compares your weights' shapes with what the features need.
3. **Run.** Pick mechanisms. **Fair mode** (default) tunes learning rate and rounds per method family on validation rows (never test rows); **quick mode** uses one setting for all. The tool measures a round and estimates the time first.
4. **Read the verdict.** Headline, findings (each with a status icon and label), a dot plot of every method against a trivial/lookup baseline, paired differences with 95% intervals, a per-site heatmap against the baseline, the settings used, caveats, and **what not to conclude**. Every chart has a table view. Export: standalone HTML report, JSON, per-site CSV.

## What it will and will not claim
- It runs the **real fedplug strategies** (FedAvg, FedProx, Adaptive, Agent policy, FedPer, SCAFFOLD, and the confound-aware probe when you name nuisance columns); it does not re-implement them.
- Every method is shown against a **simple baseline that needs no training** (majority class or training mean, or the best single-categorical-column lookup, whichever is better on validation). A trained method that does not clearly beat it is flagged. (On the thesis CMS study, a per-DRG lookup matched the neural network.)
- A difference is "reliably better" only if the 95% bootstrap interval excludes 0 **and** at least 80% of seeds agree. With 8 or more sites the bootstrap resamples sites; with fewer it resamples test rows and says so.
- **Not a privacy test.** It is a single-process simulation: no network, authentication or differential privacy. Shared preprocessing is fitted on pooled training rows, which a real deployment cannot do without a public reference.
- Uploaded weights are a **starting point**: federated training is a procedure, a trained model cannot be federated after the fact. Weights must match the architecture and feature layout; a mismatch is refused with the expected shapes.
- FedPer needs a body/head split, so it is MLP-only. Confound-aware is classification-only and needs nuisance columns.
- Seeds vary initial weights and batch order, not the data split.

## Safety of uploads
CSV text only (pandas) and numeric `.npz` arrays loaded with `allow_pickle=False` (never pickle or `.pt`); size caps (300 MB per CSV, 100 MB weights, 200 sites, 1M rows, 500 columns); session ids are random and validated; file names are sanitised; training runs in a separate process.

## Layout
`server.py` (API) · `wb/data.py` (contract checks, preprocessing, splits, profile) · `wb/runner.py` (training and evaluation, uses fedplug) · `wb/job.py` (tuning, parallel runs, comparisons) · `wb/stats.py` (paired bootstrap) · `wb/verdict.py` (plain-language findings) · `wb/report.py` (standalone report) · `static/` (UI) · `tests/` (data, end-to-end, server security).
Tests: `python -m pytest workbench/tests fedplug/tests`.
