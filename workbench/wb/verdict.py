"""Turns the numbers into plain statements, and always says what NOT to conclude. No statement is made that the comparisons do not support."""
import math

PRACTICAL = 0.02      # a "supported" difference smaller than 2% of the baseline bar's metric is called negligible


def _fmt(task, x):
    return f"{x:.4f}" if task == "regression" else f"{100 * x:.2f} percentage points"


def build(res):
    """res: the results dict from job.aggregate (methods, comparisons, meta). Returns dict(headline, findings, caveats, not_to_conclude)."""
    meta, M, C = res["meta"], res["methods"], res["comparisons"]
    task, which = meta["task"], "test"
    unit = "error rate" if task == "classification" else f"RMSE ({meta.get('target', 'target')} units)"
    f, caveats = [], []
    bar = meta["bar"]
    bar_val = M[bar]["test"]["macro_mean"] if "test" in M[bar] else float("nan")
    scale = abs(bar_val) if bar_val and not math.isnan(bar_val) else 1.0
    key = lambda a, b, w=which: f"{a}|{b}|{w}"  # noqa: E731
    mech = [m for m in meta["mechanisms"] if m in M and M[m].get("status") == "ok"]
    failed = [m for m in meta["mechanisms"] if m in M and M[m].get("status") != "ok"]

    # 1. informativeness: does anything beat the bar?
    lines, beaten, tied = [], [], []
    for m in mech + (["centralised"] if M.get("centralised", {}).get("status") == "ok" else []):
        c = C.get(key(m, bar))
        if not c:
            continue
        if c["supported"] and c["mean"] < 0:
            beaten.append(m)
        else:
            tied.append((m, c))
    bar_label = M[bar]["label"]
    if mech:
        if not beaten:
            f.append(dict(id="bar", level="bad", title="No federated method clearly beat the simple baseline",
                          text=f"The baseline '{bar_label}' needs no training. None of the trained methods was reliably better than it ({unit}). On these features the model adds little beyond the baseline, so differences between mechanisms are differences in how well they imitate a lookup."))
        elif len(beaten) < len(mech):
            f.append(dict(id="bar", level="warn", title="Some methods beat the simple baseline, some did not",
                          text=f"Better than '{bar_label}': {', '.join(M[m]['label'] for m in beaten)}. Not clearly better: {', '.join(M[m]['label'] for m, _ in tied)}."))
        else:
            f.append(dict(id="bar", level="good", title="Every trained method beat the simple baseline",
                          text=f"All methods improved on '{bar_label}' with a confidence interval excluding zero."))
    # 2. federation versus local-only
    if "local" in M and M["local"].get("status") == "ok" and mech:
        better = [m for m in mech if (C.get(key(m, "local")) or {}).get("supported") and C[key(m, "local")]["mean"] < 0]
        worse = [m for m in mech if (C.get(key(m, "local")) or {}).get("supported") and C[key(m, "local")]["mean"] > 0]
        if better:
            f.append(dict(id="local_better", level="good", title="Some federated methods beat each site training alone",
                          text=f"{', '.join(M[m]['label'] for m in better)} {'was' if len(better) == 1 else 'were'} reliably better than local-only training."))
        if worse:
            f.append(dict(id="local_worse", level="bad", title="Some federated methods were worse than each site training alone",
                          text=f"Reliably worse than local-only training: {', '.join(M[m]['label'] for m in worse)}. Sites may be better off alone with those methods on this data (for example when sites define the target differently), or the training budget may be too small for them."))
        if not better and not worse:
            f.append(dict(id="local", level="info", title="Federating and local-only training are not clearly different",
                          text="No federated method was reliably better or worse than local-only training."))
    # 3. mechanisms versus FedAvg
    if "fedavg" in mech:
        wins, losses, negl, ties = [], [], [], []
        for m in mech:
            if m == "fedavg":
                continue
            c = C.get(key(m, "fedavg"))
            if not c:
                continue
            if not c["supported"]:
                ties.append(m)
            elif abs(c["mean"]) < PRACTICAL * scale:
                negl.append((m, c))
            elif c["mean"] < 0:
                wins.append((m, c))
            else:
                losses.append((m, c))
        for m, c in wins:
            f.append(dict(id=f"win_{m}", level="good", title=f"{M[m]['label']} beat plain averaging",
                          text=f"{_fmt(task, -c['mean'])} lower {unit} than FedAvg (95% CI {_fmt(task, c['lo'])} to {_fmt(task, c['hi'])}; {c['agree']}/{c['n_seeds']} seeds agree)."))
        for m, c in losses:
            f.append(dict(id=f"loss_{m}", level="bad", title=f"{M[m]['label']} was worse than plain averaging",
                          text=f"{_fmt(task, c['mean'])} higher {unit} than FedAvg (95% CI {_fmt(task, c['lo'])} to {_fmt(task, c['hi'])}; {c['agree']}/{c['n_seeds']} seeds agree)."))
        if negl:
            f.append(dict(id="negl", level="info", title="Statistically detectable but practically negligible differences from FedAvg",
                          text=f"{', '.join(M[m]['label'] for m, _ in negl)}: the difference from FedAvg is under {int(PRACTICAL * 100)}% of the baseline's {unit}."))
        if ties:
            f.append(dict(id="ties", level="info", title="No reliable difference from FedAvg",
                          text=f"{', '.join(M[m]['label'] for m in ties)} could not be told apart from FedAvg."))
        if not wins and not losses:
            headline = "No mechanism was reliably better than plain averaging (FedAvg) on this federation."
        else:
            headline = (f"{', '.join(M[m]['label'] for m, _ in wins)} improved on FedAvg" if wins else "") + ("; " if wins and losses else "") + \
                       (f"{', '.join(M[m]['label'] for m, _ in losses)} did worse than FedAvg" if losses else "") + "."
    else:
        headline = "FedAvg was not part of this run, so mechanisms were not compared with the standard reference."
    # 4. gap to centralised
    if "fedavg" in mech and "centralised" in M and M["centralised"].get("status") == "ok":
        c = C.get(key("fedavg", "centralised"))
        if c:
            f.append(dict(id="central", level="info" if not c["supported"] else "warn", title="Gap between FedAvg and centralised training",
                          text=f"FedAvg minus centralised: {_fmt(task, c['mean'])} (95% CI {_fmt(task, c['lo'])} to {_fmt(task, c['hi'])}). "
                               + ("Centralised training pools the raw data, which a real federation cannot do; it is an upper reference, not a rival."
                                  + (" Part of a positive gap can be optimisation budget: averaging many clients takes far fewer effective steps than centralised passes." if not meta["tuned"] else ""))))
    if failed:
        f.append(dict(id="failed", level="bad", title="Some methods failed to train",
                      text="; ".join(f"{M[m]['label']}: {M[m].get('status')}" for m in failed) + ". A failure is a result for that configuration, not something to hide."))
    # caveats
    if not meta["tuned"]:
        caveats.append("Quick mode: every method used the same learning rate and number of rounds. A method that needs more rounds or a different learning rate can look worse than it is. Re-run in fair mode before drawing conclusions.")
    if meta.get("primary_metric") == "pooled":
        caveats.append(f"Only {meta['n_sites']} sites with enough test rows: the comparisons and intervals use the error over all test rows pooled (resampling rows, not sites), so they say nothing about how a new site would behave.")
    if meta["n_seeds"] < 3:
        caveats.append("Fewer than 3 seeds: the seed-agreement check is not meaningful.")
    if meta.get("excluded_sites"):
        caveats.append(f"Sites left out of the macro averages for having too few test rows: {', '.join(meta['excluded_sites'][:8])}.")
    if meta["seed_scope"]:
        caveats.append(meta["seed_scope"])
    not_to = ["This is a single-machine simulation of the protocol: it shows how the mechanisms behave on your data's heterogeneity, not that any data was protected, and no network, authentication or differential privacy was involved.",
              "The shared preprocessing was fitted on the pooled training rows, which a real deployment cannot do without a public reference or a federated statistics step.",
              "A mechanism that wins here is not shown to win on other data: on the thesis's CMS study the ranking of mechanisms reversed between two feature sets.",
              "Nothing here is a clinical, financial or regulatory validation."]
    if task == "classification":
        not_to.append("Error rate treats every mistake equally; if your costs are unequal, look at the per-site breakdown and consider a cost-aware metric before choosing a method.")
    return dict(headline=headline, findings=f, caveats=caveats, not_to_conclude=not_to)
