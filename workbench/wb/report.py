"""Standalone, self-contained HTML report: the same renderer as the app, with the results embedded. No network, no external files."""
import json
import os
import time

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "static")


def render_report(res):
    css = open(os.path.join(STATIC, "style.css"), encoding="utf-8").read()
    js = open(os.path.join(STATIC, "results.js"), encoding="utf-8").read()
    data = json.dumps(res).replace("</", "<\\/")
    m = res["meta"]
    title = f"fedplug report: {m['task']}, {m['n_sites']} sites"
    stamp = time.strftime("%Y-%m-%d %H:%M")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{css}</style></head><body><div class="wrap">
<header class="top"><div><h1>fedplug comparison report</h1>
<p class="sub">Generated {stamp} by the fedplug workbench. A single-machine simulation of federated training: it describes how mechanisms behave on this data's heterogeneity, it is not a privacy, security or clinical validation. Read "What not to conclude" at the end.</p></div></header>
<section class="card" id="results"></section></div>
<script type="application/json" id="data">{data}</script><script>{js}</script>
<script>WBResults.render(document.getElementById('results'), JSON.parse(document.getElementById('data').textContent));</script>
</body></html>"""
