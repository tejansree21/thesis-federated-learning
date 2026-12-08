"""Run the workbench on the CMS example without the web server and write the standalone HTML verdict.
    python workbench/make_example_report.py [--rounds 15] [--seeds 3] [--out workbench/example_cms_verdict.html] [--fair]
Quick mode (one setting for all methods) unless --fair. Needs cms/download_cms.py to have run. The result is an illustration of the tool, not the registered CMS study."""
import argparse, json, os, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from wb import data as D, demos as DEMO, job as J, runner as R
from wb.report import render_report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--fair", action="store_true"); ap.add_argument("--out", default=os.path.join(HERE, "example_cms_verdict.html"))
    a = ap.parse_args()
    built = DEMO.cms_example()
    if built is None: sys.exit("CMS data not found: run cms/download_cms.py first")
    files, sug = built
    sd = tempfile.mkdtemp(prefix="wb_example_")
    os.makedirs(os.path.join(sd, "files"))
    for n, df in files.items(): df.to_csv(os.path.join(sd, "files", n), index=False)
    spec = D.Spec.from_dict(dict(target=sug["target"], task=sug.get("task", "auto"), site_col=sug.get("site_col", ""), group_col=sug.get("group_col", ""),
                                 cat_cols=sug.get("cat_cols", []), drop_cols=[], nuis_cols=[]))
    cfg = dict(spec=spec.__dict__, model="mlp", hidden=64, batch=64, rounds=a.rounds, epochs=2, mu=0.01, lr=0.05, seeds=a.seeds, tune=bool(a.fair), mechanisms=None)
    json.dump(cfg, open(os.path.join(sd, "config.json"), "w")); os.makedirs(os.path.join(sd, "job"))
    J.run_job(sd)
    res = json.load(open(os.path.join(sd, "results.json")))
    open(a.out, "w", encoding="utf-8").write(render_report(res))
    print("wrote", a.out, "| mode:", "fair" if a.fair else "quick", "| rounds", a.rounds, "| seeds", a.seeds)
    shutil.rmtree(sd, ignore_errors=True)


if __name__ == "__main__":
    main()
