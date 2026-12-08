"""
One-off assembler: builds live/dashboard.html from the replay dashboard's CSS + chart helpers (viz/template.html) and
the live-specific page below, so both pages look and behave the same. The generated dashboard.html is what the
server serves; edit it directly afterwards (re-running this overwrites it).
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
tpl = open(os.path.join(HERE, "..", "viz", "template.html"), encoding="utf-8").read()
css = re.search(r"<style>(.*?)</style>", tpl, re.S).group(1)
js = re.search(r"<script>(.*)</script>", tpl, re.S).group(1)
helpers = js[js.index("/* ------------------------------------------------------------------ helpers */"):
             js.index("/* ------------------------------------------------------------------ stage")]
# the helpers reference DATA / state of the replay page; the live page defines its own, so drop those lines
helpers = re.sub(r"^const (SLOT|MECH|CLIENT|REAL|ROUNDS|state) = .*\n", "", helpers, flags=re.M)
helpers = helpers.replace("function run(mech, seed) { return DATA.runs[mech][mech === \"agent\" ? \"sim\" : seed]; }\n", "")
body = open(os.path.join(HERE, "dashboard_body.html"), encoding="utf-8").read()
live_js = open(os.path.join(HERE, "dashboard_live.js"), encoding="utf-8").read()
out = body.replace("/*__CSS__*/", css).replace("/*__HELPERS__*/", helpers).replace("/*__LIVE__*/", live_js)
open(os.path.join(HERE, "dashboard.html"), "w", encoding="utf-8").write(out)
print("wrote dashboard.html", len(out) // 1024, "KB")
