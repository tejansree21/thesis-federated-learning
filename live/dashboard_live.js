/* ------------------------------------------------------------------ live page */
const MECHS = [
  { id: "fedavg", name: "FedAvg", color: "var(--s1)" }, { id: "fedprox", name: "FedProx", color: "var(--s2)" },
  { id: "fedper", name: "FedPer", color: "var(--s3)" }, { id: "adaptive", name: "Adaptive weighting", color: "var(--s4)" },
  { id: "confound", name: "Confound-aware", color: "var(--s5)" }, { id: "scaffold", name: "SCAFFOLD", color: "var(--s6)" },
  { id: "agent", name: "Agent policy", color: "var(--s7)" }];
const MC = Object.fromEntries(MECHS.map(m => [m.id, m]));
const selected = new Set(["fedavg"]);
let S = null, lastChartKey = "", built = false;
const NET = { cx: 320, cy: 215, rx: 230, ry: 150 };
const ORDER = ["kaggle_nickparvar", "kaggle_sartaj_br35h", "cheng_figshare", "utsw_glioma", "openneuro_eu_gbm", "upenn_gbm_train", "remind_glioma", "aomic_notumor"];
const POS = Object.fromEntries(ORDER.map((id, i) => { const a = -Math.PI / 2 + i * 2 * Math.PI / ORDER.length; return [id, { x: NET.cx + NET.rx * Math.cos(a), y: NET.cy + NET.ry * Math.sin(a) }]; }));
const PH_LABEL = { idle: "idle", broadcast: "model sent", received: "got model", training: "training", uploaded: "uploaded", skipped: "sitting out", dropped: "timed out" };

function buildNet() {
  const svg = $("#net"); svg.replaceChildren();
  for (const id of ORDER) svg.append(el("line", { id: "e-" + id, class: "edge", x1: NET.cx, y1: NET.cy, x2: POS[id].x, y2: POS[id].y, stroke: "var(--s1)", "stroke-width": 3, "stroke-linecap": "round", opacity: .6 }));
  svg.append(el("rect", { x: NET.cx - 62, y: NET.cy - 34, width: 124, height: 68, rx: 12, fill: "var(--surface)", stroke: "var(--ink)", "stroke-width": 2 }),
    el("text", { x: NET.cx, y: NET.cy - 9, "text-anchor": "middle", style: { fontSize: "13px", fontWeight: 600, fill: "var(--ink)" } }, "Server"),
    el("text", { id: "srvTxt", x: NET.cx, y: NET.cy + 12, "text-anchor": "middle", style: { fontSize: "12px" } }, ""));
  for (const id of ORDER) {
    const p = POS[id], g = el("g", {});
    g.append(el("circle", { id: "n-" + id, class: "node", cx: p.x, cy: p.y, r: 24, fill: "var(--surface)", stroke: "var(--ink)", "stroke-width": 1.5 }),
      el("text", { id: "t-" + id, x: p.x, y: p.y + 4, "text-anchor": "middle", style: { fontSize: "11px", fontWeight: 600, fill: "var(--ink)" } }, ""),
      el("text", { id: "l-" + id, x: p.x, y: p.y < NET.cy - 20 ? p.y - 32 : p.y + 42, "text-anchor": "middle", style: { fontSize: "11.5px" } }, id));
    svg.append(g);
  }
  const key = (t, style) => el("span", {}, el("i", { class: "dot", style: { border: "1.5px solid var(--ink)", ...style } }), t);
  $("#netLegend").replaceChildren(key("idle", { background: "var(--surface)" }), key("training", { background: "var(--s4)" }), key("uploaded", { background: "var(--q1)" }),
    key("sitting out this round", { background: "var(--surface)", borderStyle: "dashed" }), key("timed out", { background: "var(--surface)", borderColor: "var(--crit)" }));
  built = true;
}

function updateNet() {
  if (!built) buildNet();
  const cur = S.current, col = cur ? MC[cur.mechanism].color : "var(--s1)";
  const last = cur && S.runs[cur.mechanism] ? S.runs[cur.mechanism].history[0] : null;
  const shares = last ? last.shares : null;
  $("#srvTxt").textContent = cur ? `${MC[cur.mechanism].name} · round ${cur.round}/${cur.rounds}` : (S.registered < S.expected ? `${S.registered}/${S.expected} connected` : "ready");
  for (const id of ORDER) {
    const h = S.hospitals[id], e = $("#e-" + id), n = $("#n-" + id), t = $("#t-" + id), l = $("#l-" + id);
    const ph = h ? h.phase : "offline";
    e.setAttribute("stroke", col);
    e.setAttribute("stroke-width", (1.5 + (shares && shares[id] ? shares[id] * 34 : 0.06 * 34)).toFixed(1));
    e.setAttribute("class", "edge" + (ph === "broadcast" || ph === "received" ? " down" : ph === "uploaded" && cur && cur.phase !== "broadcast" ? " up" : ""));
    n.setAttribute("class", "node " + (ph === "training" ? "training" : ph === "skipped" ? "skipped" : ph === "dropped" ? "dropped" : ""));
    n.setAttribute("fill", ph === "uploaded" ? "var(--q1)" : ph === "training" ? "var(--s4)" : h ? "var(--surface)" : "var(--grid)");
    t.textContent = shares && shares[id] !== undefined && h && cur ? `${(shares[id] * 100).toFixed(0)}%` : "";
    l.textContent = h ? h.label : id;
  }
}

function kpis() {
  const cur = S.current, run = cur ? S.runs[cur.mechanism] : null;
  const lastRun = run || Object.values(S.runs).slice(-1)[0];
  const acc = lastRun && lastRun.acc.length ? lastRun.acc[lastRun.acc.length - 1] : null;
  const loss = lastRun && lastRun.loss.length ? lastRun.loss[lastRun.loss.length - 1] : null;
  const items = [["Hospitals connected", `${S.registered}/${S.expected}`], ["Latest accuracy", acc === null ? "—" : fmt(acc) + "%"],
    ["Latest test loss", lastRun && lastRun.acc.length ? (loss === null ? "n/a or NaN" : fmt(loss, 2)) : "—"]];
  $("#kpis").replaceChildren(...items.map(([k, v]) => el("div", {}, el("div", { class: "v" }, v), el("div", { class: "k" }, k))));
}

function table() {
  const cur = S.current, mech = cur ? cur.mechanism : (Object.keys(S.runs).slice(-1)[0] || null);
  const extraH = mech === "adaptive" ? "Val acc" : mech === "confound" ? "Dampening" : mech === "fedper" ? "Own-head acc" : mech === "scaffold" ? "Local steps" : "";
  $("#tbl thead").replaceChildren(el("tr", {}, el("th", {}, "Hospital"), el("th", {}, "State"), el("th", { class: "num" }, "Share"), el("th", { class: "num" }, "Train loss"),
    extraH ? el("th", { class: "num" }, extraH) : null, el("th", { class: "num" }, "Sent up")));
  let totUp = 0, totImgs = 0;
  $("#tbl tbody").replaceChildren(...ORDER.map(id => {
    const h = S.hospitals[id];
    if (!h) return el("tr", {}, el("td", {}, id), el("td", { colspan: 5 }, "offline"));
    totUp += h.bytes_up; totImgs += h.n;
    const l = h.last || {};
    let extra = "";
    if (mech === "adaptive" && l.val_acc !== undefined) extra = fmt(l.val_acc * 100) + "%";
    if (mech === "confound" && l.dampening !== undefined) extra = l.dampening === null ? "—" : l.dampening.toFixed(2);
    if (mech === "fedper" && l.personal_acc !== undefined) extra = fmt(l.personal_acc * 100) + "%";
    if (mech === "scaffold" && l.steps !== undefined) extra = l.steps;
    return el("tr", {}, el("td", {}, h.label, el("div", { class: "note" }, `${h.n} local images · ${h.classes.join(", ")}`)),
      el("td", {}, el("span", { class: "ph " + h.phase }, PH_LABEL[h.phase] || h.phase)),
      el("td", { class: "num" }, l.share !== undefined ? (l.share * 100).toFixed(1) + "%" : "—"),
      el("td", { class: "num" }, l.train_loss !== undefined ? (l.train_loss === null ? "NaN" : l.train_loss.toFixed(3)) : "—"),
      extraH ? el("td", { class: "num" }, extra) : null, el("td", { class: "num" }, (h.bytes_up / 1024).toFixed(0) + " KB"));
  }));
  $("#ledger").textContent = `Privacy ledger: ${(totUp / 1024).toFixed(0)} KB of model parameters sent up in this run; raw images sent: 0 of ${totImgs} (they never leave their container).`;
}

function chart() {
  const runs = S.runs, ms = MECHS.filter(m => runs[m.id] && runs[m.id].acc.length);
  const maxR = Math.max(15, ...ms.map(m => runs[m.id].cfg.rounds));
  const key = JSON.stringify(ms.map(m => [m.id, runs[m.id].acc.length, runs[m.id].acc[runs[m.id].acc.length - 1]]));
  if (key === lastChartKey) return;
  lastChartKey = key;
  if (!ms.length) { $("#accChart").replaceChildren(el("p", { class: "note" }, "No runs yet: choose mechanisms above and press Run.")); $("#accLegend").replaceChildren(); $("#accTable").replaceChildren(); return; }
  const series = ms.map(m => ({ id: m.id, name: m.name, color: m.color, pts: runs[m.id].acc.map((a, i) => ({ x: i + 1, y: a })) }));
  const step = maxR > 20 ? 5 : maxR > 10 ? 2 : 1;
  lineChart($("#accChart"), { label: "Global accuracy by round", series, xmin: 1, xmax: maxR, xticks: Array.from({ length: Math.floor((maxR - 1) / step) + 1 }, (_, i) => 1 + i * step),
    ymin: 0, ymax: 100, yticks: [0, 25, 50, 75, 100], ylabel: "Accuracy (%)", yfmt: v => v + "%", tfmt: y => fmt(y) + "%" });
  legend($("#accLegend"), series.map(s => ({ name: s.name, color: s.color })));
  dataTable($("#accTable"), ["Round", ...series.map(s => s.name)], Array.from({ length: Math.max(...series.map(s => s.pts.length)) }, (_, i) => [i + 1, ...series.map(s => s.pts[i] ? fmt(s.pts[i].y) + "%" : "")]));
}

function render() {
  const cur = S.current, ready = S.registered >= S.expected;
  $("#statusTxt").textContent = !ready ? `Waiting for hospitals: ${S.registered}/${S.expected} connected` :
    cur ? `Running ${MC[cur.mechanism].name}, round ${cur.round}/${cur.rounds} (${cur.phase})${S.queue.length ? `, ${S.queue.length} more queued` : ""}` : "All hospitals connected. Ready.";
  $("#startBtn").disabled = !ready || !selected.size; $("#allBtn").disabled = !ready;
  updateNet(); kpis(); table(); chart();
  $("#log").textContent = S.log.join("\n");
}

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.json();
}
function params() {
  return { rounds: +$("#inRounds").value, epochs: +$("#inEpochs").value, lr: +$("#inLr").value, delay_ms: +$("#inDelay").value, participation: +$("#inPart").value };
}
$("#mechBtns").replaceChildren(...MECHS.map(m => {
  const b = el("button", { type: "button", "aria-pressed": String(selected.has(m.id)) }, el("i", { class: "dot", style: { background: m.color } }), m.name);
  b.addEventListener("click", () => { selected.has(m.id) ? selected.delete(m.id) : selected.add(m.id); b.setAttribute("aria-pressed", String(selected.has(m.id))); render(); });
  return b;
}));
$("#startBtn").addEventListener("click", () => api("/api/start", { ...params(), mechanisms: MECHS.filter(m => selected.has(m.id)).map(m => m.id) }));
$("#allBtn").addEventListener("click", () => api("/api/start", { ...params(), mechanisms: MECHS.map(m => m.id) }));
$("#stopBtn").addEventListener("click", () => api("/api/stop", {}));
$("#resetBtn").addEventListener("click", () => { lastChartKey = ""; api("/api/reset", {}); });

const themeBtn = $("#themeBtn"); let theme = "auto";
try { theme = localStorage.getItem("flTheme") || "auto"; } catch (e) { /* storage blocked */ }
{ const qp = new URLSearchParams(location.search), t = qp.get("theme"); if (["light", "dark"].includes(t)) theme = t;
  const only = qp.get("only");     // ?only=<section id>: show just that card (used to render figures)
  if (only) document.querySelectorAll("section.card, header, footer, .banner").forEach(e => { if (e.id !== only) e.style.display = "none"; }); }
function applyTheme() { theme === "auto" ? document.documentElement.removeAttribute("data-theme") : document.documentElement.setAttribute("data-theme", theme); themeBtn.textContent = "Theme: " + theme; }
themeBtn.addEventListener("click", () => { theme = theme === "auto" ? "light" : theme === "light" ? "dark" : "auto"; try { localStorage.setItem("flTheme", theme); } catch (e) { /* ignore */ } applyTheme(); lastChartKey = ""; });
applyTheme();

async function poll() {
  try { S = await api("/api/state"); render(); }
  catch (e) { $("#statusTxt").textContent = "Server unreachable. Retrying…"; }
  setTimeout(poll, 250);
}
poll();
