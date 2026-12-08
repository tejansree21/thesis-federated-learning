/* fedplug workbench front end: upload -> describe and check -> configure and run -> results. Talks only to this machine's server. */
(function () {
  'use strict';
  const TOKEN = decodeURIComponent(location.hash.slice(1));
  const $ = (s, r) => (r || document).querySelector(s);
  const esc = WBResults.esc;
  const S = { sid: null, columns: [], files: [], insp: null, results: null, suggested: null, poll: null };
  const DESC = {
    fedavg: 'Averages the sites\' updates, weighted by data size. The standard reference.',
    fedprox: 'Adds a pull toward the current global model during each site\'s local training.',
    adaptive: 'Weights each site by its own local validation score.',
    agent: 'Rebalances which sites count so each site is represented equally.',
    fedper: 'Shares the body of the network; every site keeps its own output layer. Neural network only.',
    scaffold: 'Corrects each site\'s drift using control variates. Can be unstable.',
    confound_thesis: 'Down-weights sites whose nuisance columns predict the label (the thesis rule). Needs nuisance columns.',
    confound_cc: 'Same idea with a chance-corrected probe. Experimental, not validated. Needs nuisance columns.'
  };
  const SLOT = { fedavg: 1, fedprox: 2, adaptive: 3, agent: 4, fedper: 5, scaffold: 6, confound_thesis: 7, confound_cc: 8 };

  async function api(path, opt) {
    opt = opt || {};
    const headers = Object.assign({ 'X-WB-Token': TOKEN }, opt.headers || {});
    let body = opt.body;
    if (body && !(body instanceof Blob) && typeof body === 'object') { body = JSON.stringify(body); headers['Content-Type'] = 'application/json'; }
    const r = await fetch('/api' + path, { method: opt.method || (body ? 'POST' : 'GET'), headers, body });
    if (!r.ok) {
      let msg = r.statusText; try { const j = await r.json(); msg = j.detail || j.error || msg; } catch (e) { /* not json */ }
      throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
    }
    return opt.raw ? r : r.json();
  }
  function say(el, text, cls) { el.textContent = text; el.className = 'note ' + (cls || ''); }
  function fmtTime(s) { if (!isFinite(s)) return '?'; if (s < 90) return Math.round(s) + ' s'; if (s < 5400) return Math.round(s / 60) + ' min'; return (s / 3600).toFixed(1) + ' h'; }
  const unlock = (id, on) => $('#' + id).classList.toggle('locked', !on);

  // ------------------------------------------------------------ theme and wipe
  function theme() {
    const b = $('#themeBtn'); const order = ['auto', 'light', 'dark'];
    let cur = 'auto'; try { cur = localStorage.getItem('wb-theme') || 'auto'; } catch (e) { /* storage blocked */ }
    function apply(t) { if (t === 'auto') document.documentElement.removeAttribute('data-theme'); else document.documentElement.setAttribute('data-theme', t); b.textContent = 'Theme: ' + t; }
    apply(cur);
    b.addEventListener('click', () => { cur = order[(order.indexOf(cur) + 1) % 3]; apply(cur); try { localStorage.setItem('wb-theme', cur); } catch (e) { /* ignore */ } });
    $('#wipeBtn').addEventListener('click', async () => {
      if (!S.sid || !confirm('Delete this session and every file you uploaded from this machine?')) return;
      try { await api('/session/' + S.sid, { method: 'DELETE' }); } catch (e) { /* already gone */ }
      try { sessionStorage.removeItem('wb-sid'); } catch (e) { /* ignore */ }
      location.reload();
    });
  }

  // ------------------------------------------------------------ step 1: data
  function renderFiles() {
    const t = $('#fileList');
    if (!S.files.length) { t.innerHTML = ''; return; }
    t.innerHTML = `<table class="files"><thead><tr><th>File</th><th>Size</th><th></th></tr></thead><tbody>${S.files.map((f) => `<tr><td>${esc(f.name)}</td><td>${(f.bytes / 1024).toFixed(0)} KB</td><td><button class="link" data-rm="${esc(f.name)}">remove</button></td></tr>`).join('')}</tbody></table>`;
    t.querySelectorAll('[data-rm]').forEach((b) => b.addEventListener('click', async () => { const r = await api('/session/' + S.sid + '/file/' + encodeURIComponent(b.dataset.rm), { method: 'DELETE' }); S.files = r.files; renderFiles(); await afterFiles(); }));
  }
  async function uploadFiles(list) {
    const msg = $('#upMsg'); const files = Array.from(list).filter((f) => /\.csv$/i.test(f.name));
    if (!files.length) { say(msg, 'Only .csv files are accepted.', 'err'); return; }
    for (let i = 0; i < files.length; i++) {
      say(msg, `Uploading ${i + 1} of ${files.length}: ${files[i].name}`);
      try { const r = await api('/session/' + S.sid + '/file?name=' + encodeURIComponent(files[i].name), { method: 'PUT', body: files[i] }); S.files = r.files; }
      catch (e) { say(msg, files[i].name + ': ' + e.message, 'err'); return; }
    }
    say(msg, `${files.length} file(s) stored on this machine only.`); renderFiles(); await afterFiles();
  }
  async function afterFiles() {
    if (!S.files.length) { unlock('s2', false); unlock('s3', false); return; }
    const c = await api('/session/' + S.sid + '/columns'); S.columns = c.columns; buildForm(); unlock('s2', true);
  }
  async function uploadWeights(file) {
    const msg = $('#wMsg');
    try { const r = await api('/session/' + S.sid + '/weights', { method: 'PUT', body: file }); say(msg, 'Stored. Arrays: ' + Object.entries(r.arrays).map(([k, v]) => `${k} ${JSON.stringify(v)}`).join(', ')); }
    catch (e) { say(msg, e.message, 'err'); }
  }
  async function loadDemos() {
    const list = await api('/demos'); const box = $('#demos');
    box.innerHTML = list.map((d) => `<button data-demo="${d.id}" ${d.available ? '' : 'disabled title="needs the CMS download"'}>${esc(d.title)}</button>`).join(' ');
    box.querySelectorAll('[data-demo]').forEach((b) => b.addEventListener('click', async () => {
      say($('#upMsg'), 'Building the example…');
      try { const r = await api('/session/' + S.sid + '/demo/' + b.dataset.demo, { method: 'POST' }); S.files = r.files; S.suggested = r.suggested; renderFiles(); say($('#upMsg'), 'Example loaded (it replaced any files you had).'); await afterFiles(); }
      catch (e) { say($('#upMsg'), e.message, 'err'); }
    }));
  }

  // ------------------------------------------------------------ step 2: describe and check
  const colOpts = (none) => (none ? '<option value="">(none)</option>' : '') + S.columns.map((c) => `<option value="${esc(c.name)}">${esc(c.name)}</option>`).join('');
  const chips = (id, cols) => `<div class="chips" id="${id}">${cols.map((c) => `<label><input type="checkbox" value="${esc(c.name)}"><span>${esc(c.name)}</span></label>`).join('')}</div>`;
  function buildForm() {
    const sg = S.suggested || {}; const one = S.files.length === 1;
    $('#form').innerHTML = `<div class="row">
      <div class="col"><label class="f" for="fTarget">What do you want to predict (target column)</label><select id="fTarget">${colOpts(false)}</select></div>
      <div class="col"><label class="f" for="fTask">Task</label><select id="fTask"><option value="auto">Detect automatically</option><option value="classification">Classification</option><option value="regression">Regression</option></select></div>
      ${one ? `<div class="col"><label class="f" for="fSite">One table for all sites: column that says which site a row belongs to</label><select id="fSite">${colOpts(true)}</select><div class="note">Leave empty if the table is a single site.</div></div>` : '<div class="col note">Each file is one site (the file name is the site name).</div>'}
      <div class="col"><label class="f" for="fGroup">Optional: group column to hold out whole groups (for example hospital)</label><select id="fGroup">${colOpts(true)}</select><div class="note">Adds an "unseen groups" test: a fifth of the groups in each site are never trained on.</div></div></div>
      <details><summary>Column roles (usually leave as is)</summary>
        <h3>Treat as categorical even if numeric</h3>${chips('fCat', S.columns)}
        <h3>Ignore (ids, free text, leaks)</h3>${chips('fDrop', S.columns)}
        <h3>Nuisance columns for the confound probe (classification only; removed from the features)</h3>${chips('fNuis', S.columns)}</details>
      <div class="row" style="margin-top:12px"><div class="col"><label class="f">Model</label>
        <label><input type="radio" name="fModel" value="mlp" checked> Neural network (MLP): all mechanisms</label><br><label><input type="radio" name="fModel" value="linear"> Linear model: no FedPer (there is no body/head split)</label></div>
        <div class="col"><label class="f" for="fHidden">Hidden units (MLP; taken from your weights if you upload any)</label><input id="fHidden" type="number" min="2" max="512" value="64"></div></div>
      <p><button id="checkBtn" class="primary">Check this federation</button> <span id="chkMsg" class="note"></span></p>`;
    const names = S.columns.map((c) => c.name);
    const guess = names.find((n) => /^(target|label|y|outcome|class|diagnosis|response)$/i.test(n)) || names[names.length - 1];
    $('#fTarget').value = guess;
    let saved = null; try { saved = JSON.parse(sessionStorage.getItem('wb-spec') || 'null'); } catch (e) { /* ignore */ }
    if (saved && names.includes(saved.target) && !S.suggested) {
      $('#fTarget').value = saved.target; $('#fTask').value = saved.task || 'auto';
      if ($('#fSite') && names.includes(saved.site_col)) $('#fSite').value = saved.site_col;
      if (names.includes(saved.group_col)) $('#fGroup').value = saved.group_col;
      [['fCat', 'cat_cols'], ['fDrop', 'drop_cols'], ['fNuis', 'nuis_cols']].forEach(([id, k]) => (saved[k] || []).forEach((c) => { const i = document.querySelector('#' + id + ' input[value="' + c + '"]'); if (i) i.checked = true; }));
    }
    if (sg.target) { $('#fTarget').value = sg.target; }
    if (sg.task) $('#fTask').value = sg.task;
    if (sg.site_col && $('#fSite')) $('#fSite').value = sg.site_col;
    if (sg.group_col) $('#fGroup').value = sg.group_col;
    (sg.cat_cols || []).forEach((c) => { const i = $('#fCat input[value="' + c + '"]'); if (i) i.checked = true; });
    $('#checkBtn').addEventListener('click', () => doInspect(false));
  }
  const checked = (id) => Array.from(document.querySelectorAll('#' + id + ' input:checked')).map((i) => i.value);
  function getSpec() {
    return { target: $('#fTarget').value, task: $('#fTask').value, site_col: $('#fSite') ? $('#fSite').value : '', group_col: $('#fGroup').value, cat_cols: checked('fCat'), drop_cols: checked('fDrop'), nuis_cols: checked('fNuis') };
  }
  function getConfig() {
    const g = (id, d) => (document.getElementById(id) ? Number(document.getElementById(id).value) : d);
    return { model: (document.querySelector('input[name=fModel]:checked') || {}).value || 'mlp', hidden: g('fHidden', 64), rounds: g('cRounds', 30), epochs: g('cEpochs', 2), seeds: g('cSeeds', 3), mu: g('cMu', 0.01), lr: g('cLr', 0.05), batch: 64,
      tune: (document.querySelector('input[name=cMode]:checked') || {}).value !== 'quick', mechanisms: Array.from(document.querySelectorAll('#mechGrid input:checked')).map((i) => i.value) };
  }
  async function doInspect(estimate) {
    try { sessionStorage.setItem('wb-spec', JSON.stringify(getSpec())); } catch (e) { /* storage blocked */ }
    const msg = $('#chkMsg') || $('#estMsg'); say(msg, estimate ? 'Measuring how long a round takes…' : 'Reading every site, this can take a moment for large files…');
    try {
      const r = await api('/session/' + S.sid + '/inspect', { body: { spec: getSpec(), config: getConfig(), estimate: !!estimate } });
      S.insp = r; if (!estimate) renderInspect(r); else renderEstimate(r.estimate);
      say(msg, '');
    } catch (e) { say(msg, e.message, 'err'); }
  }
  function renderInspect(r) {
    const box = $('#inspect'); const fail = r.checks.some((c) => c.status === 'fail');
    let h = `<ul class="checks">${r.checks.map((c) => `<li><span class="badge ${c.status}"><span aria-hidden="true">${c.status === 'ok' ? '✓' : c.status === 'warn' ? '!' : '✕'}</span> ${c.status === 'ok' ? 'OK' : c.status === 'warn' ? 'Caution' : 'Fix this'}</span><div><div class="t">${esc(c.title)}</div><div class="d">${esc(c.detail)}</div></div></li>`).join('')}</ul>`;
    if (!fail && r.profile) {
      const p = r.profile.summary; const isC = p.task === 'classification';
      h += `<h3>The federation at a glance</h3><div class="tiles">
        <div class="tile"><div class="v">${p.n_sites}</div><div class="l">sites, ${p.n_rows.toLocaleString()} rows</div></div>
        <div class="tile"><div class="v">${p.size_ratio_max_min.toFixed(1)}×</div><div class="l">largest to smallest site</div></div>
        <div class="tile"><div class="v">${isC ? p.label_shift_mean.toFixed(2) : (100 * p.between_site_variance_share).toFixed(0) + '%'}</div><div class="l">${isC ? 'average label shift (0 same mix, 1 disjoint)' : 'of target variance is between sites'}</div></div>
        <div class="tile"><div class="v">${p.feature_shift_mean.toFixed(2)}</div><div class="l">average feature shift (standardised)</div></div>
        ${isC ? `<div class="tile"><div class="v">${p.sites_missing_classes}</div><div class="l">sites that never see some class</div></div>` : ''}
        <div class="tile"><div class="v">${r.n_features}</div><div class="l">features after encoding</div></div></div>`;
      const sites = r.profile.sites.slice().sort((a, b) => b.n - a.n).slice(0, 40); const mx = Math.max(...sites.map((s) => s.n));
      h += `<details open><summary>Per-site profile (${Math.min(40, r.profile.sites.length)} largest of ${r.profile.sites.length})</summary><div class="bars" style="margin-top:8px"><b>Site</b><b>Rows</b><b>${isC ? 'Label shift' : 'Target shift'}</b>` +
        sites.map((s) => `<span>${esc(s.site)}</span><span style="display:flex;gap:6px;align-items:center"><span class="bar" style="width:${Math.max(2, (100 * s.n) / mx)}%"></span><span>${s.n}</span></span><span>${(isC ? s.label_tv : s.target_shift).toFixed(2)}</span>`).join('') + '</div></details>';
      const ex = Object.entries(r.roles.excluded);
      h += `<p class="note">Features: ${r.roles.numeric.length} numeric, ${r.roles.categorical.length} categorical${ex.length ? '. Excluded: ' + ex.map(([c, why]) => esc(c) + ' (' + esc(why) + ')').join('; ') : ''}.</p>`;
      if (r.weights) h += `<p class="note">Starting weights: ${r.weights.present ? (r.weights.ok ? '✓ ' : '✕ ') + esc(r.weights.message) : 'none uploaded, so training starts from random weights. A model on these features needs tensors of shape ' + esc(JSON.stringify(r.weights.expected)) + '.'}</p>`;
    }
    box.innerHTML = h;
    if (!fail) { buildRun(r); unlock('s3', true); }
  }

  // ------------------------------------------------------------ step 3: run
  function buildRun(r) {
    const avail = new Set(r.mechanisms); const labels = r.mechanism_labels;
    const order = ['fedavg', 'fedprox', 'adaptive', 'agent', 'fedper', 'scaffold', 'confound_thesis', 'confound_cc'];
    const why = (m) => (m === 'fedper' ? 'not available for a linear model' : 'name nuisance columns (classification only) to enable');
    $('#mechGrid').innerHTML = order.map((m) => `<label class="${avail.has(m) ? '' : 'off'}"><input type="checkbox" value="${m}" ${avail.has(m) && !m.startsWith('confound') ? 'checked' : ''} ${avail.has(m) ? '' : 'disabled'}><span class="sw" style="background:var(--s${SLOT[m]})"></span><span><b>${esc(labels[m])}</b><br><span class="note">${avail.has(m) ? esc(DESC[m]) : esc(why(m))}</span></span></label>`).join('');
  }
  function renderEstimate(e) {
    $('#estBox').innerHTML = `<div class="tiles"><div class="tile"><div class="v">${fmtTime(e.quick_seconds)}</div><div class="l">quick mode (one setting for all)</div></div><div class="tile"><div class="v">${fmtTime(e.fair_seconds)}</div><div class="l">fair mode (tunes each method)</div></div><div class="tile"><div class="v">${e.workers}</div><div class="l">parallel workers</div></div></div><p class="note">Estimates from a measured round time (${e.round_seconds.toFixed(2)} s per FedAvg round); they are rough.</p>`;
  }
  async function startRun() {
    const cfg = getConfig(); if (!cfg.mechanisms.length) { say($('#runMsg'), 'Pick at least one mechanism.', 'err'); return; }
    say($('#runMsg'), ''); $('#runBtn').disabled = true; $('#stopBtn').disabled = false; $('#results').innerHTML = ''; unlock('s4', false);
    try { await api('/session/' + S.sid + '/run', { body: { spec: getSpec(), config: cfg } }); } catch (e) { say($('#runMsg'), e.message, 'err'); $('#runBtn').disabled = false; return; }
    poll();
  }
  function poll() {
    clearInterval(S.poll);
    const t0 = Date.now(); let lastPhase = '', phaseStart = t0;
    S.poll = setInterval(async () => {
      let s; try { s = await api('/session/' + S.sid + '/status'); } catch (e) { return; }
      if (s.phase !== lastPhase) { lastPhase = s.phase; phaseStart = Date.now(); }
      const pct = s.total ? Math.round((100 * (s.done || 0)) / s.total) : 0;
      let eta = ''; if (s.total && s.done >= 2 && s.status === 'running') eta = ` · about ${fmtTime(((Date.now() - phaseStart) / s.done) * (s.total - s.done))} left in this phase`;
      $('#prog').style.width = pct + '%'; $('#progTxt').textContent = `${s.phase || 'starting'}: ${s.message || ''}${eta}`;
      if (s.status === 'done') { clearInterval(S.poll); $('#runBtn').disabled = false; $('#stopBtn').disabled = true; $('#prog').style.width = '100%'; await showResults(); }
      else if (s.status === 'error' || s.status === 'stopped') { clearInterval(S.poll); $('#runBtn').disabled = false; $('#stopBtn').disabled = true; say($('#runMsg'), (s.status === 'stopped' ? 'Stopped. ' : 'The run failed: ') + (s.message || ''), 'err'); }
    }, 1500);
  }
  async function showResults() {
    S.results = await api('/session/' + S.sid + '/results'); unlock('s4', true);
    WBResults.render($('#results'), S.results); $('#exports').hidden = false; $('#s4').scrollIntoView({ behavior: 'smooth' });
  }
  function download(name, blob) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 4000); }
  function csvOf(res) {
    const rows = [['test_set', 'method', 'site', 'test_rows', 'primary_metric']];
    Object.entries(res.methods).forEach(([k, m]) => (res.meta.which_sets || ['test']).forEach((w) => { if (m[w]) Object.entries(m[w].per_site).forEach(([s, v]) => rows.push([w, k, s, v.n, v.primary])); }));
    return rows.map((r) => r.map((c) => '"' + String(c).replace(/"/g, '""') + '"').join(',')).join('\n');
  }

  async function init() {
    theme();
    let sid = null; try { sid = sessionStorage.getItem('wb-sid'); } catch (e) { /* ignore */ }
    try { if (sid) await api('/session/' + sid); else sid = null; } catch (e) { sid = null; }
    if (!sid) sid = (await api('/session', { method: 'POST' })).id;
    try { sessionStorage.setItem('wb-sid', sid); } catch (e) { /* ignore */ }
    S.sid = sid;
    const info = await api('/session/' + sid); S.files = info.files; renderFiles();
    const dz = $('#drop');
    ['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('over'); }));
    ['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('over'); }));
    dz.addEventListener('drop', (e) => uploadFiles(e.dataTransfer.files));
    $('#pick').addEventListener('change', (e) => uploadFiles(e.target.files));
    $('#pickW').addEventListener('change', (e) => e.target.files[0] && uploadWeights(e.target.files[0]));
    $('#estBtn').addEventListener('click', () => doInspect(true));
    $('#runBtn').addEventListener('click', startRun);
    $('#stopBtn').addEventListener('click', async () => { await api('/session/' + S.sid + '/stop', { method: 'POST' }); });
    $('#dlReport').addEventListener('click', async () => { const r = await api('/session/' + S.sid + '/report', { raw: true }); download('fedplug_report.html', await r.blob()); });
    $('#dlJson').addEventListener('click', () => download('fedplug_results.json', new Blob([JSON.stringify(S.results, null, 1)], { type: 'application/json' })));
    $('#dlCsv').addEventListener('click', () => download('fedplug_per_site.csv', new Blob([csvOf(S.results)], { type: 'text/csv' })));
    await loadDemos();
    if (S.files.length) await afterFiles();
    const st = await api('/session/' + sid + '/status').catch(() => ({}));
    if (st.status === 'running') { unlock('s3', true); $('#runBtn').disabled = true; $('#stopBtn').disabled = false; poll(); } else if (info.has_results) { unlock('s2', true); unlock('s3', true); await showResults(); }
  }
  if (!TOKEN) { document.body.innerHTML = '<div class="wrap"><h1>Open the link the server printed</h1><p class="sub">The address contains a token after the # sign, and this page needs it.</p></div>'; } else init().catch((e) => { document.body.insertAdjacentHTML('afterbegin', '<p class="err" style="padding:16px">' + esc(e.message) + '</p>'); });
})();
