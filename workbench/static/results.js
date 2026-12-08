/* Renders a workbench results.json: verdict, comparison charts, per-site heatmap, tables. Used by the app and inlined into the exported report.
   Charts are SVG/HTML with direct labels and a table view; method colours follow the entity (fixed slots), never its rank. */
(function (root) {
  'use strict';
  const ORDER = ['trivial', 'lookup', 'local', 'centralised', 'fedavg', 'fedprox', 'adaptive', 'agent', 'fedper', 'scaffold', 'confound_thesis', 'confound_cc'];
  const SLOT = { fedavg: 1, fedprox: 2, adaptive: 3, agent: 4, fedper: 5, scaffold: 6, confound_thesis: 7, confound_cc: 8 };
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const BADGE = { good: 'Good', warn: 'Caution', bad: 'Problem', info: 'Note', ok: 'OK', fail: 'Fail' };
  const ICON = { good: '✓', warn: '!', bad: '✕', info: 'i', ok: '✓', fail: '✕' };

  let tipEl = null;
  function tip() {
    if (!tipEl) { tipEl = document.createElement('div'); tipEl.className = 'tip'; document.body.appendChild(tipEl); }
    return tipEl;
  }
  function wireTips(scope) {
    scope.querySelectorAll('[data-tip]').forEach((n) => {
      const show = (e) => {
        const t = tip(); t.innerHTML = n.getAttribute('data-tip'); t.style.display = 'block';
        const r = n.getBoundingClientRect(); const x = e.clientX || r.right; const y = e.clientY || r.top;
        t.style.left = Math.min(window.innerWidth - 330, x + 14) + 'px'; t.style.top = Math.max(8, y + 14) + 'px';
      };
      n.addEventListener('mousemove', show); n.addEventListener('focus', show);
      n.addEventListener('mouseleave', () => { tip().style.display = 'none'; }); n.addEventListener('blur', () => { tip().style.display = 'none'; });
    });
  }

  const isClf = (res) => res.meta.task === 'classification';
  function fv(res, x) { return x == null || !isFinite(x) ? 'n/a' : isClf(res) ? (100 * x).toFixed(1) + '%' : (Math.abs(x) >= 100 ? x.toFixed(0) : x.toPrecision(3)); }
  function fd(res, x) { if (x == null || !isFinite(x)) return 'n/a'; const s = x > 0 ? '+' : x < 0 ? '−' : ''; return s + (isClf(res) ? (100 * Math.abs(x)).toFixed(2) + ' pp' : Math.abs(x).toPrecision(3)); }
  const slotColor = (k) => (SLOT[k] ? `var(--s${SLOT[k]})` : 'var(--muted)');
  function glyph(k, cx, cy, r, extra) {
    extra = extra || '';
    if (SLOT[k]) return `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${slotColor(k)}" stroke="var(--surface)" stroke-width="2" ${extra}/>`;
    if (k === 'trivial' || k === 'lookup') return `<rect x="${cx - r}" y="${cy - r}" width="${2 * r}" height="${2 * r}" fill="var(--muted)" stroke="var(--surface)" stroke-width="2" ${extra}/>`;
    return `<rect x="${cx - r}" y="${cy - r}" width="${2 * r}" height="${2 * r}" transform="rotate(45 ${cx} ${cy})" fill="none" stroke="var(--ink2)" stroke-width="2.2" ${extra}/>`;
  }
  const SHORT = { trivial: 'Trivial', lookup: 'Lookup', local: 'Local-only', centralised: 'Centralised', fedavg: 'FedAvg', fedprox: 'FedProx', adaptive: 'Adaptive', agent: 'Agent', fedper: 'FedPer', scaffold: 'SCAFFOLD', confound_thesis: 'Confound (thesis)', confound_cc: 'Confound (cc)' };
  const present = (res, which) => ORDER.filter((k) => res.methods[k] && res.methods[k][which]);
  const label = (res, k) => res.methods[k].label;
  const whichName = (w) => (w === 'unseen' ? 'unseen groups' : 'held-out rows');
  function tableHTML(head, rows) {
    return `<div class="scroll"><table class="t"><thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  }
  function ticks(lo, hi, n) { const out = []; for (let i = 0; i <= n; i++) out.push(lo + ((hi - lo) * i) / n); return out; }

  // ---------------------------------------------------------------- chart A: how good is each method
  function chartA(box, res, st) {
    const keys = present(res, st.which);
    const get = (k) => res.methods[k][st.which];
    const val = (k) => (st.metric === 'macro' ? get(k).macro_mean : get(k).pooled_mean);
    const bar = res.meta.bar;
    const vals = keys.map(val).concat(st.metric === 'macro' ? keys.flatMap((k) => get(k).per_seed_macro || []) : []).filter(isFinite);
    let lo = Math.min(...vals), hi = Math.max(...vals); const pad = (hi - lo) * 0.1 || 0.05; lo -= pad; hi += pad;
    const W = 780, L = 230, R = 70, T = 30, RH = 34, B = 40, H = T + RH * keys.length + B, x = (v) => L + ((v - lo) / (hi - lo)) * (W - L - R);
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Dot plot of the primary metric by method, lower is better">`;
    ticks(lo, hi, 5).forEach((t) => { s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${T - 6}" y2="${H - B}"/><text x="${x(t)}" y="${H - B + 16}" text-anchor="middle">${fv(res, t)}</text>`; });
    s += `<line class="axis" x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}"/><text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">${isClf(res) ? 'Error rate' : 'RMSE'} on ${whichName(st.which)}, ${st.metric === 'macro' ? 'average over sites' : 'all rows pooled'} (lower is better)</text>`;
    if (res.methods[bar] && res.methods[bar][st.which] && isFinite(val(bar))) {
      s += `<line x1="${x(val(bar))}" x2="${x(val(bar))}" y1="${T - 6}" y2="${H - B}" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="5 4"/><text x="${x(val(bar))}" y="${T - 12}" text-anchor="middle">simple baseline ${fv(res, val(bar))}</text>`;
    }
    keys.forEach((k, i) => {
      const y = T + RH * i + RH / 2, m = get(k), v = val(k);
      const tipHtml = `<b>${esc(label(res, k))}</b>Average over sites: ${fv(res, m.macro_mean)} ±${fv(res, m.macro_sd)} (seeds)<br>All rows pooled: ${fv(res, m.pooled_mean)}<br>Worst site: ${fv(res, m.worst_mean)}${m.worst_site ? ' (' + esc(m.worst_site) + ')' : ''}<br>` +
        Object.entries(m.secondary || {}).map(([a, b]) => `${esc(a.replace('_', ' '))}: ${typeof b === 'number' ? b.toPrecision(4) : b}`).join('<br>') +
        (res.methods[k].setting ? `<br>lr ${res.methods[k].setting.lr}, ${res.methods[k].setting.rounds} ${k === 'centralised' || k === 'local' ? 'epochs' : 'rounds'}${res.methods[k].setting.tuned ? ' (tuned)' : ''}` : '');
      s += `<g class="pt" tabindex="0" data-tip="${esc(tipHtml)}" aria-label="${esc(label(res, k))}: ${fv(res, v)}"><rect x="0" y="${y - RH / 2}" width="${W}" height="${RH}" fill="transparent"/>`;
      s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}" opacity=".5"/>${glyph(k, 14, y, 6)}<text x="30" y="${y + 4}" ${k === bar ? 'font-weight="600"' : ''}>${esc(label(res, k).slice(0, 34))}</text>`;
      if (st.metric === 'macro') (m.per_seed_macro || []).forEach((sv) => { s += `<circle cx="${x(sv)}" cy="${y}" r="3" fill="var(--muted)" opacity=".55"/>`; });
      s += glyph(k, x(v), y, 7) + `<text class="val" x="${x(v) + 13}" y="${y + 4}">${fv(res, v)}</text></g>`;
    });
    s += '</svg>';
    const legend = `<div class="legend"><span>${glyph('trivial', 7, 7, 5).replace('<rect', '<svg width="14" height="14" viewBox="0 0 14 14"><rect')}</svg>simple baseline</span><span><svg width="14" height="14" viewBox="0 0 14 14">${glyph('local', 7, 7, 4)}</svg>reference (not a mechanism)</span><span><svg width="14" height="14" viewBox="0 0 14 14"><circle cx="7" cy="7" r="5" fill="var(--s1)"/></svg>mechanism (colour = which one)</span><span><svg width="14" height="14" viewBox="0 0 14 14"><circle cx="7" cy="7" r="3" fill="var(--muted)" opacity=".6"/></svg>one seed</span></div>`;
    const rows = keys.map((k) => { const m = get(k); return [label(res, k), fv(res, m.macro_mean), fv(res, m.macro_sd), fv(res, m.pooled_mean), fv(res, m.worst_mean), m.worst_site || '']; });
    box.querySelector('.plot').innerHTML = st.table ? tableHTML(['Method', 'Average over sites', 'SD over seeds', 'All rows pooled', 'Worst site', 'Worst site name'], rows) : legend + s;
    wireTips(box);
  }

  // ---------------------------------------------------------------- chart B: paired differences
  function chartB(box, res, st) {
    const refKey = st.ref === 'bar' ? res.meta.bar : st.ref;
    const rows = ORDER.filter((k) => k !== refKey).map((k) => ({ k, c: res.comparisons[`${k}|${refKey}|${st.which}`] })).filter((r) => r.c && res.methods[r.k]);
    if (!rows.length) { box.querySelector('.plot').innerHTML = '<p class="note">No comparison against this reference was computed (the reference did not run).</p>'; return; }
    const ext = Math.max(...rows.map((r) => Math.max(Math.abs(r.c.lo), Math.abs(r.c.hi), Math.abs(r.c.mean)))) * 1.15 || 0.01;
    const W = 780, L = 230, R = 160, T = 36, RH = 34, B = 40, H = T + RH * rows.length + B, x = (v) => L + ((v + ext) / (2 * ext)) * (W - L - R);
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Paired difference from ${esc(res.methods[refKey].label)} with 95% intervals">`;
    ticks(-ext, ext, 4).forEach((t) => { s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${T - 6}" y2="${H - B}"/><text x="${x(t)}" y="${H - B + 16}" text-anchor="middle">${fd(res, t)}</text>`; });
    s += `<line x1="${x(0)}" x2="${x(0)}" y1="${T - 6}" y2="${H - B}" stroke="var(--ink2)" stroke-width="1.5"/><line class="axis" x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}"/>`;
    s += `<text x="${x(0) - 8}" y="${T - 16}" text-anchor="end">← better than ${esc(res.methods[refKey].label.slice(0, 24))}</text><text x="${x(0) + 8}" y="${T - 16}">worse →</text>`;
    s += `<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">Difference in ${isClf(res) ? 'error rate' : 'RMSE'} on ${whichName(st.which)} (paired, 95% interval)</text>`;
    rows.forEach((r, i) => {
      const y = T + RH * i + RH / 2, c = r.c, k = r.k;
      const verdict = !c.supported ? 'not clearly different' : c.mean < 0 ? 'reliably better' : 'reliably worse';
      const tipHtml = `<b>${esc(label(res, k))} vs ${esc(res.methods[refKey].label)}</b>Difference ${fd(res, c.mean)} (95% ${fd(res, c.lo)} to ${fd(res, c.hi)})<br>${c.agree} of ${c.n_seeds} seeds agree in sign<br>Interval from resampling ${c.mode === 'sites' ? c.n_sites + ' sites' : 'test rows (few sites)'}<br>${verdict}`;
      s += `<g class="pt" tabindex="0" data-tip="${esc(tipHtml)}" aria-label="${esc(label(res, k))}: ${fd(res, c.mean)}, ${verdict}"><rect x="0" y="${y - RH / 2}" width="${W}" height="${RH}" fill="transparent"/>`;
      s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}" opacity=".5"/>${glyph(k, 14, y, 6)}<text x="30" y="${y + 4}">${esc(label(res, k).slice(0, 34))}</text>`;
      s += `<line x1="${x(c.lo)}" x2="${x(c.hi)}" y1="${y}" y2="${y}" stroke="${slotColor(k)}" stroke-width="2.5"/>`;
      s += c.supported ? glyph(k, x(c.mean), y, 7) : `<circle cx="${x(c.mean)}" cy="${y}" r="6.5" fill="var(--surface)" stroke="${slotColor(k)}" stroke-width="2.5"/>`;
      s += `<text x="${W - R + 12}" y="${y + 4}">${verdict}</text></g>`;
    });
    s += '</svg>';
    const legend = '<div class="legend"><span>● filled: interval excludes 0 and the seeds agree</span><span>○ hollow: not clearly different</span></div>';
    const trows = rows.map((r) => [label(res, r.k), fd(res, r.c.mean), fd(res, r.c.lo), fd(res, r.c.hi), `${r.c.agree}/${r.c.n_seeds}`, r.c.mode, r.c.supported ? 'yes' : 'no']);
    box.querySelector('.plot').innerHTML = st.table ? tableHTML(['Method', 'Difference', 'Low (95%)', 'High (95%)', 'Seeds agree', 'Resampled', 'Supported'], trows) : legend + s;
    wireTips(box);
  }

  // ---------------------------------------------------------------- chart C: per-site heatmap against the simple baseline
  function chartC(box, res, st) {
    const keys = present(res, st.which).filter((k) => k !== res.meta.bar);
    const barSites = res.methods[res.meta.bar][st.which].per_site;
    const sites = Object.keys(barSites).sort((a, b) => barSites[b].n - barSites[a].n);
    const cell = (k, s) => { const m = res.methods[k][st.which].per_site[s]; return m ? m.primary - barSites[s].primary : null; };
    const all = keys.flatMap((k) => sites.map((s) => cell(k, s))).filter((v) => v != null && isFinite(v)).map(Math.abs).sort((a, b) => a - b);
    const cap = all.length ? all[Math.floor(0.95 * (all.length - 1))] || 1e-9 : 1;
    const bg = (v) => { if (v == null) return 'transparent'; const t = Math.min(1, Math.abs(v) / cap); return `color-mix(in srgb, var(${v < 0 ? '--pole-a' : '--pole-b'}) ${Math.round(t * 62)}%, var(--mid))`; };
    let h = `<div class="scroll"><table class="t heat"><thead><tr><th>Site</th><th>Test rows</th>${keys.map((k) => `<th title="${esc(label(res, k))}">${esc(SHORT[k] || label(res, k))}</th>`).join('')}</tr></thead><tbody>`;
    sites.forEach((s) => {
      h += `<tr><td>${esc(s)}</td><td>${barSites[s].n}</td>` + keys.map((k) => {
        const v = cell(k, s); const m = res.methods[k][st.which].per_site[s];
        const tipHtml = `<b>${esc(s)}: ${esc(label(res, k))}</b>${isClf(res) ? 'Error rate' : 'RMSE'} ${fv(res, m ? m.primary : null)}<br>simple baseline ${fv(res, barSites[s].primary)}<br>difference ${fd(res, v)}`;
        return `<td tabindex="0" data-tip="${esc(tipHtml)}" style="background:${bg(v)}">${v == null ? '' : fd(res, v).replace(' pp', '')}</td>`;
      }).join('') + '</tr>';
    });
    h += '</tbody></table></div>';
    box.querySelector('.plot').innerHTML = `<div class="legend"><span style="background:color-mix(in srgb, var(--pole-a) 62%, var(--mid));width:18px;height:12px;display:inline-block"></span>better than the simple baseline<span style="background:color-mix(in srgb, var(--pole-b) 62%, var(--mid));width:18px;height:12px;display:inline-block"></span>worse<span>cells: difference in ${isClf(res) ? 'error rate (percentage points)' : 'RMSE'}; colour saturates at the 95th percentile of |difference|</span></div>` + h;
    wireTips(box);
  }

  function section(res, title, blurb, id, controls, drawFn, st) {
    const box = document.createElement('div'); box.className = 'chartbox'; box.id = id;
    box.innerHTML = `<h3>${esc(title)}</h3><p class="note">${blurb}</p><div class="tools"></div><div class="plot"></div>`;
    const tools = box.querySelector('.tools');
    function redraw() { drawFn(box, res, st); tools.querySelectorAll('.seg').forEach((sg) => sg.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(String(st[sg.dataset.key]) === b.dataset.val)))); }
    controls.forEach((c) => {
      if (c.options.length < 2 && !c.force) return;
      const sg = document.createElement('div'); sg.className = 'seg'; sg.dataset.key = c.key; sg.setAttribute('role', 'group'); sg.setAttribute('aria-label', c.name);
      c.options.forEach(([val, text]) => { const b = document.createElement('button'); b.type = 'button'; b.dataset.val = String(val); b.textContent = text; b.addEventListener('click', () => { st[c.key] = c.key === 'table' ? val === 'true' : val; redraw(); }); sg.appendChild(b); });
      tools.appendChild(sg);
    });
    redraw();
    return box;
  }

  // ---------------------------------------------------------------- main
  function render(container, res, opts) {
    opts = opts || {};
    container.innerHTML = '';
    const M = res.meta, V = res.verdict, sets = M.which_sets || ['test'];
    const whichOpts = sets.map((w) => [w, w === 'unseen' ? 'Unseen groups' : 'Held-out rows']);
    const head = document.createElement('div');
    const modeTxt = M.tuned ? 'fair mode (learning rate and rounds tuned per method on validation rows)' : 'quick mode (one setting for every method)';
    head.innerHTML = `<div class="verdict"><div class="h">${esc(V.headline)}</div></div>
      <div class="chips"><span class="chip">${esc(M.task)}</span><span class="chip">${M.n_sites} sites</span><span class="chip">${M.n_features} features</span><span class="chip">${esc(M.model === 'mlp' ? 'MLP, hidden ' + M.hidden : 'linear model')}</span><span class="chip">${M.n_seeds} seeds</span><span class="chip">${esc(modeTxt)}</span>${M.uploaded_weights ? '<span class="chip">uploaded starting weights</span>' : ''}<span class="chip">metric: ${esc(M.unit)}, lower is better</span></div>
      <ul class="findings">${V.findings.map((f) => `<li><span class="badge ${f.level}"><span aria-hidden="true">${ICON[f.level] || ''}</span> ${BADGE[f.level] || ''}</span><div><div class="ft">${esc(f.title)}</div><div class="fd">${esc(f.text)}</div></div></li>`).join('')}</ul>`;
    container.appendChild(head);
    const mkTools = (extra) => [{ key: 'which', name: 'Test set', options: whichOpts }].concat(extra || []).concat([{ key: 'table', name: 'View', force: true, options: [['false', 'Chart'], ['true', 'Table']] }]);
    container.appendChild(section(res, 'How good is each method?', 'Each row is one method. The dashed line is a simple baseline that needs no training; a trained method is only informative if it clearly beats it. Small grey dots are the individual seeds.', 'chA',
      mkTools([{ key: 'metric', name: 'Average', options: [['macro', 'Average over sites'], ['pooled', 'All rows pooled']] }]), chartA, { which: sets[0], metric: M.primary_metric || 'macro', table: false }));
    const refs = [['fedavg', 'vs FedAvg'], ['bar', 'vs simple baseline'], ['local', 'vs local-only']].filter(([r]) => ORDER.some((k) => res.comparisons[`${k}|${r === 'bar' ? M.bar : r}|test`]));
    container.appendChild(section(res, 'Is the difference real?', 'Paired differences on the same test rows, with a 95% interval. Filled means the interval excludes zero and the seeds agree; hollow means the data cannot tell the methods apart.', 'chB',
      mkTools([{ key: 'ref', name: 'Compared with', options: refs }]), chartB, { which: sets[0], ref: refs.length ? refs[0][0] : 'fedavg', table: false }));
    container.appendChild(section(res, 'Where does each method help or hurt?', 'Per site, each method against the simple baseline. Sorted by the number of test rows; small sites are noisy.', 'chC', mkTools([]).filter((c) => c.key !== 'table'), chartC, { which: sets[0] }));
    const setRows = Object.keys(res.methods).filter((k) => res.methods[k].setting).map((k) => { const m = res.methods[k]; return [m.label, m.status, m.setting.lr, m.setting.rounds + (k === 'local' || k === 'centralised' ? ' epochs' : ' rounds'), m.setting.tuned ? 'tuned on validation' : 'fixed']; });
    const tail = document.createElement('div');
    tail.innerHTML = `<h3>Settings used</h3>${tableHTML(['Method', 'Status', 'Learning rate', 'Budget', 'How chosen'], setRows)}
      ${V.caveats.length ? `<h3>Caveats on this run</h3><ul class="plain">${V.caveats.map((c) => `<li>${esc(c)}</li>`).join('')}</ul>` : ''}
      <h3>What not to conclude</h3><ul class="plain">${V.not_to_conclude.map((c) => `<li>${esc(c)}</li>`).join('')}</ul>
      ${M.notes && M.notes.length ? `<h3>Preprocessing notes</h3><ul class="plain">${M.notes.map((c) => `<li>${esc(c)}</li>`).join('')}</ul>` : ''}`;
    container.appendChild(tail);
  }
  root.WBResults = { render, esc, ORDER };
})(window);
