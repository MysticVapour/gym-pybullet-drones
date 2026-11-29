(function () {
  const M = ["PID", "MPC", "NN"];
  const NAME = { PID: "PID", MPC: "MPC", NN: "Learned (NN)" };
  const CONDS = [["nominal", "Nominal"], ["aero", "Aero"], ["motor_lag", "Motor lag 72 ms"],
                 ["estimated", "Estimated state"], ["all", "All three"]];
  const charts = [];
  let D = null, level = "4";

  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const col = (m) => css("--" + m.toLowerCase());
  const pct = (x) => (x == null ? "–" : Math.round(100 * x) + "%");
  const fx = (x, d = 2) => (x == null ? "–" : Number(x).toFixed(d));
  const el = (id) => document.getElementById(id);

  function legend(id, items) {
    el(id).innerHTML = items.map(([c, t, dash]) =>
      `<span><i class="dot" style="background:${c}${dash ? ";border-radius:2px;height:3px;width:16px" : ""}"></i>${t}</span>`).join("");
  }

  function base(extra) {
    const ink2 = css("--ink-2"), rule = css("--rule");
    const o = {
      responsive: true, maintainAspectRatio: false, animation: false,
      interaction: { mode: "nearest", intersect: false },
      plugins: { legend: { display: false },
        tooltip: { backgroundColor: css("--panel"), titleColor: css("--ink"), bodyColor: ink2,
                   borderColor: rule, borderWidth: 1, padding: 10 } },
      scales: {
        x: { type: "linear", grid: { color: rule, drawTicks: false }, border: { color: rule },
             ticks: { color: ink2, font: { family: "IBM Plex Mono" } }, title: { display: true, color: ink2 } },
        y: { grid: { color: rule, drawTicks: false }, border: { display: false },
             ticks: { color: ink2, font: { family: "IBM Plex Mono" } }, title: { display: true, color: ink2 } } } };
    return deepMerge(o, extra || {});
  }
  function deepMerge(a, b) {
    for (const k in b) {
      if (b[k] && typeof b[k] === "object" && !Array.isArray(b[k])) a[k] = deepMerge(a[k] || {}, b[k]);
      else a[k] = b[k];
    }
    return a;
  }
  function make(id, cfg) { const c = new Chart(el(id), cfg); charts.push(c); return c; }

  function tiles() {
    el("tiles").innerHTML = M.map((m) => {
      const a = D.best[m], c = D.sweep[m][String(a)] || D.sweep[m][a.toFixed(1)];
      return `<div class="tile"><div class="k"><i class="dot" style="background:${col(m)}"></i>${NAME[m]}</div>
        <div class="v">${fx(c.lap)} s</div>
        <div class="s">Best lap finishing all 10 courses · a_max ${a} m/s² · ${fx(D.compute[m].ms, D.compute[m].ms < 0.1 ? 3 : 2)} ms per decision</div></div>`;
    }).join("");
    el("tilenote").textContent = "Lap time is the mean over the 10 test courses, measured from the start of the timed run to the crossing of gate 6.";
  }

  function sweepCharts() {
    const lines = (key, scale) => M.map((m) => ({
      label: NAME[m], borderColor: col(m), backgroundColor: col(m), borderWidth: 2, pointRadius: 4,
      pointHoverRadius: 6, spanGaps: false,
      data: Object.entries(D.sweep[m]).map(([a, c]) => ({ x: +a, y: c[key] == null ? null : c[key] * scale, c }))
    }));
    legend("lg1", M.map((m) => [col(m), NAME[m]]));
    legend("lg2", M.map((m) => [col(m), NAME[m]]));
    make("c_success", { type: "line", data: { datasets: lines("success", 100) }, options: base({
      scales: { x: { title: { text: "a_max (m/s²)" }, min: 1, max: 10 },
                y: { title: { text: "Courses finished (%)" }, min: 0, max: 105, ticks: { stepSize: 20 } } },
      plugins: { tooltip: { callbacks: {
        title: (it) => "a_max " + it[0].parsed.x + " m/s²",
        label: (it) => `${it.dataset.label}: ${Math.round(it.parsed.y)}% finished, ${pct(it.raw.c.gates)} of gates` } } } }) });
    make("c_lap", { type: "line", data: { datasets: lines("lap", 1).map((d) => (
      { ...d, data: d.data.map((p) => ({ ...p, y: p.c.success > 0 ? p.y : null })) })) }, options: base({
      scales: { x: { title: { text: "a_max (m/s²)" }, min: 1, max: 10 }, y: { title: { text: "Lap time (s)" } } },
      plugins: { tooltip: { callbacks: {
        title: (it) => "a_max " + it[0].parsed.x + " m/s²",
        label: (it) => `${it.dataset.label}: ${fx(it.parsed.y)} s ± ${fx(it.raw.c.lap_sd)} (${pct(it.raw.c.success)} finished)` } } } }) });
    const as = [...new Set(M.flatMap((m) => Object.keys(D.sweep[m]).map(Number)))].sort((a, b) => a - b);
    let h = "<table><thead><tr><th>a_max</th>" + M.map((m) => `<th>${NAME[m]} finished</th><th>${NAME[m]} lap (s)</th><th>${NAME[m]} path err (cm)</th>`).join("") + "</tr></thead><tbody>";
    for (const a of as) {
      h += `<tr><td>${a}</td>` + M.map((m) => {
        const c = D.sweep[m][String(a)] || D.sweep[m][a.toFixed(1)];
        return c ? `<td class="${c.success === 1 ? "ok" : c.success === 0 ? "bad" : ""}">${pct(c.success)}</td><td>${c.success ? fx(c.lap) : "–"}</td><td>${fx(c.path_err, 1)}</td>` : "<td>–</td><td>–</td><td>–</td>";
      }).join("") + "</tr>";
    }
    el("t_sweep").innerHTML = h + "</tbody></table>";
  }

  function flightChart() {
    const F = D.flights, ds = [];
    ds.push({ label: "Racing line", data: F.ref.map(([x, y]) => ({ x, y })), showLine: true, pointRadius: 0,
              borderColor: css("--ink-3"), borderDash: [5, 4], borderWidth: 1.5 });
    F.gates.forEach((g, i) => ds.push({ label: "Gate " + (i + 1), data: g.map(([x, y]) => ({ x, y })), showLine: true,
      pointRadius: 0, borderColor: css("--ink"), borderWidth: 5 }));
    M.forEach((m) => {
      const r = F.runs[m];
      ds.push({ label: NAME[m], data: r.xy.map(([x, y]) => ({ x, y })), showLine: true, pointRadius: 0,
                borderColor: col(m), borderWidth: 2 });
      if (r.crash) { const [x, y] = r.xy[r.xy.length - 1];
        ds.push({ label: NAME[m] + " crash", data: [{ x, y }], pointStyle: "crossRot", pointRadius: 10,
                  pointBorderWidth: 3, borderColor: col(m), backgroundColor: col(m) }); }
    });
    legend("lg3", [[css("--ink-3"), "Racing line", true], ...M.map((m) => {
      const r = F.runs[m];
      return [col(m), `${NAME[m]}: ${r.success ? fx(r.lap) + " s, " + fx(r.path_err, 1) + " cm from the line" : "hit gate " + (r.gates + 1)}`];
    })]);
    make("c_flight", { type: "scatter", data: { datasets: ds }, options: base({
      scales: { x: { title: { text: "x (m)" }, min: -1, max: 4.2 }, y: { title: { text: "y (m)" }, min: -0.6, max: 3.6 } },
      plugins: { tooltip: { callbacks: { label: (it) => `${it.dataset.label} (${fx(it.parsed.x)}, ${fx(it.parsed.y)})` } } } }) });
    const pid = F.runs.PID;
    el("flightcap").textContent = `The nominal course flown at a_max = 4 m/s². The dashed line is the racing line and each gate is the bar across its opening. ` +
      (pid.crash ? `PID falls behind in the first turn and hits gate ${pid.gates + 1}; MPC and the learned flier both finish in ${fx(F.runs.MPC.lap)} s.` : "");
  }

  function robustTable() {
    const lv = Object.keys(D.robust.PID).sort((a, b) => +a - +b);
    el("lvl").innerHTML = lv.map((a) => `<button type="button" data-a="${a}" aria-pressed="${a === level}">a_max ${a}</button>`).join("");
    el("lvl").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      level = b.dataset.a; robustTable(); lagChart(); }));
    let h = "<table><thead><tr><th>Method</th>" + CONDS.map(([, t]) => `<th>${t}</th>`).join("") + "</tr></thead><tbody>";
    for (const m of M) {
      h += `<tr><td><i class="dot" style="background:${col(m)};margin-right:8px"></i>${NAME[m]}</td>` + CONDS.map(([k]) => {
        const c = (D.robust[m][level] || {})[k];
        if (!c) return "<td>–</td>";
        return `<td class="${c.success === 1 ? "ok" : c.success <= 0.2 ? "bad" : ""}">${pct(c.success)} <span class="note">· ${fx(c.path_err, 1)} cm</span></td>`;
      }).join("") + "</tr>";
    }
    el("t_robust").innerHTML = h + "</tbody></table>";
  }

  let lagC = null;
  function lagChart() {
    const taus = ["0.0", "0.03", "0.072", "0.12"];
    const ds = M.map((m) => ({ label: NAME[m], borderColor: col(m), backgroundColor: col(m), borderWidth: 2, pointRadius: 4,
      data: taus.map((t) => { const c = ((D.lag[m] || {})[level] || {})[t]; return c ? { x: 1000 * +t, y: 100 * c.success, c } : null; }).filter(Boolean) }));
    legend("lg4", M.map((m) => [col(m), NAME[m]]));
    el("lagcap").textContent = `At a_max ${level} m/s², 10 courses per point. The real Crazyflie's motors measure about 72 ms. Beyond about 100 ms the shared attitude controller is unstable even in hover.`;
    if (lagC) { lagC.data.datasets = ds; lagC.update(); return; }
    lagC = make("c_lag", { type: "line", data: { datasets: ds }, options: base({
      scales: { x: { title: { text: "Motor time constant (ms)" }, min: 0, max: 125 },
                y: { title: { text: "Courses finished (%)" }, min: 0, max: 105, ticks: { stepSize: 20 } } },
      plugins: { tooltip: { callbacks: { title: (it) => it[0].parsed.x + " ms motor lag",
        label: (it) => `${it.dataset.label}: ${Math.round(it.parsed.y)}% finished, path err ${fx(it.raw.c.path_err, 1)} cm` } } } }) });
  }

  function cpuChart() {
    make("c_cpu", { type: "bar", data: { labels: M.map((m) => NAME[m]), datasets: [{
      data: M.map((m) => D.compute[m].ms), backgroundColor: M.map(col), borderRadius: 4, barThickness: 22 }] },
      options: base({ indexAxis: "y",
        scales: { x: { type: "logarithmic", min: 0.01, max: 30, title: { text: "ms per decision (log scale)" } },
                  y: { type: "category", title: { display: false } } },
        plugins: { tooltip: { callbacks: { label: (it) => {
          const c = D.compute[M[it.dataIndex]];
          return [`${fx(c.ms, 3)} ms controller`, `${fx(c.ms_with_estimator, 2)} ms including camera + filter`]; } } } } }) });
  }

  function estChart() {
    const E = D.flights.estimation;
    make("c_est", { type: "scatter", data: { datasets: [
      { label: "Filter error", data: E.t.map((t, i) => ({ x: t, y: E.err_cm[i] })), showLine: true, pointRadius: 0,
        borderColor: col("MPC"), borderWidth: 2 },
      { label: "Single camera fix", data: E.fix_t.map((t, i) => ({ x: t, y: E.fix_err_cm[i] })), pointRadius: 2.5,
        backgroundColor: css("--ink-3"), borderColor: css("--ink-3") } ] },
      options: base({ scales: { x: { title: { text: "Time since start (s)" } }, y: { title: { text: "Position error (cm)" }, min: 0 } },
        plugins: { tooltip: { callbacks: { label: (it) => `${it.dataset.label}: ${fx(it.parsed.y, 1)} cm at ${fx(it.parsed.x)} s` } } } }) });
    const mean = E.err_cm.reduce((a, b) => a + b, 0) / E.err_cm.length;
    el("estcap").textContent = `MPC flying on the estimate, nominal course, a_max 4: ${E.n_fixes} camera fixes accepted and ${E.n_rejected} rejected; filter error ${fx(mean, 1)} cm on average. Grey dots are individual fixes before filtering.`;
  }

  function text() {
    const C = window.CONTENT;
    el("findings").innerHTML = C.findings.map((f) => `<li>${f}</li>`).join("");
    el("limits").innerHTML = C.limits.map((f) => `<li>${f}</li>`).join("");
    el("stages").insertAdjacentHTML("beforeend", C.stages.map((s) => `
      <details><summary>${s.title}</summary>
        <h3>Concepts</h3><ul>${s.concepts.map((c) => `<li>${c}</li>`).join("")}</ul>
        <h3>Lines that matter</h3><ul>${s.code.map(([f, t]) => `<li><code>racing/${f}</code> ${t}</li>`).join("")}</ul>
        <h3>Check your understanding</h3><ol>${s.questions.map((q) => `<li>${q}</li>`).join("")}</ol>
      </details>`).join(""));
  }

  function renderAll() {
    charts.splice(0).forEach((c) => c.destroy()); lagC = null;
    tiles(); sweepCharts(); flightChart(); robustTable(); lagChart(); cpuChart(); estChart();
  }

  text();
  fetch("data.json").then((r) => r.json()).then((d) => {
    D = d; el("cam").src = D.camera;
    if (typeof Chart === "undefined") throw new Error("chart library did not load");
    Chart.defaults.font.family = "IBM Plex Sans, system-ui, sans-serif";
    renderAll();
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener && mq.addEventListener("change", renderAll);
    new MutationObserver(renderAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }).catch((e) => {
    el("tiles").innerHTML = `<p class="err">The results could not be loaded (${e.message}). Reload the page to try again.</p>`;
  });
})();
