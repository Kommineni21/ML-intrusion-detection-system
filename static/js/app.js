(() => {
  "use strict";
  const { features, classes } = window.IDS;
  const COLORS = {
    BENIGN: "var(--c-benign)", DoS: "var(--c-dos)", DDoS: "var(--c-ddos)",
    PortScan: "var(--c-portscan)", BruteForce: "var(--c-bruteforce)",
  };
  const $ = (s) => document.querySelector(s);
  const esc = (v) => String(v).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (v) => `${(v * 100).toFixed(1)}%`;

  const form = $("#predict-form");
  const stats = { total: 0, benign: 0, attacks: 0, anom: 0 };
  let currentActual = null; // ground-truth label of a loaded sample

  async function api(url, opts) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || data.detail || `Request failed (${res.status})`);
    return data;
  }

  // ------------------------------------------------------------ status
  async function loadStatus() {
    const el = $("#model-status");
    try {
      const h = await api("/api/health");
      el.textContent = `Model ready · ${h.model}${h.anomaly_detector ? " + IsolationForest" : ""}`;
      el.className = "pill pill-ok";
    } catch (e) {
      el.textContent = "Model not trained - run python main.py";
      el.className = "pill pill-bad";
    }
  }

  // ------------------------------------------------------------ samples
  document.querySelectorAll(".chip").forEach((btn) =>
    btn.addEventListener("click", async () => {
      try {
        const { samples } = await api(`/api/samples?label=${encodeURIComponent(btn.dataset.label)}`);
        const s = samples[0];
        features.forEach((f) => { form.elements[f].value = s[f]; form.elements[f].classList.remove("invalid"); });
        currentActual = s.Label;
        $("#sample-note").textContent = `Loaded a random held-out test record (actual label: ${s.Label}).`;
      } catch (e) { $("#sample-note").textContent = e.message; }
    }));

  form.addEventListener("input", () => { currentActual = null; $("#sample-note").textContent = ""; });
  form.addEventListener("reset", () => {
    currentActual = null; $("#sample-note").textContent = "";
    features.forEach((f) => form.elements[f].classList.remove("invalid"));
  });

  // ------------------------------------------------------------ predict
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const record = {};
    let ok = true;
    features.forEach((f) => {
      const input = form.elements[f];
      const v = input.value.trim();
      const bad = v === "" || isNaN(Number(v)) || Number(v) < 0;
      input.classList.toggle("invalid", bad);
      if (bad) ok = false; else record[f] = Number(v);
    });
    if (!ok) { $("#sample-note").textContent = "Fill every field with a non-negative number."; return; }

    const btn = form.querySelector(".btn-primary");
    btn.disabled = true;
    try {
      const r = await api("/api/predict", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(record),
      });
      renderResult(r);
      addHistory(record, r, currentActual);
      bumpStats([r]);
    } catch (e) {
      $("#result").className = "result empty";
      $("#result").innerHTML = `<p class="error">${esc(e.message)}</p>`;
    } finally { btn.disabled = false; }
  });

  function renderResult(r) {
    const threat = r.is_attack;
    const sorted = Object.entries(r.probabilities).sort((a, b) => b[1] - a[1]);
    const bars = sorted.map(([c, p]) => `
      <div class="bar-row"><span>${esc(c)}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%;background:${COLORS[c]}"></div></div>
        <span class="bar-val">${pct(p)}</span></div>`).join("");
    const anom = r.anomaly ? `
      <div class="anom"><span>Isolation Forest</span>
        <span>${r.anomaly.is_anomaly ? '<b class="flag">Anomalous</b>' : "Looks normal"} · score ${r.anomaly.score.toFixed(3)}</span></div>` : "";
    $("#result").className = "result";
    $("#result").innerHTML = `
      <div class="verdict ${threat ? "threat" : "safe"}">
        <div class="verdict-icon">${threat ? "!" : "✓"}</div>
        <div><div class="verdict-label">${esc(r.prediction)}</div><div class="verdict-status">${esc(r.status)}</div></div>
        <div class="verdict-conf"><b>${pct(r.confidence)}</b><div class="verdict-status">confidence</div></div>
      </div>
      <div class="bars">${bars}</div>${anom}`;
  }

  // ------------------------------------------------------------ stats/history
  function bumpStats(results) {
    results.forEach((r) => {
      stats.total++; r.is_attack ? stats.attacks++ : stats.benign++;
      if (r.anomaly && r.anomaly.is_anomaly) stats.anom++;
    });
    $("#stat-total").textContent = stats.total;
    $("#stat-benign").textContent = stats.benign;
    $("#stat-attacks").textContent = stats.attacks;
    $("#stat-anom").textContent = stats.anom;
  }

  const badge = (label) => `<span class="label-badge"><span class="dot" style="background:${COLORS[label] || "var(--muted)"}"></span>${esc(label)}</span>`;

  function addHistory(record, r, actual) {
    const tbody = $("#history tbody");
    const empty = tbody.querySelector(".empty-row");
    if (empty) empty.remove();
    const tr = document.createElement("tr");
    const actualCell = actual ? `<span class="${actual !== r.prediction ? "mismatch" : ""}">${esc(actual)}</span>` : "-";
    tr.innerHTML = `<td class="num">${new Date().toLocaleTimeString()}</td>
      <td class="num">${esc(record["Destination Port"])}</td><td>${badge(r.prediction)}</td>
      <td class="num">${pct(r.confidence)}</td>
      <td>${r.anomaly ? (r.anomaly.is_anomaly ? "Yes" : "No") : "-"}</td><td>${actualCell}</td>`;
    tbody.prepend(tr);
    while (tbody.rows.length > 100) tbody.deleteRow(-1);
  }

  $("#clear-history").addEventListener("click", () => {
    $("#history tbody").innerHTML = '<tr class="empty-row"><td colspan="6">No detections yet</td></tr>';
  });

  // ------------------------------------------------------------ batch
  $("#batch-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const file = $("#batch-file").files[0];
    const out = $("#batch-result");
    if (!file) return;
    const fd = new FormData(); fd.append("file", file);
    const btn = ev.target.querySelector(".btn-primary");
    btn.disabled = true; out.innerHTML = '<p class="hint" style="margin-top:12px">Analysing…</p>';
    try {
      const d = await api("/api/predict/batch", { method: "POST", body: fd });
      bumpStats(d.results);
      const tags = classes.map((c) => `<span class="tag" style="border-left-color:${COLORS[c]}">${esc(c)}: <b>${d.counts[c]}</b></span>`).join("");
      const acc = d.accuracy !== undefined ? `<span class="tag">Accuracy vs Label column: <b>${pct(d.accuracy)}</b></span>` : "";
      const rows = d.results.slice(0, 500).map((r, i) => `<tr><td class="num">${i + 1}</td><td>${badge(r.prediction)}</td>
        <td class="num">${pct(r.confidence)}</td><td>${r.anomaly ? (r.anomaly.is_anomaly ? "Yes" : "No") : "-"}</td>
        <td>${r.actual ? `<span class="${r.actual !== r.prediction ? "mismatch" : ""}">${esc(r.actual)}</span>` : "-"}</td></tr>`).join("");
      out.innerHTML = `<div class="batch-summary"><span class="tag">Total: <b>${d.total}</b></span>
        <span class="tag" style="border-left-color:var(--bad)">Intrusions: <b>${d.attacks}</b></span>${tags}${acc}</div>
        <div class="table-wrap"><table><thead><tr><th>#</th><th>Prediction</th><th>Confidence</th><th>Anomaly</th><th>Actual</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
        ${d.total > 500 ? `<p class="hint">Showing first 500 of ${d.total} rows.</p>` : ""}`;
    } catch (e) {
      out.innerHTML = `<p class="error">${esc(e.message)}</p>`;
    } finally { btn.disabled = false; }
  });

  $("#download-sample").addEventListener("click", async (ev) => {
    ev.preventDefault();
    try {
      const { samples } = await api("/api/samples?n=50");
      const header = [...features, "Label"];
      const csv = [header.join(","), ...samples.map((s) => header.map((h) => s[h]).join(","))].join("\n");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
      a.download = "sample_traffic.csv"; a.click();
      URL.revokeObjectURL(a.href);
    } catch (e) { $("#batch-result").innerHTML = `<p class="error">${esc(e.message)}</p>`; }
  });

  // ------------------------------------------------------------ model info
  async function loadModelInfo() {
    try {
      const m = await api("/api/model-info");
      $("#model-meta").textContent = `Selected by ${m.selection_metric} · ${m.n_train} train / ${m.n_test} test records`;
      $("#comparison tbody").innerHTML = Object.entries(m.models).map(([name, s]) => `
        <tr class="${name === m.best_model ? "best" : ""}"><td>${esc(name)}</td>
        <td class="num">${s.cv_f1_mean.toFixed(4)} ± ${s.cv_f1_std.toFixed(3)}</td>
        <td class="num">${s.accuracy.toFixed(4)}</td><td class="num">${s.precision_macro.toFixed(4)}</td>
        <td class="num">${s.recall_macro.toFixed(4)}</td><td class="num">${s.f1_macro.toFixed(4)}</td></tr>`).join("");
      const a = m.anomaly_detection;
      if (a) {
        const rates = Object.entries(a.detection_rate_by_class).map(([c, v]) => `${esc(c)} ${pct(v)}`).join(" · ");
        $("#anomaly-info").innerHTML = `<b>Isolation Forest</b> (trained on ${esc(a.trained_on)}): benign-vs-attack
          accuracy ${pct(a.accuracy)}, precision ${pct(a.precision)}, recall ${pct(a.recall)}.<br>Flagged as anomalous: ${rates}`;
      }
      $("#figures").innerHTML = m.figures.map((f) =>
        `<figure><img src="${esc(f)}" alt="${esc(f.split("/").pop().replace(/_/g, " ").replace(".png", ""))}" loading="lazy"></figure>`).join("");
    } catch (e) {
      $("#model-meta").textContent = e.message;
    }
  }

  loadStatus();
  loadModelInfo();
})();
