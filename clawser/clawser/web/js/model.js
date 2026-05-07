let lastModelPayload = null;

async function loadCheckpoints() {
  const data = await api("/api/model/checkpoints");
  $("checkpoint-select").innerHTML = `<option value="">No checkpoint</option>` + data.checkpoints.map((c) => `<option value="${c.path}">${c.relative_path}</option>`).join("");
}

document.querySelectorAll(".subtabs button").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".subtabs button").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".subtab").forEach((s) => s.classList.remove("active"));
    btn.classList.add("active");
    $(`model-sub-${btn.dataset.sub}`).classList.add("active");
  });
});

function renderGlobals(payload) {
  const names = payload.obs_meta.global_features;
  $("obs-globals").innerHTML = payload.obs.globals.map((value, i) => {
    const width = Math.min(100, Math.abs(value) * 100);
    return `<div class="metric"><strong>${i}. ${names[i]}</strong><span>${Number(value).toFixed(3)}</span><div class="bar"><i style="width:${width}%"></i></div></div>`;
  }).join("");
}

function renderActionBars(payload) {
  const dist = payload.action_distribution;
  if (!dist) {
    $("action-bars").innerHTML = `<p>${payload.reason || "No checkpoint selected."}</p>`;
    return;
  }
  const rows = dist.per_slot.filter((s) => s.launch_p >= 0.05).sort((a, b) => b.launch_p - a.launch_p);
  $("action-bars").innerHTML = `<div class="metric"><strong>Best action</strong><span>planet #${dist.best_action.planet_id} to #${dist.best_action.target_planet_id}, p=${dist.best_action.launch_probability.toFixed(3)}</span></div>` +
    rows.map((slot) => `<details class="derived-card" ${slot.slot === dist.best_action.slot ? "open" : ""}>
      <summary>slot ${slot.slot} / planet #${slot.planet_id} launch ${slot.launch_p.toFixed(3)}</summary>
      <div class="bar"><i style="width:${slot.launch_p * 100}%"></i></div>
      <h3>Targets</h3>
      ${slot.target_top10.map((t) => `<div class="score-line"><span>#${t.planet_id ?? t.slot}</span><span>${t.prob.toFixed(3)}</span></div><div class="bar"><i style="width:${t.prob * 100}%"></i></div>`).join("")}
      <h3>Buckets</h3>
      ${slot.bucket_p.map((p, i) => `<div class="score-line"><span>bucket ${i}</span><span>${p.toFixed(3)}</span></div><div class="bar"><i style="width:${p * 100}%"></i></div>`).join("")}
    </details>`).join("");
}

async function renderModelBoard(payload) {
  const step = await getStep(payload.step);
  drawBoardCanvas($("model-board-canvas"), step, {showActions: false, showOrbits: true, centroid: $("show-centroid").checked ? payload.centroid : null});
  const canvas = $("model-board-canvas");
  const ctx = canvas.getContext("2d");
  const planets = new Map(step.planets.map((p) => [p.id, p]));
  if ($("show-predicted").checked && payload.action_distribution) {
    payload.action_distribution.per_slot.filter((s) => s.launch_p > 0.15 && s.target_top10[0]).forEach((slot) => {
      const src = planets.get(slot.planet_id);
      const dst = planets.get(slot.target_top10[0].planet_id);
      if (!src || !dst) return;
      const a = worldToCanvas(canvas, src.x, src.y);
      const b = worldToCanvas(canvas, dst.x, dst.y);
      ctx.strokeStyle = "rgba(110,142,251,0.85)";
      ctx.lineWidth = 1 + slot.launch_p * 5;
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    });
  }
  if ($("show-actual").checked) {
    payload.actual_action.forEach((action) => {
      const src = planets.get(action.from_planet_id);
      if (!src) return;
      const a = worldToCanvas(canvas, src.x, src.y);
      const len = Math.min(24, 6 + action.ships / 3) * (canvas.width / 100);
      ctx.strokeStyle = "rgba(255,255,255,0.9)";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(a.x + Math.cos(action.angle) * len, a.y - Math.sin(action.angle) * len); ctx.stroke();
    });
  }
}

function renderFeatureInspector(payload) {
  const select = $("feature-select");
  select.innerHTML = payload.obs_meta.planet_features.map((name, i) => `<option value="planet:${i}">${i}. ${name}</option>`).join("") +
    payload.obs_meta.global_features.map((name, i) => `<option value="global:${i}">global ${i}. ${name}</option>`).join("");
  function draw() {
    const [kind, idxRaw] = select.value.split(":");
    const idx = Number(idxRaw);
    const canvas = $("feature-distribution");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const values = kind === "planet" ? payload.obs.my_planets.map((row) => row[idx]) : [payload.obs.globals[idx]];
    const max = Math.max(1e-9, ...values.map((v) => Math.abs(v)));
    values.forEach((value, i) => {
      const w = Math.abs(value) / max * (canvas.width - 110);
      const y = 10 + i * Math.max(3, (canvas.height - 20) / values.length);
      ctx.fillStyle = value >= 0 ? "#ef5350" : "#4fc3f7";
      ctx.fillRect(92, y, w, Math.max(2, (canvas.height - 20) / values.length - 1));
    });
    const sat = kind === "planet" ? payload.feature_saturation.planet_features[idx] : payload.feature_saturation.global_features[idx];
    $("feature-saturation").textContent = `${sat.saturated}/${sat.total} values saturated (${(sat.share * 100).toFixed(1)}%).`;
  }
  select.onchange = draw;
  draw();
}

function renderModel(payload) {
  lastModelPayload = payload;
  $("model-divergence").textContent = payload.divergence_score == null ? payload.reason || "" : `divergence ${payload.divergence_score.toFixed(3)}`;
  drawHeatmap($("obs-my"), payload.obs.my_planets, {title: "my planets"});
  drawHeatmap($("obs-enemy"), payload.obs.enemy_planets, {title: "enemy planets"});
  renderGlobals(payload);
  renderActionBars(payload);
  renderModelBoard(payload);
  renderFeatureInspector(payload);
}

$("model-run").addEventListener("click", async () => {
  const payload = { replay_id: state.replayId, step: Number($("model-step").value), checkpoint: $("checkpoint-select").value };
  const data = await api("/api/model/run", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload) });
  renderModel(data);
});
["show-predicted", "show-actual", "show-centroid"].forEach((id) => $(id).addEventListener("change", () => lastModelPayload && renderModelBoard(lastModelPayload)));
$("feature-mute").addEventListener("click", () => {
  const current = JSON.parse(localStorage.getItem("clawser.mutedFeatures") || "[]");
  if (!current.includes($("feature-select").value)) current.push($("feature-select").value);
  localStorage.setItem("clawser.mutedFeatures", JSON.stringify(current));
  $("muted-features").innerHTML = current.map((item) => `<li>${item}</li>`).join("");
});
loadCheckpoints().catch((err) => $("model-divergence").textContent = err.message);
