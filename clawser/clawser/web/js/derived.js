function renderValueCard(name, item) {
  const card = document.createElement("div");
  card.className = "derived-card";
  const meta = item.meta || {};
  card.innerHTML = `<h3>${name}</h3><p>${item.description}</p>`;
  if (item.error) {
    card.append(metric("Error", item.error, "#ef5350"));
    return card;
  }
  const value = item.value;
  if (meta.viz_type === "per_player_bar" || (value && typeof value === "object" && !Array.isArray(value))) {
    const numeric = Object.entries(value || {}).filter(([, v]) => typeof v === "number");
    const max = Math.max(1e-9, ...numeric.map(([, v]) => Math.abs(v)));
    numeric.forEach(([owner, v]) => {
      const color = colorForOwner(Number(owner));
      const row = document.createElement("div");
      row.innerHTML = `<div class="score-line"><span>${playerLabel(Number(owner))}</span><span class="mono">${Number(v).toFixed(3)} ${meta.unit || ""}</span></div><div class="bar"><i style="width:${Math.min(100, Math.abs(v) / max * 100)}%;background:${color.main}"></i></div>`;
      card.append(row);
    });
    if (!numeric.length) card.append(metric("Value", JSON.stringify(value)));
  } else if (Array.isArray(value)) {
    card.append(metric("Samples", value.length));
  } else {
    card.append(metric("Value", typeof value === "number" ? value.toFixed(3) : JSON.stringify(value)));
  }
  return card;
}

async function loadDerived() {
  if (!state.replayId) return;
  const [admin, derived] = await Promise.all([api("/api/derived/admin"), api(`/api/derived/${state.replayId}`)]);
  $("metric-admin").innerHTML = admin.metrics.map((m) => `<label title="${m.description}"><input type="checkbox" data-metric="${m.name}" ${m.enabled ? "checked" : ""}> ${m.name} (${m.category})</label>`).join("");
  $("derived-output").innerHTML = "";
  const groups = {};
  Object.entries(derived.metrics).forEach(([name, item]) => {
    groups[item.category] = groups[item.category] || [];
    groups[item.category].push([name, item]);
  });
  Object.entries(groups).forEach(([category, entries]) => {
    const section = document.createElement("section");
    section.className = "info-section";
    section.innerHTML = `<h3>${category}</h3>`;
    const grid = document.createElement("div");
    grid.className = "grid";
    entries.forEach(([name, item]) => grid.append(renderValueCard(name, item)));
    section.append(grid);
    $("derived-output").append(section);
  });
  $("metric-admin").querySelectorAll("input").forEach((input) => input.addEventListener("change", async () => {
    await api("/api/derived/admin", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ name: input.dataset.metric, enabled: input.checked }) });
    await loadDerived();
  }));
}
