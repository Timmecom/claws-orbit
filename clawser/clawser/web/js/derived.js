async function loadDerived() {
  if (!state.replayId) return;
  const [admin, derived] = await Promise.all([api("/api/derived/admin"), api(`/api/derived/${state.replayId}`)]);
  $("metric-admin").innerHTML = admin.metrics.map((m) => `<label><input type="checkbox" data-metric="${m.name}" ${m.enabled ? "checked" : ""}> ${m.name} (${m.category})</label>`).join("<br>");
  $("derived-output").textContent = JSON.stringify(derived.metrics, null, 2);
  $("metric-admin").querySelectorAll("input").forEach((input) => input.addEventListener("change", async () => {
    await api("/api/derived/admin", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ name: input.dataset.metric, enabled: input.checked }) });
    await loadDerived();
  }));
}

