async function loadCheckpoints() {
  const data = await api("/api/model/checkpoints");
  $("checkpoint-select").innerHTML = `<option value="">No checkpoint</option>` + data.checkpoints.map((c) => `<option value="${c.path}">${c.relative_path}</option>`).join("");
}

$("model-run").addEventListener("click", async () => {
  const payload = { replay_id: state.replayId, step: Number($("model-step").value), checkpoint: $("checkpoint-select").value };
  const data = await api("/api/model/run", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload) });
  $("model-output").textContent = JSON.stringify(data, null, 2);
});
loadCheckpoints().catch((err) => $("model-output").textContent = err.message);

