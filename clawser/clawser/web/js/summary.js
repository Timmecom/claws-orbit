async function loadSummarySections() {
  const data = await api("/api/summary/sections");
  $("summary-sections").innerHTML = data.sections.map((s) => `<label><input type="checkbox" data-section="${s.name}" checked> ${s.title}</label>`).join("<br>");
}

function selectedSections() {
  return Array.from($("summary-sections").querySelectorAll("input:checked")).map((input) => input.dataset.section);
}

$("summary-build").addEventListener("click", async () => {
  const text = await api(`/api/summary/${state.replayId}`, { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ sections: selectedSections(), checkpoint: $("checkpoint-select").value, step: Number($("model-step").value) }) });
  $("summary-output").value = text;
});

$("summary-download").addEventListener("click", async () => {
  const response = await fetch(`/api/summary/${state.replayId}/download`, { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ sections: selectedSections(), fmt: "md", checkpoint: $("checkpoint-select").value, step: Number($("model-step").value) }) });
  if (!response.ok) throw new Error(await response.text());
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "clawser-summary.md";
  a.click();
  URL.revokeObjectURL(url);
});
