async function loadSummarySections() {
  const data = await api("/api/summary/sections");
  const saved = JSON.parse(localStorage.getItem("clawser.summarySections") || "null");
  const sections = saved || data.sections.map((s) => s.name);
  $("summary-sections").innerHTML = sections.map((name) => {
    const spec = data.sections.find((s) => s.name === name) || {name, title: name};
    return `<label draggable="true" data-section-row="${spec.name}"><input type="checkbox" data-section="${spec.name}" checked> ${spec.title}</label>`;
  }).join("");
  let dragging = null;
  $("summary-sections").querySelectorAll("label").forEach((label) => {
    label.addEventListener("dragstart", () => dragging = label);
    label.addEventListener("dragover", (event) => event.preventDefault());
    label.addEventListener("drop", (event) => {
      event.preventDefault();
      if (dragging && dragging !== label) {
        label.before(dragging);
        localStorage.setItem("clawser.summarySections", JSON.stringify(selectedSections(false)));
      }
    });
  });
}

function selectedSections(checkedOnly = true) {
  const inputs = Array.from($("summary-sections").querySelectorAll("input"));
  return inputs.filter((input) => !checkedOnly || input.checked).map((input) => input.dataset.section);
}

function renderMarkdown(markdown) {
  $("summary-output").value = markdown;
  $("summary-rendered").innerHTML = window.marked ? marked.parse(markdown) : `<pre>${markdown}</pre>`;
}

$("summary-build").addEventListener("click", async () => {
  const data = await api(`/api/summary/${state.replayId}`, { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ sections: selectedSections(), checkpoint: $("checkpoint-select").value, step: Number($("model-step").value) }) });
  renderMarkdown(data.markdown || "");
});

async function downloadSummary(fmt) {
  const response = await fetch(`/api/summary/${state.replayId}/download`, { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ sections: selectedSections(), fmt, checkpoint: $("checkpoint-select").value, step: Number($("model-step").value) }) });
  if (!response.ok) throw new Error(await response.text());
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = fmt === "json" ? "clawser-summary.json" : "clawser-summary.md";
  a.click();
  URL.revokeObjectURL(url);
}

$("summary-download").addEventListener("click", () => downloadSummary("md"));
$("summary-download-json").addEventListener("click", () => downloadSummary("json"));
