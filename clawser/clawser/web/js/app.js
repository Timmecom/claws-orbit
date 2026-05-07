const state = {
  replayId: null,
  replay: null,
  playerLabels: [],
  currentStep: 0,
  activeTab: "board"
};
const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(await response.text());
  return response.headers.get("content-type")?.includes("application/json") ? response.json() : response.text();
}

function setStatus(text) { $("status").textContent = text; }

function playerLabel(index) {
  return state.playerLabels[index] ?? `Player ${index}`;
}
window.playerLabel = playerLabel;

async function refreshReplays() {
  const data = await api("/api/replays");
  const select = $("replay-select");
  select.innerHTML = "";
  data.replays.forEach((r) => {
    const option = document.createElement("option");
    option.value = r.id;
    option.textContent = `${r.episode_id} (${r.steps} steps)`;
    select.appendChild(option);
  });
  if (!state.replayId && data.replays[0]) {
    select.value = data.replays[0].id;
    await selectReplay(data.replays[0].id);
  }
}
window.refreshReplays = refreshReplays;

async function selectReplay(id) {
  state.replayId = id;
  state.replay = await api(`/api/replay/${id}`);
  state.playerLabels = (state.replay.team_names || []).map((name, i) => name || `Player ${i}`);
  $("step-slider").max = Math.max(0, state.replay.steps - 1);
  $("model-step").max = Math.max(0, state.replay.steps - 1);
  setStatus(`Loaded replay ${state.replay.episode_id} with ${state.replay.steps} steps.`);
  await Promise.all([
    loadBoardInfo(),
    loadTrends(),
    loadStep(0),
    loadEvents(),
    loadDerived(),
    loadSummarySections()
  ]);
}
window.selectReplay = selectReplay;

document.querySelectorAll(".tabs button").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.activeTab = btn.dataset.tab;
    document.querySelectorAll(".tabs button").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

$("file-input").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  const data = await api("/api/replays/upload", { method: "POST", body: form });
  state.replayId = data.replay.id;
  await refreshReplays();
  $("replay-select").value = state.replayId;
  await selectReplay(state.replayId);
});

$("path-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const path = $("path-input").value.trim();
  if (!path) return;
  const data = await api("/api/replays/load-path", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ path }) });
  state.replayId = data.replays[0]?.id || state.replayId;
  await refreshReplays();
  $("replay-select").value = state.replayId;
  await selectReplay(state.replayId);
});

$("replay-select").addEventListener("change", (event) => selectReplay(event.target.value));
window.addEventListener("load", () => refreshReplays().catch((err) => setStatus(err.message)));
