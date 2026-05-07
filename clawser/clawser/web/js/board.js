const boardRuntime = {
  stepCache: new Map(),
  currentStep: 0,
  nextStep: null,
  speed: 1,
  playing: false,
  lastFrame: performance.now(),
  progress: 0,
  stars: Array.from({length: 160}, () => ({x: Math.random() * 100, y: Math.random() * 100, a: 0.2 + Math.random() * 0.8}))
};
const BASE_FRAME_MS = 200;

function metric(label, value, accent = "var(--accent-1)") {
  const div = document.createElement("div");
  div.className = "metric";
  div.style.borderLeftColor = accent;
  div.innerHTML = `<strong>${label}</strong><span>${value ?? "n/a"}</span>`;
  return div;
}
window.metric = metric;

function worldToCanvas(canvas, x, y) {
  return {x: (x / 100) * canvas.width, y: ((100 - y) / 100) * canvas.height};
}
window.worldToCanvas = worldToCanvas;

function drawBoardCanvas(canvas, step, options = {}) {
  if (!canvas || !step) return;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const scale = canvas.width / 100;
  ctx.fillStyle = "#050512";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  boardRuntime.stars.forEach((s) => {
    const p = worldToCanvas(canvas, s.x, s.y);
    ctx.fillStyle = `rgba(255,255,255,${s.a * 0.65})`;
    ctx.fillRect(p.x, p.y, 1, 1);
  });
  const sun = worldToCanvas(canvas, 50, 50);
  const pulse = 1 + Math.sin(performance.now() * 0.003) * 0.08;
  const grad = ctx.createRadialGradient(sun.x, sun.y, 2 * scale, sun.x, sun.y, 12 * scale * pulse);
  grad.addColorStop(0, "rgba(255,214,102,0.95)");
  grad.addColorStop(1, "rgba(255,160,40,0)");
  ctx.fillStyle = grad;
  ctx.beginPath(); ctx.arc(sun.x, sun.y, 12 * scale * pulse, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#ffd166";
  ctx.beginPath(); ctx.arc(sun.x, sun.y, 3.8 * scale, 0, Math.PI * 2); ctx.fill();

  if (options.showOrbits !== false) {
    step.planets.filter((p) => p.is_comet || Math.hypot(p.x - (p.init_x ?? p.x), p.y - (p.init_y ?? p.y)) > 0.01).forEach((p) => {
      const radius = Math.hypot((p.init_x ?? p.x) - 50, (p.init_y ?? p.y) - 50) * scale;
      ctx.setLineDash(p.is_comet ? [4, 4] : [2, 5]);
      ctx.strokeStyle = p.is_comet ? "rgba(255,255,255,0.20)" : "rgba(110,142,251,0.12)";
      ctx.beginPath(); ctx.arc(sun.x, sun.y, radius, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
    });
  }

  step.planets.forEach((p) => {
    const pos = worldToCanvas(canvas, p.x, p.y);
    const color = colorForOwner(p.owner);
    const r = Math.max(2.2, p.radius) * scale;
    ctx.shadowColor = color.glow;
    ctx.shadowBlur = p.owner >= 0 ? 18 : 6;
    ctx.fillStyle = color.main;
    ctx.beginPath(); ctx.arc(pos.x, pos.y, r, 0, Math.PI * 2); ctx.fill();
    ctx.shadowBlur = 0;
    ctx.strokeStyle = p.is_comet ? "#ffffff" : "rgba(255,255,255,0.45)";
    ctx.lineWidth = p.is_comet ? 2 : 1;
    ctx.stroke();
    if (options.startingIds?.has(p.id)) {
      ctx.strokeStyle = color.main;
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.arc(pos.x, pos.y, r + 5, 0, Math.PI * 2); ctx.stroke();
    }
    if (p.is_comet) {
      ctx.fillStyle = "#fff";
      ctx.font = `${Math.max(10, r)}px "JetBrains Mono"`;
      ctx.textAlign = "center";
      ctx.fillText("*", pos.x, pos.y - r - 4);
    }
    ctx.fillStyle = "#060614";
    ctx.font = `${Math.max(10, Math.min(18, r))}px "JetBrains Mono"`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(Math.round(p.ships), pos.x, pos.y);
  });

  if (options.showActions !== false) {
    step.players?.forEach((player) => player.action.forEach((a) => {
      const src = step.planets.find((p) => p.id === a.from_planet_id);
      if (!src) return;
      const start = worldToCanvas(canvas, src.x, src.y);
      const len = Math.min(18, 5 + a.ships / 4) * scale;
      const end = {x: start.x + Math.cos(a.angle) * len, y: start.y - Math.sin(a.angle) * len};
      ctx.strokeStyle = colorForOwner(player.player).main;
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(start.x, start.y); ctx.lineTo(end.x, end.y); ctx.stroke();
    }));
  }

  if (options.showFleets !== false) {
    step.fleets.forEach((f) => {
      const interp = options.nextStep?.fleets?.find((n) => n.id === f.id);
      const t = options.interp ?? 0;
      const x = interp ? f.x + (interp.x - f.x) * t : f.x;
      const y = interp ? f.y + (interp.y - f.y) * t : f.y;
      const pos = worldToCanvas(canvas, x, y);
      const color = colorForOwner(f.owner);
      ctx.strokeStyle = color.glow;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(pos.x - Math.cos(f.angle) * 10, pos.y + Math.sin(f.angle) * 10);
      ctx.lineTo(pos.x, pos.y);
      ctx.stroke();
      ctx.shadowColor = color.glow;
      ctx.shadowBlur = 12;
      ctx.fillStyle = color.main;
      ctx.beginPath(); ctx.arc(pos.x, pos.y, Math.max(3, Math.min(9, 3 + f.ships / 18)), 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0;
    });
  }

  if (options.centroid) {
    const p = worldToCanvas(canvas, options.centroid.x, options.centroid.y);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(p.x, p.y, (options.centroid.radius || 4) * scale, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(p.x - 8, p.y); ctx.lineTo(p.x + 8, p.y); ctx.moveTo(p.x, p.y - 8); ctx.lineTo(p.x, p.y + 8); ctx.stroke();
  }
}
window.drawBoardCanvas = drawBoardCanvas;

async function getStep(step) {
  if (!state.replayId) return null;
  const clamped = Math.max(0, Math.min(step, state.replay.steps - 1));
  if (!boardRuntime.stepCache.has(clamped)) {
    boardRuntime.stepCache.set(clamped, await api(`/api/replay/${state.replayId}/step/${clamped}`));
  }
  return boardRuntime.stepCache.get(clamped);
}

async function loadStep(step) {
  if (!state.replayId) return;
  boardRuntime.currentStep = Math.max(0, Math.min(step, state.replay.steps - 1));
  state.currentStep = boardRuntime.currentStep;
  boardRuntime.progress = 0;
  const data = await getStep(boardRuntime.currentStep);
  boardRuntime.nextStep = await getStep(Math.min(boardRuntime.currentStep + 1, state.replay.steps - 1));
  $("step-slider").value = boardRuntime.currentStep;
  $("step-label").textContent = `${boardRuntime.currentStep} / ${state.replay.steps - 1}`;
  renderScoreboard(data);
  drawBoardCanvas($("board-canvas"), data, {
    nextStep: boardRuntime.nextStep,
    interp: boardRuntime.progress,
    showActions: $("action-toggle").checked,
    showOrbits: $("orbits-toggle").checked
  });
}
window.loadStep = loadStep;

function renderScoreboard(step) {
  const stats = new Map();
  (state.playerLabels || []).forEach((_, i) => stats.set(i, {ships: 0, planets: 0, production: 0}));
  step.planets.forEach((p) => {
    if (p.owner < 0) return;
    if (!stats.has(p.owner)) stats.set(p.owner, {ships: 0, planets: 0, production: 0});
    const s = stats.get(p.owner);
    s.ships += p.ships; s.planets += 1; s.production += p.production;
  });
  $("scoreboard").innerHTML = Array.from(stats.entries()).map(([owner, s]) => {
    const c = colorForOwner(owner);
    return `<div class="score-card" style="background:${c.bg};border-color:${c.glow}">
      <strong style="color:${c.main}">${playerLabel(owner)}</strong>
      <div class="score-line"><span>ships</span><span class="score-value">${Math.round(s.ships)}</span></div>
      <div class="score-line"><span>planets</span><span class="score-value">${s.planets}</span></div>
      <div class="score-line"><span>production</span><span class="score-value">${s.production.toFixed(1)}</span></div>
    </div>`;
  }).join("");
}

function renderTick(now) {
  const dt = now - boardRuntime.lastFrame;
  boardRuntime.lastFrame = now;
  if (boardRuntime.playing && state.replay) {
    boardRuntime.progress += (dt / BASE_FRAME_MS) * boardRuntime.speed;
    if (boardRuntime.progress >= 1) {
      const next = boardRuntime.currentStep + Math.floor(boardRuntime.progress);
      boardRuntime.progress %= 1;
      loadStep(next > state.replay.steps - 1 ? 0 : next);
    }
  }
  const step = boardRuntime.stepCache.get(boardRuntime.currentStep);
  if (step) {
    drawBoardCanvas($("board-canvas"), step, {
      nextStep: boardRuntime.nextStep,
      interp: boardRuntime.progress,
      showActions: $("action-toggle").checked,
      showOrbits: $("orbits-toggle").checked
    });
  }
  requestAnimationFrame(renderTick);
}
requestAnimationFrame(renderTick);

function setPlaying(value) {
  boardRuntime.playing = value;
  $("play-btn").textContent = value ? "Pause" : "Play";
}

[0.25, 0.5, 1, 2, 4, 8, 16].forEach((speed) => {
  const btn = document.createElement("button");
  btn.dataset.speed = speed;
  btn.textContent = `${speed}x`;
  if (speed === 1) btn.classList.add("active");
  btn.addEventListener("click", () => {
    boardRuntime.speed = speed;
    document.querySelectorAll("#speed-buttons button").forEach((b) => b.classList.toggle("active", Number(b.dataset.speed) === speed));
  });
  $("speed-buttons").append(btn);
});

$("step-slider").addEventListener("input", (event) => loadStep(Number(event.target.value)));
$("action-toggle").addEventListener("change", () => loadStep(boardRuntime.currentStep));
$("orbits-toggle").addEventListener("change", () => loadStep(boardRuntime.currentStep));
$("restart-btn").addEventListener("click", () => loadStep(0));
$("step-back-btn").addEventListener("click", () => loadStep(boardRuntime.currentStep - 1));
$("step-fwd-btn").addEventListener("click", () => loadStep(boardRuntime.currentStep + 1));
$("end-btn").addEventListener("click", () => loadStep(state.replay.steps - 1));
$("play-btn").addEventListener("click", () => setPlaying(!boardRuntime.playing));
window.addEventListener("keydown", (event) => {
  if (state.activeTab !== "replay" || event.target.matches("input,textarea,select")) return;
  if (event.code === "Space") { event.preventDefault(); setPlaying(!boardRuntime.playing); }
  if (event.key === "ArrowLeft") loadStep(boardRuntime.currentStep - 1);
  if (event.key === "ArrowRight") loadStep(boardRuntime.currentStep + 1);
  if (event.key.toLowerCase() === "r") loadStep(0);
  if (event.key === "Home") loadStep(0);
  if (event.key === "End") loadStep(state.replay.steps - 1);
});

async function loadEvents() {
  if (!state.replayId) return;
  const data = await api(`/api/replay/${state.replayId}/events`);
  $("events-list").innerHTML = data.events.slice(0, 80).map((e) => `<li data-step="${e.step}">Step ${e.step}: ${e.message}</li>`).join("");
  $("events-list").querySelectorAll("li").forEach((li) => li.addEventListener("click", () => loadStep(Number(li.dataset.step))));
}
window.loadEvents = loadEvents;
