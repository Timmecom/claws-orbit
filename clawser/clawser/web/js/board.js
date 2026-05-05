function metric(label, value) {
  const div = document.createElement("div");
  div.className = "metric";
  div.innerHTML = `<strong>${label}</strong><span>${value}</span>`;
  return div;
}

async function loadBoard() {
  if (!state.replayId) return;
  const board = await api(`/api/board/${state.replayId}`);
  const el = $("board-info");
  el.innerHTML = "";
  el.append(metric("Planets", board.planet_count));
  el.append(metric("Total production", board.total_production));
  el.append(metric("Initial ships", board.total_initial_ships));
  el.append(metric("Angular velocity", Number(board.angular_velocity).toFixed(6)));
  el.append(metric("Quadrants", Object.entries(board.production_by_quadrant).map(([k, v]) => `${k}: ${v}`).join(" | ")));
}

function ownerClass(owner) { return `owner-${owner}`; }

async function loadStep(step) {
  if (!state.replayId) return;
  const data = await api(`/api/replay/${state.replayId}/step/${step}`);
  $("step-slider").value = step;
  $("step-label").textContent = step;
  renderBoard(data);
}

function renderBoard(step) {
  const svg = $("board-svg");
  svg.innerHTML = `<defs><marker id="arrow" markerWidth="5" markerHeight="5" refX="4" refY="2.5" orient="auto"><path d="M0,0 L5,2.5 L0,5 Z" fill="#1b6f68"></path></marker></defs>`;
  const sun = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  sun.setAttribute("cx", 50); sun.setAttribute("cy", 50); sun.setAttribute("r", 4); sun.setAttribute("fill", "#f2c14e");
  svg.appendChild(sun);
  step.planets.forEach((p) => {
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    c.setAttribute("class", `planet ${ownerClass(p.owner)}`);
    c.setAttribute("cx", p.x); c.setAttribute("cy", 100 - p.y); c.setAttribute("r", Math.max(1.2, p.radius));
    const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
    title.textContent = `P${p.id} owner=${p.owner} ships=${p.ships} prod=${p.production}`;
    c.appendChild(title);
    svg.appendChild(c);
    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("x", p.x); text.setAttribute("y", 100 - p.y + .8); text.setAttribute("text-anchor", "middle"); text.setAttribute("font-size", "2.4");
    text.textContent = Math.round(p.ships);
    svg.appendChild(text);
  });
  step.fleets.forEach((f) => {
    const pt = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    pt.setAttribute("class", "fleet");
    pt.setAttribute("cx", f.x); pt.setAttribute("cy", 100 - f.y); pt.setAttribute("r", 0.9 + Math.min(2, f.ships / 30));
    pt.setAttribute("fill", f.owner === 0 ? "#2474b5" : "#c44e52");
    svg.appendChild(pt);
  });
  if ($("action-toggle").checked) {
    step.players.forEach((player) => player.action.forEach((a) => {
      const src = step.planets.find((p) => p.id === a.from_planet_id);
      if (!src) return;
      const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
      const len = Math.min(16, 5 + a.ships / 4);
      line.setAttribute("class", "action");
      line.setAttribute("x1", src.x); line.setAttribute("y1", 100 - src.y);
      line.setAttribute("x2", src.x + Math.cos(a.angle) * len); line.setAttribute("y2", 100 - (src.y + Math.sin(a.angle) * len));
      svg.appendChild(line);
    }));
  }
}

$("step-slider").addEventListener("input", (event) => loadStep(Number(event.target.value)));
$("action-toggle").addEventListener("change", () => loadStep(Number($("step-slider").value)));
$("play-btn").addEventListener("click", () => {
  state.playing = !state.playing;
  $("play-btn").textContent = state.playing ? "Pause" : "Play";
  clearInterval(state.timer);
  if (state.playing) {
    state.timer = setInterval(() => {
      let next = Number($("step-slider").value) + 2;
      if (next > Number($("step-slider").max)) next = 0;
      loadStep(next);
    }, 250);
  }
});

async function loadEvents() {
  if (!state.replayId) return;
  const data = await api(`/api/replay/${state.replayId}/events`);
  $("events-list").innerHTML = data.events.slice(0, 80).map((e) => `<li>Step ${e.step}: ${e.message}</li>`).join("");
}

$("similar-btn").addEventListener("click", async () => {
  const data = await api(`/api/board/${state.replayId}/similar`);
  $("similar-results").innerHTML = data.results.length ? data.results.map((r) => `<div class="metric"><strong>${r.episode_id}</strong><span>${Number(r.score).toFixed(4)} ${r.path}</span></div>`).join("") : "<p>No index found. Run python -m clawser.clawser.cli index-boards.</p>";
});

