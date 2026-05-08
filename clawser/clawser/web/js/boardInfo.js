function fmt(value, digits = 2) {
  return typeof value === "number" ? value.toFixed(digits) : value ?? "n/a";
}

function drawThumbnail(canvas, thumbnail) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#050512";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  (thumbnail.planets || []).forEach((p) => {
    const color = colorForOwner(p.owner);
    const x = (p.x / 100) * canvas.width;
    const y = ((100 - p.y) / 100) * canvas.height;
    ctx.fillStyle = color.main;
    ctx.beginPath();
    ctx.arc(x, y, Math.max(2, p.r * 0.8), 0, Math.PI * 2);
    ctx.fill();
    if (p.is_comet) {
      ctx.strokeStyle = "#fff";
      ctx.stroke();
    }
  });
}

async function loadBoardInfo() {
  if (!state.replayId) return;
  const [board, index] = await Promise.all([
    api(`/api/board/${state.replayId}`),
    api("/api/board/index/status")
  ]);
  const startingIds = new Set(board.starting_planets.map((p) => p.id));
  drawBoardCanvas($("board-info-canvas"), {planets: board.initial_planets, fleets: [], players: []}, {showFleets: false, showActions: false, showOrbits: true, startingIds});
  $("board-info-identity").innerHTML = "";
  $("board-info-identity").append(
    metric("Episode", board.episode_id),
    metric("Seed", board.seed),
    metric("Players", (board.team_names || []).map((n, i) => n || `Player ${i}`).join(" vs ")),
    metric("Episode steps", board.configuration.episodeSteps ?? board.replay.steps),
    metric("Ship speed", board.configuration.shipSpeed ?? "n/a"),
    metric("Comet speed", board.configuration.cometSpeed ?? "n/a")
  );
  $("board-info-layout-metrics").innerHTML = "";
  $("board-info-layout-metrics").append(
    metric("Planets", board.planet_count),
    metric("Rotating / static", `${board.rotating_planet_count} / ${board.static_planet_count}`),
    metric("Comets", `${board.comet_count} (${(board.comet_planet_ids || []).join(", ") || "none"})`),
    metric("Total production", fmt(board.total_production, 1)),
    metric("Rotating production share", `${fmt(board.rotating_production_share * 100, 1)}%`),
    metric("Mean production", `${fmt(board.production_per_planet, 2)} +/- ${fmt(board.production_stddev, 2)}`),
    metric("Largest planet", board.largest_planet ? `#${board.largest_planet.id} prod ${board.largest_planet.production}` : "n/a"),
    metric("Closest opponent start", board.closest_starting_pair ? `${fmt(board.closest_starting_pair.distance, 2)} units` : "n/a")
  );
  $("board-info-quadrants").innerHTML = "";
  Object.entries(board.quadrants).forEach(([q, item]) => {
    $("board-info-quadrants").append(metric(q, `${item.planet_count} planets | ${(item.production_share * 100).toFixed(1)}% prod | quotient ${item.quotient.toFixed(3)}`));
  });
  $("board-info-starting").innerHTML = `<table><thead><tr><th>Planet</th><th>Team</th><th>Ships</th><th>Production</th><th>Quadrant</th></tr></thead><tbody>${
    board.starting_planets.map((p) => `<tr><td>#${p.id}</td><td>${p.team_name}</td><td>${Math.round(p.ships)}</td><td>${p.production}</td><td>${p.quadrant}</td></tr>`).join("")
  }</tbody></table>`;
  renderSimilarPanel(index);
}
window.loadBoardInfo = loadBoardInfo;

function renderSimilarPanel(status) {
  const el = $("board-info-similar");
  el.innerHTML = `<h3>Find Similar Boards</h3>`;
  if (!status.indexed) {
    const banner = document.createElement("div");
    banner.className = "metric";
    banner.innerHTML = `<strong>Index is empty</strong><span>Build it from the local replay corpus.</span><br><button id="build-index-btn">Build index</button>`;
    el.append(banner);
    $("build-index-btn").addEventListener("click", async () => {
      $("build-index-btn").textContent = "Building...";
      const result = await api("/api/board/index/build", {method: "POST"});
      setStatus(`Indexed ${result.indexed} boards in ${result.took_ms} ms.`);
      await loadBoardInfo();
    });
  } else {
    el.append(metric("Indexed boards", status.indexed));
  }
  const btn = document.createElement("button");
  btn.id = "similar-btn";
  btn.textContent = "Find similar boards";
  btn.addEventListener("click", findSimilarBoards);
  el.append(btn);
  const results = document.createElement("div");
  results.id = "similar-results";
  el.append(results);
}

async function findSimilarBoards() {
  const data = await api(`/api/board/${state.replayId}/similar`);
  const results = $("similar-results");
  results.innerHTML = data.results.length ? "" : "<p>No similar boards found. Build or refresh the index.</p>";
  data.results.forEach((r, idx) => {
    const card = document.createElement("div");
    card.className = "similar-card";
    card.innerHTML = `<canvas width="80" height="80"></canvas><div><strong>${r.episode_id}</strong><p>score ${Number(r.score).toFixed(4)}</p><p>${(r.reasons || []).join(", ")}</p></div><button data-path="${r.path}">Open</button>`;
    results.append(card);
    drawThumbnail(card.querySelector("canvas"), r.thumbnail);
    card.querySelector("button").addEventListener("click", async () => {
      const loaded = await api("/api/board/load-similar", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({path: r.path})});
      state.replayId = loaded.replay.id;
      await refreshReplays();
      $("replay-select").value = state.replayId;
      await selectReplay(state.replayId);
      document.querySelector('[data-tab="board"]').click();
    });
  });
}
