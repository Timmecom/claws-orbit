async function loadTrends() {
  if (!state.replayId) return;
  const data = await api(`/api/trends/${state.replayId}`);
  const traces = [];
  Object.entries(data.players).forEach(([player, series]) => {
    traces.push({ x: data.step, y: series.ships, name: `P${player} ships`, type: "scatter" });
    traces.push({ x: data.step, y: series.production, name: `P${player} production`, type: "scatter" });
    traces.push({ x: data.step, y: series.planet_count, name: `P${player} planets`, type: "scatter", yaxis: "y2" });
  });
  traces.push({ x: data.step, y: data.fleet_count, name: "fleets", type: "scatter", yaxis: "y2" });
  Plotly.newPlot("trend-chart", traces, { margin: { t: 20 }, yaxis2: { overlaying: "y", side: "right" }, legend: { orientation: "h" } }, { responsive: true });
}

