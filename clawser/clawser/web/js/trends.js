const trendFamilies = [
  {key: "ships", label: "Ships", target: "trend-ships"},
  {key: "production", label: "Production", target: "trend-production"},
  {key: "planet_count", label: "Planets", target: "trend-planets"},
  {key: "fleets", label: "Fleets", target: "trend-fleets"}
];

function makeTrace(data, player, series, key) {
  const color = colorForOwner(Number(player)).main;
  return {
    x: data.step,
    y: series[key],
    name: `${playerLabel(Number(player))} ${key.replace("_", " ")}`,
    type: "scatter",
    mode: "lines",
    line: {color, width: 2}
  };
}

function plotTheme(title) {
  return {
    title: {text: title, font: {color: "#e0e0f0", size: 15}},
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: {color: "#e0e0f0", family: "Outfit"},
    margin: {t: 42, r: 20, b: 40, l: 54},
    xaxis: {gridcolor: "rgba(100,120,255,0.10)", zerolinecolor: "rgba(100,120,255,0.15)"},
    yaxis: {gridcolor: "rgba(100,120,255,0.10)", zerolinecolor: "rgba(100,120,255,0.15)"},
    legend: {orientation: "h"}
  };
}

async function loadTrends() {
  if (!state.replayId) return;
  const data = await api(`/api/trends/${state.replayId}`);
  $("trend-controls").innerHTML = trendFamilies.map((f) => `<label><input type="checkbox" data-family="${f.key}" checked> ${f.label}</label>`).join("");
  function render() {
    trendFamilies.forEach((family) => {
      const visible = $(`trend-controls`).querySelector(`[data-family="${family.key}"]`).checked;
      $(family.target).style.display = visible ? "block" : "none";
      if (!visible) return;
      let traces;
      if (family.key === "fleets") {
        traces = [{x: data.step, y: data.fleet_count, name: "all fleets", type: "scatter", mode: "lines", line: {color: "#a777e3", width: 2}}];
        Object.entries(data.players).forEach(([player, series]) => traces.push(makeTrace(data, player, series, "fleets")));
      } else {
        traces = Object.entries(data.players).map(([player, series]) => makeTrace(data, player, series, family.key));
      }
      Plotly.newPlot(family.target, traces, plotTheme(family.label), {responsive: true, displayModeBar: false});
    });
  }
  $("trend-controls").querySelectorAll("input").forEach((input) => input.addEventListener("change", render));
  render();
}
