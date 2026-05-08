function heatColor(value) {
  const v = Math.max(-1, Math.min(1, Number(value) || 0));
  const a = Math.abs(v);
  if (v >= 0) return `rgba(${95 + 120 * a}, ${110 - 20 * a}, ${135 - 70 * a}, ${0.25 + 0.75 * a})`;
  return `rgba(${70 - 20 * a}, ${150 + 50 * a}, ${245}, ${0.25 + 0.75 * a})`;
}

function drawHeatmap(canvas, matrix, options = {}) {
  if (!canvas || !matrix) return;
  const ctx = canvas.getContext("2d");
  const rows = matrix.length || 1;
  const cols = matrix[0]?.length || 1;
  const cw = canvas.width / cols;
  const ch = canvas.height / rows;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  matrix.forEach((row, r) => row.forEach((value, c) => {
    ctx.fillStyle = heatColor(value);
    ctx.fillRect(c * cw, r * ch, Math.ceil(cw), Math.ceil(ch));
  }));
  ctx.strokeStyle = "rgba(255,255,255,0.08)";
  ctx.lineWidth = 1;
  for (let c = 0; c <= cols; c += 1) {
    ctx.beginPath(); ctx.moveTo(c * cw, 0); ctx.lineTo(c * cw, canvas.height); ctx.stroke();
  }
  if (options.title) {
    ctx.fillStyle = "#e0e0f0";
    ctx.font = "12px JetBrains Mono";
    ctx.fillText(options.title, 8, 16);
  }
}
