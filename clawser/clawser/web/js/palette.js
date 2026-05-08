window.PLAYER_COLORS = [
  {main:"#4fc3f7", glow:"rgba(79,195,247,0.35)", bg:"rgba(79,195,247,0.10)"},
  {main:"#ef5350", glow:"rgba(239,83,80,0.35)", bg:"rgba(239,83,80,0.10)"},
  {main:"#66bb6a", glow:"rgba(102,187,106,0.35)", bg:"rgba(102,187,106,0.10)"},
  {main:"#ffa726", glow:"rgba(255,167,38,0.35)", bg:"rgba(255,167,38,0.10)"}
];
window.NEUTRAL_COLOR = {main:"#555570", glow:"rgba(85,85,112,0.25)", bg:"rgba(85,85,112,0.12)"};

window.colorForOwner = function colorForOwner(owner) {
  return owner >= 0 ? window.PLAYER_COLORS[owner % window.PLAYER_COLORS.length] : window.NEUTRAL_COLOR;
};
