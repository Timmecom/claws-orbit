"""Quick smoke test for bleed_001 vs v2_value."""
import sys
import traceback
sys.path.insert(0, "test_agents_v2")
sys.path.insert(0, "rule-agents")

from arena_core import run_series, summarize_head_to_head

N = 10
print(f"Running {N} games: bleed_001 (A) vs v2_value (B) ...", flush=True)
try:
    results = run_series(
        ["rule-agents/bleed_001.py", "rule-agents/v2_value.py"],
        games=N,
        players=2,
        policy_mode="stochastic",
        seed_base=42,
    )
except Exception:
    traceback.print_exc()
    sys.exit(1)

for i, g in enumerate(results, 1):
    winner = ",".join(g["winner_roles"])
    print(f"  game {i:02d}: winner={winner}  steps={g['steps']}", flush=True)

w_a, w_b, ties = summarize_head_to_head(results)
print(f"\nResults: A(bleed_001)={w_a}  B(v2_value)={w_b}  ties={ties}", flush=True)
pct = w_a / N * 100 if N > 0 else 0
print(f"bleed_001 win rate: {pct:.0f}%", flush=True)
