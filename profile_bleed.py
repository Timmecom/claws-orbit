"""Profile bleed_001 to find bottlenecks."""
import sys, cProfile, pstats, io
sys.path.insert(0, "test_agents_v2")
sys.path.insert(0, "rule-agents")

from arena_core import run_series

pr = cProfile.Profile()
pr.enable()

results = run_series(
    ["rule-agents/bleed_001.py", "rule-agents/v2_value.py"],
    games=1,
    players=2,
    policy_mode="stochastic",
    seed_base=42,
)

pr.disable()
s = io.StringIO()
ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
ps.print_stats(40)
print(s.getvalue())

s2 = io.StringIO()
ps2 = pstats.Stats(pr, stream=s2).sort_stats("tottime")
ps2.print_stats(40)
print("\n=== BY TOTAL TIME ===")
print(s2.getvalue())
