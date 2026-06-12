from __future__ import annotations

from test_agents_v1 import matchup_compare


def test_run_comparison_runs_cartesian_product_with_distinct_seeds(monkeypatch) -> None:
    calls = []

    def fake_run_series(**kwargs):
        calls.append(kwargs)
        return [{"winner": "unused"}] * kwargs["games"]

    monkeypatch.setattr(matchup_compare, "run_series", fake_run_series)
    monkeypatch.setattr(matchup_compare, "summarize_head_to_head", lambda results: (2, 1, 0))

    results = matchup_compare.run_comparison(
        ["starter", "random"],
        ["noop", "rand_starter"],
        games=3,
        requested_players=2,
        policy_mode="deterministic",
        seed=10,
    )

    assert len(results) == 4
    assert [call["agent_specs"] for call in calls] == [
        ["starter", "noop"],
        ["starter", "rand_starter"],
        ["random", "noop"],
        ["random", "rand_starter"],
    ]
    assert [call["seed_base"] for call in calls] == [10, 13, 16, 19]
    assert len({id(call["competitor_cache"]) for call in calls}) == 1


def test_render_table_uses_rows_and_columns_in_requested_order() -> None:
    results = [
        matchup_compare.MatchupResult("a", "x", 3, 1, 0),
        matchup_compare.MatchupResult("a", "y", 2, 2, 0),
        matchup_compare.MatchupResult("b", "x", 1, 2, 1),
        matchup_compare.MatchupResult("b", "y", 0, 4, 0),
    ]

    table = matchup_compare.render_table(["a", "b"], ["x", "y"], results)

    assert [cell.strip() for cell in table.splitlines()[0].split("|")] == ["Agent", "x", "y"]
    assert "a     | 3-1-0 (75%) | 2-2-0 (50%)" in table
    assert "b     | 1-2-1 (25%) | 0-4-0 (0%)" in table


def test_parser_requires_both_groups() -> None:
    parser = matchup_compare.build_parser()
    args = parser.parse_args(["--agents", "a", "b", "--opponents", "x"])

    assert args.agents == ["a", "b"]
    assert args.opponents == ["x"]


def test_confidence_label_classifies_better_worse_and_noise() -> None:
    assert matchup_compare.MatchupResult("a", "b", 18, 2, 0).confidence_label == "statistically better"
    assert matchup_compare.MatchupResult("a", "b", 2, 18, 0).confidence_label == "statistically worse"
    assert matchup_compare.MatchupResult("a", "b", 10, 10, 0).confidence_label == "inconclusive/noise"
    assert matchup_compare.MatchupResult("a", "b", 0, 0, 20).confidence_label == "inconclusive/noise"
