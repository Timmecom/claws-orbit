import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / "python_version"
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))

from state_set_curriculum import StateSetBuffer, priority_from_advantages


def _snapshot(num_agents=2, step_count=20, done=False):
    return {
        "schema_version": 1,
        "num_agents": num_agents,
        "step_count": step_count,
        "done": done,
    }


def test_state_set_buffer_capacity_and_partition_sampling():
    buf = StateSetBuffer(capacity=3, seed=123)
    assert buf.insert([_snapshot(2), _snapshot(4), _snapshot(2), _snapshot(4)], [1, 2, 3, 4]) == 4
    assert len(buf) == 3
    assert buf.diagnostics()["fill"] == 3

    p2 = buf.sample(10, num_players=2)
    assert p2
    assert all(record.num_players == 2 for record in p2)

    p4 = buf.sample(10, num_players=4)
    assert p4
    assert all(record.num_players == 4 for record in p4)


def test_state_set_buffer_rejects_unsafe_states():
    buf = StateSetBuffer(capacity=8, min_step=10, max_step=50)
    inserted = buf.insert([
        _snapshot(2, step_count=5),
        _snapshot(2, step_count=60),
        _snapshot(2, step_count=20, done=True),
        {"num_agents": 2, "step_count": 20, "done": False},
        _snapshot(2, step_count=20),
    ])
    assert inserted == 1
    diag = buf.diagnostics()
    assert diag["reject_counts"]["too_early"] == 1
    assert diag["reject_counts"]["too_late"] == 1
    assert diag["reject_counts"]["terminal"] == 1
    assert diag["reject_counts"]["missing_schema"] == 1


def test_state_set_buffer_updates_priorities_by_record_id():
    buf = StateSetBuffer(capacity=4)
    buf.insert([_snapshot(2), _snapshot(2)], [1.0, 2.0])
    ids = [record.record_id for record in buf.records]
    assert buf.update_priorities([ids[0], 9999], [10.0, 20.0]) == 1
    assert buf.records[0].priority == 10.0
    assert buf.records[1].priority == 2.0


def test_state_set_buffer_filters_by_required_tags():
    from state_set_curriculum import StateStartRecord

    buf = StateSetBuffer(capacity=8, seed=0)
    records = [
        StateStartRecord(_snapshot(2), priority=1.0, num_players=2, step_count=20, tags=("midgame",)),
        StateStartRecord(_snapshot(2), priority=1.0, num_players=2, step_count=20, tags=("endgame", "failure_state")),
        StateStartRecord(_snapshot(4), priority=1.0, num_players=4, step_count=20, tags=("endgame", "failure_state")),
    ]
    assert buf.insert(records) == 3
    p2_failure = buf.sample(8, num_players=2, required_tags=("failure_state",))
    assert len(p2_failure) == 1
    assert p2_failure[0].num_players == 2
    assert "failure_state" in p2_failure[0].tags
    assert buf.sample(8, num_players=2, required_tags=("missing",)) == []


def test_priority_from_advantages():
    adv = np.asarray([[1.0, -2.0], [-3.0, 4.0]], dtype=np.float32)
    np.testing.assert_allclose(priority_from_advantages(adv, "abs_gae_mean"), [2.0, 3.0])
    np.testing.assert_allclose(priority_from_advantages(adv, "abs_gae_max"), [3.0, 4.0])
