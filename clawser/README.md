# Clawser

Local replay and model analysis for Orbit Wars.

## Quickstart

From the repository root:

```powershell
python -m clawser.run
```

Open `http://127.0.0.1:8765`. Drag a replay JSON, such as `replay_tool_archive/episode-75896068.json`, into the upload area. The six tabs share the loaded replay list.

## What It Provides

- Board info: static board counts, production totals, quadrants, fingerprints, and similar-board lookup.
- Trends: per-step ships, production, fleets, planet counts, and remaining time.
- Replays: SVG board scrubber with play, 2x speed, fleet markers, actions, and key moments.
- Detailed and derived: decorator-registered metrics that can be enabled or disabled from the UI.
- Model view: checkpoint listing, observation rebuild chokepoint, decoded obs labels, masked policy probabilities when ML dependencies are available.
- Summarizer: long-form `.md` or `.txt` exports with explicit numbers from each tab.

## Adding a Metric

Add a function to `clawser/clawser/derived/*.py`:

```python
from .registry import derived_metric

@derived_metric(
    name="my_metric",
    category="custom",
    description="Short human-readable description.",
)
def my_metric(replay):
    return {"value": 42}
```

Restart the server. The metric appears in the Derived tab. Enable/disable state is stored in `clawser/derived_config.json` and takes effect without a restart.

## Checkpoints

Checkpoint discovery scans `rl/checkpoints/` and `checkpoints_for_training/` for `.zip` files. Model inference uses the same `OrbitWarsTransformerPolicy` and action-mask helpers as `python_version/orbit_env.py` where available.

## Templates

Summary sections live under `clawser/clawser/summarizer/templates/`. Edit the `.j2` files to change the exported narrative without touching route code.

