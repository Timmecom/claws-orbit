# Adding a Derived Metric

1. Open or create a file under `clawser/clawser/derived/`.
2. Import `derived_metric`.
3. Decorate a function that accepts one `Replay`.
4. Return a number, string, list, or dictionary.

```python
from .registry import derived_metric

@derived_metric(
    name="dummy_metric",
    category="debug",
    description="Returns a fixed value while testing registry wiring.",
)
def dummy_metric(replay):
    return {"value": 42}
```

Restart the server after adding code. Enable or disable the metric from the UI; that state is stored in `clawser/derived_config.json` and is applied during compute and summary generation.
