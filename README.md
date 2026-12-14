# sensor-agent-lab

A stateful agent loop that manages the lifecycle of deep learning models on
multivariate sensor time series: it queries a time-series store, validates and
chunks the data, pre-trains a self-supervised encoder, searches and mutates
forecasting architectures in parallel, deploys the best one under a latency
budget, then monitors it for drift and recalibrates it when its KPIs decay.

Data: [UCI HAR](https://archive.ics.uci.edu/dataset/240) raw inertial signals
(9 channels: body/total accelerometer and gyroscope, 50 Hz, 30 subjects).

## The loop

```
LOAD ─► VALIDATE ─► REPRESENT ─► SEARCH ─► DEPLOY ─► MONITOR ──► REPORT
 SQL     shape, NaN,  masked AE     CNN / LSTM /   best RMSE    │  ▲
 on      range, dead  pre-training  Transformer,   under the    ▼  │
 DuckDB  channels     + linear      mutated over   latency    RECALIBRATE
                      probe         generations    budget     (fine-tune, keep
                                    (parallel)                 only if better)
```

* **Tools** (`tools.py`): `query_windows`, `validate`, `extract_features`
  (time- and frequency-domain), `chunk` (sliding windows). Each has a JSON
  schema in `TOOL_SPECS`, so the same registry can be given to an LLM
  function-calling API. The default policy is deterministic for reproducibility;
  `SensorAgent.decide_next` is the routing hook.
* **Backends** (`models.py`): 1D CNN, LSTM and Transformer encoder forecasters
  built from a config dict, plus a patch-based masked autoencoder.
* **KPIs** (`train.py`): RMSE, MAE, median single-window CPU latency, parameter
  count, training time; compared with a persistence baseline.
* **Drift** (`drift.py`): Population Stability Index on window features, and a
  dynamic threshold (median + k·MAD of healthy KPI history) to flag decay.
* **Audit trail**: every KPI and state transition goes to DuckDB tables
  `kpi_log` and `events`; a Markdown report is written per run.

Monitoring replays the unseen test subjects one by one; from the sixth subject
on, a sensor fault is injected (accelerometer gain ×1.6 and +0.15 g offset) to
check that the agent detects decay and recalibrates.

## Run

```bash
uv venv && uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[dev]"
pytest -q
./scripts/get_data.sh
python scripts/run_agent.py --har "data/UCI HAR Dataset"   # writes runs/report.md
```

## Results

RESULTS_PLACEHOLDER
