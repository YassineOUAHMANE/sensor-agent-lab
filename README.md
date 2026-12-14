# sensor-agent-lab

A stateful agent loop that manages the lifecycle of deep learning models on
multivariate sensor time series: it queries a time-series store, validates and
chunks the data, pre-trains a self-supervised encoder, searches and mutates
forecasting architectures in parallel, deploys the best one under a latency
budget, then monitors it for drift and recalibrates it when its KPIs decay.

<p align="center">
  <img src="docs/demo.svg" alt="Animated replay of a real agent run: search, deploy, drift detection and recalibration" width="900">
  <br><sub>Replay of a real run (<code>docs/run.log</code>, rendered by <code>scripts/make_demo.py</code>).</sub>
</p>

Data: [UCI HAR](https://archive.ics.uci.edu/dataset/240) raw inertial signals
(9 channels: body/total accelerometer and gyroscope, 50 Hz, 30 subjects).

## The loop

```mermaid
flowchart LR
    DB[("DuckDB<br/>1.3M sensor samples")] --> LOAD
    LOAD["LOAD<br/>SQL query"] --> VALIDATE["VALIDATE<br/>shape · NaN · range<br/>dead channels"]
    VALIDATE -->|ok| REPRESENT["REPRESENT<br/>masked autoencoder<br/>+ linear probe"]
    VALIDATE -->|bad data| REPORT
    REPRESENT --> SEARCH

    subgraph SEARCH["SEARCH · parallel workers"]
        direction TB
        SEED["seed configs<br/>CNN · LSTM · Transformer"] --> EVAL["train + KPIs<br/>RMSE · MAE · latency"]
        EVAL --> MUT["mutate top-2<br/>skip duplicates"]
        MUT -->|next generation| EVAL
    end

    SEARCH --> DEPLOY["DEPLOY<br/>best RMSE under<br/>latency budget"]
    DEPLOY --> MONITOR["MONITOR<br/>RMSE + PSI drift<br/>dynamic MAD threshold"]
    MONITOR -->|decay| RECAL["RECALIBRATE<br/>fine-tune, keep<br/>only if better"]
    RECAL --> MONITOR
    MONITOR -->|stream done| REPORT["REPORT<br/>Markdown + kpi_log"]

    classDef data fill:#1f6feb,stroke:#1f6feb,color:#fff
    classDef ok fill:#238636,stroke:#238636,color:#fff
    classDef alert fill:#da3633,stroke:#da3633,color:#fff
    class DB data
    class DEPLOY ok
    class RECAL alert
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

Full run on CPU (8 cores), `runs/report.md`. Forecasting 16 future samples
(0.32 s) from 64 past samples, all 9 channels z-scored; validation on 4 held-out
training subjects, monitoring on the 9 unseen test subjects.

**Architecture search** (9 experiments, 3 generations, 3 parallel workers):

| model | RMSE | MAE | CPU latency | params |
|---|---|---|---|---|
| persistence baseline | 0.873 | – | – | – |
| **1D-CNN, 3 layers (deployed)** | **0.527** | **0.282** | **0.40 ms** | 634 k |
| Transformer, 4 layers | 0.530 | 0.285 | 1.50 ms | 729 k |
| Transformer, 2 layers | 0.530 | 0.293 | 0.62 ms | 662 k |
| LSTM, 2 layers | 0.569 | 0.305 | 1.24 ms | 62 k |

The CNN wins on both error and latency; deeper Transformers match it only at
3–4× the latency and training time.

**Monitoring and recalibration.** With the injected fault, the dynamic
threshold fired on the first drifted subject and again two subjects later
(no false alarm on the 5 clean ones); the drifted subjects in between stayed
under the limit because the model had just been recalibrated.
Fine-tuning on half of the batch and evaluating on the other half brought RMSE
from 1.06 to 0.78 and from 0.96 to 0.85; both were accepted. PSI is already
0.4–0.95 between clean subjects (people move differently), so the agent
thresholds on the KPI rather than on PSI alone.

**Self-supervised pre-training** (`scripts/ssl_ablation.py`, linear probe on the
6 activities of unseen subjects):

| encoder | mean pooling | mean + std pooling |
|---|---|---|
| random init | 0.800 | 0.895 |
| masked AE (mask 0.4, 8 epochs) | 0.789 | **0.907** |
| masked AE (mask 0.6, 20 epochs) | 0.816 | 0.903 |
| masked AE (mask 0.6, 20 epochs, patch 16) | 0.746 | 0.902 |

Honest reading: pooling matters far more than pre-training here (+10 points);
masked-AE pre-training adds about one point, which is within run-to-run noise.
A random Transformer is already a strong feature extractor on this small,
clean dataset; pre-training should pay off more with unlabeled data at scale.
