"""Stateful agent loop over the model lifecycle.

States: LOAD -> VALIDATE -> REPRESENT -> SEARCH -> DEPLOY -> MONITOR
-> (RECALIBRATE -> MONITOR)* -> REPORT. Every transition, KPI and decision is
written to DuckDB, so a run can be audited or resumed from the log.

The policy here is deterministic (rule-based mutation and routing) so results
are reproducible; `decide_next` is the single place where an LLM policy using
`tools.TOOL_SPECS` could be plugged in instead.
"""
from __future__ import annotations

import copy
import json
import multiprocessing as mp
import random
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import torch

from . import tools
from .drift import DynamicThreshold, feature_drift
from .train import (Scaler, error_kpis, fit, linear_probe, naive_kpis, predict,
                    pretrain_mae, run_experiment)
from .models import MaskedAutoencoder, build_forecaster

SEED_CONFIGS = [
    {"arch": "cnn", "hidden": 64, "layers": 3, "dropout": 0.1, "lr": 1e-3},
    {"arch": "lstm", "hidden": 64, "layers": 2, "dropout": 0.1, "lr": 1e-3},
    {"arch": "transformer", "hidden": 64, "layers": 2, "dropout": 0.1, "lr": 1e-3},
]
SEARCH_SPACE = {"arch": ["cnn", "lstm", "transformer"], "hidden": [32, 64, 128],
                "layers": [1, 2, 3, 4], "dropout": [0.0, 0.1, 0.2], "lr": [3e-4, 1e-3, 3e-3]}


@dataclass
class AgentConfig:
    db_path: str = "runs/lab.duckdb"
    out_dir: str = "runs"
    context: int = 64
    horizon: int = 16
    stride: int = 16
    epochs: int = 5
    generations: int = 2
    children_per_gen: int = 3
    workers: int = 3
    latency_budget_ms: float = 5.0
    val_subjects: tuple[int, ...] = (25, 26, 27, 28)
    drift_gain: float = 1.6       # simulated sensor gain fault on accelerometers
    drift_offset: float = 0.15    # in g
    drift_from_batch: int = 5
    seed: int = 0


@dataclass
class AgentState:
    name: str = "LOAD"
    data: dict = field(default_factory=dict)
    experiments: list[dict] = field(default_factory=list)
    deployed: dict | None = None
    monitor: list[dict] = field(default_factory=list)
    recalibrations: list[dict] = field(default_factory=list)
    ssl: dict = field(default_factory=dict)


def mutate(cfg: dict, rng: random.Random) -> dict:
    """Change one or two hyper-parameters, or switch backend."""
    child = copy.deepcopy(cfg)
    for key in rng.sample(list(SEARCH_SPACE), k=rng.choice([1, 2])):
        options = [v for v in SEARCH_SPACE[key] if v != child[key]]
        child[key] = rng.choice(options)
    return child


def _worker(args):
    cfg, train, val, epochs, seed = args
    torch.set_num_threads(2)
    model, kpis = run_experiment(cfg, train, val, epochs=epochs, seed=seed)
    return cfg, kpis, model.state_dict()


class SensorAgent:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.run_id = uuid.uuid4().hex[:8]
        self.rng = random.Random(cfg.seed)
        self.state = AgentState()
        Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(cfg.db_path)
        self.con.execute("CREATE TABLE IF NOT EXISTS kpi_log (run_id VARCHAR, ts TIMESTAMP, "
                         "stage VARCHAR, subject VARCHAR, metric VARCHAR, value DOUBLE)")
        self.con.execute("CREATE TABLE IF NOT EXISTS events (run_id VARCHAR, ts TIMESTAMP, "
                         "state VARCHAR, message VARCHAR)")

    # ---- logging -------------------------------------------------------
    def log(self, message: str):
        print(f"[{self.state.name:<11}] {message}")
        self.con.execute("INSERT INTO events VALUES (?, now(), ?, ?)",
                         [self.run_id, self.state.name, message])

    def log_kpis(self, stage: str, subject: str, kpis: dict):
        rows = [[self.run_id, stage, subject, k, float(v)] for k, v in kpis.items()
                if isinstance(v, (int, float))]
        self.con.executemany("INSERT INTO kpi_log VALUES (?, now(), ?, ?, ?, ?)", rows)

    # ---- states --------------------------------------------------------
    def load(self):
        c = self.cfg
        tr = tools.query_windows(self.con, "train")
        te = tools.query_windows(self.con, "test")
        is_val = np.isin(tr["subject"], c.val_subjects)
        self.state.data = {
            "train": {k: v[~is_val] for k, v in tr.items()},
            "val": {k: v[is_val] for k, v in tr.items()},
            "test": te,
        }
        sizes = {k: len(v["x"]) for k, v in self.state.data.items()}
        self.log(f"loaded windows {sizes} (validation = subjects {list(c.val_subjects)})")
        return "VALIDATE"

    def validate(self):
        for split, d in self.state.data.items():
            rep = tools.validate(d["x"])
            self.log(f"{split}: {json.dumps(rep)}")
            if not rep["ok"]:
                return "REPORT"
        d = self.state.data
        self.scaler = Scaler(d["train"]["x"])
        self.ref_features = tools.extract_features(d["train"]["x"])
        c = self.cfg
        self.pairs = {s: tools.chunk(self.scaler(d[s]["x"]), c.context, c.horizon, c.stride)
                      for s in ("train", "val")}
        self.log(f"chunked {len(self.pairs['train'][0])} train / "
                 f"{len(self.pairs['val'][0])} val (past={c.context}, future={c.horizon})")
        return "REPRESENT"

    def represent(self):
        """Self-supervised pre-training, judged by a linear probe on activities."""
        d = self.state.data
        xtr, xte = self.scaler(d["train"]["x"]), self.scaler(d["test"]["x"])
        t0 = time.perf_counter()
        mae = pretrain_mae(xtr, epochs=8, seed=self.cfg.seed)
        torch.manual_seed(self.cfg.seed)
        rand = MaskedAutoencoder(xtr.shape[-1], length=xtr.shape[1])
        emb = lambda m, x: torch.cat([m.embed(torch.from_numpy(x[i:i + 1024]))
                                      for i in range(0, len(x), 1024)]).numpy()
        acc_ssl = linear_probe(emb(mae, xtr), d["train"]["activity"],
                               emb(mae, xte), d["test"]["activity"])
        acc_rand = linear_probe(emb(rand, xtr), d["train"]["activity"],
                                emb(rand, xte), d["test"]["activity"])
        self.state.ssl = {"probe_acc_pretrained": acc_ssl, "probe_acc_random": acc_rand,
                          "pretrain_s": time.perf_counter() - t0}
        self.log_kpis("ssl", "all", self.state.ssl)
        self.log(f"linear probe accuracy: pretrained {acc_ssl:.3f} vs random init {acc_rand:.3f}")
        return "SEARCH"

    def _run_batch(self, configs: list[dict], generation: int):
        c = self.cfg
        jobs = [(cfg, self.pairs["train"], self.pairs["val"], c.epochs, c.seed) for cfg in configs]
        # spawn, not fork: forking after torch has started its thread pool deadlocks
        with ProcessPoolExecutor(max_workers=c.workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(_worker, jobs))
        for cfg, kpis, weights in results:
            exp = {"id": f"g{generation}-{len(self.state.experiments)}", "generation": generation,
                   "cfg": cfg, "kpis": kpis, "weights": weights}
            self.state.experiments.append(exp)
            self.log_kpis("search", exp["id"], kpis)
            self.log(f"{exp['id']} {cfg} -> rmse {kpis['rmse']:.4f}, "
                     f"latency {kpis['latency_ms']:.2f} ms, {kpis['params']} params")

    def _feasible(self):
        return [e for e in self.state.experiments
                if e["kpis"]["latency_ms"] <= self.cfg.latency_budget_ms]

    def search(self):
        naive = naive_kpis(*self.pairs["val"])
        self.state.data["naive"] = naive
        self.log(f"persistence baseline rmse {naive['rmse']:.4f}")
        self._run_batch(SEED_CONFIGS, generation=0)
        for gen in range(1, self.cfg.generations + 1):
            parents = sorted(self._feasible(), key=lambda e: e["kpis"]["rmse"])[:2]
            seen = {json.dumps(e["cfg"], sort_keys=True) for e in self.state.experiments}
            children = []
            for _ in range(50 * self.cfg.children_per_gen):  # bounded retries
                child = mutate(self.rng.choice(parents)["cfg"], self.rng)
                key = json.dumps(child, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    children.append(child)
                if len(children) == self.cfg.children_per_gen:
                    break
            self.log(f"generation {gen}: mutating {[p['id'] for p in parents]}")
            self._run_batch(children, generation=gen)
        return "DEPLOY"

    def deploy(self):
        best = min(self._feasible(), key=lambda e: e["kpis"]["rmse"])
        c = self.cfg
        model = build_forecaster(best["cfg"], 9, c.context, c.horizon)
        model.load_state_dict(best["weights"])
        self.model = model
        self.threshold = DynamicThreshold(k=4.0)
        self.state.deployed = {"id": best["id"], "cfg": best["cfg"], "kpis": best["kpis"]}
        torch.save(model.state_dict(), Path(c.out_dir) / "deployed.pt")
        (Path(c.out_dir) / "deployed.json").write_text(json.dumps(self.state.deployed, indent=2))
        self.log(f"deployed {best['id']} {best['cfg']} (val rmse {best['kpis']['rmse']:.4f})")
        return "MONITOR"

    def _stream(self):
        """Unseen test subjects arrive one batch at a time; later ones get a sensor fault."""
        te = self.state.data["test"]
        for i, subj in enumerate(sorted(set(te["subject"].tolist()))):
            x = te["x"][te["subject"] == subj].copy()
            drifted = i >= self.cfg.drift_from_batch
            if drifted:
                x[..., 6:9] = x[..., 6:9] * self.cfg.drift_gain + self.cfg.drift_offset
                x[..., 0:3] = x[..., 0:3] * self.cfg.drift_gain
            yield i, int(subj), x, drifted

    def monitor(self):
        c, thr = self.cfg, self.threshold
        for i, subj, x, drifted in self._stream():
            if i < len(self.state.monitor):
                continue
            past, future = tools.chunk(self.scaler(x), c.context, c.horizon, c.stride)
            kpis = error_kpis(predict(self.model, past), future)
            kpis.update(feature_drift(self.ref_features, tools.extract_features(x)))
            decayed = thr.check(kpis["rmse"])
            rec = {"batch": i, "subject": subj, "injected_drift": drifted,
                   "threshold": thr.limit(), "decay": decayed, **kpis}
            self.state.monitor.append(rec)
            self.log_kpis("monitor", str(subj), kpis)
            self.log(f"batch {i} subject {subj}: rmse {kpis['rmse']:.4f} "
                     f"psi {kpis['psi_mean']:.3f} limit {rec['threshold']} decay={decayed}")
            if decayed:
                self.pending = (past, future)
                return "RECALIBRATE"
        return "REPORT"

    def recalibrate(self):
        """Fine-tune on the first half of the decayed batch, evaluate on the rest."""
        past, future = self.pending
        half = len(past) // 2
        before = error_kpis(predict(self.model, past[half:]), future[half:])
        candidate = copy.deepcopy(self.model)
        fit(candidate, past[:half], future[:half], epochs=10, lr=3e-4, seed=self.cfg.seed)
        after = error_kpis(predict(candidate, past[half:]), future[half:])
        accepted = after["rmse"] < before["rmse"]
        if accepted:
            self.model = candidate
            torch.save(self.model.state_dict(), Path(self.cfg.out_dir) / "deployed.pt")
        rec = {"batch": self.state.monitor[-1]["batch"], "rmse_before": before["rmse"],
               "rmse_after": after["rmse"], "accepted": accepted}
        self.state.recalibrations.append(rec)
        self.log_kpis("recalibrate", str(self.state.monitor[-1]["subject"]), rec)
        self.log(f"recalibration rmse {before['rmse']:.4f} -> {after['rmse']:.4f} "
                 f"({'accepted' if accepted else 'rejected'})")
        return "MONITOR"

    def report(self):
        from .report import write_report
        path = write_report(self)
        self.log(f"report written to {path}")
        return None

    # ---- loop ----------------------------------------------------------
    def decide_next(self, proposed: str | None) -> str | None:
        """Routing hook. A guard stops runaway recalibration loops."""
        if proposed == "RECALIBRATE" and len(self.state.recalibrations) >= 10:
            return "REPORT"
        return proposed

    def run(self):
        handlers = {"LOAD": self.load, "VALIDATE": self.validate, "REPRESENT": self.represent,
                    "SEARCH": self.search, "DEPLOY": self.deploy, "MONITOR": self.monitor,
                    "RECALIBRATE": self.recalibrate, "REPORT": self.report}
        while self.state.name:
            nxt = self.decide_next(handlers[self.state.name]())
            if nxt is None:
                break
            self.state.name = nxt
        self.con.close()
        return self.state
