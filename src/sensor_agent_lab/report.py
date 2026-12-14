"""Standardised Markdown evaluation report for one agent run."""
from __future__ import annotations

from pathlib import Path


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def write_report(agent) -> Path:
    s, c = agent.state, agent.cfg
    lines = [f"# Run `{agent.run_id}`", ""]

    if s.ssl:
        lines += ["## Self-supervised pre-training", "",
                  "Masked-patch autoencoder, linear probe on 6 activities (unseen test subjects).", "",
                  "| encoder | probe accuracy |", "|---|---|",
                  f"| random init | {s.ssl['probe_acc_random']:.3f} |",
                  f"| masked AE pre-trained | {s.ssl['probe_acc_pretrained']:.3f} |", ""]

    if s.experiments:
        naive = s.data.get("naive", {})
        lines += ["## Architecture search", "",
                  f"Forecast {c.horizon} samples from {c.context} (z-scored, validation subjects). "
                  f"Latency budget {c.latency_budget_ms} ms. Persistence baseline RMSE "
                  f"{naive.get('rmse', float('nan')):.4f}.", "",
                  "| id | arch | hidden | layers | dropout | lr | RMSE | MAE | latency ms | params | train s |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for e in sorted(s.experiments, key=lambda e: e["kpis"]["rmse"]):
            g, k = e["cfg"], e["kpis"]
            lines.append(f"| {e['id']} | {g['arch']} | {g['hidden']} | {g['layers']} | {g['dropout']} | "
                         f"{g['lr']} | {k['rmse']:.4f} | {k['mae']:.4f} | {k['latency_ms']:.2f} | "
                         f"{k['params']} | {k['train_s']:.1f} |")
        lines.append("")

    if s.deployed:
        lines += [f"**Deployed:** `{s.deployed['id']}` {s.deployed['cfg']}", ""]

    if s.monitor:
        lines += ["## Monitoring", "",
                  "| batch | subject | injected drift | RMSE | PSI mean | limit | decay |",
                  "|---|---|---|---|---|---|---|"]
        for m in s.monitor:
            lines.append(f"| {m['batch']} | {m['subject']} | {m['injected_drift']} | {m['rmse']:.4f} | "
                         f"{m['psi_mean']:.3f} | {_fmt(m['threshold'])} | {m['decay']} |")
        lines.append("")

    if s.recalibrations:
        lines += ["## Recalibrations", "", "| batch | RMSE before | RMSE after | accepted |",
                  "|---|---|---|---|"]
        for r in s.recalibrations:
            lines.append(f"| {r['batch']} | {r['rmse_before']:.4f} | {r['rmse_after']:.4f} | {r['accepted']} |")
        lines.append("")

    path = Path(c.out_dir) / "report.md"
    path.write_text("\n".join(lines))
    return path
