"""Ingest UCI HAR (if needed) and run the full agent loop.

    python scripts/run_agent.py --har "data/UCI HAR Dataset"
"""
import argparse
from pathlib import Path

from sensor_agent_lab.agent import AgentConfig, SensorAgent
from sensor_agent_lab.ingest import ingest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--har", default="data/UCI HAR Dataset")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--generations", type=int, default=2)
    args = ap.parse_args()

    Path(args.out).mkdir(exist_ok=True)
    db = str(Path(args.out) / "lab.duckdb")
    print("ingest:", ingest(args.har, db))
    cfg = AgentConfig(db_path=db, out_dir=args.out, epochs=args.epochs,
                      generations=args.generations)
    SensorAgent(cfg).run()


if __name__ == "__main__":
    main()
