"""Command line: python -m app.cli eval improved [--judge]. Exits 1 when the quality gate fails."""
import argparse
import sys

from .config import load_config
from .db import init_db
from .runner import create_run, execute_run


def main() -> int:
    p = argparse.ArgumentParser(prog="evalops")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="evaluate a config from configs/ and apply the quality gate")
    e.add_argument("config")
    e.add_argument("--judge", action="store_true", help="add LLM-judged Ragas metrics (needs GEMINI_API_KEY)")
    a = p.parse_args()
    try:
        cfg = load_config(a.config)
    except KeyError as err:
        print(err.args[0], file=sys.stderr)
        return 2
    init_db()
    run = execute_run(create_run(cfg, a.judge), cfg, a.judge)
    if run.status == "failed":
        print(f"RUN FAILED: {run.error}", file=sys.stderr)
        return 1
    for k, v in run.metrics.items():
        print(f"{k:28} {v:.4f}")
    print()
    for c in run.gate_checks:
        limit = f">= {c['min']}" if c["min"] is not None else f"<= {c['max']}"
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['metric']} = {c['value']} (needs {limit})")
    if run.mlflow_error:
        print(f"\nWarning: MLflow logging failed: {run.mlflow_error}", file=sys.stderr)
    print(f"\nQUALITY GATE {'PASSED' if run.gate_passed else 'FAILED'}")
    return 0 if run.gate_passed else 1


if __name__ == "__main__":
    sys.exit(main())
