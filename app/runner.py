"""Runs the evaluation set against one RAG config, stores results and logs them to MLflow."""
import json
import logging
import threading
import time

from .config import RagConfig, settings
from .db import EvalResult, EvalRun, Session
from .evals import aggregate, score_all
from .gate import check_gate
from .llm import pacer
from .rag import answer

log = logging.getLogger("evalops")
busy = threading.Lock()  # one evaluation at a time per process


def create_run(cfg: RagConfig, judged: bool) -> str:
    with Session() as s:
        run = EvalRun(config_name=cfg.name, config={**cfg.model_dump(), "judged": judged}, metrics={}, gate_checks=[])
        s.add(run)
        s.commit()
        return run.id


def _log_mlflow(run: EvalRun) -> str:
    import mlflow
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    with mlflow.start_run(run_name=run.config_name) as m:
        mlflow.log_params(run.config)
        mlflow.log_metrics(run.metrics)
        mlflow.set_tags({"gate": "passed" if run.gate_passed else "failed", "evalops_run_id": run.id})
        return m.info.run_id


def execute_run(run_id: str, cfg: RagConfig, judged: bool) -> EvalRun:
    try:
        questions = json.loads(settings.eval_set_path.read_text(encoding="utf-8"))
        limits = json.loads(settings.gate_path.read_text(encoding="utf-8"))
        traces = []
        for q in questions:
            if cfg.provider == "gemini":
                time.sleep(pacer.delay())  # waits here, outside the traced response time
            traces.append(answer(q["question"], cfg, source="eval", run_id=run_id))
        scores = score_all(list(zip(questions, traces)), judged)
        metrics = aggregate(scores, traces)
        passed, checks = check_gate(metrics, limits, judged)
        with Session() as s:
            s.add_all(EvalResult(run_id=run_id, trace_id=t.id, question_id=q["id"], answerable=q["answerable"],
                                 expected=q["reference"], scores=sc)
                      for q, t, sc in zip(questions, traces, scores))
            run = s.get(EvalRun, run_id)
            run.metrics, run.gate_passed, run.gate_checks = metrics, passed, checks
            try:
                run.mlflow_run_id = _log_mlflow(run)
            except Exception as e:  # results are safe in PostgreSQL; show the problem instead of hiding it
                log.exception("MLflow logging failed")
                run.mlflow_error = f"{type(e).__name__}: {e}"[:1000]
            run.status = "completed"
            s.commit()
            return run
    except Exception as e:
        log.exception("evaluation run failed")
        with Session() as s:
            run = s.get(EvalRun, run_id)
            run.status, run.error, run.gate_passed = "failed", f"{type(e).__name__}: {e}"[:2000], False
            s.commit()
            return run


def compare(a: EvalRun, b: EvalRun, ra: list[EvalResult], rb: list[EvalResult]) -> dict:
    """Metric changes from run A to run B, and the questions whose result flipped."""
    metrics = [{"metric": k, "a": a.metrics.get(k), "b": b.metrics.get(k),
                "delta": round(b.metrics[k] - a.metrics[k], 6) if k in a.metrics and k in b.metrics else None}
               for k in sorted(a.metrics.keys() | b.metrics.keys())]

    def ok(r: EvalResult) -> bool:
        return r.scores.get("answer_correct" if r.answerable else "refusal_correct") == 1.0

    before = {r.question_id: ok(r) for r in ra}
    after = {r.question_id: ok(r) for r in rb}
    shared = sorted(before.keys() & after.keys())
    return {"metrics": metrics,
            "fixed": [q for q in shared if after[q] and not before[q]],
            "broken": [q for q in shared if before[q] and not after[q]]}
