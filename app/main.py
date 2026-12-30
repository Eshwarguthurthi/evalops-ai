"""HTTP API and dashboard."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from .config import load_config, settings
from .db import EvalResult, EvalRun, Session, Trace, init_db
from .rag import answer
from .runner import busy, compare, create_run, execute_run


@asynccontextmanager
async def lifespan(_):
    init_db()
    yield


app = FastAPI(title="EvalOps AI", lifespan=lifespan)


def row(obj, *skip) -> dict:
    return {c.name: getattr(obj, c.name) for c in obj.__table__.columns if c.name not in skip}


def config_or_404(name: str):
    try:
        cfg = load_config(name)
    except KeyError as e:
        raise HTTPException(404, e.args[0])
    if cfg.provider == "gemini" and not settings.gemini_api_key:
        raise HTTPException(400, "This config needs GEMINI_API_KEY. Add it to .env and restart.")
    return cfg


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    config: str = "improved"


class ChunkIn(BaseModel):
    source: str = Field(max_length=300)
    text: str = Field(max_length=20000)
    score: float | None = None


class TraceIn(BaseModel):
    """A request recorded by another RAG application."""
    source: str = Field(min_length=1, max_length=40)
    provider: str = Field(max_length=40)
    model: str = Field(max_length=80)
    question: str = Field(min_length=1, max_length=20000)
    answer: str = Field("", max_length=50000)
    refused: bool = False
    chunks: list[ChunkIn] = Field(default_factory=list, max_length=50)
    retrieval_ms: float = Field(0, ge=0)
    generation_ms: float = Field(0, ge=0)
    total_ms: float = Field(0, ge=0)
    input_tokens: int = Field(0, ge=0)
    output_tokens: int = Field(0, ge=0)
    cost_usd: float | None = Field(None, ge=0)
    error: str | None = Field(None, max_length=2000)


class RunIn(BaseModel):
    config: str
    judge: bool = False


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    with Session() as s:
        s.execute(select(1))
    return {"status": "ok", "gemini_configured": bool(settings.gemini_api_key)}


@app.get("/api/configs")
def configs():
    return [load_config(p.stem) for p in sorted(settings.configs_dir.glob("*.json"))]


@app.post("/api/ask")
def ask(body: Ask):
    t = answer(body.question, config_or_404(body.config))
    if t.error:
        raise HTTPException(502, {"message": "The request failed; see its trace.", "trace_id": t.id})
    return row(t)


@app.post("/api/traces", status_code=201)
def ingest(body: TraceIn):
    if body.source in ("api", "eval"):
        raise HTTPException(422, "source names 'api' and 'eval' are reserved")
    with Session() as s:
        t = Trace(**body.model_dump())
        s.add(t)
        s.commit()
        return {"id": t.id}


@app.get("/api/traces")
def traces(source: str | None = None, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
    q = select(Trace).order_by(Trace.created_at.desc()).limit(limit).offset(offset)
    if source:
        q = q.where(Trace.source == source)
    with Session() as s:
        return [row(t, "chunks") for t in s.scalars(q)]


@app.get("/api/traces/{trace_id}")
def trace(trace_id: str):
    with Session() as s:
        t = s.get(Trace, trace_id)
        if not t:
            raise HTTPException(404, "trace not found")
        return row(t)


@app.get("/api/stats")
def stats():
    """Totals for live traffic; evaluation requests are left out."""
    with Session() as s:
        n, avg, p95, tokens, cost, refused, errors, unpriced = s.execute(
            select(func.count(), func.avg(Trace.total_ms),
                   func.percentile_cont(0.95).within_group(Trace.total_ms),
                   func.sum(Trace.input_tokens + Trace.output_tokens), func.sum(Trace.cost_usd),
                   func.count().filter(Trace.refused), func.count(Trace.error),
                   func.count().filter(Trace.cost_usd.is_(None)))
            .where(Trace.source != "eval")).one()
    return {"requests": n, "avg_ms": avg or 0, "p95_ms": p95 or 0, "tokens": tokens or 0, "cost_usd": cost or 0,
            "refused": refused, "errors": errors, "unpriced": unpriced}


def _background(run_id, cfg, judged):
    try:
        execute_run(run_id, cfg, judged)
    finally:
        busy.release()


@app.post("/api/runs", status_code=202)
def start_run(body: RunIn, tasks: BackgroundTasks):
    cfg = config_or_404(body.config)
    if body.judge and not settings.gemini_api_key:
        raise HTTPException(400, "LLM-judged metrics need GEMINI_API_KEY")
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "An evaluation is already running")
    try:
        run_id = create_run(cfg, body.judge)
    except Exception:
        busy.release()
        raise
    tasks.add_task(_background, run_id, cfg, body.judge)
    return {"id": run_id}


@app.get("/api/runs")
def runs(limit: int = Query(30, ge=1, le=200)):
    with Session() as s:
        return [row(r) for r in s.scalars(select(EvalRun).order_by(EvalRun.created_at.desc()).limit(limit))]


def _run(s, run_id) -> tuple[EvalRun, list[EvalResult]]:
    r = s.get(EvalRun, run_id)
    if not r:
        raise HTTPException(404, "run not found")
    return r, list(s.scalars(select(EvalResult).where(EvalResult.run_id == run_id).order_by(EvalResult.question_id)))


@app.get("/api/compare")
def compare_runs(a: str, b: str):
    with Session() as s:
        (ra, xa), (rb, xb) = _run(s, a), _run(s, b)
        if ra.status != "completed" or rb.status != "completed":
            raise HTTPException(409, "both runs must be completed")
        return {"a": row(ra), "b": row(rb), **compare(ra, rb, xa, xb)}


@app.get("/api/runs/{run_id}")
def run_detail(run_id: str):
    with Session() as s:
        r, results = _run(s, run_id)
        found = {t.id: t for t in s.scalars(select(Trace).where(Trace.run_id == run_id))}
        return {**row(r), "results": [
            {**row(x), "question": found[x.trace_id].question, "answer": found[x.trace_id].answer} for x in results]}
