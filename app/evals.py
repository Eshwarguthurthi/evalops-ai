"""Scoring: custom checks for every question, plus Ragas metrics."""
import asyncio
import logging
import re

import numpy as np

from .config import settings
from .db import Trace
from .llm import pacer

log = logging.getLogger("evalops")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("\u2019", "'")).strip()


def custom_scores(q: dict, t: Trace) -> dict:
    """Deterministic checks. A request that crashed scores zero on every check that applies."""
    if not q["answerable"]:
        return {"refusal_correct": float(t.refused and not t.error)}
    evidence = norm(q["evidence"])
    rank = next((i for i, c in enumerate(t.chunks, 1) if evidence in norm(c["text"])), None)
    text = norm(t.answer)
    has_facts = all(any(norm(form) in text for form in fact) for fact in q["facts"])
    return {
        "retrieval_hit": float(rank is not None),
        "reciprocal_rank": 1 / rank if rank else 0.0,
        "answer_correct": float(has_facts and not t.refused and not t.error),
        "false_refusal": float(t.refused),
    }


def _ragas_basic():
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.metrics.collections import RougeScore, SemanticSimilarity

    from .rag import embed

    class LocalEmbedding(BaseRagasEmbedding):
        def embed_text(self, text, **kw):
            return embed([text])[0].tolist()

        async def aembed_text(self, text, **kw):
            return self.embed_text(text)

    return RougeScore(rouge_type="rougeL", mode="recall"), SemanticSimilarity(embeddings=LocalEmbedding())


def _ragas_judge():
    """Ragas metrics that ask an LLM. Gemini is called through its OpenAI-compatible endpoint."""
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextRecall, FactualCorrectness, Faithfulness

    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is required for LLM-judged metrics")

    async def wait_turn(_request):  # runs before every HTTP request, retries included
        await asyncio.sleep(pacer.delay())

    client = AsyncOpenAI(api_key=settings.gemini_api_key, base_url=settings.judge_base_url, max_retries=5,
                         http_client=DefaultAsyncHttpxClient(event_hooks={"request": [wait_turn]}))
    llm = llm_factory(settings.judge_model, client=client, max_tokens=4096)
    return Faithfulness(llm=llm), ContextRecall(llm=llm), FactualCorrectness(llm=llm)


async def _score_all(pairs: list[tuple[dict, Trace]], judged: bool) -> list[dict]:
    rouge, similarity = _ragas_basic()
    judge = _ragas_judge() if judged else None
    gate = asyncio.Semaphore(settings.judge_concurrency)

    async def ask(name: str, make) -> tuple[str, float | None]:
        async with gate:
            try:
                value = float((await make()).value)
                return name, value if np.isfinite(value) else None
            except Exception as e:  # one bad judge reply must not lose the whole run
                log.warning("judge metric %s failed: %s", name, e)
                return name, None

    async def one(q: dict, t: Trace) -> dict:
        s = custom_scores(q, t)
        if not q["answerable"] or t.error:
            return s
        s["ragas_rouge_recall"] = (await rouge.ascore(reference=q["reference"], response=t.answer)).value
        s["ragas_semantic_similarity"] = (await similarity.ascore(reference=q["reference"], response=t.answer)).value
        if judge:
            faithful, recall, factual = judge
            texts = [c["text"] for c in t.chunks]
            jobs = [ask("ragas_context_recall", lambda: recall.ascore(
                user_input=q["question"], retrieved_contexts=texts, reference=q["reference"]))]
            if not t.refused:  # a refusal makes no claims to check
                jobs += [
                    ask("ragas_faithfulness", lambda: faithful.ascore(
                        user_input=q["question"], response=t.answer, retrieved_contexts=texts)),
                    ask("ragas_factual_correctness", lambda: factual.ascore(
                        response=t.answer, reference=q["reference"])),
                ]
            s.update(await asyncio.gather(*jobs))
        return s

    return await asyncio.gather(*(one(q, t) for q, t in pairs))


def score_all(pairs, judged: bool) -> list[dict]:
    return asyncio.run(_score_all(pairs, judged))


NAMES = {"retrieval_hit": "retrieval_hit_rate", "reciprocal_rank": "retrieval_mrr",
         "answer_correct": "answer_accuracy", "refusal_correct": "refusal_accuracy",
         "false_refusal": "false_refusal_rate"}


def aggregate(scores: list[dict], traces: list[Trace]) -> dict:
    """Mean of each score over the questions it applies to, plus cost and speed."""
    out: dict[str, float] = {}
    failed = 0
    for key in sorted({k for s in scores for k in s}):
        values = [s[key] for s in scores if s.get(key) is not None]
        failed += sum(1 for s in scores if key in s and s[key] is None)
        if values:
            out[NAMES.get(key, key)] = float(np.mean(values))
    latency = [t.total_ms for t in traces]
    costs = [t.cost_usd for t in traces]
    out["judge_failures"] = float(failed)
    out["error_rate"] = sum(bool(t.error) for t in traces) / len(traces)
    out["latency_p50_ms"] = float(np.percentile(latency, 50))
    out["latency_p95_ms"] = float(np.percentile(latency, 95))
    out["total_tokens"] = float(sum(t.input_tokens + t.output_tokens for t in traces))
    if None not in costs:
        out["total_cost_usd"] = float(sum(costs))
    return {k: round(v, 6) for k, v in out.items()}
