import json
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from app import evals, llm
from app.config import RagConfig, load_config, settings
from app.db import Trace
from app.gate import check_gate
from app.rag import chunk_text

Q = {"id": "A1", "answerable": True, "question": "How long?", "reference": "3 weeks.",
     "evidence": "leave is 3 weeks", "facts": [["3 weeks", "three weeks"]]}


def trace(**kw):
    base = dict(answer="It is 3 weeks.", refused=False, error=None, total_ms=10, cost_usd=0.0, input_tokens=1,
                output_tokens=1, chunks=[{"text": "other"}, {"text": "Paternity leave is\n3 weeks."}])
    return Trace(**{**base, **kw})


def test_chunks_overlap_and_cover_everything():
    words = [str(i) for i in range(100)]
    chunks = chunk_text(" ".join(words), 30, 10)
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    assert set(" ".join(chunks).split()) == set(words)
    assert chunk_text("a b", 30, 10) == ["a b"]


def test_config_rejects_bad_overlap_and_unknown_names():
    with pytest.raises(ValueError):
        RagConfig(name="x", chunk_words=20, overlap_words=20)
    with pytest.raises(KeyError):
        load_config("../quality_gate")


def test_scores_for_correct_answer():
    s = evals.custom_scores(Q, trace())
    assert s == {"retrieval_hit": 1, "reciprocal_rank": 0.5, "answer_correct": 1, "false_refusal": 0}


def test_wrong_refused_and_crashed_answers_score_zero():
    assert evals.custom_scores(Q, trace(answer="4 weeks"))["answer_correct"] == 0
    assert evals.custom_scores(Q, trace(refused=True))["answer_correct"] == 0
    assert evals.custom_scores(Q, trace(error="boom"))["answer_correct"] == 0
    u = {"answerable": False}
    assert evals.custom_scores(u, trace(refused=True)) == {"refusal_correct": 1}
    assert evals.custom_scores(u, trace())["refusal_correct"] == 0
    assert evals.custom_scores(u, trace(refused=True, error="boom"))["refusal_correct"] == 0


def test_refusal_wording():
    assert llm.is_refusal(llm.REFUSAL)
    assert llm.is_refusal("The context does not mention this.")
    assert not llm.is_refusal("Gift cards cannot be returned.")


def test_gate_pass_fail_and_missing():
    limits = {"a": {"min": 0.8}, "b": {"max": 1}, "j": {"min": 0.5, "only_if_judged": True}}
    assert check_gate({"a": 0.8, "b": 1}, limits, False)[0]
    assert not check_gate({"a": 0.79, "b": 1}, limits, False)[0]
    assert not check_gate({"b": 1}, limits, False)[0]
    assert not check_gate({"a": 1, "b": 1}, limits, True)[0]  # judged metric missing
    assert not check_gate({}, {}, False)[0]


def test_cost_uses_price_for_the_day_and_unknown_is_none():
    assert llm.cost_usd("gemini", "gemini-3.8-flash", 1_000_000, 1_000_000, date(2026, 12, 31)) == 4.5
    assert llm.cost_usd("gemini", "gemini-3.8-flash", 1_000_000, 1_000_000, date(2027, 1, 1)) == 9.0
    assert llm.cost_usd("gemini", "no-such-model", 5, 5) is None
    assert "total_cost_usd" not in evals.aggregate([{}], [trace(cost_usd=None)])


def test_pacer_spreads_calls(monkeypatch):
    p = llm.Pacer()
    assert [p.delay(), p.delay()] == [0, 0]
    monkeypatch.setattr(settings, "gemini_rpm", 60)
    waits = [p.delay() for _ in range(3)]
    assert waits == pytest.approx([0, 1, 2], abs=0.1)


def test_shipped_gate_rejects_missing_judge_scores():
    limits = json.loads(settings.gate_path.read_text(encoding="utf-8"))
    good = {k: r.get("min", r.get("max")) for k, r in limits.items()}
    assert check_gate(good, limits, True)[0]
    assert not check_gate({**good, "judge_failures": 1}, limits, True)[0]


def test_gemini_call_counts_thinking_tokens(monkeypatch):
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return SimpleNamespace(text=" 3 weeks. ", usage_metadata=SimpleNamespace(
            prompt_token_count=50, candidates_token_count=5, thoughts_token_count=7))

    monkeypatch.setattr(settings, "gemini_api_key", "fake")
    monkeypatch.setattr(llm, "_client", SimpleNamespace(models=SimpleNamespace(generate_content=fake)))
    g = llm.generate("How long?", [{"source": "a.md", "text": "3 weeks {x}"}], RagConfig(name="g", provider="gemini"), None)
    assert (g.text, g.input_tokens, g.output_tokens, g.estimated) == ("3 weeks.", 50, 12, False)
    assert "3 weeks {x}" in seen["contents"] and "How long?" in seen["contents"]


class FakeJudge(BaseHTTPRequestHandler):
    """Speaks the OpenAI chat format and fills in whichever schema Ragas asks for."""
    broken = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = json.dumps(body)
        if self.broken:
            self.send_response(400); self.end_headers(); self.wfile.write(b"{}"); return
        if "classifications" in text:
            out = {"classifications": [{"statement": "s", "reason": "r", "attributed": 1}]}
        elif "verdict" in text:
            out = {"statements": [{"statement": "s", "reason": "r", "verdict": 1}, {"statement": "t", "reason": "r", "verdict": 0}]}
        elif "claims" in text:
            out = {"claims": ["s", "t"]}
        else:
            out = {"statements": ["s", "t"]}
        msg = {"role": "assistant", "content": json.dumps(out)}
        if body.get("tools"):
            name = body["tools"][0]["function"]["name"]
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": name, "arguments": json.dumps(out)}}]}
        data = json.dumps({"id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": [
            {"index": 0, "finish_reason": "stop", "message": msg}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def judge(monkeypatch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeJudge)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(settings, "gemini_api_key", "fake")
    monkeypatch.setattr(settings, "judge_base_url", f"http://127.0.0.1:{srv.server_port}/")
    yield FakeJudge
    srv.shutdown()


def test_ragas_judge_metrics(judge):
    s = evals.score_all([(Q, trace())], judged=True)[0]
    assert s["ragas_faithfulness"] == 0.5
    assert s["ragas_context_recall"] == 1.0
    assert s["ragas_factual_correctness"] == 0.5


def test_failed_judge_is_counted_and_fails_the_gate(judge, monkeypatch):
    monkeypatch.setattr(judge, "broken", True)
    t = trace()
    m = evals.aggregate(evals.score_all([(Q, t)], judged=True), [t])
    assert m["judge_failures"] == 3 and "ragas_faithfulness" not in m
    assert not check_gate(m, {"ragas_faithfulness": {"min": 0.5, "only_if_judged": True}}, True)[0]
