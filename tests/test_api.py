from app import rag
from app.config import settings


def test_ask_is_traced_with_chunks_time_tokens_and_cost(client):
    r = client.post("/api/ask", json={"question": "How long is paternity leave?"})
    assert r.status_code == 200 and "3 weeks" in r.json()["answer"]
    t = client.get(f"/api/traces/{r.json()['id']}").json()
    assert t["chunks"][0]["source"] == "leave_policy.md"
    assert t["total_ms"] > 0 and t["input_tokens"] > 0 and t["cost_usd"] == 0 and t["tokens_estimated"]
    assert client.get("/api/stats").json()["requests"] == 1


def test_off_topic_question_is_refused(client):
    assert client.post("/api/ask", json={"question": "What is the boiling point of nitrogen?"}).json()["refused"]


def test_failed_request_is_still_traced(client, monkeypatch):
    def boom(*a):
        raise RuntimeError("model down")
    monkeypatch.setattr(rag, "generate", boom)
    r = client.post("/api/ask", json={"question": "How long is paternity leave?"})
    assert r.status_code == 502
    assert "model down" in client.get(f"/api/traces/{r.json()['detail']['trace_id']}").json()["error"]
    assert client.get("/api/stats").json()["errors"] == 1


def test_external_traces_and_validation(client):
    body = {"source": "my-rag", "provider": "gemini", "model": "m", "question": "q", "answer": "a"}
    r = client.post("/api/traces", json=body)
    assert r.status_code == 201
    assert client.get("/api/traces?source=my-rag").json()[0]["cost_usd"] is None
    assert client.get("/api/stats").json()["unpriced"] == 1
    assert client.post("/api/traces", json={**body, "source": "eval"}).status_code == 422
    assert client.post("/api/traces", json={**body, "input_tokens": -1}).status_code == 422


def test_bad_requests(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "x", "config": "nope"}).status_code == 404
    assert client.post("/api/ask", json={"question": "x", "config": "gemini"}).status_code == 400
    assert client.post("/api/runs", json={"config": "improved", "judge": True}).status_code == 400
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/").status_code == 200


def test_run_compare_gate_and_mlflow(client):
    ids = [client.post("/api/runs", json={"config": c}).json()["id"] for c in ("baseline", "improved")]
    base, good = (client.get(f"/api/runs/{i}").json() for i in ids)
    assert base["status"] == good["status"] == "completed", (base["error"], good["error"])
    assert len(good["results"]) == 40
    assert base["gate_passed"] is False and good["gate_passed"] is True
    assert client.get("/api/stats").json()["requests"] == 0  # evaluation traffic is separate
    d = client.get(f"/api/compare?a={ids[0]}&b={ids[1]}").json()
    delta = {m["metric"]: m["delta"] for m in d["metrics"]}
    assert delta["refusal_accuracy"] > 0 and d["fixed"]

    import mlflow
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    logged = mlflow.get_run(good["mlflow_run_id"]).data
    assert logged.metrics["answer_accuracy"] == good["metrics"]["answer_accuracy"]
    assert logged.tags["gate"] == "passed"


def test_only_one_run_at_a_time(client):
    from app.runner import busy
    with busy:
        assert client.post("/api/runs", json={"config": "improved"}).status_code == 409


def test_crashed_run_is_marked_failed(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "eval_set_path", tmp_path / "missing.json")
    i = client.post("/api/runs", json={"config": "improved"}).json()["id"]
    r = client.get(f"/api/runs/{i}").json()
    assert r["status"] == "failed" and r["gate_passed"] is False
