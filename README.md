# EvalOps AI: RAG evaluation and monitoring

Records every request a RAG app handles, scores the app on a fixed question set, compares versions, and fails the build when quality drops.

Built with Python, FastAPI, PostgreSQL, FAISS, Ragas, MLflow and Docker.

## What it does

- **Tracing:** stores the question, retrieved chunks with similarity scores, answer, retrieval and generation time, tokens, cost and errors in PostgreSQL. Other RAG apps can send their own requests to `POST /api/traces`.
- **Evals:** 40 questions about a fictional company, 28 answerable and 12 not. Custom checks cover retrieval, facts in the answer and refusals. Ragas adds text similarity and, with a Gemini key, LLM-judged faithfulness, context recall and factual correctness.
- **Version comparison:** every run is logged to MLflow. The dashboard shows metric changes and which questions were fixed or broken.
- **Quality gate:** limits live in `quality_gate.json`. The command exits with code 1 if any limit is missed, so CI fails.

## Run it with Docker

```
docker compose up --build
```

Dashboard: http://localhost:8000. API docs: http://localhost:8000/docs. MLflow: http://localhost:5000.
If port 8000 or 5000 is already in use, set `API_PORT` or `MLFLOW_PORT` in `.env` first.
The build downloads the embedding model (all-MiniLM-L6-v2), so it takes a few minutes the first time.

If the build stops with `CERTIFICATE_VERIFY_FAILED`, antivirus (such as Avast) or a company proxy is scanning HTTPS. Export its root certificate as a Base64 `.crt` file into `certs/` and build again. Git ignores these files. Do not share an image built with one, because that image trusts your scanner's certificate.

## Run it without Docker

Needs Python 3.12 and a PostgreSQL database matching `DATABASE_URL`. On Windows, use a short folder path such as `C:\projects\evalops-ai`; long paths stop some libraries from loading.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env
uvicorn app.main:app
```

## Evaluate and compare

```
python -m app.cli eval baseline
python -m app.cli eval improved
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

To use Gemini, put `GEMINI_API_KEY` in `.env`, then run `python -m app.cli eval gemini --judge`. This makes a few hundred API calls, which may be charged. `GEMINI_RPM` in `.env` spaces out the calls to stay under your key's per-minute limit. At 12 per minute the full run takes about 22 minutes.

## Results with Gemini

One run on 30 December 2026. `gemini-3.5-flash-lite` wrote the answers and also judged them.

| Metric | Score | Gate limit | Result |
|---|---|---|---|
| Retrieval hit rate | 96.4% | at least 90% | Pass |
| Answer accuracy | 96.4% (27 of 28) | at least 80% | Pass |
| Correct refusals | 100% (12 of 12) | at least 70% | Pass |
| False refusals | 3.6% (1 of 28) | at most 10% | Pass |
| Ragas faithfulness | 98.1% | at least 85% | Pass |
| Ragas context recall | 96.4% | at least 85% | Pass |
| 95th percentile response time | 5.5 s | at most 5 s | **Fail** |

**The quality gate failed** because the slowest responses were just over the time limit. The median was 0.9 s. The 40 answers cost about $0.006, not counting the judge's calls.

- The one wrong answer was the expense claim deadline (A27). Retrieval did not find the right passage, so the model refused instead of guessing.
- Ragas factual correctness was only 27.2%, and it has no gate limit. It compares claims with very short reference answers such as "Within 15 minutes.", so it marked some correct answers as zero. Full-sentence references should make it more useful.

## Results (offline mode)

| Metric | baseline | improved |
|---|---|---|
| Retrieval hit rate | 96.4% | 96.4% |
| Answer accuracy | 96.4% | 89.3% |
| Correct refusals | 41.7% | 83.3% |
| False refusals | 0% | 7.1% |
| Quality gate | Failed | Passed |

The improved version uses smaller chunks (60 words instead of 200) and a higher similarity cut-off (0.40 instead of 0.20). It refuses twice as many unanswerable questions, at the cost of refusing two answerable ones.

## Limits to know about

- **Offline mode is not an LLM.** It copies the two most relevant sentences from the retrieved text, so tests and CI are free and repeatable. Its token counts are word-count estimates and its cost is zero.
- **The judge is not independent.** The same Gemini model answers and judges, which can inflate judged scores. Set `JUDGE_MODEL` to use a different one. Scores also vary a little between runs.
- **Small test set.** 40 questions on six short documents show the method, not production accuracy. The configs were chosen using the same questions, so the scores are optimistic.
- **The similarity limit is a regression floor.** It was lowered from 0.60 to 0.45 after the first runs scored about 0.50, because copied sentences are longer than the short reference answers.
- **No login.** Run it locally, or add authentication before putting it online.

## Tests

The tests need a separate database with `test` in its name, because they drop its tables. Set `TEST_DATABASE_URL`, then run `pytest`. Gemini and the LLM judge are tested against fake servers.
