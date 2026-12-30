"""The RAG app under test: chunk, embed, search with FAISS, answer, and trace every request."""
import threading
import time
from functools import lru_cache

import faiss
import numpy as np

from .config import RagConfig, settings
from .db import Session, Trace
from .llm import REFUSAL, cost_usd, generate, is_refusal

_lock = threading.Lock()


@lru_cache(maxsize=1)
def _model():
    import truststore
    truststore.inject_into_ssl()  # use the operating system's certificates for the model download
    from fastembed import TextEmbedding
    return TextEmbedding(settings.embedding_model, cache_dir=settings.embedding_cache_dir)


def embed(texts: list[str]) -> np.ndarray:
    """Unit-length vectors, so inner product equals cosine similarity."""
    with _lock:
        v = np.array(list(_model().embed(texts)), dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    out = []
    for start in range(0, len(words), size - overlap):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return out


class Index:
    def __init__(self, size: int, overlap: int):
        self.chunks: list[dict] = []
        for path in sorted(settings.docs_dir.glob("*.md")):
            for i, text in enumerate(chunk_text(path.read_text(encoding="utf-8"), size, overlap)):
                self.chunks.append({"id": f"{path.stem}#{i}", "source": path.name, "text": text})
        if not self.chunks:
            raise RuntimeError(f"no .md documents found in {settings.docs_dir}")
        vectors = embed([c["text"] for c in self.chunks])
        self.faiss = faiss.IndexFlatIP(vectors.shape[1])
        self.faiss.add(vectors)

    def search(self, question: str, k: int) -> list[dict]:
        scores, ids = self.faiss.search(embed([question]), min(k, len(self.chunks)))
        return [{**self.chunks[i], "score": round(float(s), 4)} for s, i in zip(scores[0], ids[0])]


@lru_cache(maxsize=8)
def get_index(size: int, overlap: int) -> Index:
    return Index(size, overlap)


def answer(question: str, cfg: RagConfig, source: str = "api", run_id: str | None = None) -> Trace:
    """Answer one question and store its trace. Failures are stored too, in `error`."""
    index = get_index(cfg.chunk_words, cfg.overlap_words)  # built before the timer starts
    offline = cfg.provider == "offline"
    t = Trace(source=source, run_id=run_id, config_name=cfg.name, provider=cfg.provider,
              model="extractive" if offline else cfg.model, question=question, answer="", refused=False,
              chunks=[], retrieval_ms=0, generation_ms=0, input_tokens=0, output_tokens=0,
              tokens_estimated=offline, cost_usd=0.0)
    start = mid = time.perf_counter()
    try:
        t.chunks = index.search(question, cfg.top_k)
        mid = time.perf_counter()
        t.retrieval_ms = (mid - start) * 1000
        if t.chunks[0]["score"] < cfg.min_score:
            t.answer = REFUSAL  # nothing relevant was found: skip the model call
        else:
            g = generate(question, t.chunks, cfg, embed)
            t.answer, t.input_tokens, t.output_tokens = g.text, g.input_tokens, g.output_tokens
            t.tokens_estimated = g.estimated
            t.cost_usd = cost_usd(cfg.provider, cfg.model, g.input_tokens, g.output_tokens)
        t.refused = is_refusal(t.answer)
    except Exception as e:
        t.error = f"{type(e).__name__}: {e}"[:2000]
    end = time.perf_counter()
    t.generation_ms, t.total_ms = (end - mid) * 1000, (end - start) * 1000
    with Session() as s:
        s.add(t)
        s.commit()
    return t
