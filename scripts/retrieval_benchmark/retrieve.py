"""First-stage runs of the retrieval benchmark, at chunk level.

For every embedding model with chunk and question vectors: a dense run (exact cosine over all chunks)
and a hybrid run (Reciprocal Rank Fusion, k=60, of the dense top 50 and the keyword top 50, the limits
and constant of the serving code). The keyword run is the corpus file's own FTS5 index (BM25) with an OR
of the question's content words, so it is the same for every model. Read-only on the corpus file.

Writes <out>/runs/<name>.json: {question id: [[chunk rowid, score], ...]} (top 100).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
from models import EMBEDDINGS

from bddk_mcp.store.doc_store import normalize_search_text
from bddk_mcp.store.vector_store import _FTS_RELAXED_STOPWORDS, _FTS_TOKEN_RE, _RRF_K

DEPTH = 100
FUSION_DEPTH = 50


def keyword_match(question: str) -> str | None:
    terms: list[str] = []
    for match in _FTS_TOKEN_RE.finditer(question):
        term = normalize_search_text(match.group(0))
        if match.group(0).lower() in _FTS_RELAXED_STOPWORDS or term in terms:
            continue
        terms.append(term)
    return " OR ".join(f'"{term}"*' for term in terms[:16]) or None


def keyword_run(conn: sqlite3.Connection, question: str) -> list[list]:
    match = keyword_match(question)
    if match is None:
        return []
    rows = conn.execute(
        "SELECT rowid, -bm25(chunks_fts, 2.0, 1.0) AS score FROM chunks_fts WHERE chunks_fts MATCH ? "
        "ORDER BY score DESC LIMIT ?",
        (match, DEPTH),
    ).fetchall()
    return [[int(rowid), float(score)] for rowid, score in rows]


def rrf(first: list[list], second: list[list]) -> list[list]:
    scores: dict[int, float] = {}
    for ranking in (first[:FUSION_DEPTH], second[:FUSION_DEPTH]):
        for rank, (rowid, _) in enumerate(ranking, 1):
            scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (_RRF_K + rank)
    return [[rowid, score] for rowid, score in sorted(scores.items(), key=lambda item: -item[1])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--questions", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    questions = json.loads(Path(args.questions).read_text())
    conn = sqlite3.connect(f"file:{args.corpus}?mode=ro", uri=True)
    rowids = np.array([row[0] for row in conn.execute("SELECT rowid FROM chunks ORDER BY rowid")])

    keyword = {question["id"]: keyword_run(conn, question["question"]) for question in questions}
    (runs / "bm25.json").write_text(json.dumps(keyword))
    print(f"bm25: {sum(1 for hits in keyword.values() if hits)}/{len(questions)} questions with hits")

    for spec in EMBEDDINGS:
        chunk_file, question_file = out / "emb" / f"{spec.slug}.npy", out / "qemb" / f"{spec.slug}.npy"
        if not (chunk_file.exists() and question_file.exists()):
            print(f"MISSING {spec.name}")
            continue
        matrix = np.load(chunk_file).astype(np.float32)
        vectors = np.load(question_file).astype(np.float32)
        assert matrix.shape[0] == len(rowids) and vectors.shape[0] == len(questions), spec.name
        dense, hybrid = {}, {}
        for question, vector in zip(questions, vectors, strict=True):
            scores = matrix @ vector
            top = np.argsort(-scores, kind="stable")[:DEPTH]
            dense[question["id"]] = [[int(rowids[position]), float(scores[position])] for position in top]
            hybrid[question["id"]] = rrf(dense[question["id"]], keyword[question["id"]])
        (runs / f"{spec.slug}__dense.json").write_text(json.dumps(dense))
        (runs / f"{spec.slug}__hybrid.json").write_text(json.dumps(hybrid))
        print(f"runs written: {spec.name}")


if __name__ == "__main__":
    main()
