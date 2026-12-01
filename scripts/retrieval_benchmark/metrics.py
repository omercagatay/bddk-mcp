"""Metrics of the retrieval benchmark for every first stage x reranker combination.

A question's relevant passages are the chunks that overlap its evidence quote, plus (with --judgments)
the chunks a pooled relevance judgement graded 2 ("answers it"); chunks graded 1 ("partly") count only in
nDCG. Its relevant documents are the gold document, the
documents the question writer listed as also answering it, and the documents of judged-relevant chunks.
A reranked system reorders the first stage's top --depth chunks by the reranker's score.

Writes <out>/results.json (per system: metrics, per-style metrics, per-question first relevant ranks)
and <out>/results.csv. Read-only on the corpus file.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sqlite3
from pathlib import Path

CUTOFF = 10
BASELINE = "intfloat__multilingual-e5-base__hybrid|none"


def gold_passages(conn: sqlite3.Connection, question: dict) -> set[int]:
    text = conn.execute(
        "SELECT markdown_content FROM documents WHERE document_id = ?", (question["doc_id"],)
    ).fetchone()[0]
    start = text.find(question["evidence"])
    if start < 0:
        raise ValueError(f"{question['id']}: evidence is not in document {question['doc_id']}")
    end = start + len(question["evidence"])
    rows = conn.execute(
        "SELECT rowid FROM chunks WHERE doc_id = ? AND start_char < ? AND end_char > ?",
        (question["doc_id"], end, start),
    ).fetchall()
    if not rows:
        raise ValueError(f"{question['id']}: no chunk covers the evidence")
    return {row[0] for row in rows}


def first_rank(ranking: list, relevant: set) -> int | None:
    for rank, item in enumerate(ranking[:CUTOFF], 1):
        if item in relevant:
            return rank
    return None


def ndcg(ranking: list[int], grades: dict[int, int]) -> float:
    gained = sum(
        (2 ** grades.get(rowid, 0) - 1) / math.log2(rank + 1) for rank, rowid in enumerate(ranking[:CUTOFF], 1)
    )
    ideal = sorted(grades.values(), reverse=True)[:CUTOFF]
    best = sum((2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(ideal, 1))
    return gained / best if best else 0.0


def summarise(rows: list[dict]) -> dict:
    count = len(rows)
    summary = {"n": count}
    for level in ("passage", "doc"):
        ranks = [row[f"{level}_rank"] for row in rows]
        for k in (1, 3, 5, 10):
            summary[f"{level}_hit@{k}"] = sum(1 for rank in ranks if rank and rank <= k) / count
        summary[f"{level}_mrr@10"] = sum(1 / rank for rank in ranks if rank) / count
    summary["ndcg@10"] = sum(row["ndcg"] for row in rows) / count
    return summary


def bootstrap(values: list[float], other: list[float] | None = None, rounds: int = 2000) -> tuple[float, float]:
    """95 % interval of the mean of ``values``, or of the paired mean difference to ``other``."""
    generator = random.Random(20261130)
    count = len(values)
    deltas = values if other is None else [a - b for a, b in zip(values, other, strict=True)]
    means = sorted(sum(deltas[generator.randrange(count)] for _ in range(count)) / count for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--judgments", help="pooled judgements JSON: {question id: {chunk rowid: grade 0..2}}")
    parser.add_argument("--depth", type=int, default=20)
    args = parser.parse_args()
    out = Path(args.out)
    conn = sqlite3.connect(f"file:{args.corpus}?mode=ro", uri=True)
    chunk_doc = dict(conn.execute("SELECT rowid, doc_id FROM chunks"))
    questions = json.loads(Path(args.questions).read_text())
    answerable = [question for question in questions if question["doc_id"]]
    unanswerable = [question for question in questions if not question["doc_id"]]
    judgments = json.loads(Path(args.judgments).read_text()) if args.judgments else {}

    grades: dict[str, dict[int, int]] = {}
    relevant_docs: dict[str, set[str]] = {}
    for question in answerable:
        graded = {rowid: 2 for rowid in gold_passages(conn, question)}
        for rowid, grade in judgments.get(question["id"], {}).items():
            if int(grade) > 0:
                graded.setdefault(int(rowid), int(grade))
        grades[question["id"]] = graded
        docs = {question["doc_id"], *question.get("also_relevant", [])}
        docs.update(chunk_doc[rowid] for rowid, grade in graded.items() if grade == 2)
        relevant_docs[question["id"]] = docs

    runs = {path.stem: json.loads(path.read_text()) for path in sorted((out / "runs").glob("*.json"))}
    rerankers = {"none": None}
    for path in sorted((out / "rerank").glob("*.json")):
        if not path.name.endswith(".timing.json"):
            rerankers[path.stem] = json.loads(path.read_text())

    results = {}
    for run_name, run in runs.items():
        for reranker_name, scores in rerankers.items():
            rows, top_scores, complete = [], {}, True
            for question in questions:
                hits = run.get(question["id"], [])
                ranking = [int(rowid) for rowid, _ in hits]
                top_score = hits[0][1] if hits else None
                if scores is not None:
                    cached = scores.get(question["id"], {})
                    head = ranking[: args.depth]
                    if any(str(rowid) not in cached for rowid in head):
                        complete = False
                        break
                    head.sort(key=lambda rowid: -cached[str(rowid)])
                    ranking = head + ranking[args.depth :]
                    top_score = cached[str(head[0])] if head else None
                top_scores[question["id"]] = top_score
                if not question["doc_id"]:
                    continue
                docs = list(dict.fromkeys(chunk_doc[rowid] for rowid in ranking))
                graded = grades[question["id"]]
                rows.append(
                    {
                        "id": question["id"],
                        "style": question["style"],
                        "passage_rank": first_rank(ranking, {rowid for rowid, grade in graded.items() if grade == 2}),
                        "doc_rank": first_rank(docs, relevant_docs[question["id"]]),
                        "ndcg": ndcg(ranking, graded),
                        "top": ranking[:CUTOFF],
                    }
                )
            if not complete:
                continue
            entry = {"first_stage": run_name, "reranker": reranker_name, "overall": summarise(rows)}
            entry["by_style"] = {
                style: summarise([row for row in rows if row["style"] == style])
                for style in sorted({row["style"] for row in rows})
            }
            entry["per_question"] = rows
            entry["top_score_answerable"] = [top_scores[question["id"]] for question in answerable]
            entry["top_score_unanswerable"] = [top_scores[question["id"]] for question in unanswerable]
            results[f"{run_name}|{reranker_name}"] = entry

    def per_question(entry: dict, key: str) -> list[float]:
        if key == "hit5":
            return [1.0 if row["passage_rank"] and row["passage_rank"] <= 5 else 0.0 for row in entry["per_question"]]
        return [1 / row["passage_rank"] if row["passage_rank"] else 0.0 for row in entry["per_question"]]

    baseline = results.get(BASELINE)
    for entry in results.values():
        for key in ("hit5", "mrr"):
            entry[f"{key}_ci"] = bootstrap(per_question(entry, key))
            if baseline:
                entry[f"{key}_vs_baseline_ci"] = bootstrap(per_question(entry, key), per_question(baseline, key))
        yes = [score for score in entry["top_score_answerable"] if score is not None]
        no = [score for score in entry["top_score_unanswerable"] if score is not None]
        if yes and no:  # probability that an answerable question's top score exceeds an unanswerable one's
            entry["answerable_auc"] = sum((a > b) + 0.5 * (a == b) for a in yes for b in no) / (len(yes) * len(no))

    (out / "results.json").write_text(json.dumps(results))
    columns = ["first_stage", "reranker", "n"] + [key for key in next(iter(results.values()))["overall"] if key != "n"]
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*columns, "hit5_ci_low", "hit5_ci_high", "d_hit5_low", "d_hit5_high", "answerable_auc"])
        for entry in sorted(results.values(), key=lambda item: -item["overall"]["passage_mrr@10"]):
            overall = entry["overall"]
            writer.writerow(
                [entry["first_stage"], entry["reranker"], overall["n"]]
                + [round(overall[key], 4) for key in columns[3:]]
                + [round(value, 4) for value in entry["hit5_ci"]]
                + [round(value, 4) for value in entry.get("hit5_vs_baseline_ci", (0, 0))]
                + [round(entry.get("answerable_auc", float("nan")), 4)]
            )
    print(f"{len(results)} systems, {len(answerable)} answerable and {len(unanswerable)} unanswerable questions")


if __name__ == "__main__":
    main()
