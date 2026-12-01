"""Reranker scores of the retrieval benchmark, cached per (question, chunk) pair.

The pairs are the union, over every first-stage run in <out>/runs, of each question's top --depth
chunks, so one pass serves every embedding x reranker combination. Resumable: scores already in
<out>/rerank/<slug>.json are kept. Read-only on the corpus file.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

from models import RERANKERS, RerankerSpec, reranker_by_name

_QWEN_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
    'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
_QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_QWEN_TASK = "Given a web search query, retrieve relevant passages that answer the query"


class CrossEncoderScorer:
    def __init__(self, spec: RerankerSpec, device: str) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(
            spec.name, max_length=spec.max_length, trust_remote_code=spec.trust_remote_code, device=device
        )

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [float(score) for score in self._model.predict(pairs, batch_size=8, show_progress_bar=False)]


class Qwen3Scorer:
    def __init__(self, spec: RerankerSpec, device: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(spec.name, padding_side="left")
        self._device = device
        self._model = AutoModelForCausalLM.from_pretrained(spec.name).to(device).eval()
        self._yes = self._tokenizer.convert_tokens_to_ids("yes")
        self._no = self._tokenizer.convert_tokens_to_ids("no")
        self._prefix = self._tokenizer.encode(_QWEN_PREFIX, add_special_tokens=False)
        self._suffix = self._tokenizer.encode(_QWEN_SUFFIX, add_special_tokens=False)
        self._body = spec.max_length - len(self._prefix) - len(self._suffix)

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        torch = self._torch
        scores: list[float] = []
        for start in range(0, len(pairs), 4):
            texts = [
                f"<Instruct>: {_QWEN_TASK}\n<Query>: {query}\n<Document>: {passage}"
                for query, passage in pairs[start : start + 4]
            ]
            encoded = self._tokenizer(texts, add_special_tokens=False, truncation=True, max_length=self._body)
            ids = [self._prefix + item + self._suffix for item in encoded["input_ids"]]
            batch = self._tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(self._device)
            with torch.no_grad():
                logits = self._model(**batch).logits[:, -1, :]
            both = torch.stack([logits[:, self._no], logits[:, self._yes]], dim=1)
            scores.extend(float(value) for value in (both[:, 1] - both[:, 0]).float())
        return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--reranker", required=True, help="reranker name, or 'all'")
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--runs", help="comma-separated first-stage run names; default: every run")
    parser.add_argument(
        "--allow-remote-code",
        action="store_true",
        help="also run models whose repository code is downloaded and executed (trust_remote_code)",
    )
    parser.add_argument("--bf16", action="store_true", help="bfloat16 autocast (AMX); faster on CPU")
    parser.add_argument("--limit", type=int, default=0, help="smoke test: score only N pairs")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    out = Path(args.out)
    (out / "rerank").mkdir(parents=True, exist_ok=True)
    questions = {question["id"]: question["question"] for question in json.loads(Path(args.questions).read_text())}
    wanted: dict[str, set[int]] = {qid: set() for qid in questions}
    only = set(args.runs.split(",")) if args.runs else None
    for run_file in sorted((out / "runs").glob("*.json")):
        if only is not None and run_file.stem not in only:
            continue
        for qid, hits in json.loads(run_file.read_text()).items():
            wanted[qid].update(int(rowid) for rowid, _ in hits[: args.depth])
    conn = sqlite3.connect(f"file:{args.corpus}?mode=ro", uri=True)
    texts = dict(conn.execute("SELECT rowid, chunk_text FROM chunks"))
    print(f"pairs wanted: {sum(len(ids) for ids in wanted.values())} for {len(questions)} questions", flush=True)

    specs = RERANKERS if args.reranker == "all" else (reranker_by_name(args.reranker),)
    for spec in specs:
        if spec.trust_remote_code and not args.allow_remote_code:
            print(f"SKIP {spec.name}: needs --allow-remote-code", flush=True)
            continue
        target = out / "rerank" / f"{spec.slug}.json"
        cache: dict[str, dict[str, float]] = json.loads(target.read_text()) if target.exists() else {}
        todo = [
            (qid, rowid) for qid, ids in wanted.items() for rowid in sorted(ids) if str(rowid) not in cache.get(qid, {})
        ]
        if args.limit:
            todo = todo[: args.limit]
        if not todo:
            print(f"SKIP {spec.name}: complete", flush=True)
            continue
        try:
            scorer = (Qwen3Scorer if spec.kind == "qwen3" else CrossEncoderScorer)(spec, args.device)
            started = saved = time.time()
            for start in range(0, len(todo), 64):
                part = todo[start : start + 64]
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
                    scores = scorer.score([(questions[qid], texts[rowid]) for qid, rowid in part])
                for (qid, rowid), score in zip(part, scores, strict=True):
                    cache.setdefault(qid, {})[str(rowid)] = score
                if time.time() - saved > 120 and not args.limit:
                    target.write_text(json.dumps(cache))
                    saved = time.time()
                    print(f"  {spec.name}: {start + len(part)}/{len(todo)} {time.time() - started:.0f}s", flush=True)
            seconds = time.time() - started
            if args.limit:
                print(f"SMOKE {spec.name}: {len(todo)} pairs in {seconds:.0f}s, sample {scores[:3]}", flush=True)
                continue
            target.write_text(json.dumps(cache))
            timing = out / "rerank" / f"{spec.slug}.timing.json"
            previous = json.loads(timing.read_text()) if timing.exists() else {"pairs": 0, "seconds": 0.0}
            timing.write_text(
                json.dumps({"pairs": previous["pairs"] + len(todo), "seconds": previous["seconds"] + seconds})
            )
            print(f"DONE {spec.name}: {len(todo)} pairs in {seconds:.0f}s", flush=True)
            del scorer
        except Exception as error:  # one model failing must not stop the others
            print(f"FAILED {spec.name}: {type(error).__name__}: {str(error)[:500]}", flush=True)


if __name__ == "__main__":
    main()
