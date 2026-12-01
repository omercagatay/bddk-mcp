"""Embed the corpus chunks (and, with --queries, the benchmark questions) with one embedding model.

Read-only on the corpus file. Writes <out>/emb/<slug>.npy (float16, L2-normalised, in chunk rowid
order), <out>/emb/<slug>.json (timing) and, with --queries, <out>/qemb/<slug>.npy.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
from models import EMBEDDINGS, EmbeddingSpec, embedding_by_name


def load_chunks(corpus: str) -> tuple[list[int], list[str]]:
    conn = sqlite3.connect(f"file:{corpus}?mode=ro", uri=True)
    rows = conn.execute("SELECT rowid, chunk_text FROM chunks ORDER BY rowid").fetchall()
    return [row[0] for row in rows], [row[1] or "" for row in rows]


def corpus_vectors(corpus: str) -> np.ndarray:
    conn = sqlite3.connect(f"file:{corpus}?mode=ro", uri=True)
    rows = conn.execute("SELECT embedding FROM chunks ORDER BY rowid").fetchall()
    return np.stack([np.frombuffer(row[0], dtype=np.float16) for row in rows])


def load_model(spec: EmbeddingSpec, device: str = "cpu"):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    model = SentenceTransformer(spec.name, trust_remote_code=spec.trust_remote_code, device=device)
    model.max_seq_length = min(spec.max_seq_length, model.max_seq_length or spec.max_seq_length)
    return model


def encode(model, spec: EmbeddingSpec, texts: list[str], *, query: bool, batch_size: int, bf16: bool) -> np.ndarray:
    import torch

    prefix = spec.query_prefix if query else spec.passage_prefix
    kwargs = dict(spec.query_kwargs if query else spec.passage_kwargs)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        vectors = _encode(model, [prefix + text for text in texts], batch_size, kwargs)
    vectors = vectors.astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors.astype(np.float16)


def _encode(model, texts: list[str], batch_size: int, kwargs: dict) -> np.ndarray:
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
        **kwargs,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", required=True, help="model name, or 'all'")
    parser.add_argument("--queries", help="questions JSON; embeds the questions instead of the chunks")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--allow-remote-code",
        action="store_true",
        help="also run models whose repository code is downloaded and executed (trust_remote_code)",
    )
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--bf16", action="store_true", help="bfloat16 autocast (AMX); about 2.5x faster on CPU")
    parser.add_argument("--limit", type=int, default=0, help="smoke test: embed only the first N chunks")
    args = parser.parse_args()
    out = Path(args.out)
    specs = EMBEDDINGS if args.model == "all" else tuple(embedding_by_name(name) for name in args.model.split(","))
    for spec in specs:
        if spec.trust_remote_code and not args.allow_remote_code:
            print(f"SKIP {spec.name}: needs --allow-remote-code", flush=True)
            continue
        target = out / ("qemb" if args.queries else "emb") / f"{spec.slug}.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not args.limit:
            print(f"SKIP {spec.name}: {target} exists", flush=True)
            continue
        try:
            started = time.time()
            if args.queries:
                questions = json.loads(Path(args.queries).read_text())
                texts = [question["question"] for question in questions]
                model = load_model(spec, args.device)
                vectors = encode(model, spec, texts, query=True, batch_size=args.batch_size, bf16=False)
            elif spec.from_corpus:
                vectors = corpus_vectors(args.corpus)
                model = None
            else:
                _, texts = load_chunks(args.corpus)
                if args.limit:
                    texts = texts[: args.limit]
                model = load_model(spec, args.device)
                loaded = time.time()
                parts = []
                partial = target.parent / f"{spec.slug}.partial"
                partial.mkdir(exist_ok=True)
                for start in range(0, len(texts), 512):
                    part_file = partial / f"{start}.npy"
                    if part_file.exists() and not args.limit:
                        parts.append(np.load(part_file))
                        continue
                    part = encode(
                        model, spec, texts[start : start + 512], query=False, batch_size=args.batch_size, bf16=args.bf16
                    )
                    if not args.limit:
                        np.save(part_file, part)
                    parts.append(part)
                    done = min(start + 512, len(texts))
                    print(f"  {spec.name}: {done}/{len(texts)} {time.time() - loaded:.0f}s", flush=True)
                vectors = np.concatenate(parts)
            seconds = time.time() - started
            if args.limit:
                print(f"SMOKE {spec.name}: {vectors.shape} in {seconds:.0f}s", flush=True)
                continue
            np.save(target, vectors)
            meta = {
                "model": spec.name,
                "shape": list(vectors.shape),
                "seconds": round(seconds, 1),
                "max_seq_length": getattr(model, "max_seq_length", None),
                "parameters": sum(p.numel() for p in model.parameters()) if model is not None else None,
                "what": "queries" if args.queries else "chunks",
                "precision": "production float32"
                if spec.from_corpus
                else ("bf16" if args.bf16 and not args.queries else "float32"),
            }
            target.with_suffix(".json").write_text(json.dumps(meta))
            print(f"DONE {spec.name}: {vectors.shape} in {seconds:.0f}s", flush=True)
            del model
        except Exception as error:  # one model failing must not stop the others
            print(f"FAILED {spec.name}: {type(error).__name__}: {str(error)[:500]}", flush=True)


if __name__ == "__main__":
    main()
