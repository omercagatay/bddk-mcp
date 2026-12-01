# Retrieval benchmark: embedding models and rerankers on Turkish inspector questions

A measurement, not a change of the server: nothing here is imported by `bddk_mcp`, and the serving
pipeline still has one embedding model and no reranker. Adopting any result is the owner's decision.

Measured on 2026-11-30 against a throwaway corpus file built from `seed_data/` (332 documents,
12,837 chunks), on a 4-core CPU container without a GPU.

## What is measured

- **Questions** (`questions.json`): 160 answerable and 14 unanswerable Turkish questions written for
  this benchmark by agents from the public regulation texts of the corpus, independent of
  `tests/fixtures/section_search_audit.json`. Six styles: `D` natural question, `A` keyword query,
  `G` everyday wording without the regulation's terms, `X` typed without Turkish letters,
  `K` abbreviation, `C` case or two concepts. Each answerable question carries a verbatim evidence
  quote; the gold passages are the chunks that overlap it. **No inspector wrote or reviewed them.**
- **Pooled judgements** (`judgments.json`): the top three passages of 27 systems that were not gold
  (1,721 passages) were graded by agents: 2 answers the question, 1 partly, 0 not. Only grade 2 counts
  as a hit; grade 1 counts in nDCG.
- **First stages**, at chunk level: each embedding model alone (dense), the corpus file's own FTS5
  index alone (`bm25`), and both fused with Reciprocal Rank Fusion (hybrid; k = 60, top 50 of each,
  as in the serving code).
- **Rerankers** reorder the first stage's top 20 chunks.

## What it does not measure

- The serving pipeline's own layers above retrieval (named documents, glossary expansion, query
  restoration, boosts, thresholds, document-level deduplication) are not in the harness. The numbers
  compare models under one neutral pipeline; they are not the scores of `search_document_store`.
- Candidate embeddings were computed with bfloat16 autocast (2.5 times faster on this CPU). Against
  float32 on 192 chunks: mean cosine 0.9997, 96.7 % of the top ten unchanged. The production model
  (`intfloat/multilingual-e5-base`) uses the vectors stored in the corpus file. Reranker scores were
  computed with bfloat16 as well.
- Not run: models that need `trust_remote_code` (`Alibaba-NLP/gte-multilingual-base` and its reranker,
  `Snowflake/snowflake-arctic-embed-m-v2.0`, `jinaai/jina-embeddings-v3`,
  `jinaai/jina-reranker-v2-base-multilingual`, `nomic-ai/nomic-embed-text-v2-moe`), the gated
  `google/embeddinggemma-300m`, `Qwen/Qwen3-Embedding-0.6B` (about three hours on this CPU),
  `intfloat/multilingual-e5-large-instruct` (failed under bfloat16) and API-only models.
- 160 questions give wide intervals: differences of two or three points between the large models are
  not established. Judgements were pooled from the stronger systems only, which slightly disadvantages
  the weak ones.
- Legal currentness is not judged: several gold passages are drafts, repealed texts or dated decisions.

## Results

`results.csv` holds every system. Passage hit: a passage that answers the question is in the top k.

| First stage (hybrid) | Reranker | hit@1 | hit@5 | document hit@5 |
|---|---|---|---|---|
| multilingual-e5-base (production model) | none | 0.613 | 0.775 | 0.950 |
| multilingual-e5-base | mmarco-mMiniLMv2-L12 | 0.731 | 0.850 | 0.963 |
| multilingual-e5-base | bge-reranker-v2-m3 | 0.787 | 0.894 | 0.994 |
| multilingual-e5-base | bge-reranker-v2-m3-turkish-triplet | 0.787 | 0.900 | 0.994 |
| multilingual-e5-base | bge-reranker-base | 0.550 | 0.825 | 0.938 |
| bge-m3 | none | 0.650 | 0.856 | 0.981 |
| turkish-e5-large | none | 0.637 | 0.900 | 0.969 |
| multilingual-e5-large | none | 0.662 | 0.881 | 0.981 |
| bge-m3 | bge-reranker-v2-m3 | 0.806 | 0.919 | 0.994 |
| multilingual-e5-large | bge-reranker-v2-m3 | 0.806 | 0.931 | 0.981 |
| turkish-e5-large | bge-reranker-v2-m3 | 0.800 | 0.925 | 0.981 |
| multilingual-e5-base | Qwen3-Reranker-0.6B | 0.581 | 0.856 | 0.975 |
| bm25 only | none | 0.494 | 0.744 | 0.912 |

Paired differences (bootstrap, 95 %):

- production + bge-reranker-v2-m3 against production: hit@1 +0.175 [0.106, 0.250], hit@5 +0.119 [0.062, 0.175].
- production + mMiniLM against production: hit@1 +0.119 [0.050, 0.188], hit@5 +0.075 [0.025, 0.131].
- bge-m3 + bge-reranker-v2-m3 against production + bge-reranker-v2-m3: hit@1 +0.019 [0.000, 0.044], hit@5 +0.025 [0.006, 0.050].
- the Turkish fine-tune of the reranker against the original: hit@1 0.000 [-0.031, 0.031].

`Qwen3-Reranker-0.6B` was scored on three hybrid runs only (production, bge-m3, turkish-e5-large), with a
hand-written scoring loop under bfloat16 that was not checked against a reference implementation; its
low hit@1 may be the model or that loop.

Missed questions were classified by an agent (`failure_classes.json`): with a reranker the remaining
misses are mostly "right document, wrong provision"; vocabulary mismatch falls from 12 to 2 cases.

## Reproducing

```bash
B=/tmp/bddk-bench; S=scripts/retrieval_benchmark
uv run bddk-mcp build --corpus $B/corpus.sqlite            # throwaway file outside every checkout
uv run python $S/embed.py --corpus $B/corpus.sqlite --out $B/out --model all --bf16
uv run python $S/embed.py --corpus $B/corpus.sqlite --out $B/out --model all --queries $S/questions.json
uv run python $S/retrieve.py --corpus $B/corpus.sqlite --out $B/out --questions $S/questions.json
uv run python $S/rerank.py --corpus $B/corpus.sqlite --out $B/out --questions $S/questions.json --reranker all --bf16
uv run python $S/metrics.py --corpus $B/corpus.sqlite --out $B/out --questions $S/questions.json --judgments $S/judgments.json
```

Models that need `trust_remote_code` are skipped unless `--allow-remote-code` is passed, because that
downloads and executes code from the model repository. `--device cuda` is accepted by `embed.py` and `rerank.py` but has not been run.
