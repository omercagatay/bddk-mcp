"""Model registry of the retrieval benchmark: how each embedding model and reranker is called.

Every embedding model embeds the same chunk texts (the production chunks of the corpus file) and the
same question texts; only the prefixes or prompts its model card prescribes differ.
"""

from __future__ import annotations

from dataclasses import dataclass

_E5_INSTRUCT_TASK = "Given a web search query, retrieve relevant passages that answer the query"
_TR_E5_TASK = "Given a Turkish search query, retrieve relevant passages written in Turkish that best answer the query"


@dataclass(frozen=True)
class EmbeddingSpec:
    name: str
    query_prefix: str = ""
    passage_prefix: str = ""
    max_seq_length: int = 512
    trust_remote_code: bool = False
    query_kwargs: tuple[tuple[str, str], ...] = ()
    passage_kwargs: tuple[tuple[str, str], ...] = ()
    from_corpus: bool = False  # production vectors stored in the corpus file
    note: str = ""

    @property
    def slug(self) -> str:
        return self.name.replace("/", "__")


EMBEDDINGS: tuple[EmbeddingSpec, ...] = (
    EmbeddingSpec("intfloat/multilingual-e5-base", "query: ", "passage: ", from_corpus=True, note="production"),
    EmbeddingSpec("intfloat/multilingual-e5-small", "query: ", "passage: "),
    EmbeddingSpec("Alibaba-NLP/gte-multilingual-base", trust_remote_code=True),
    EmbeddingSpec("ibm-granite/granite-embedding-278m-multilingual"),
    EmbeddingSpec("Snowflake/snowflake-arctic-embed-m-v2.0", "query: ", trust_remote_code=True),
    EmbeddingSpec("emrecan/bert-base-turkish-cased-mean-nli-stsb-tr", note="Turkish, STS-trained"),
    EmbeddingSpec("trmteb/turkish-embedding-model", note="Turkish"),
    EmbeddingSpec("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", max_seq_length=128),
    EmbeddingSpec("sentence-transformers/LaBSE", max_seq_length=256),
    EmbeddingSpec("BAAI/bge-m3", note="dense vector only"),
    EmbeddingSpec("intfloat/multilingual-e5-large", "query: ", "passage: "),
    EmbeddingSpec("Snowflake/snowflake-arctic-embed-l-v2.0", "query: "),
    EmbeddingSpec(
        "ytu-ce-cosmos/turkish-e5-large",
        f"Instruct: {_TR_E5_TASK}\nQuery: ",
        note="Turkish fine-tune of e5-large-instruct",
    ),
    EmbeddingSpec("intfloat/multilingual-e5-large-instruct", f"Instruct: {_E5_INSTRUCT_TASK}\nQuery: "),
    EmbeddingSpec("Qwen/Qwen3-Embedding-0.6B", f"Instruct: {_E5_INSTRUCT_TASK}\nQuery:"),
    EmbeddingSpec(
        "jinaai/jina-embeddings-v3",
        trust_remote_code=True,
        query_kwargs=(("task", "retrieval.query"),),
        passage_kwargs=(("task", "retrieval.passage"),),
        note="CC-BY-NC licence",
    ),
    EmbeddingSpec("nomic-ai/nomic-embed-text-v2-moe", "search_query: ", "search_document: ", trust_remote_code=True),
)


@dataclass(frozen=True)
class RerankerSpec:
    name: str
    kind: str = "cross-encoder"  # or "qwen3"
    trust_remote_code: bool = False
    max_length: int = 512
    note: str = ""

    @property
    def slug(self) -> str:
        return self.name.replace("/", "__")


RERANKERS: tuple[RerankerSpec, ...] = (
    RerankerSpec("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"),
    RerankerSpec("Alibaba-NLP/gte-multilingual-reranker-base", trust_remote_code=True),
    RerankerSpec("BAAI/bge-reranker-base", note="trained on Chinese and English"),
    RerankerSpec("jinaai/jina-reranker-v2-base-multilingual", trust_remote_code=True, note="CC-BY-NC licence"),
    RerankerSpec("BAAI/bge-reranker-v2-m3"),
    RerankerSpec("seroe/bge-reranker-v2-m3-turkish-triplet", note="Turkish fine-tune"),
    RerankerSpec("Qwen/Qwen3-Reranker-0.6B", kind="qwen3"),
)


def embedding_by_name(name: str) -> EmbeddingSpec:
    return next(spec for spec in EMBEDDINGS if name in (spec.name, spec.slug))


def reranker_by_name(name: str) -> RerankerSpec:
    return next(spec for spec in RERANKERS if name in (spec.name, spec.slug))
