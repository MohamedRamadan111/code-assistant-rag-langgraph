from __future__ import annotations

import logging

from datasets import load_dataset
from langchain_core.documents import Document

from app.rag.vector_store import VectorStore
from app.utils import log_call

logger = logging.getLogger(__name__)

_DATASET_NAME = "openai/openai_humaneval"
_DATASET_SPLIT = "test"


def _build_document(example: dict) -> Document:
    """Convert a single HumanEval example into a LangChain Document."""
    return Document(
        page_content=example["prompt"],
        metadata={
            "task_id": example["task_id"],
            "canonical_solution": example["canonical_solution"],
            "source": "humaneval",
        },
    )


@log_call
def ingest_humaneval(vector_store: VectorStore) -> list[Document]:
    """
    Load HumanEval, embed every task description, and store in Chroma.

    Returns
    -------
    list[Document]
        All ingested documents (used to prime the BM25 index).
    """
    logger.info("Downloading HumanEval dataset …")
    dataset = load_dataset(_DATASET_NAME, split=_DATASET_SPLIT)

    documents = [_build_document(ex) for ex in dataset]
    logger.info("Built %d documents. Storing in Chroma …", len(documents))

    success = vector_store.add_documents(documents)
    if success:
        logger.info("Chroma ingestion complete (%d docs).", len(documents))
    else:
        logger.error("Chroma ingestion failed — check logs.")

    return documents if success else []



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    from app.rag.retrieval import HybridRetriever

    store = VectorStore()
    hybrid = HybridRetriever(store)

    docs = ingest_humaneval(store)

    if docs:
        hybrid.fit_bm25(docs)
        print(f"  Ingested {len(docs)} HumanEval examples into Chroma + BM25.")
