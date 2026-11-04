"""Embeddings, FAISS, BM25, RRF, reranking and index lifecycle (Phase 4).

Entry points (spec §10):

* ``build_index(config=None, doc_ids=None, rebuild=False) -> BuildReport``
* ``retrieve(query, config=None, query_id=None) -> list[EvidenceRecord]``

Lower level: ``IndexManager`` (refresh / add_documents / delete_documents /
rebuild_document / rebuild / status), ``Retriever`` (search, assert_evidence_current),
``gate`` (tokenizer gate and model input-limit checks).

Imports are lazy so ``import trustqa.retrieval`` does not pull in torch or FAISS.
"""

from __future__ import annotations

__all__ = ["build_index", "retrieve", "IndexManager", "Retriever"]


def __getattr__(name: str):
    if name in ("build_index", "retrieve", "Retriever"):
        from trustqa.retrieval import retriever

        return getattr(retriever, name)
    if name == "IndexManager":
        from trustqa.retrieval.lifecycle import IndexManager

        return IndexManager
    raise AttributeError(name)
