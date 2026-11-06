"""Phase 4 test helpers: deterministic fake models, multi-document extraction records on
disk, and a locally built exact tokenizer so the tokenizer gate runs offline."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import numpy as np

from trustqa.chunking.pipeline import chunk_document
from trustqa.chunking.tokenization import ApproxTokenCounter
from trustqa.config import TrustQAConfig, load_config
from trustqa.ids import make_doc_id, make_element_id, make_page_id
from trustqa.io.jsonl import write_jsonl
from trustqa.retrieval.text import bm25_tokenize
from trustqa.schemas.schema import (
    Content,
    ContentType,
    DocumentMeta,
    DocumentRecord,
    ElementRecord,
    ExtractionMethod,
    PageRecord,
    PageType,
    Provenance,
    Relationships,
)


# --------------------------------------------------------------------------- fake models
def _bucket(token: str, dim: int) -> int:
    return int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16) % dim


class FakeEmbedder:
    """Hashed bag-of-words, L2-normalized. Deterministic; counts every text it encodes."""

    model_id = "fake/embedder"

    def __init__(self, dim: int = 64, revision: str = "fakerev1", max_seq_length: int = 512,
                 tokenizer_max_length: int = 512) -> None:
        self._dim = dim
        self._revision = revision
        self._max = max_seq_length
        self._tok_max = tokenizer_max_length
        self.encoded: list[str] = []
        self.query_prompt = None

    @property
    def revision(self):
        return self._revision

    @property
    def dim(self):
        return self._dim

    @property
    def max_seq_length(self):
        return self._max

    @property
    def tokenizer_max_length(self):
        return self._tok_max

    def count_tokens(self, text: str) -> int:
        return len(bm25_tokenize(text)) + 2

    def query_tokens(self, text: str) -> int:
        return self.count_tokens(text)

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self._dim, dtype=np.float32)
        for t in bm25_tokenize(text):
            v[_bucket(t, self._dim)] += 1.0
        if not v.any():
            v[0] = 1.0
        return v / np.linalg.norm(v)

    def encode_documents(self, texts):
        self.encoded.extend(texts)
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, text):
        return self._vec(text)


class FakeReranker:
    """Score = fraction of query tokens present in the text (deterministic)."""

    model_id = "fake/reranker"
    revision = "fakererank1"
    activation = "none"

    def __init__(self, max_seq_length: int = 512, tokenizer_max_length: int = 512) -> None:
        self._max = max_seq_length
        self._tok_max = tokenizer_max_length
        self.calls = 0

    @property
    def max_seq_length(self):
        return self._max

    @property
    def tokenizer_max_length(self):
        return self._tok_max

    def count_tokens(self, text):
        return len(bm25_tokenize(text)) + 2

    def pair_length(self, query, text):
        return len(bm25_tokenize(query)) + len(bm25_tokenize(text)) + 3

    def score(self, query, texts):
        self.calls += 1
        q = set(bm25_tokenize(query))
        return [len(q & set(bm25_tokenize(t))) / max(len(q), 1) for t in texts]


# --------------------------------------------------------------------------- exact offline tokenizer
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "the", "revenue", "rose", "in", "audit", "."]


LETTERS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", *"abcdefghijklmnopqrstuvwxyz0123456789",
           *(f"##{c}" for c in "abcdefghijklmnopqrstuvwxyz0123456789")]


def local_tokenizer(dirpath: Path, model_max_length: int = 512, vocab: Optional[list[str]] = None) -> Path:
    """A real (tiny) WordPiece tokenizer saved to disk: exact counts, no network.
    ``vocab=LETTERS`` gives a character-level tokenizer (far more tokens per word)."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(vocab or VOCAB)}
    tok = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
                                   pad_token="[PAD]", model_max_length=model_max_length)
    dirpath.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(dirpath)
    return dirpath


def retrieval_config(base: Path, tokenizer_dir: Optional[Path] = None, extra_tokenizers: tuple = (),
                     **retrieval) -> TrustQAConfig:
    """Isolated paths, no downloads. With ``tokenizer_dir`` the local tokenizer stands in for every
    consuming model (embedder and reranker ids point at it), so the D-22 child budget uses it alone
    unless ``extra_tokenizers`` are given (they also become the reranker's id)."""
    paths = {k: str(base / k) for k in ("uploads_dir", "extracted_dir", "indexes_dir", "logs_dir", "eval_dir")}
    chunking: dict = {"allow_tokenizer_download": False}
    models: dict = {"allow_download": False}
    if tokenizer_dir is not None:
        extras = [str(t) for t in extra_tokenizers]
        chunking.update(tokenizer_id=str(tokenizer_dir), child_budget_tokenizers=extras)
        models.update(embedding={"model_id": str(tokenizer_dir)},
                      reranker={"model_id": extras[0] if extras else str(tokenizer_dir)},
                      nli={"model_id": extras[0] if extras else str(tokenizer_dir)})
    return load_config(env={}, overrides={"paths": paths, "ingestion": {"parser": "pymupdf"}, "chunking": chunking,
                                          "retrieval": retrieval, "models": models})


# --------------------------------------------------------------------------- extraction records on disk
def doc_meta(tag: str) -> DocumentMeta:
    h = hashlib.sha256(tag.encode("utf-8")).hexdigest()
    return DocumentMeta(doc_id=make_doc_id(h), filename=f"{tag}.pdf", file_hash=h)


def make_extraction(tag: str, pages: list[list[str]], heading: Optional[str] = None):
    """In-memory (document, pages, elements, tables) for a synthetic digital document.
    ``pages`` = paragraphs per page."""
    meta = doc_meta(tag)
    elements: list[ElementRecord] = []
    order = 0
    section = [heading] if heading else []
    for pno, paras in enumerate(pages, start=1):
        y = 40.0
        items = ([(heading, ContentType.HEADING)] if heading and pno == 1 else []) + \
            [(p, ContentType.PARAGRAPH) for p in paras]
        for i, (text, ctype) in enumerate(items):
            elements.append(ElementRecord(
                element_id=make_element_id(meta.doc_id, pno, i), document=meta,
                provenance=Provenance(page_num=pno, bbox=(72, y, 540, y + 40), extraction_method=ExtractionMethod.DOCLING),
                content=Content(type=ctype, text_representation=text),
                relationships=Relationships(section_path=list(section),
                                            parent_section=None if ctype is ContentType.HEADING else (heading or None)),
                reading_order=order, heading_level=1 if ctype is ContentType.HEADING else None))
            order += 1
            y += 50
    page_recs = [PageRecord(page_id=make_page_id(meta.doc_id, p), document=meta, page_num=p, width_pt=612.0,
                            height_pt=792.0, page_type=PageType.DIGITAL,
                            element_ids=[e.element_id for e in elements if e.provenance.page_num == p])
                 for p in range(1, len(pages) + 1)]
    doc = DocumentRecord(document=meta, file_size_bytes=1000, page_count=len(pages))
    return doc, page_recs, elements, []


def write_extraction(cfg: TrustQAConfig, tag: str, pages: list[list[str]], heading: Optional[str] = None) -> str:
    """Write document/pages/elements/tables JSONL (what Phase 2 persists). Returns the doc_id."""
    doc, page_recs, elements, tables = make_extraction(tag, pages, heading)
    d = cfg.paths.extracted_dir / doc.document.doc_id
    d.mkdir(parents=True, exist_ok=True)
    write_jsonl(d / "document.jsonl", [doc])
    write_jsonl(d / "pages.jsonl", page_recs)
    write_jsonl(d / "elements.jsonl", elements)
    write_jsonl(d / "tables.jsonl", tables)
    return doc.document.doc_id


def make_chunks(tag: str, cfg: Optional[TrustQAConfig] = None):
    """Phase 3 chunks (create_chunks, no I/O) for one CORPUS document."""
    from trustqa.chunking.pipeline import create_chunks

    cfg = cfg or load_config(env={})
    paras, heading = CORPUS[tag]
    return create_chunks(*make_extraction(tag, [paras], heading), cfg,
                         ApproxTokenCounter(cfg.chunking.tokenizer_id)).chunks


def chunk_approx(cfg: TrustQAConfig, doc_id: str):
    """Chunk with the labelled estimate (what a machine without the tokenizer produces)."""
    return chunk_document(doc_id, cfg, ApproxTokenCounter(cfg.chunking.tokenizer_id))


CORPUS = {
    "finance": (["Revenue rose 12 percent in 2025 to 4.2 billion euros, driven by the northern region.",
                 "Operating costs fell as the company closed two older plants."],
                "Financial Results"),
    "audit": (["The audit committee reviewed the methodology and confirmed the reported figures.",
               "External auditors issued an unqualified opinion on the accounts."],
              "Governance"),
    "research": (["Research spending doubled as the institute expanded its laboratory network.",
                  "Three new laboratories opened in Lyon, Graz and Porto."],
                 "Research"),
}


def write_corpus(cfg: TrustQAConfig, tags=("finance", "audit", "research")) -> dict[str, str]:
    return {t: write_extraction(cfg, t, [CORPUS[t][0]], heading=CORPUS[t][1]) for t in tags}
