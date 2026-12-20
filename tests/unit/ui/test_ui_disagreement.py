"""Calm "sources disagree" summary, value pages and document summaries (pure view helpers)."""

from __future__ import annotations

from trustqa.ui.views import conflict_summary, doc_summary, value_page, value_sentence


def _ev(eid, text, prov, name="bleu.pdf", doc="DOC_1"):
    return {"evidence_id": eid, "document": {"doc_id": doc, "filename": name},
            "content": {"text_representation": text}, "provenance": prov}


class _View:
    def __init__(self, conflicts, evidence):
        self.fa = {"conflicts": conflicts}
        self.evidence = {e["evidence_id"]: e for e in evidence}


A = _ev("E1", "Our model reaches 41.8 BLEU. It trains fast.", [{"page_num": 1, "char_start": 0, "char_end": 45}])
B = _ev("E2", "Intro text here. On WMT 2014 English-French we get 41.0 BLEU.",
        [{"page_num": 7, "char_start": 0, "char_end": 17}, {"page_num": 8, "char_start": 17, "char_end": 70}])


def test_value_page_and_sentence_point_at_where_the_value_is_written():
    assert value_page(B, "41.0") == 8 and value_page(A, "41.8") == 1
    assert value_sentence(B, "41.0") == "On WMT 2014 English-French we get 41.0 BLEU."
    assert value_sentence(A, "41.8") == "Our model reaches 41.8 BLEU."


def test_conflict_summary_dedupes_and_reads_plainly():
    cf = {"is_resolved": False, "evidence_ids": ["E1", "E2"], "values": ["41.8", "41.0"]}
    d = conflict_summary(_View([cf, dict(cf)], [A, B]))
    assert [(r["value"], r["page"]) for r in d["rows"]] == [("41.8", 1), ("41.0", 8)]
    assert d["sentence"] == "bleu reports different values: 41.8 (page 1), 41.0 (page 8)."
    assert d["one_document"] and "None" not in d["sentence"]


def test_conflict_summary_is_none_without_an_unresolved_disagreement():
    resolved = {"is_resolved": True, "evidence_ids": ["E1", "E2"], "values": ["41.8", "41.0"]}
    same = {"is_resolved": False, "evidence_ids": ["E1", "E2"], "values": ["41.8", "41.8 [contradicting]"]}
    assert conflict_summary(_View([resolved], [A, B])) is None
    assert conflict_summary(_View([same], [A, B])) is None


def test_doc_summary_known_papers_and_uploads():
    assert doc_summary({"filename": "bert_2018.pdf"}).startswith("BERT (2018)")
    assert doc_summary({"filename": "mine.pdf", "page_count": 12}) == "Your upload · 12 pages"
