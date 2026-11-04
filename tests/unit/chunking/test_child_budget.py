"""D-07 amendment (D-22): child chunks fit EVERY consuming model's tokenizer (max count);
parents are still sized with the primary tokenizer."""

from __future__ import annotations

from chunk_builders import DocBuilder, words
from trustqa.chunking.pipeline import create_chunks
from trustqa.chunking.tokenization import (
    ApproxTokenCounter,
    MaxTokenCounter,
    child_tokenizer_id_for,
    get_child_token_counter,
    get_token_counter,
    reset_token_counter_cache,
)
from trustqa.config import load_config

CFG = load_config(env={})
CC = CFG.chunking
PRIMARY = ApproxTokenCounter(CC.tokenizer_id)


class Hungry:
    """A stand-in for a tokenizer that needs more tokens than the primary (like XLM-R on tables)."""

    is_exact = True
    tokenizer_id = "hungry"

    def count(self, text: str) -> int:
        return (PRIMARY.count(text) * 3 + 1) // 2


def _doc():
    b = DocBuilder(n_pages=1)
    b.heading("Results")
    b.element(words(60, "a"))                      # long paragraph: cut into windows
    b.table([["Region", "Revenue (USD m)", "Staff"]],
            [[f"Region {i}", f"{1000 + i},5", str(i)] for i in range(120)], caption="Revenue by region")
    return b.build()


def test_max_counter():
    m = MaxTokenCounter([PRIMARY, Hungry()])
    t = "The audit committee reviewed 1,234 records."
    assert m.count(t) == max(PRIMARY.count(t), Hungry().count(t)) == Hungry().count(t)
    assert m.tokenizer_id == f"max({PRIMARY.tokenizer_id},hungry)" and m.is_exact is False


def test_children_fit_every_tokenizer_parents_use_primary():
    child = MaxTokenCounter([PRIMARY, Hungry()])
    old = create_chunks(*_doc(), CFG, PRIMARY)                  # pre-D-22 rule: primary only
    new = create_chunks(*_doc(), CFG, PRIMARY, child)
    assert any(Hungry().count(c.content.text_representation) > CC.child_max_tokens for c in old.children)
    for c in new.children:
        text = c.content.text_representation
        assert c.tokenizer_id == child.tokenizer_id and c.token_count == child.count(text)
        assert PRIMARY.count(text) <= CC.child_max_tokens and Hungry().count(text) <= CC.child_max_tokens
    for p in new.parents:
        assert p.tokenizer_id == PRIMARY.tokenizer_id and p.token_count == PRIMARY.count(p.content.text_representation)
    assert len(new.children) > len(old.children)                # stricter budget, more children
    assert [p.content.text_representation for p in new.parents] == [p.content.text_representation for p in old.parents]
    assert new.child_tokenizer_id == child.tokenizer_id
    assert {t["tokenizer_id"]: t["role"] for t in new.tokenizers} == {PRIMARY.tokenizer_id: "parent+child",
                                                                      "hungry": "child"}


def test_injected_counter_alone_governs_both_levels():
    r = create_chunks(*_doc(), CFG, PRIMARY)
    assert {c.tokenizer_id for c in r.chunks} == {PRIMARY.tokenizer_id} and r.child_tokenizer_id == PRIMARY.tokenizer_id


def test_child_counter_from_config(tmp_path):
    reset_token_counter_cache()
    cfg = load_config(env={}, overrides={"chunking": {"tokenizer_id": str(tmp_path / "a"),
                                                      "child_budget_tokenizers": [str(tmp_path / "b")],
                                                      "allow_tokenizer_download": False}}).chunking
    c = get_child_token_counter(cfg)
    assert isinstance(c, MaxTokenCounter) and [m.tokenizer_id for m in c.members] == [
        f"approx-wordpiece-v1(target={tmp_path / 'a'})", f"approx-wordpiece-v1(target={tmp_path / 'b'})"]
    assert child_tokenizer_id_for(cfg) == f"max({tmp_path / 'a'},{tmp_path / 'b'})"
    single = cfg.model_copy(update={"child_budget_tokenizers": []})
    assert get_child_token_counter(single) is get_token_counter(single)
    assert child_tokenizer_id_for(single) == str(tmp_path / "a")
    reset_token_counter_cache()
