"""Header health chip: a fresh start that only lacks downloaded model weights is "Warming up" (neutral), not a
warning; real problems still say "Needs attention" and explain why on hover."""

from trustqa.ui import components as C

OK = {"ok": True, "detail": {}}
BAD = {"ok": False, "detail": {}}


def _health(**over):
    h = {"status": "degraded", "ollama": OK, "index": OK, "ram": OK, "tesseract": OK,
         "models": {"embedder": BAD, "reranker": OK, "nli": OK}}
    h.update(over)
    return h


def test_missing_weights_only_is_warming_up():
    chip = C.health_chip(_health())
    assert "Warming up" in chip and "tq-neutral" in chip and "Needs attention" not in chip


def test_real_problems_need_attention_with_reasons():
    chip = C.health_chip(_health(ollama=BAD))
    assert "Needs attention" in chip and "tq-warn" in chip and "language model" in chip


def test_healthy():
    assert "System healthy" in C.health_chip({**_health(), "status": "ok", "models": {"embedder": OK}})


def test_abstention_message_never_presents_a_draft_as_an_answer():
    from trustqa.ui.views import abstention_message

    assert "unverified" in abstention_message("0 of 1 claims supported", True)
    assert "isn't covered in your documents" in abstention_message(None, False)
    assert "different answers" in abstention_message("1 unresolved conflict(s)", True)
