"""Compare TrustQA's model-loading path with a plain transformers load, each in a fresh cache."""
import sys, tempfile, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from trustqa.retrieval.models import ModelPool
from trustqa.verification.nli_verifier import HFNLIModel

PAIRS = [("A man is eating pizza.", "A man eats something."), ("A man is eating pizza.", "A woman is sleeping."),
         ("The sky is blue.", "The sky is green.")]
for mid in sys.argv[1:]:
    for mode in ("trustqa", "plain"):
        cache = tempfile.mkdtemp()
        if mode == "trustqa":
            m = HFNLIModel(mid, None, "cpu", cache, True, 8, ModelPool(2))
            tok = m._tokenizer()
            print(mid, mode, "max_length", m.max_length, "tok", type(tok).__name__, "vocab", len(tok))
            print("   ids", tok("The encoder has six identical layers.")["input_ids"])
            print("   probs", [{k.value: round(v, 3) for k, v in r.items()} for r in m.predict(PAIRS)])
        else:
            tok = AutoTokenizer.from_pretrained(mid, cache_dir=cache)
            mm = AutoModelForSequenceClassification.from_pretrained(mid, cache_dir=cache).eval()
            print(mid, mode, "tok", type(tok).__name__, "vocab", len(tok))
            print("   ids", tok("The encoder has six identical layers.")["input_ids"])
            enc = tok([p for p, _ in PAIRS], [h for _, h in PAIRS], padding=True, return_tensors="pt")
            with torch.no_grad():
                print("   probs", torch.softmax(mm(**enc).logits, -1).round(decimals=3).tolist(), mm.config.id2label)
