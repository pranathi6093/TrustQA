import transformers, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
print("transformers", transformers.__version__, "torch", torch.__version__)
for mid in ["cross-encoder/nli-deberta-v3-small", "cross-encoder/ms-marco-MiniLM-L6-v2"]:
    tok = AutoTokenizer.from_pretrained(mid)
    print(mid, type(tok).__name__)
    for s in ["The encoder has six identical layers.", "Paris is the capital of France."]:
        ids = tok(s)["input_ids"]
        print("  ", ids[:20], tok.convert_ids_to_tokens(ids)[:12])
    m, info = AutoModelForSequenceClassification.from_pretrained(mid, output_loading_info=True)
    print("  loading info:", {k: (v[:8] if isinstance(v, list) else v) for k, v in info.items()})
    pairs = [("A man is eating pizza.", "A man eats something."), ("A man is eating pizza.", "A woman is sleeping."),
             ("The sky is blue.", "The sky is green.")]
    enc = tok([p for p, _ in pairs], [h for _, h in pairs], padding=True, return_tensors="pt")
    with torch.no_grad():
        print("  logits", m(**enc).logits.tolist())
for name in ["sentencepiece", "tiktoken", "protobuf", "tokenizers"]:
    try:
        mod = __import__(name if name != "protobuf" else "google.protobuf", fromlist=["x"]); print(name, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(name, "MISSING", e)
