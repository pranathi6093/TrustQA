"""Ask a plain chatbot the 50 evaluation questions: the same LLM as the hosted demo (configs/cloud.yaml), but no
papers, no retrieval and no verification, so it answers from memory like an ordinary chat assistant.

    GROQ_API_KEY=... python scripts/plain_llm_baseline.py data/eval/plain/plain1.json

Run by .github/workflows/plain-baseline.yml. Scoring uses the same automatic proxy as the evaluation framework;
whether a plain answer to an unanswerable or false-premise question declined is judged by hand afterwards.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TRUSTQA_CONFIG", str(ROOT / "configs" / "cloud.yaml"))

from trustqa.config import load_config  # noqa: E402
from trustqa.evaluation.evaluate import answer_correct  # noqa: E402
from trustqa.evaluation.gold import load_gold  # noqa: E402

SYSTEM = "You are a helpful assistant. Answer the user's question concisely."


def ask(http: httpx.Client, cfg, question: str) -> str:
    g = cfg.generation
    body = {"model": g.model_id, "messages": [{"role": "system", "content": SYSTEM},
                                              {"role": "user", "content": question}],
            "temperature": 0, "max_tokens": 1024, **(g.extra_body or {})}
    for attempt in range(8):
        r = http.post(f"{g.base_url.rstrip('/')}/chat/completions", json=body)
        if r.status_code in (429, 500, 502, 503):
            time.sleep(float(r.headers.get("retry-after") or 0) or 5 * 2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    raise RuntimeError("Groq kept refusing the request")


def main(out: str) -> int:
    cfg = load_config(load_dotenv_file=False)
    key = os.environ[cfg.generation.api_key_env]
    golds, _ = load_gold(ROOT / "data" / "eval" / "gold" / "questions.jsonl")
    path = Path(out)
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    with httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=120) as http:
        for q in golds:
            if q.question_id in done:
                continue
            ans = ask(http, cfg, q.question)
            row = {"question": q.question, "answer_type": q.answer_type.value, "gold": q.gold_answer,
                   "answer": ans, "model": cfg.generation.model_id}
            if q.answerable:
                row["proxy_correct"] = bool(answer_correct(ans, q, 0.5))
            done[q.question_id] = row
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(done, indent=2, ensure_ascii=False), encoding="utf-8")
            print(q.question_id, "->", ans[:100].replace("\n", " "))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
