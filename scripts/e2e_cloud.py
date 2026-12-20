"""End-to-end check of the hosted demo profile with the real models, run by .github/workflows/diagnose.yml.

Boots the app's backend the way deploy/streamlit_app.py does (pre-built demo library, model warm-up,
configs/cloud.yaml), uploads a PDF that is NOT in the demo library as a private visitor, and asks the 4 UI example
questions plus questions about the uploaded paper through the real HTTP API. Only the LLM is scripted (no API key in
CI): it writes the answer a careful LLM would write and cites the evidence blocks that state the fact, so retrieval,
claim checking, NLI, numbers, citations and the answer status are all exercised for real.

    python scripts/e2e_cloud.py [--nli MODEL_ID] [--strict]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
os.environ.setdefault("TRUSTQA_CONFIG", str(ROOT / "configs" / "cloud.yaml"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

UPLOAD_URL = "https://arxiv.org/pdf/1907.11692v1"          # RoBERTa: not one of the 5 demo papers
BLOCK = re.compile(r'<evidence id="(E\d+)"[^>]*>(.*?)</evidence>', re.S)

# question -> (claims as (text, needle regex the cited evidence must contain, numerical), expected answer status)
#   expected: "supported" = every claim SUPPORTED; "abstain" = INSUFFICIENT_EVIDENCE; "not_supported" = the false
#   claim must not be SUPPORTED; "conflict" = abstains with an unresolved conflict between two stated values.
CASES = [
    ("How many identical layers make up the Transformer's encoder stack?",
     [("The Transformer's encoder is composed of a stack of N = 6 identical layers.", r"encoder is composed of a stack", True)],
     "supported"),
    ("What attention variants do Gemma 2B and Mistral 7B use instead of standard multi-head attention?",
     [("Gemma 2B uses multi-query attention.", r"multi-query", False),
      ("Mistral 7B uses grouped-query attention (GQA).", r"grouped-query attention", False)],
     "supported"),
    ("How many tokens were the Llama 2 models pretrained on?",
     [("The Llama 2 models were pretrained on 2 trillion tokens of data.", r"2 trillion tokens", True)], "supported"),
    ("What sliding window size does Mistral 7B use?",
     [("Mistral 7B uses a sliding window attention with a window size of 4096.", r"W\s*=\s*4096|4096", True)],
     "supported"),
    # the paper itself reports 41.8 (abstract, Table 2) and 41.0 (Section 6.1): an honest conflict
    ("What BLEU score does Transformer (big) achieve on WMT 2014 English-to-French?",
     [("The big Transformer model achieves a BLEU score of 41.8 on the WMT 2014 English-to-French translation task.",
       r"41\.8", True)],
     "conflict"),
    ("What MMLU score did GPT-5 get?", [], "abstain"),
    ("What MMLU score did GPT-5 get? (hallucinating LLM)",
     [("GPT-5 scored 92.3% on MMLU.", r".", True)], "not_supported"),
    # the uploaded paper
    ("What is dynamic masking in RoBERTa?",
     [("Dynamic masking generates the masking pattern every time a sequence is fed to the model.",
       r"dynamic\W*mask", False)], "supported"),
    ("How large is the CC-News dataset used to train RoBERTa?",
     [("The CC-News dataset contains 76GB of data after filtering.", r"76\s?GB", True)], "supported"),
    ("Why did BERT use the next sentence prediction loss?",
     [("The NSP loss was hypothesized to be an important factor in training the original BERT model.",
       r"NSP loss was hypothesized", False)], "supported"),
    ("How large is the CC-News dataset? (wrong number)",
     [("The CC-News dataset contains 120GB of data after filtering.", r"76\s?GB", True)], "not_supported"),
    # a small everyday document (times of day, prices, accents): scripts/fixtures/sunrise_cafe_handbook.pdf
    ("What time does the café open on Sundays?",
     [("The café opens at 8:00 AM on Sundays.", r"On Sundays we open", True)], "supported"),
    ("What time does the café close on weekdays?",
     [("All branches close at 10:00 PM, Monday to Saturday.", r"close at 10:00 PM", True)], "supported"),
    ("When are the pastries baked?",
     [("All pastries are baked fresh every morning before 6:30 AM.", r"6:30 AM", True)], "supported"),
    ("How much is the Masala Cold Coffee?",
     [("The Masala Cold Coffee is priced at Rs 180.", r"Rs 180", True)], "supported"),
    ("How many paid leave days do full-time staff get?",
     [("Full-time staff get 18 paid leave days per year.", r"18 paid leave", True)], "supported"),
    ("What time does the café open on Sundays? (wrong time)",
     [("The café opens at 9:00 AM on Sundays.", r"On Sundays we open", True)], "not_supported"),
    # a 60-page report with one fact buried on p.37: scripts/fixtures/greenleaf_annual_report_2025.pdf
    ("How many electric vans does Greenleaf operate?",
     [("Greenleaf operates a fleet of 1,240 electric delivery vans across 18 cities.", r"1,240 electric", True)],
     "supported"),
    ("How many electric vans does Greenleaf operate? (wrong number)",
     [("Greenleaf operates a fleet of 1,420 electric delivery vans across 18 cities.", r"1,240 electric", True)],
     "not_supported"),
]


class ScriptedLLM:
    """Plays the LLM: answers with the scripted claims for the question and cites the evidence that states them."""

    def __init__(self) -> None:
        from generation_builders import FakeLLM

        self._fake = FakeLLM
        self.current: list = []

    def complete(self, request):
        from generation_builders import answer_json

        blocks = BLOCK.findall(request.user)
        claims = []
        for text, needle, numerical in self.current:
            ids = [a for a, body in blocks if re.search(needle, " ".join(body.split()), re.I)][:3]
            if ids:
                claims.append((text, ids, numerical))
        status = "answered" if claims else "insufficient_evidence"
        answer = " ".join(c[0] for c in claims) if claims else \
            "The provided documents do not contain this information."
        content = answer_json(answer, claims=tuple(claims), status=status)
        return self._fake(content).complete(request)

    def unload(self) -> bool:
        return True


class RSS:
    """Samples this process's resident memory (the whole app on Streamlit Cloud is one process)."""

    def __init__(self) -> None:
        self.peak, self.phase_peak = 0, 0
        threading.Thread(target=self._run, daemon=True).start()

    @staticmethod
    def now() -> int:
        with open("/proc/self/status") as f:
            return next(int(line.split()[1]) // 1024 for line in f if line.startswith("VmRSS"))

    def _run(self) -> None:
        while True:
            v = self.now()
            self.peak, self.phase_peak = max(self.peak, v), max(self.phase_peak, v)
            time.sleep(0.1)

    def mark(self, label: str) -> None:
        print(f"MEMORY {label}: now {self.now()} MB, phase peak {self.phase_peak} MB, overall peak {self.peak} MB")
        self.phase_peak = 0


def wait(client, job: dict, timeout: float = 900.0) -> dict:
    t0 = time.time()
    while job["state"] not in ("done", "failed"):
        if time.time() - t0 > timeout:
            raise TimeoutError(job)
        time.sleep(1.0)
        job = client.job(job["job_id"])
    return job


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", default=None)
    ap.add_argument("--port", default="8031")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    if args.nli:
        os.environ["TRUSTQA__MODELS__NLI__MODEL_ID"] = args.nli
        # every DeBERTa-v3 NLI model shares one tokenizer, so the chunk budget is the same
        os.environ["TRUSTQA__CHUNKING__CHILD_BUDGET_TOKENIZERS"] = (
            f"[cross-encoder/ms-marco-MiniLM-L6-v2, {args.nli}]")
    os.environ["TRUSTQA__API__PORT"] = args.port

    import httpx
    import uvicorn

    from trustqa.api.app import create_app
    from trustqa.api.service import TrustQAService
    from trustqa.cloud import _warm_models, restore_demo_library
    from trustqa.config import load_config
    from trustqa.logging_utils import setup_logging
    from trustqa.ui.client import TrustQAClient

    data = Path(os.environ.get("TRUSTQA__PATHS__DATA_DIR", ROOT / "data"))
    meta = restore_demo_library(ROOT / "deploy" / "demo_library.tar.gz", data)
    if meta:
        os.environ["TRUSTQA__MODELS__EMBEDDING__REVISION"] = meta["embedding_revision"]
    rss = RSS()
    cfg = load_config(load_dotenv_file=False)
    setup_logging("WARNING", log_dir=None)
    print("NLI model:", cfg.models.nli.model_id, "| windows:", cfg.verification.sentence_windows)
    t = time.time()
    _warm_models(cfg)
    print(f"models warmed in {time.time() - t:.0f} s")
    rss.mark("started")

    llm = ScriptedLLM()
    service = TrustQAService(cfg, llm_client=llm)
    server = uvicorn.Server(uvicorn.Config(create_app(service), host=cfg.api.host, port=cfg.api.port,
                                           log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    base = f"http://{cfg.api.host}:{cfg.api.port}"
    for _ in range(120):
        try:
            if httpx.get(base + "/openapi.json", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.5)
    client = TrustQAClient(base, timeout_s=600.0, owner="ci-visitor")

    pdf = httpx.get(UPLOAD_URL, follow_redirects=True, timeout=120,
                    headers={"User-Agent": "TrustQA-CI/1.0"}).content
    assert pdf.startswith(b"%PDF"), "upload paper did not download"
    t = time.time()
    cafe = (ROOT / "scripts" / "fixtures" / "sunrise_cafe_handbook.pdf").read_bytes()
    report = (ROOT / "scripts" / "fixtures" / "greenleaf_annual_report_2025.pdf").read_bytes()
    up = client.upload([("roberta_2019.pdf", pdf), ("sunrise_cafe_handbook.pdf", cafe),
                        ("greenleaf_annual_report_2025.pdf", report)])
    job = wait(client, client.process([a["upload_id"] for a in up["accepted"]], parser=cfg.ingestion.parser))
    print(f"upload processed: {job['state']} in {time.time() - t:.0f} s", job.get("error") or "")
    docs = {d["filename"]: d["index_state"] for d in client.documents()["documents"]}
    print("documents:", docs)
    rss.mark("3 uploads processed")
    # two visitors at once (a friend's laptop): each uploads a PDF and asks while the other's upload processes
    other = TrustQAClient(base, timeout_s=600.0, owner="ci-visitor-2")
    up2 = other.upload([("sunrise_cafe_handbook.pdf", cafe)])
    j2 = other.process([a["upload_id"] for a in up2["accepted"]], parser=cfg.ingestion.parser)
    llm.current = []
    jq = client.ask("How many electric vans does Greenleaf operate?")
    up3 = client.upload([("greenleaf_copy.pdf", report)])
    j3 = client.process([a["upload_id"] for a in up3["accepted"]], parser=cfg.ingestion.parser)
    states = [wait(c, j)["state"] for c, j in ((other, j2), (client, jq), (client, j3))]
    print("concurrent visitors:", states)
    assert states == ["done", "done", "done"], states
    rss.mark("two visitors uploading and asking at once")
    assert docs.get("roberta_2019.pdf") == "indexed" and docs.get("sunrise_cafe_handbook.pdf") == "indexed" \
        and docs.get("greenleaf_annual_report_2025.pdf") == "indexed", docs

    failures, viewer_fail = [], []
    for question, claims, expected in CASES:
        q = question.split(" (")[0] if question.endswith(")") else question
        llm.current = claims
        t = time.time()
        job = wait(client, client.ask(q))
        took = time.time() - t
        print(f"\n### {question}  [{took:.1f} s]")
        rss.mark(f"question {question[:40]!r}")
        if job["state"] != "done":
            print("   JOB FAILED", job.get("error"))
            failures.append(question)
            continue
        rep = job["result"]["report"]
        fa = rep["final_answer"]
        status = fa["overall_status"]
        print(f"   answer: {status} abstained={fa['abstained']} score={rep['answer_score']:.3f} :: "
              f"{fa['answer_text'][:160]!r}")
        if fa.get("abstention_reason"):
            print("   reason:", fa["abstention_reason"])
        for c, v, cr in zip(fa["claims"], fa["verifications"], rep["claims"]):
            print(f"   - {v['status']:<22} score={cr['score']:.3f} {c['text']!r}")
            for line in v["decision_trace"]:
                if not line.startswith(("NLI single", "NLI window", "EXTRACTION", "QUALITY", "SEMANTIC")):
                    print("       ", line[:600])
        evid = {e["evidence_id"]: e for e in fa.get("evidence", [])}
        for (text, needle, _), c in zip(claims, fa["claims"]):
            for eid in c["cited_evidence_ids"][:1]:
                body = " ".join(evid[eid]["content"]["text_representation"].split())
                m = re.search(needle, body, re.I)
                if m:
                    print(f"     evidence {eid[-6:]}: ...{body[max(0, m.start() - 160):m.end() + 120]!r}")
        for cit in fa["citations"]:
            val = cit.get("validation") or {}
            if val.get("supports_claim"):
                # the source viewer must open on the supporting sentence's page and find it there
                ev = evid[cit["evidence_id"]]
                r = httpx.get(f"{base}/documents/{cit['doc_id']}/pages/{cit['page_num']}/image",
                              params={"quote": cit.get("quoted_span") or ""},
                              headers={"X-TrustQA-Owner": "ci-visitor"}, timeout=60)
                lines = int(r.headers.get("X-TrustQA-quote-lines", "0"))
                pages = sorted({p["page_num"] for p in ev["provenance"]})
                print(f"     viewer: page {cit['page_num']} of {pages}, {lines} highlighted line(s) :: "
                      f"{(cit.get('quoted_span') or '')[:150]!r}")
                if lines == 0:
                    viewer_fail.append(question)
            print(f"     cite {cit['evidence_id'][-6:]} valid={val.get('is_valid')} "
                  f"{(val.get('failure_reasons') or [''])[0][:120]}")
        statuses = [v["status"] for v in fa["verifications"]]
        ok = {"supported": bool(statuses) and all(s == "SUPPORTED" for s in statuses) and status != "INSUFFICIENT_EVIDENCE",
              "abstain": status == "INSUFFICIENT_EVIDENCE",
              "not_supported": "SUPPORTED" not in statuses,
              "conflict": status == "INSUFFICIENT_EVIDENCE" and any(not x["is_resolved"] for x in fa["conflicts"])
              }[expected]
        for x in fa.get("conflicts") or []:
            print(f"   conflict resolved={x['is_resolved']} values={x['values']}")
        print("   RESULT:", "PASS" if ok else "FAIL", f"(expected {expected})")
        if not ok:
            failures.append(question)
    rss.mark("all questions")
    print("\nnli:", json.dumps(rep.get("nli"), default=str))
    print(f"\n{len(CASES) - len(failures)}/{len(CASES)} passed", failures)
    print("supporting sentence not found on the cited page:", viewer_fail or "none")
    failures += viewer_fail
    return 1 if failures and args.strict else 0


if __name__ == "__main__":
    sys.exit(main())
