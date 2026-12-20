<div align="center">

# TrustQA

**Ask questions across your PDFs and get answers that are checked claim by claim against the source pages.**

[![Live demo](https://img.shields.io/badge/Live_demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://trust-q-a.streamlit.app/)
[![How it works](https://img.shields.io/badge/How_it_works-landing_page-FF7A50)](https://pranathi6093.github.io/TrustQA/)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
[![Tests](https://github.com/pranathi6093/TrustQA/actions/workflows/ci.yml/badge.svg)](https://github.com/pranathi6093/TrustQA/actions/workflows/ci.yml)
![Test count](https://img.shields.io/badge/tests-830%2B_passing-2EA44F)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-hybrid_search-0467DF)

<br>

<img src="docs/media/demo.gif" alt="TrustQA demo: a verified answer with its source page, a question about a freshly uploaded PDF, and a refusal when the answer isn't in the documents" width="1000">

<sub>Thirty seconds in the live app: a cited answer with its source page, a question about an uploaded PDF, and a refusal to guess. Waiting for the model is cut short; real answers take 10 to 30 seconds.</sub>

</div>

Most RAG chatbots answer confidently even when the documents don't support them. TrustQA is a multi-document
question-answering system for real-world PDFs (digital, scanned and table-heavy) that **verifies its own
answers**. It splits every answer into atomic claims, checks each one against the cited evidence with an
NLI model and a numerical validator, detects contradictions across documents, and **abstains** instead of
guessing when the evidence isn't there. Every claim links back to the exact PDF page, with the evidence
region highlighted.

Built as our NLP course project by a team of four (see [Team](#team)), then evaluated on 50 hand-verified
questions over 5 well-known ML papers.

## Live demo

**▶ [Try TrustQA live](https://trust-q-a.streamlit.app/)**

The demo comes pre-loaded with five public papers (*Attention Is All You Need*, BERT, Gemma, Llama 2,
Mistral 7B). Good questions to try:

| Question | What it shows |
| --- | --- |
| How many identical layers make up the Transformer's encoder stack? | A verified factual answer with page citations |
| What attention variants do Gemma 2B and Mistral 7B use instead of standard multi-head attention? | One answer synthesised from two documents |
| What BLEU score does Transformer (big) achieve on WMT 2014 English-to-French? | A real conflict: the paper reports 41.0 in the text and 41.8 in a table |
| What MMLU score did GPT-5 get? | Abstention: the papers don't say, so TrustQA refuses to guess |

> The free demo runs a lighter profile (Groq-hosted LLM, smaller verifier models) on a small CPU, so answers
> take 20–60 s. The [results](#results) below were measured on exactly this profile.

## How it works

```mermaid
flowchart LR
    A[PDFs] --> B["Ingestion<br/>Docling / PyMuPDF<br/>+ Tesseract OCR"]
    B --> C["Chunking<br/>parent/child chunks<br/>with page + bbox provenance"]
    C --> D[("Hybrid index<br/>FAISS dense + BM25")]
    Q[Question] --> E["Retrieval<br/>RRF fusion +<br/>cross-encoder rerank"]
    D --> E
    E --> F["Grounded generation<br/>LLM drafts atomic claims<br/>that cite evidence IDs"]
    F --> G["Independent verification<br/>NLI entailment · number checks<br/>citation validation · conflicts"]
    G --> H{"Enough<br/>support?"}
    H -- yes --> I["Answer + per-claim status<br/>+ clickable page citations"]
    H -- no --> J[Abstain and explain why]
```

1. **Ingestion.** Each page is classified as digital, scanned or mixed. Layout-aware parsing (Docling) extracts
   text and table structure; scanned regions go through Tesseract OCR. Every element keeps its page number,
   bounding box, extraction method and OCR confidence, and quality problems become explicit warnings rather
   than silent errors.
2. **Retrieval.** Dense search (BGE-small embeddings in FAISS) and BM25 run in parallel, are fused with
   Reciprocal Rank Fusion and reranked by a cross-encoder.
3. **Generation.** The LLM must answer *only* from the retrieved evidence, as structured JSON: atomic claims,
   each citing evidence IDs, plus any conflicts it noticed.
4. **Verification** (no LLM involved). Each claim is checked by an NLI model against its cited evidence, numbers
   are matched against the source (including table cells and units), citations are validated, and all
   retrieved evidence is scanned for contradictions. Low OCR quality reduces a claim's score. Claims end up
   SUPPORTED, INSUFFICIENT_EVIDENCE or CONTRADICTED, and the answer is VERIFIED, PARTIALLY_SUPPORTED or
   abstains.
5. **Interface.** A FastAPI backend runs the pipeline as background jobs; a Streamlit UI shows the answer, a
   per-claim verification breakdown, and a source viewer that renders the cited page with the evidence region
   highlighted. An Evidence Explorer exposes every retrieval stage, NLI score and decision trace. Any answer
   can be exported with its cited pages and quotes as Markdown or PDF.

## Architecture

```mermaid
flowchart LR
    U(["User's browser"]) --> UI

    subgraph APP["Streamlit Community Cloud (one Python process)"]
        UI["Streamlit UI<br/>chat, source viewer,<br/>verification breakdown"] -- "HTTP on 127.0.0.1" --> API["FastAPI backend<br/>background jobs,<br/>health checks"]
        API --> ING["Ingestion + chunking<br/>PyMuPDF / Docling, Tesseract OCR"]
        API --> RET["Retrieval<br/>FAISS + BM25, RRF, reranker"]
        API --> VER["Verification<br/>NLI, number checks,<br/>citations, conflicts"]
        ING --> STORE[("Indexes + page images<br/>per-session private uploads")]
        RET --> STORE
    end

    API -- "grounded prompt,<br/>JSON schema" --> LLM["LLM<br/>Groq (hosted demo)<br/>Ollama Qwen3 (local)"]
    HF["Hugging Face models<br/>BGE embeddings, reranker,<br/>DeBERTa NLI"] -.-> RET
    HF -.-> VER

    subgraph GH["GitHub"]
        CI["Actions: tests on every PR"]
        LIB["Actions: prebuilt demo library"]
        EVAL["Actions: live accuracy eval"]
        PAGES["Pages: landing page"]
    end
    LIB -. "demo_library.tar.gz" .-> STORE
```

The UI never calls a model directly: it sends the question to the FastAPI backend, which runs retrieval,
generation and verification as a background job and returns the answer with every claim's evidence and status.
Locally the two halves run as separate processes (`uvicorn` and `streamlit run`); on the hosted demo
`deploy/streamlit_app.py` starts the backend in a thread of the same process. The only external call at question
time is the LLM; every check that decides whether an answer is shown runs locally without an LLM.

**Tests and CI.** About 830 unit and integration tests cover parsing, chunking, retrieval, generation contracts,
verification, the API and the UI. The [Tests workflow](.github/workflows/ci.yml) runs them on every pull request
and push to `main`; tests that need large model downloads or a running Ollama server are marked and run on the full
local stack instead. Run them with `pip install -e .[dev] && pytest -m "not requires_models and not requires_ollama"`.

## Plain AI vs TrustQA

We asked the **same AI model** (`gpt-oss-120b`, the one the live demo uses) all 50 evaluation questions
twice: once as an ordinary chatbot with no papers, and once through TrustQA. Every answer was checked by hand.

| Out of 50 questions | Plain chatbot | TrustQA |
| --- | --- | --- |
| Correct answers | 22 | 20 |
| Correctly declined, corrected a false premise, or flagged a conflict | 2 | **9** |
| Declined although the papers have the answer | 0 | 16 |
| **Wrong answers** | **26 (52%)** | **5 (10%)** |
| Answers with a page citation | none | every answer |

The plain chatbot gets about as many answers right, but it **never says "I don't know"**: half its answers are
wrong, stated just as confidently as the right ones, and there is no way to tell which is which.

| Question | Plain chatbot | TrustQA |
| --- | --- | --- |
| How many NVIDIA GPUs were used to train Gemma? *(trick: Gemma was trained on TPUs)* | "Gemma was trained on a cluster of **256 NVIDIA GPUs**." ❌ | Declines: the papers don't say. ✅ |
| What MMLU score does BERT-Large achieve? *(not in the papers)* | "BERT-Large scores around **68%** on MMLU." ❌ | Declines: the papers don't say. ✅ |
| What were the total carbon emissions of pretraining the Llama 2 family? | "roughly **0.25 metric tonnes** of CO₂ equivalent" ❌ | "**539 tCO2eq**", cited to Llama 2 paper p. 7 ✅ |
| How many tokens were the Gemma 2B and 7B models trained on? | "about **1.4 trillion** tokens … for both" ❌ | "**3T** tokens (2B) and **6T** tokens (7B)", cited to Gemma p. 3 ✅ |
| What BLEU score does Transformer (big) achieve on WMT 2014 English-to-French? *(the paper says both 41.0 and 41.8)* | "about **41.8**" (one value, no warning) ❌ | Flags that the paper gives two different scores ✅ |

Every question with both answers is in [docs/plain_vs_trustqa.md](docs/plain_vs_trustqa.md).

## Results

Measured on **the live demo's own setup** (`configs/cloud.yaml`: PyMuPDF parsing, MiniLM reranker,
DeBERTa-v3-base NLI verifier, `gpt-oss-120b` on Groq) with the team's **50 questions** over the 5 papers:
40 that the papers answer, 6 unanswerable or false-premise questions, and 4 where the papers disagree.
Run `live1`, December 2026, through the [Live accuracy evaluation](.github/workflows/eval-live.yml) workflow.
Every answer was compared by hand with the team's gold answer; all 50 answers are in
[answers.md](https://github.com/pranathi6093/TrustQA/blob/eval-results/data/eval/runs/live1/evaluation/answers.md).

| Out of 50 questions | TrustQA (live) | Same pipeline, verification off |
| --- | --- | --- |
| Answered correctly | **20** | 25 |
| Correctly declined, or flagged that the papers disagree | **9** | 7 |
| Partly answered | 0 | 2 |
| Declined although the papers have the answer | 16 | 6 |
| **Wrong answers** | **5 (10%)** | 10 (20%) |
| Correct when it answers | **80%** (20 of 25) | 69% (27 of 39) |

| Automatic metrics (95% bootstrap CI) | TrustQA (live) | Verification off |
| --- | --- | --- |
| Retrieval recall@5 / MRR | 0.78 [0.66, 0.87] / 0.76 | same retrieval |
| Citation precision (cited page is a gold page) | **0.72** [0.56, 0.85] | 0.63 [0.52, 0.74] |
| Citation recall | 0.78 [0.60, 0.92] | 0.72 [0.58, 0.84] |
| Time per question (GitHub Actions CPU) | 19.6 s (retrieval 1.7, LLM 12.5, verification 5.3) | |

**What we learned.** Verification halves the wrong answers (10 to 5) and makes the citations more precise,
and TrustQA refused 5 of the 6 trick questions (GPT-5's MMLU score, "why is BERT decoder-only?"). The
price is caution: it declined 16 questions the papers do answer, 5 of which the unverified pipeline got right,
and most of the rest come from retrieval missing the right passage (recall@5 0.78). The wrong answers that
got through are instructive: two repeat a figure the paper itself rounds or miscalculates (BERT's
"128,000 tokens" per batch is really 131,072), one wrongly says Llama 2 7B uses grouped-query attention, and
one accepts a false premise about Llama 2 34B. Loosening the verifier for well-cited answers and improving
recall are the clear next steps.

*Limitations:* 50 questions is a pilot, the gold answers had a single annotation pass (AI-drafted, checked by
the team), and the run uses one LLM sample per question. The framework's stricter automatic proxy (token F1)
is in [report.md](https://github.com/pranathi6093/TrustQA/blob/eval-results/data/eval/runs/live1/evaluation/report.md).
An earlier run of the heavier local configuration (Qwen3-4B on Ollama, Docling, DeBERTa-v3-large) and its
ablations are in [PROJECT_STATE.md §7.11](PROJECT_STATE.md); the six worked demonstrations are in
[docs/demos.md](docs/demos.md).

## Tech stack

| Area | Tools |
| --- | --- |
| Document processing | Docling, PyMuPDF, Tesseract OCR, Pillow |
| Retrieval | sentence-transformers (BAAI/bge-small-en-v1.5), FAISS, rank-bm25, BGE / MiniLM cross-encoder rerankers |
| Generation | Qwen3-4B via Ollama (local), or any OpenAI-compatible API (Groq) for the hosted demo |
| Verification | DeBERTa-v3 NLI cross-encoders, custom numerical and citation validators |
| Backend / UI | FastAPI, Uvicorn, Streamlit (custom dark/light theme) |
| Data contract | Pydantic v2 schemas, JSONL records with full provenance |
| Quality | pytest (790+ unit and integration tests), evaluation framework with 11 ablations and bootstrap CIs |

## Run it locally

**Quick start with a free hosted LLM (no GPU, about 3 GB RAM):**

```bash
git clone https://github.com/pranathi6093/TrustQA.git && cd TrustQA
python -m venv .venv && source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r deploy/requirements.txt
export GROQ_API_KEY=gsk_...                              # free key: https://console.groq.com/keys
streamlit run deploy/streamlit_app.py
```

This is the same single-process app as the live demo: it starts the API in the background and indexes the 5
demo papers on first launch. Tesseract (`apt install tesseract-ocr` / `brew install tesseract`) is only needed
for scanned PDFs.

**Full evaluated configuration (local Ollama LLM, Docling, larger models, ~16 GB RAM):** see the
[developer guide](docs/DEVELOPER_GUIDE.md), which covers installation, the CLI scripts, the REST API, the
evaluation framework and every configuration option.

## Deploy the live demo (free)

1. Get a free API key at [console.groq.com/keys](https://console.groq.com/keys).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **Create app** →
   **Deploy a public app from GitHub**.
3. Repository `pranathi6093/TrustQA`, branch `main`, main file path `deploy/streamlit_app.py`. Under
   **Advanced settings** pick Python **3.12** and paste into Secrets:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
4. Deploy. The first start installs dependencies and indexes the demo papers, which takes several minutes.

What the hosted profile ([`configs/cloud.yaml`](configs/cloud.yaml)) changes, and why: Ollama can't run on free
hosts, so generation goes to Groq's OpenAI-compatible API (`openai/gpt-oss-120b`, structured JSON output); the
reranker and NLI verifier are swapped for smaller models (MiniLM cross-encoder, DeBERTa-v3-base NLI) and PDFs are
parsed with PyMuPDF instead of Docling so the app fits in a free instance's memory. Because a smaller NLI model is
less reliable on long passages, the hosted profile also judges each claim on the cited chunk's sentence windows, lets
only cited passages veto a claim on wording (numbers from any passage still can), and accepts a value stated in cited
text unless NLI contradicts it. The pipeline code is identical; the "End-to-end demo check" workflow tests the hosted
profile with the real models.

## Repository layout

```
src/trustqa/
  ingestion/      PDF classification, Docling / PyMuPDF parsing, OCR, tables, quality warnings
  chunking/       parent/child chunking with provenance
  retrieval/      FAISS + BM25 indexes, RRF fusion, reranking, index lifecycle
  generation/     LLM clients (Ollama, OpenAI-compatible), prompts, claim decomposition
  verification/   NLI, numerical, citation and contradiction checks, scoring
  evaluation/     gold data, metrics, ablations, reports, demos
  api/            FastAPI app, background jobs, health checks
  ui/             Streamlit app and components
  cloud.py        single-process hosting for the live demo
configs/          default.yaml (evaluated), cloud.yaml (hosted demo)
deploy/           Streamlit Community Cloud entry point and requirements
data/eval/gold/   the 50 team-verified evaluation questions
docs/             developer guide, demonstrations, annotation guide
tests/            unit and integration tests
```

## Team

TrustQA was built by:

- **Deepti Katti** ([@DeeptiKatti](https://github.com/DeeptiKatti)), [original repository](https://github.com/DeeptiKatti/NLP_TrustQA)
- **Dhanishka**
- **Pranathi** ([@pranathi6093](https://github.com/pranathi6093))
- **Keerthi**

The evaluation questions were drafted with AI assistance and then checked by hand against the PDFs by the team.
