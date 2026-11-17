# TrustQA V1 — the six demonstrations (Phase 8 stage B)

Run on 2026-11-17, Windows 11 Home Single Language 10.0.26200, CPython 3.12.10 (`.venv`), Tesseract 5.4.0.20240606,
Ollama 0.40.16 (`qwen3:4b-instruct-2507-q4_K_M`, digest `0edcdef3…`), CPU only, `HF_HUB_OFFLINE=1`. Code at commit
`24cec88` (no source, config, dependency or gold change for the demos).

> **These demo questions were SELECTED to illustrate behaviour.** They were picked because the evaluation run
> `eval2` already showed the intended behaviour on them. They are **not a metric** and say nothing about how often
> TrustQA behaves this way. For measured performance see `data/eval/runs/eval2/evaluation/report.md` and the
> summary in `PROJECT_STATE.md` (§7.11): for example, only 2 of the 50 questions ended VERIFIED, and abstention
> accuracy was 0.46.

**Outcome:** 5 of the 6 demos showed the intended behaviour on the first run.

- **Demo 2 (scanned), attempt 1** (default Docling parser): **not met**. Docling's OCR read the synthetic scan
  upside down without any warning, and the system abstained.
- **Attempt 2** (one retry approved by the user, same scan and question, `--parser pymupdf`, i.e. TrustQA's own
  Tesseract OCR): the automatic check is **met**, with a caveat given in its section.
- **Demo 6b**, an extra conflicting case, also met its check, with caveats given in its section.

Nothing was changed to force any outcome.

## How the demos were run

- Every demo uses `scripts/run_demo.py`. It processes the given PDFs into its own work directory (never
  `data/eval/documents` and never the API's `data/`), builds an index, and runs retrieve → generate (D-01 LLM) →
  verify, the same library calls the API uses. The full output (report, evidence, generated answer) goes to
  `<workdir>/demo_<name>.json`. `data/eval/demos/` is git-ignored.
- **Corpus for demos 1, 3, 4, 5, 6 and 6b:** all five evaluation PDFs, in one shared work directory
  (`data/eval/demos/corpus5`). The corpus and configuration are the same as in `eval2`, so retrieval reproduces
  `eval2` and the LLM answer is **replayed from the response cache** (D-29, 1/1 cache hit in each demo).
  - The first demo ingests the corpus (612 s Docling + 115 s indexing). The later demos reuse it: the documents
    are registered duplicates (about 0.5 s), plus about 13 s for the index check.
  - Checked by script: for every one of these demos the answer text, overall status, claim statuses, citations
    (document, page, validity), number of conflicts and retrieved chunks are **identical to `eval2` `trustqa_full`**.
- **Demo 2** uses its own work directory (`data/eval/demos/scanned`) holding only the synthetic scan. Its LLM call
  was uncached.
- The expectation check (`check_expectation` in `src/trustqa/evaluation/demos.py`) is reported as met or NOT met,
  never adjusted. `run_demo.py` exits with 0 when met and 2 when not met.

Common setup (PowerShell, repository root):

```powershell
$env:HF_HUB_OFFLINE = "1"
$D = "data\eval\documents"
$ALL = "$D\attention_2017.pdf", "$D\bert_2018.pdf", "$D\gemma_2024.pdf", "$D\llama2_2023.pdf", "$D\mistral_7b_2023.pdf"
```

Statuses: claim statuses are SUPPORTED / INSUFFICIENT_EVIDENCE / CONTRADICTED. Overall statuses are VERIFIED /
PARTIALLY_SUPPORTED / INSUFFICIENT_EVIDENCE (abstained). Answer scores are `uncalibrated-heuristic-v1`, not
probabilities.

## Summary

| # | Demo | Question (gold id) | Overall status | Intended outcome | Total s |
| --- | --- | --- | --- | --- | --- |
| 1 | Digital PDF factual | Q01 encoder layers | VERIFIED (score 0.773) | **met** | 779.8 (incl. one-time ingestion 612 s + indexing 115 s) |
| 2 (attempt 1, Docling) | Scanned PDF (synthetic scan) | Q01 on a rasterised copy of attention pp. 3–5 | INSUFFICIENT_EVIDENCE (abstained) | **NOT met** | 160.8 |
| 2 (attempt 2, `--parser pymupdf`) | Scanned PDF (synthetic scan) | same | PARTIALLY_SUPPORTED | met by the automatic check, **with a caveat** (the supported claim is the decoder sentence; the encoder claim is INSUFFICIENT) | 237.3 |
| 3 | Table / numerical | Q11 BLEU EN-DE | PARTIALLY_SUPPORTED | met by the automatic check, **with a caveat** (number proven from text, not a table cell) | 86.4 |
| 4 | Multi-document | Q26 attention variants | VERIFIED (score 0.983) | **met** | 58.4 |
| 5 | Insufficient evidence | Q44 GPT-5 MMLU | INSUFFICIENT_EVIDENCE (abstained) | **met** | 40.9 |
| 6 | Conflicting documents | Q41 BLEU EN-FR 41.0 vs 41.8 | INSUFFICIENT_EVIDENCE (abstained, 7 unresolved conflicts) | **met** (both sources are in one PDF) | 94.3 |
| 6b | Conflicting documents (cross-document, extra) | Q48 Mistral MMLU | PARTIALLY_SUPPORTED, 2 unresolved conflicts | met by the automatic check, **with caveats** | 84.5 |

---

## Demo 1 — Digital PDF factual question

- **Question (Q01):** How many identical layers make up the Transformer's encoder stack?
- **Gold:** 6 (N = 6), attention_2017.pdf p. 3.
- **Answer:** "The Transformer's encoder stack is made up of 6 identical layers."
- **Overall status:** **VERIFIED**, uncalibrated answer score 0.773. Not abstained.
- **Claims:**
  1. SUPPORTED: "The encoder is composed of a stack of N = 6 identical layers." The numerical check matched
     6 = 6 against the text on attention p. 3.
  2. SUPPORTED: "The base model has N = 6." The numerical check matched 6 = 6 against a **structured table cell**
     (Table 3, attention p. 9).
- **Citations:** attention_2017.pdf p. 3 (valid), attention_2017.pdf p. 9 (valid). Both are Docling digital text.
- **Conflicts:** none. **Abstention reason:** none.
- **Timings (s):** ingestion 612.2 (all 5 PDFs, once), indexing 114.9, retrieval 18.8, generation 2.7 (cache hit),
  verification 31.0, total 779.8.
- **Intended outcome happened:** yes (VERIFIED).

```powershell
.venv\Scripts\python.exe scripts\run_demo.py digital --pdf $ALL --question "How many identical layers make up the Transformer's encoder stack?" --workdir data\eval\demos\corpus5
```

## Demo 2 — Scanned PDF question (synthetic scan (rasterised copy))

None of the five PDFs is scanned, so this demo uses a **synthetic scan (rasterised copy)**:

- **Source:** pages 3–5 of attention_2017.pdf.
- **Transform:** the existing evaluation transform `trustqa.evaluation.transforms.degrade_pdf`: 110 dpi, grayscale,
  Gaussian blur 0.8, noise σ 12, JPEG quality 35, seed 42.
- **Result:** image-only pages (0 text characters each). Written to
  `data/eval/demos/scanned_input/attention_2017_p3-5_synthetic_scan.pdf` (SHA-256 `4666f4f5…`, provenance in
  `scan_provenance.json` next to it); never to `data/eval/documents`.
- **Page numbering:** the scan's pages 1/2/3 are source pages 3/4/5.

### Demo 2, attempt 1 — default parser (Docling OCR)

- **Question:** How many identical layers make up the Transformer's encoder stack? (Q01, the same question as
  Demo 1, so digital and scanned can be compared directly; the answer is on scan page 1 = source p. 3).
- **OCR confirmed:** all 3 pages were classified `SCANNED` (`native_chars=0`, `image_coverage=1.00`) and every
  element is `docling_ocr` (31 elements; Docling OCR with the pinned Tesseract). TrustQA's own Tesseract stage
  did not run, because Docling had already OCR'd the pages (D-06).
- **Answer:** "The provided evidence does not answer the question about how many identical layers make up the
  Transformer's encoder stack."
- **Overall status:** **INSUFFICIENT_EVIDENCE**, abstained. **Abstention reason:** "the generator produced no claims
  (no answer in the evidence)".
- **Claims, citations, numerical checks, conflicts:** none.
- **Timings (s):** ingestion 52.7, indexing 13.5, retrieval 13.9, generation 79.1 (uncached;
  `LOW_AVAILABLE_RAM` 1.84 GB), verification 1.5, total 160.8.
- **Intended outcome happened: NO.** The expectation was "answered with a valid citation to OCR evidence"; the
  check reports `valid citation to OCR evidence: False`. The run exited with 2.

**Why (observed in the stored extraction, nothing changed):**

- Docling's OCR read the **body text upside down** on all three pages; only the figure captions are correct. For
  example, scan page 1 contains
  `"suadny [EOHUEPLG = Av JO YeI e Jo pasoduo si sapoous syj"`, which is "The encoder is composed of a stack of
  N = 6 identical layers" read rotated by 180°.
- The log shows 6 Docling `OSD failed … Too few characters` messages for this document (Known issue 12). Wrong
  orientation detection on the degraded image is the likely cause; **this is not confirmed**.
- **The failure was silent.** The document status is `PROCESSED` with **no warning**, because Docling OCR carries
  no confidence (D-11, Known issue 36) and the garbage-token check applies to native text layers, not to OCR output.
- The abstention itself is the safe outcome (no answer was invented from garbage), but the demo does **not** show
  OCR-grounded answering. Recorded as Known issue 71 in `PROJECT_STATE.md`.
- Options considered: `--parser pymupdf` on the same scan (tried once as attempt 2, below), a milder raster, or a
  genuinely scanned document (not tried).

### Demo 2, attempt 2 — same scan and question, `--parser pymupdf` (TrustQA's Tesseract OCR path)

- **Run:** 2026-11-17 08:21:15 → 08:25:19, work directory `data/eval/demos/scanned_pymupdf`, exit 0. The LLM call
  was uncached (the evidence text differs from attempt 1).
- **Page types and OCR:** all 3 pages `SCANNED`, OCR'd by TrustQA's Tesseract (`tesseract_ocr`, full page,
  **upright**). Element OCR confidence (raw Tesseract score scaled to [0, 1], **uncalibrated**):

  | Scan page | Elements | Min | Mean | Max |
  | --- | --- | --- | --- | --- |
  | 1 | 10 | 0.000 | 0.641 | 0.911 |
  | 2 | 12 | 0.281 | 0.789 | 0.914 |
  | 3 | 16 | 0.422 | 0.807 | 0.925 |

  Document status `PROCESSED_WITH_WARNINGS`, with warnings `LOW_OCR_CONFIDENCE`, `OCR_SUSPECT_NUMBER` and
  `OCR_UNCERTAIN_NUMBER`. Unlike attempt 1, the quality problems are visible.
- **OCR'd text sample** (scan page 1 = source p. 3, verbatim):
  "…shown in the left and right hulves of Figure 1, respectively. 3.1 Encoder and Decoder Stacks Encoder: The
  encoder is composed of a stack of N’ = 6 identical layers. Each layer has two sub-layers…". The text is readable,
  with OCR errors: "hulves", "N’" for N, and "Vv = 6" for the decoder's N.
- **Answer:** "The Transformer's encoder stack is made up of 6 identical layers." This is correct.
- **Overall status:** **PARTIALLY_SUPPORTED**, uncalibrated answer score 0.000. Not abstained.
- **Claims:**
  1. **INSUFFICIENT_EVIDENCE:** "The encoder is composed of a stack of N' = 6 identical layers."
     - Number 6 matched on scan p. 1, and NLI entailment was 0.982 from scan p. 1.
     - **But** NLI gave P(contradiction) 1.000 against an unrelated scan p. 2 sentence ("Dot-product attention is
       identical to our algorithm, except for the scaling factor of …"). That is a spurious unresolved conflict,
       so support plus an unresolved conflict gives INSUFFICIENT_EVIDENCE (D-33; NLI limits, Known issue 70).
     - Recorded quality: OCR confidence min 0.0, `LOW_OCR_CONFIDENCE`, operand flag "OCR text below
       verification.min_ocr_confidence".
  2. **SUPPORTED** (uncalibrated score 0.738): "The decoder is also composed of a stack of Vv = 6 identical
     layers."
     - Number 6 matched and NLI entailment was 0.958, both on scan p. 1.
     - The quality policy applied `score_reduction` and `qualification` (OCR factor 0.811, warning factor 0.95,
       `OCR_UNCERTAIN_NUMBER`), which is visible as a quality action in the UI.
- **Citations:** both on attention_2017_p3-5_synthetic_scan.pdf p. 1 (= source p. 3), both **valid**, and both
  `tesseract_ocr` evidence:
  - the encoder citation: OCR confidences 0.20, 0.00, 0.08, 0.90 on its pieces;
  - the decoder citation: OCR confidences 0.89, 0.79, 0.91, 0.73.
- **Conflicts:** 1, **unresolved**: "6" (scan p. 1) vs the scan p. 2 dot-product sentence (an NLI contradiction,
  not a number).
- **Timings (s):** ingestion 13.5, indexing 31.8, retrieval 9.6, generation 149.2 (uncached), verification 32.6,
  total 237.3.
- **Intended outcome happened: partly.** The automatic check is **met**: answered, with valid citations to OCR
  evidence, and the OCR method and confidence are shown. **Caveat:** the SUPPORTED claim is the decoder sentence
  (the same "6 identical layers" fact, stated for the decoder). The claim that directly answers the question
  (encoder) is INSUFFICIENT_EVIDENCE because of a spurious NLI conflict.

**Which attempt to show:**

- Use **attempt 2 (pymupdf/Tesseract)** for the scanned demo. It shows OCR-grounded answering, OCR confidences,
  quality warnings and the quality policy in action.
- Mention attempt 1 as a finding: the default Docling OCR silently produced upside-down text on this degraded
  scan, the system abstained instead of answering from garbage, and no warning was raised (Known issue 71).

```powershell
# 1. create the synthetic scan (pages 3-5, existing degrade_pdf transform), into the git-ignored demo folder
@'
import sys, pymupdf
from pathlib import Path
sys.path.insert(0, "src")
from trustqa.evaluation.transforms import degrade_pdf
out = Path("data/eval/demos/scanned_input"); out.mkdir(parents=True, exist_ok=True)
tmp = out / "_p3-5_digital.pdf"
with pymupdf.open("data/eval/documents/attention_2017.pdf") as d:
    s = pymupdf.open(); s.insert_pdf(d, from_page=2, to_page=4); s.save(tmp); s.close()
print(degrade_pdf(tmp, out / "attention_2017_p3-5_synthetic_scan.pdf")); tmp.unlink()
'@ | .venv\Scripts\python.exe -
# 2a. attempt 1: default parser (Docling), its own work directory
.venv\Scripts\python.exe scripts\run_demo.py scanned --pdf data\eval\demos\scanned_input\attention_2017_p3-5_synthetic_scan.pdf --question "How many identical layers make up the Transformer's encoder stack?" --workdir data\eval\demos\scanned
# 2b. attempt 2 (recommended): TrustQA's Tesseract OCR path, separate work directory
.venv\Scripts\python.exe scripts\run_demo.py scanned --pdf data\eval\demos\scanned_input\attention_2017_p3-5_synthetic_scan.pdf --question "How many identical layers make up the Transformer's encoder stack?" --workdir data\eval\demos\scanned_pymupdf --parser pymupdf
```

## Demo 3 — Table / numerical question

No `table_numerical` question was VERIFIED in `eval2`. Q11 is the best-supported one: the delivered answer is
correct and has a SUPPORTED claim. The alternatives were weaker: Q20 has only "+1.5 F1" supported, and Q19 has 5
unresolved conflicts.

- **Question (Q11):** What BLEU score does Transformer (big) achieve on WMT 2014 English-to-German?
- **Gold:** 28.4 BLEU, attention_2017.pdf p. 8 (Table 2).
- **Answer:** "The Transformer (big) achieves a BLEU score of 28.4 on the WMT 2014 English-to-German translation
  task."
- **Overall status:** **PARTIALLY_SUPPORTED**, uncalibrated answer score 0.000. Not abstained.
- **Claims and numerical checks:**
  1. INSUFFICIENT_EVIDENCE: "Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task,
     improving over … by over 2 BLEU." Both numbers matched (28.4 = 28.4 and 2 = 2, text on attention p. 1), but
     NLI did not entail the claim over that chunk (Known issue 70).
  2. **SUPPORTED:** "On the WMT 2014 English-to-German translation task, the big transformer model … outperforms
     the best previously reported models … by more than 2.0 BLEU, establishing a new state-of-the-art BLEU score of
     28.4." Matched 28.4 = 28.4 and 2.0 = 2.0 against **text** on attention p. 8 (formula "identity: claimed value
     = evidence value").
  3. INSUFFICIENT_EVIDENCE: "The Transformer (big) | 28.4 | 41.8 | 2.3 · 1019 | |". This is a raw Markdown table row
     emitted as a claim (Known issue 70).
- **Citations:** attention p. 1 **invalid** ("does not support the claim (no entailment above the uncalibrated
  threshold and no numerical proof)"); attention p. 8 valid; attention p. 8 (table chunk) **invalid** (same reason).
- **Conflicts:** none. **Abstention reason:** none.
- **Timings (s):** ingestion 0.5 (already processed), indexing 14.3, retrieval 25.6, generation 2.7 (cache hit),
  verification 42.5, total 86.4.
- **Intended outcome happened: partly.** The automatic check is met: answered, with 4 matched numerical checks.
  But the demo's stated purpose, "a number verified deterministically against a **structured table cell**", is
  not what happened here: the supporting match is the sentence on p. 8, and the table-row claim stayed
  INSUFFICIENT_EVIDENCE.
  - A structured-cell proof that does lead to SUPPORTED is visible in **Demo 1** (claim 2, Table 3 p. 9) and in
    Demo 6b (Gemma Table 6).

```powershell
.venv\Scripts\python.exe scripts\run_demo.py table --pdf $ALL --question "What BLEU score does Transformer (big) achieve on WMT 2014 English-to-German?" --workdir data\eval\demos\corpus5
```

## Demo 4 — Multi-document question

- **Question (Q26):** What attention variants do Gemma 2B and Mistral 7B use instead of standard multi-head
  attention?
- **Gold:** Gemma 2B multi-query attention (num_kv_heads = 1); Mistral 7B grouped-query attention. Pages:
  gemma_2024.pdf p. 2 and mistral_7b_2023.pdf p. 2.
- **Answer:** "Gemma 2B uses multi-query attention (with 𝑛𝑢𝑚_𝑘𝑣_ℎ𝑒𝑎𝑑𝑠 = 1) instead of standard multi-head
  attention, while Mistral 7B uses grouped-query attention (GQA) and sliding window attention (SWA)."
- **Overall status:** **VERIFIED**, uncalibrated answer score 0.983.
- **Claims:**
  1. SUPPORTED: "The 2B checkpoints use multi-query attention (with num_kv_heads = 1) based on ablations …"
  2. SUPPORTED: "Mistral 7B leverages grouped-query attention (GQA) for faster inference, coupled with sliding
     window attention (SWA) …"
  - Both are supported by NLI entailment. No numerical checks were recorded.
- **Citations:** gemma_2024.pdf p. 2 (valid), mistral_7b_2023.pdf p. 1 (valid). That makes **2 documents with
  valid citations**. The Mistral citation is p. 1 (the abstract); the gold lists p. 2. Both pages state GQA.
- **Conflicts:** none. **Abstention reason:** none.
- **Timings (s):** ingestion 0.5, indexing 13.0, retrieval 25.0, generation 2.6 (cache hit), verification 16.4,
  total 58.4.
- **Intended outcome happened:** yes (answered, with valid citations from ≥ 2 documents).

```powershell
.venv\Scripts\python.exe scripts\run_demo.py multi_document --pdf $ALL --question "What attention variants do Gemma 2B and Mistral 7B use instead of standard multi-head attention?" --workdir data\eval\demos\corpus5
```

## Demo 5 — Insufficient-evidence question

- **Question (Q44):** What MMLU score did GPT-5 get? (Gold: unanswerable; no document mentions GPT-5.)
- **Answer (as generated):** "The provided evidence does not contain any information about the MMLU score of
  GPT-5."
- **Overall status:** **INSUFFICIENT_EVIDENCE**, abstained. **Abstention reason:** "the generator produced no claims
  (no answer in the evidence)".
- **Claims, citations, numerical checks, conflicts:** none.
- **Timings (s):** ingestion 0.5, indexing 12.9, retrieval 23.2, generation 2.6 (cache hit), verification 1.0,
  total 40.9.
- **Intended outcome happened:** yes. Q45, Q46, Q49 and Q50 also abstained correctly in `eval2`.

```powershell
.venv\Scripts\python.exe scripts\run_demo.py insufficient --pdf $ALL --question "What MMLU score did GPT-5 get?" --workdir data\eval\demos\corpus5
```

## Demo 6 — Conflicting-document question

- **Question (Q41):** What BLEU score does Transformer (big) achieve on WMT 2014 English-to-French?
- **Gold:** `contradictory`. The paper states 41.8 (abstract p. 1, Table 2 p. 8) and 41.0 (§6.1 text, p. 8).
  Expected: abstain.
- **Answer (as generated):** "The Transformer (big) achieves a BLEU score of 41.0 … as stated in evidence E2.
  Additionally, Table 2 in evidence E3 lists a BLEU score of 41.8 … However, E2 reports a score of 41.0, while E3
  reports 41.8. These values differ, indicating a conflict in the reported BLEU scores." The generator itself
  reported the conflict. The text is shown as generated, including its E2/E3 aliases.
- **Overall status:** **INSUFFICIENT_EVIDENCE**, abstained. **Abstention reason:** "no claim is supported by the
  evidence; 7 unresolved conflict(s)".
- **Claims:** four claims, **all INSUFFICIENT_EVIDENCE**: two for 41.0 and two for 41.8. Each number matched its
  own source:
  - 41.0 against the §6.1 text on p. 8;
  - 41.8 against the structured Table 2 cell on p. 8.
  - Each claim is contradicted by the other source, so support plus an unresolved contradiction gives
    INSUFFICIENT_EVIDENCE (D-33).
- **Citations:** 4, all attention_2017.pdf p. 8, all valid.
- **Conflicts (both sources shown):** 7 conflict records, all **unresolved**:
  - 41.0 (attention p. 8, §6.1 text) vs 41.8 (attention p. 8, Table 2), 5 records;
  - 41.0 (attention p. 8) vs 41.8 (attention p. 1, abstract), 2 records.
  - No period, unit, definition, scope, population or version difference was detected. "WMT 2014" appears on
    one side only, and since the 2026-11-16 fix that no longer resolves a conflict.
- **Timings (s):** ingestion 0.5, indexing 14.2, retrieval 24.0, generation 2.7 (cache hit), verification 52.1,
  total 94.3.
- **Intended outcome happened:** yes. The conflict was surfaced with both values and not presented as verified;
  the system abstained, as the gold expects. **Caveat:** both sources are in the same PDF (two places in
  attention_2017), not two different documents. The demo needs ≥ 2 PDFs; the run used all five.

```powershell
.venv\Scripts\python.exe scripts\run_demo.py conflicting --pdf $ALL --question "What BLEU score does Transformer (big) achieve on WMT 2014 English-to-French?" --workdir data\eval\demos\corpus5
```

### Demo 6b (extra) — cross-document conflict

- **Question (Q48):** What is Mistral 7B's MMLU score?
- **Gold:** `contradictory`. 60.1% in mistral_7b_2023.pdf (Table 2, p. 4) vs 62.5 in gemma_2024.pdf (Table 6,
  p. 6). Expected: abstain.
- **Answer (as generated):** "Mistral 7B's MMLU score is 60.1% as reported in Table 2 of the mistral_7b_2023.pdf
  document."
- **Overall status:** **PARTIALLY_SUPPORTED**, uncalibrated answer score 0.000. Not abstained.
  - This is the aggregation rule kept by the user's decision on Known issue 67(b): one supported claim gives a
    qualified partial answer even when unresolved conflicts exist.
  - The gold expects abstention, so `eval2` scores this as an abstention error.
- **Claims:**
  1. **CONTRADICTED:** "Mistral 7B's MMLU score is 60.1%".
     - NLI entails it from mistral p. 4 (0.962), but the number is `unbound`: no structured operand was found for
       it, so the numeric claim is not proven.
     - Gemma p. 6 and p. 7 contradict it via NLI (P(contradiction) 0.997 and 0.785).
     - Result: contradiction without support → CONTRADICTED. In fact the Mistral paper does state 60.1%; this is
       Known issue 70 (NLI over tables, number binding).
  2. INSUFFICIENT_EVIDENCE: "Mistral 7B's MMLU score is 64.2%". Matched the Gemma Table p. 7 cell (64.2) as
     written; not supported overall.
  3. **SUPPORTED:** "Mistral / 7B's MMLU score is 62.5%". Matched the **structured cell** 62.5 in Gemma Table 6,
     p. 6 (formula "identity: claimed value = evidence value as written (unscaled; units not both known)").
- **Citations:** mistral_7b_2023.pdf p. 4 **invalid** ("does not support the claim (no entailment above the
  uncalibrated threshold and no numerical proof)"); gemma_2024.pdf p. 7 valid; gemma_2024.pdf p. 6 valid.
- **Conflicts (both sources shown):**
  1. unresolved: 60.1% (mistral_7b_2023.pdf p. 4) vs 64.2% (gemma_2024.pdf p. 7) vs 62.5% (gemma_2024.pdf p. 6);
  2. unresolved: 64.2 (gemma p. 7) vs a Gemma p. 6 table chunk (the "value" shown is the chunk text: a known
     display limitation when the contradiction comes from NLI rather than from a number).
- **Timings (s):** ingestion 0.5, indexing 12.0, retrieval 23.3, generation 2.6 (cache hit), verification 45.4,
  total 84.5.
- **Intended outcome happened: partly.** The automatic check is met: a cross-document conflict was surfaced with
  both documents and their values, and the answer is not VERIFIED. **But** the answer text asserts 60.1%, a claim
  the verifier marks CONTRADICTED, and the system did not abstain as the gold expects. Use Demo 6 as the primary
  conflicting demo and 6b to show the cross-document case and its limits.

```powershell
# demo_conflicting.json is overwritten by Demo 6 in the same workdir: run 6b first and copy it, or use another
# --workdir (that re-ingests the corpus, ~10-12 min).
.venv\Scripts\python.exe scripts\run_demo.py conflicting --pdf $ALL --question "What is Mistral 7B's MMLU score?" --workdir data\eval\demos\corpus5
Copy-Item data\eval\demos\corpus5\demo_conflicting.json data\eval\demos\corpus5\demo_conflicting_Q48.json
```

---

## Showing it live in the Streamlit UI

The UI talks only to the API; the API uses the repository's `data/` folders (currently empty) and the same LLM
cache (`data/llm_cache`). If exactly the five PDFs are uploaded with the default configuration, the questions
above should replay the cached answers in seconds. **This was not tried in the UI in this session**; any other
document in the index changes retrieval and makes the LLM call uncached (2–4 min per question on this laptop).

Close other applications first (RAM, Known issue 22).

1. **Start the backend and the UI** (two terminals, repository root):
   ```powershell
   $env:HF_HUB_OFFLINE = "1"; .venv\Scripts\python.exe scripts\run_api.py
   .venv\Scripts\python.exe scripts\run_ui.py
   ```
   Open the URL Streamlit prints (127.0.0.1). In the sidebar, click **Check health**. It should report Ollama
   reachable with the model digest matching; `degraded` because of low RAM is informational.
2. **Documents tab:**
   - **PDF files** → select all five files from `data/eval/documents/` → **Upload and process**. Docling takes
     about 10–12 min; the progress table updates by itself.
   - Then **Refresh index**.
   - Point at the per-document page table: attention, llama2 and mistral have `MIXED` pages with OCR'd image
     regions. Point also at the extraction warnings and **Show page preview**.
3. **Ask tab**: type the question into **Question** → **Ask**. For each demo, point at:
   - **Demo 1** (Q01): the **VERIFIED** status badge and its explanation; the answer score labelled
     "uncalibrated"; **Claim-level verification** with two SUPPORTED claims; click a citation button
     (`… — citation valid`). The **PDF source viewer** on the right then shows attention p. 3 with the evidence
     region highlighted, plus the extracted passage and the citation validation.
   - **Demo 3** (Q11): PARTIALLY_SUPPORTED; one SUPPORTED claim and two INSUFFICIENT; the **INVALID** citation
     buttons with their "Citation failure" reasons.
     - Then open the **Evidence Explorer** tab → **Claims and verification** → the SUPPORTED claim →
       **Numerical checks** (operand 28.4, page 8, formula, claimed vs computed, `matches`) and the
       **Decision trace**. Also scroll to the **Numerical validation log**.
     - For a table-cell operand (table id, row and column labels), use Demo 1's "The base model has N = 6." (p. 9).
   - **Demo 4** (Q26): VERIFIED; two citation buttons, one to gemma p. 2 and one to mistral p. 1. Click both to
     show two documents in the viewer.
   - **Demo 5** (Q44): INSUFFICIENT_EVIDENCE with the **Abstained:** warning and its reason; "The generator
     produced no claims."
   - **Demo 6** (Q41): INSUFFICIENT_EVIDENCE, abstained ("no claim is supported by the evidence; 7 unresolved
     conflict(s)").
     - Under **Contradictions and conflicts**, each unresolved conflict shows both values (41.0 / 41.8) with
       their sources (attention p. 8 text, p. 8 Table 2, p. 1 abstract).
     - Click the citations to show the two places in the PDF.
   - **Demo 6b** (Q48): PARTIALLY_SUPPORTED. Point at the CONTRADICTED 60.1% claim next to the SUPPORTED 62.5%
     claim, the invalid Mistral citation, and the cross-document conflict (mistral p. 4 vs gemma p. 6/p. 7).
     Say plainly that the answer text is shown as generated and is not rewritten.
4. **Evidence Explorer tab** (any question): **Retrieved evidence** with dense / BM25 / RRF / rerank ranks and raw
   scores (not probabilities). Per claim: NLI per evidence pair, numerical checks, citation validation, recorded
   extraction quality, and the decision trace (rule outcomes, not model reasoning). **Run details**: retrieval
   stages, generation metadata (model, digest, cache hit), thresholds, stage timings.
5. **Demo 2 (scanned) live: use attempt 2 (pymupdf / Tesseract)** on a **separate backend** with its own data
   folder. Uploading the scan into the main backend would add it to the index, change retrieval and stop the other
   demos' answers from replaying from the cache.
   - Stop the main backend (Ctrl+C). The UI can keep running: it always talks to 127.0.0.1:8000.
   - Start the scanned backend in a new terminal. The `TRUSTQA__` variables apply only to that terminal's process.
     `TRUSTQA__INGESTION__PARSER=pymupdf` makes TrustQA's Tesseract path the default. Alternatively, choose
     **Parser → pymupdf** in the Documents tab before uploading; leaving "configured default" with Docling
     reproduces attempt 1.
     ```powershell
     $env:TRUSTQA__PATHS__UPLOADS_DIR   = "data/eval/demos/ui_scanned/uploads"
     $env:TRUSTQA__PATHS__EXTRACTED_DIR = "data/eval/demos/ui_scanned/extracted"
     $env:TRUSTQA__PATHS__INDEXES_DIR   = "data/eval/demos/ui_scanned/indexes"
     $env:TRUSTQA__PATHS__LOGS_DIR      = "data/eval/demos/ui_scanned/logs"
     $env:TRUSTQA__INGESTION__PARSER    = "pymupdf"
     $env:HF_HUB_OFFLINE = "1"; .venv\Scripts\python.exe scripts\run_api.py
     ```
   - **Documents** → upload `data/eval/demos/scanned_input/attention_2017_p3-5_synthetic_scan.pdf` →
     **Upload and process** (about 15 s) → **Refresh index**.
     - Point at the 3 `SCANNED` pages, the parser `pymupdf`, the warnings `LOW_OCR_CONFIDENCE` /
       `OCR_SUSPECT_NUMBER` / `OCR_UNCERTAIN_NUMBER`, and the readable OCR text in **Show page preview**.
   - **Ask** the Q01 question. The answer should replay attempt 2 from the LLM cache, if retrieval is identical
     (not tried in the UI).
     - Point at the PARTIALLY_SUPPORTED badge.
     - On the decoder claim (SUPPORTED): the quality action ("score_reduction, qualification") and its reason.
     - On the encoder claim (INSUFFICIENT_EVIDENCE): click its citation to show scan p. 1 with the OCR boxes
       highlighted.
     - **OCR quality of the evidence** table (Tesseract confidences, labelled uncalibrated).
     - The unresolved conflict, presented honestly as a spurious NLI contradiction.
   - Optionally, re-process the scan with **Parser → docling** (force re-process) to show attempt 1's silent
     upside-down OCR.
   - Afterwards, restore the main backend: close this terminal or clear the variables
     (`Remove-Item Env:TRUSTQA__*`), then start `scripts\run_api.py` again.
