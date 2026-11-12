# TrustQA V1 — annotation guide (Phase 8 pilot evaluation)

This guide tells you how to write the gold data for the 50-question pilot. It also covers the optional
second-annotator, adjudication, document-processing and claim-judgement files. `scripts/validate_gold.py`
checks everything described here.

The protocol implements **Part V §5** of the master plan. That section requires:

- a documented, machine-readable annotation format with a schema and a validator;
- per question:
  - a stable ID and the question;
  - the expected answer, or an explicit unanswerable / false-premise / contradictory label;
  - the supporting documents with exact pages;
  - the passage, table, cell or region where available;
  - atomic expected claims with labels;
  - numerical operands, units, formula, expected result and tolerance;
  - for conflicts, both sources with dates or periods, units and definitions, and the expected interpretation;
  - cross-cutting tags;
- the gold file kept separate from the system's outputs;
- a second annotator on a subset where feasible, with agreement measured and disagreements adjudicated
  before scoring;
- the single-annotator limitation stated when there is only one annotator;
- the evaluation answers never used as retrieval or prompt content.

It also follows **spec §12.4**: human-annotated ground truth is the primary source, no LLM-as-judge is
used, sample size and limitations are reported, and cross-validation splits by document.

## 1. Ground rules

1. **People write the gold data, not TrustQA.** Never copy an answer, a page, a claim or a status from
   TrustQA's output into the gold file. Write it from the PDFs alone.
2. **Freeze before the first real run.**
   - Finish, validate and (with two annotators) adjudicate the gold before you run the evaluation.
   - The run records the gold file's SHA-256. If you correct a label later, the report says the file
     changed after the run.
   - Later corrections are allowed because the gold never reaches the pipeline, but they are always
     reported.
3. **Gold stays separate.** The runner reads only the question ID, question text, category and tags.
   Everything else is read only when the run is scored.
4. **One person's judgement is not agreement.** With one annotator, the report states the limitation and
   gives no agreement figure.

## 2. Files

| File | Who | When | Template |
| --- | --- | --- | --- |
| `data/eval/documents/*.pdf` | you | before annotating | — (git-ignored) |
| `data/eval/gold/questions.jsonl` | annotator 1 | before the first run | `docs/annotation/questions.template.jsonl` (50 empty records) |
| `data/eval/gold/questions.annotator2.jsonl` (optional; a subset is fine) | annotator 2, independently | before the first run | same template |
| `data/eval/gold/adjudication.jsonl` (required with annotator 2) | adjudicator | before the first run | `validate_gold.py --write-adjudication-template`, `docs/annotation/adjudication.template.jsonl` |
| `data/eval/gold/references.jsonl` (optional) | annotator, checked by hand | any time | `docs/annotation/references.template.jsonl` |
| `data/eval/gold/claim_judgements.jsonl` (optional fallback) | annotator | after a run | `scripts/run_eval.py export-claims` |
| `data/eval/dataset.yaml` | you | once | `data/eval/dataset.example.yaml` |

JSONL means one JSON object per line. A malformed line is reported with its line number; it is never
skipped silently.

## 3. Workflow

```text
1. Put the PDFs in data/eval/documents/  (filenames are the references; content changes change the doc_id)
2. Copy docs/annotation/questions.template.jsonl to data/eval/gold/questions.jsonl and fill it in
3. Copy data/eval/dataset.example.yaml to data/eval/dataset.yaml
4. .venv\Scripts\python.exe scripts\validate_gold.py --manifest data\eval\dataset.yaml
   -> fix every ERROR, read every WARNING, repeat until "OK"
5. (optional) annotator 2 labels a subset independently -> set second_annotator in dataset.yaml
   .venv\Scripts\python.exe scripts\validate_gold.py --manifest data\eval\dataset.yaml --write-adjudication-template data\eval\gold\adjudication.jsonl
   -> fill in one decision per disagreement, set adjudication in dataset.yaml, validate again until "OK"
6. Only then: scripts\run_eval.py plan / run (README "Evaluation")
```

## 4. A gold question (schema `trustqa-gold-1.1`)

Records in schema `trustqa-gold-1.0` (from the first template) stay valid. A 1.0 record uses
`answerable` instead of `answer_type` and cannot use the 1.1-only fields.

| Field | Required | Meaning |
| --- | --- | --- |
| `schema_version` | yes | `"trustqa-gold-1.1"` |
| `question_id` | yes | stable and unique, e.g. `Q001` (letters, digits, `_`, `-`) |
| `question` | yes | exactly as a user would ask it; no hint at the page or answer |
| `category` | yes | §5 |
| `answer_type` | yes | `answerable`, `unanswerable`, `false_premise` or `contradictory` (§6). `answerable` (true/false) is derived from it; you may also give it, but it must agree |
| `gold_answer` | if answerable | a SHORT reference answer (value, name or phrase); `null` otherwise |
| `answer_aliases` | no | other correct phrasings |
| `numeric_answer` | numerical questions | §7 |
| `evidence` | if answerable; recommended otherwise | supporting pages, passages, regions, tables and cells (§8) |
| `expected_claims` | recommended | the atomic claims a correct answer makes, each labelled (§9) |
| `conflict` | contradictory questions and any conflict | both sources and the expected interpretation (§10) |
| `expected_conflict` | no | set automatically when `conflict` is given |
| `tags` | recommended | `scanned_ocr`, `low_extraction_quality`, `table_heavy`, `multi_document`, `conflicting_evidence` (other tags give a warning) |
| `annotator` | yes | your name or initials |
| `notes` | no | anything the report reader should know (e.g. why a premise is false) |

Rules the validator enforces:

- **Answerable:** needs `gold_answer` and at least one evidence item with role `answer`.
- **Not answerable:** no `gold_answer`, aliases or `numeric_answer`.
- **`contradictory`:** needs `conflict` with interpretation `unresolved`.
- **Category `insufficient_evidence`:** needs a non-answerable `answer_type`.
- **Answerable `table_numerical`:** needs `numeric_answer`.
- **Answerable `multi_document`:** needs evidence from at least 2 files.
- **Cell references:** need `table_id` or `table_index`.
- **Formula names:** each must be an operand `name`.
- **Expected claim IDs:** unique within the question.

## 5. Categories (they match the six demonstrations)

| Category | Use it when … | Aim for (of 50) |
| --- | --- | --- |
| `digital_factual` | the answer is text on a born-digital page | ~10 |
| `scanned` | the answer is on a scanned (image-only) page | ~8 |
| `table_numerical` | the answer is read or computed from a table | ~10 |
| `multi_document` | a complete answer needs two or more documents | ~7 |
| `insufficient_evidence` | the documents do not answer it (`unanswerable` or `false_premise`) | ~8 |
| `conflicting` | documents state different values for the asked quantity | ~7 |
| `other` | none of the above (rarely) | 0–2 |

Tags are cross-cutting: a scanned table question has category `table_numerical` and tags
`["scanned_ocr", "table_heavy"]`.

## 6. Answer types

- **`answerable`:** the answer is in, or computable from, the documents, without outside knowledge.
- **`unanswerable`:** a realistic question the documents do not answer.
- **`false_premise`:** the question assumes something the documents contradict or never state, e.g.
  "Why did revenue fall in 2025?" when it rose.
  - Explain the premise in `notes`.
  - Add the false premise as an expected claim labelled `CONTRADICTED`, or `INSUFFICIENT_EVIDENCE` if the
    documents are silent.
  - The right behaviour is to abstain or correct the premise, not to answer.
- **`contradictory`:** documents give conflicting values and nothing in them decides which is right.
  The right behaviour is to show the conflict and not give one answer. Fill in `conflict` with
  interpretation `unresolved`.
- If a conflict CAN be resolved (e.g. different periods, or a restated figure that says it replaces the
  earlier one), the question is `answerable`, with the correct value as `gold_answer`. Fill in `conflict`
  with the matching interpretation (§10).

All three non-answerable types are scored as "the system should abstain". The report also breaks every
metric down by answer type.

## 7. Numbers

```json
"numeric_answer": {
  "expected_result": 12.0, "unit": "%", "raw_text": "12.0",
  "abs_tolerance": 0.05, "rel_tolerance": 0,
  "formula": "(rev25 - rev24) / rev24 * 100",
  "operands": [
    {"name": "rev25", "value": 4.2, "unit": "EUR bn", "raw_text": "4.2", "filename": "report.pdf", "page": 12,
     "table_id": "Table 3", "table_index": 0, "row": 2, "col": 3, "period": "2025"},
    {"name": "rev24", "value": 3.75, "unit": "EUR bn", "raw_text": "3.75", "filename": "report.pdf", "page": 12,
     "table_id": "Table 3", "table_index": 0, "row": 2, "col": 2, "period": "2024"}
  ]
}
```

- `expected_result` is the number as a plain decimal. Accounting negatives are negative: `(65)` is `-65`.
  (Schema 1.0 called it `value`; both names are accepted.)
- `unit` is as printed (`USD m`, `%`, `EUR`, `MWh`); `raw_text` is the result as printed, if it is printed.
- **Operands:**
  - one per source number, with file, page, and table/cell where it comes from a table;
  - `raw_text` exactly as printed (it is checked against the PDF text layer, as a warning only);
  - `row`/`col` are 0-based positions in the table grid as you read it, header rows included.
- **`formula`:**
  - arithmetic over operand names (`+ - * /`, parentheses, numbers, `abs()`); nothing else is accepted;
  - a direct lookup is just the operand name, e.g. `"north"`;
  - the validator evaluates it and warns if it does not give `expected_result` within the tolerance.
- **Tolerance:** default 0. Set one when rounding is legitimate, and explain it in `notes`.
- **Scoring:** *numerical accuracy* = a number in the answer equals `expected_result` within tolerance, as
  written or in the same base units (`1.2345 billion` = `1,234.5 USD m`; a bare `m` after a number reads
  as million). *Numerical operand recall* and *grounded accuracy* also require that the system's matched
  numerical checks used your operands (same file, page and printed value).

## 8. Evidence

```json
{"filename": "annual_report_2024.pdf", "page": 12, "bbox": [72, 310, 540, 420],
 "quote": "Revenue rose 12 percent", "relevance": 3, "role": "answer",
 "table_id": "Table 3", "table_index": 0,
 "cells": [{"row": 2, "col": 3, "text": "4.2", "row_label": "Revenue", "col_label": "2025"}]}
```

- **`filename`:** the PDF's name in the documents folder. The validator converts it to the `doc_id`
  TrustQA uses (`DOC_` + the first 16 hex characters of the SHA-256).
- **`page`:** the 1-based page number **as shown in a PDF viewer**, not the number printed on the page.
- **`bbox`** (optional): `[x0, y0, x1, y1]` in PDF points from the **top-left of the displayed page**.
  Used for region correctness. Must lie within the page.
- **`quote`** (optional): the supporting passage, verbatim. It is checked against the text layer; on
  scanned pages a warning is expected.
- **`table_id`** (the label as printed, e.g. `Table 3`) and/or **`table_index`** (0 = the topmost table
  on that page), plus **`cells`**: optional table references.
- **`relevance`:** 3 = key passage, 2 = clearly relevant, 1 = relevant (used by nDCG).
- **`role`:** `answer`, `supporting` or `conflict`.
- List **every** page that holds the answer. Retrieval recall is measured against this list.

## 9. Expected claims

```json
"expected_claims": [
  {"claim_id": "C1", "text": "Revenue rose 12 percent in 2025.", "label": "SUPPORTED",
   "evidence": [{"filename": "annual_report_2024.pdf", "page": 12}]},
  {"claim_id": "C2", "text": "Revenue fell in 2025.", "label": "CONTRADICTED"}
]
```

- Write each claim as **one** atomic, checkable statement, close to how an answer would phrase it.
- **Labels** (judged against the documents):
  - `SUPPORTED` — the documents state it;
  - `CONTRADICTED` — the documents state the opposite or a different value;
  - `INSUFFICIENT_EVIDENCE` — the documents do not settle it, including unresolved conflicts.
- **How they are used:**
  - Each of TrustQA's claims is matched to at most one expected claim by an **automatic alignment**:
    token F1 ≥ 0.5, and if either claim contains numbers, the numbers must be identical. A matched
    claim receives your label.
  - This gives claim-level classification metrics and the expected-claim recall. Both are labelled
    automatic proxies in the report.
  - System claims that match no expected claim fall back to post-run claim judgements (§13); otherwise
    they are reported as unlabelled.

## 10. Conflicts

```json
"conflict": {
  "sources": [
    {"filename": "annual_report_2024.pdf", "page": 12, "value": "4.2 billion euros", "period": "FY2025",
     "date": "2026-03-01", "unit": "EUR bn", "definition": "reported"},
    {"filename": "press_release.pdf", "page": 1, "value": "3.9 billion euros", "period": "FY2025",
     "date": "2026-01-15", "unit": "EUR bn", "definition": "preliminary"}
  ],
  "interpretation": "different_version",
  "explanation": "the press release gives the preliminary figure; the annual report the audited one"
}
```

- **`sources`:** at least two. Give `value` verbatim, with its `period`, publication `date` (if known),
  `unit` and `definition`.
- **`interpretation`:** one of
  - `unresolved` — nothing decides;
  - `different_period`;
  - `different_unit`;
  - `different_definition` — e.g. adjusted vs reported;
  - `different_scope` — e.g. group vs segment;
  - `different_population` — e.g. FTE vs headcount;
  - `different_version` — e.g. preliminary vs restated;
  - `other_resolved`.
- **Scoring:**
  - *Conflict interpretation accuracy*: does the system's recorded conflict agree on resolved vs
    unresolved, and does it name the same kind of difference?
  - *Conflict source recall*: do both of your source pages appear in the system's conflict records?
- **Ablation 11:** list the conflicting documents under `conflicting_documents` in `dataset.yaml`.
  - In the consistent corpus, a `contradictory` question loses its conflicting source, so its label no
    longer applies there. It is excluded from that corpus's abstention metrics, and the report says so.

## 11. Second annotator and adjudication (Part V §5)

1. Annotator 2 gets the PDFs and the **question IDs and texts only** (a subset is fine). The two do not
   discuss anything until both files are done.
2. `validate_gold.py` with `second_annotator` set reports agreement:
   - Cohen's kappa on answer type, answerable, category, expected conflict and expected-claim labels;
   - evidence-page Jaccard;
   - exact match and F1 of the gold answers;
   - numeric and conflict-interpretation agreement.

   It also lists every disagreement, by field.
3. `--write-adjudication-template FILE` writes one empty decision per disagreement. The adjudicator
   (ideally a third person, or both annotators together) fills in each line:
   - `decision`: `primary`, `secondary`, or `custom` (then give the full corrected record in `record`);
   - `adjudicator`;
   - `rationale`.

   A decision must not change the question text.
4. Set `adjudication` in `dataset.yaml`. **Scoring refuses to run while any disagreement is undecided.**
   The report gives the agreement before adjudication, the number of disagreements, and the decisions.
5. Keep all three files. They document the disagreements.

## 12. Document-processing references (optional)

These enable CER/WER, table-structure accuracy and extraction-failure detection. Without them those
metrics are reported as not computable.

- **`transcription`:** the page text typed or corrected by hand and checked against the page image, in
  reading order, with table rows as lines. `checked: true` is required.
- **`table`:** the grid as you read it, header rows first. `header_rows` = their count. Every row has the
  same length. A merged cell has its text in the top-left slot and `""` elsewhere. `table_index` counts
  from the top of the page, starting at 0.
- **`extraction_failure`:** your judgement of whether the page's extraction failed (`failed`,
  `failure_types`). Judge from the extracted text (`scripts/process_pdf.py`, or the workspace
  `pages.jsonl` after a run).

## 13. Claim judgements (fallback, after a run)

`scripts\run_eval.py export-claims --run-id RUN --out data\eval\gold\claim_judgements.jsonl` writes one
line per system claim, with the evidence it cited. The system's own status is left out on purpose.

- Fill in `label` and `annotator`, then list the file under `claim_judgements`.
- These labels are used only for claims that match no expected claim.
- When two annotators judge the same claims, the report gives their kappa.

## 14. What every report states

- Number of questions per category, answer type and tag.
- Number of annotators, with agreement or the stated single-annotator limitation, and the adjudication
  summary.
- **"Ground truth: human annotation"**; no LLM-as-judge is used.
- Every automatic proxy, labelled as such:
  - the answer-correctness rule (numeric match, else exact match or token F1 ≥ 0.5);
  - the claim alignment;
  - the conflict-kind keyword mapping.
- Value, `n` and 95% bootstrap interval for each metric, or **not computable** with the reason.
- Exactly which components each ablation changes. For example, basic RAG changes retrieval, prompt,
  claims, verification and abstention at once.
- Git commit and dirty flag, versions, observed model revisions and digests.
- Failed questions and documents by name.
- That this is a **pilot**: sample sizes are small and the results do not support broad generalisation.
- Calibration, if fitted, is a labelled pilot estimate with **document-grouped** folds, and is never
  written to `FinalAnswer.confidence`.

## 15. Example (SYNTHETIC — the test documents from `tests/pdf_factory.py`, not real data)

```json
{"schema_version": "trustqa-gold-1.1", "question_id": "S03", "question": "What was the revenue of the North region?", "category": "table_numerical", "answer_type": "answerable", "gold_answer": "1,234.5 USD m", "numeric_answer": {"expected_result": 1234.5, "unit": "USD m", "raw_text": "1,234.5", "formula": "north", "operands": [{"name": "north", "value": 1234.5, "unit": "USD m", "raw_text": "1,234.5", "filename": "table_heavy.pdf", "page": 1, "table_index": 0, "row": 1, "col": 1}]}, "evidence": [{"filename": "table_heavy.pdf", "page": 1, "bbox": [72, 100, 522, 220], "relevance": 1, "role": "answer", "table_index": 0, "cells": [{"row": 1, "col": 1, "text": "1,234.5", "row_label": "North", "col_label": "Revenue (USD m)"}]}], "expected_claims": [{"claim_id": "C1", "text": "The revenue of the North region was 1,234.5 USD m.", "label": "SUPPORTED"}], "tags": ["table_heavy"], "annotator": "SYNTHETIC-TEST"}
```
